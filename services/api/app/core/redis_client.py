"""Lightweight zero-dependency RESP2 Redis client and queue helpers."""

from __future__ import annotations

import json
import logging
import os
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

LOGGER = logging.getLogger("api.core.redis_client")

DEFAULT_REDIS_TIMEOUT_SEC = 1.5
DEFAULT_JOB_TTL_SECONDS = 86400


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_redis_url() -> str:
    return str(os.getenv("REDIS_URL", "")).strip()


def get_queue_backend_mode() -> str:
    return str(os.getenv("QUEUE_BACKEND", "auto")).strip().lower() or "auto"


class RedisRespClient:
    """Minimal synchronous RESP2 TCP client supporting queue and status operations."""

    def __init__(self, redis_url: str, *, timeout_sec: float = DEFAULT_REDIS_TIMEOUT_SEC) -> None:
        parsed = urlparse(redis_url)
        if parsed.scheme not in {"redis", "rediss"} or not parsed.hostname:
            raise ValueError(f"unsupported REDIS_URL: {redis_url}")
        self.host = parsed.hostname
        self.port = int(parsed.port or 6379)
        self.password = parsed.password
        db_part = parsed.path.lstrip("/")
        self.db = int(db_part) if db_part.isdigit() else 0
        self.timeout_sec = max(0.2, float(timeout_sec))

    def _encode_command(self, *args: str | int) -> bytes:
        parts = [f"*{len(args)}\r\n".encode("utf-8")]
        for arg in args:
            raw = str(arg).encode("utf-8")
            parts.append(f"${len(raw)}\r\n".encode("utf-8"))
            parts.append(raw + b"\r\n")
        return b"".join(parts)

    @staticmethod
    def _read_line(sock_file) -> bytes:
        line = sock_file.readline()
        if not line:
            raise ConnectionError("unexpected EOF from redis")
        return line.rstrip(b"\r\n")

    def _read_reply(self, sock_file) -> Any:
        line = self._read_line(sock_file)
        prefix = line[:1]
        body = line[1:]
        if prefix == b"+":
            return body.decode("utf-8", errors="replace")
        if prefix == b"-":
            raise RuntimeError(body.decode("utf-8", errors="replace"))
        if prefix == b":":
            return int(body)
        if prefix == b"$":
            length = int(body)
            if length < 0:
                return None
            data = sock_file.read(length)
            sock_file.read(2)  # CRLF
            return data.decode("utf-8", errors="replace")
        if prefix == b"*":
            count = int(body)
            if count < 0:
                return None
            return [self._read_reply(sock_file) for _ in range(count)]
        raise RuntimeError(f"unexpected RESP prefix: {line!r}")

    def execute(self, *args: str | int) -> Any:
        with socket.create_connection((self.host, self.port), timeout=self.timeout_sec) as sock:
            sock.settimeout(self.timeout_sec)
            sock_file = sock.makefile("rb")
            if self.password:
                sock.sendall(self._encode_command("AUTH", self.password))
                self._read_reply(sock_file)
            if self.db:
                sock.sendall(self._encode_command("SELECT", self.db))
                self._read_reply(sock_file)
            sock.sendall(self._encode_command(*args))
            return self._read_reply(sock_file)

    def ping(self) -> bool:
        return str(self.execute("PING")).upper() == "PONG"

    def lpush(self, key: str, value: str) -> int:
        return int(self.execute("LPUSH", key, value))

    def rpop(self, key: str) -> str | None:
        val = self.execute("RPOP", key)
        return None if val is None else str(val)

    def llen(self, key: str) -> int:
        return int(self.execute("LLEN", key))

    def hset(self, key: str, mapping: dict[str, Any], *, ttl_sec: int = DEFAULT_JOB_TTL_SECONDS) -> None:
        flat: list[str] = ["HSET", key]
        for k, v in mapping.items():
            flat.append(str(k))
            flat.append(json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v))
        self.execute(*flat)
        if ttl_sec > 0:
            self.execute("EXPIRE", key, int(ttl_sec))

    def hgetall(self, key: str) -> dict[str, str]:
        raw = self.execute("HGETALL", key)
        if not isinstance(raw, list):
            return {}
        return {str(raw[i]): str(raw[i + 1]) for i in range(0, len(raw) - 1, 2)}


def get_active_redis_client() -> RedisRespClient | None:
    mode = get_queue_backend_mode()
    if mode == "file":
        return None
    redis_url = get_redis_url()
    if not redis_url:
        return None
    try:
        client = RedisRespClient(redis_url)
        if client.ping():
            return client
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("redis_unavailable fallback_to_file err=%s", exc)
    return None


def queue_key(queue_name: str) -> str:
    return f"ecg:queue:{queue_name}"


def job_hash_key(job_id: str) -> str:
    return f"ecg:job:{job_id}"


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


def ensure_queue_dirs(artifacts_root: Path, queue_name: str) -> dict[str, Path]:
    base = artifacts_root / "_queue" / queue_name
    pending = base / "pending"
    running = base / "running"
    done = base / "done"
    failed = base / "failed"
    for p in (pending, running, done, failed):
        p.mkdir(parents=True, exist_ok=True)
    return {
        "base": base,
        "pending": pending,
        "running": running,
        "done": done,
        "failed": failed,
    }


def notify_redis_enqueue(queue_name: str, payload: dict[str, Any]) -> str:
    client = get_active_redis_client()
    if client is None:
        return "file"
    job_id = str(payload["job_id"])
    envelope = json.dumps(
        {
            "job_id": job_id,
            "run_id": str(payload.get("run_id", "")),
            "queue": queue_name,
        },
        ensure_ascii=True,
    )
    try:
        client.lpush(queue_key(queue_name), envelope)
        client.hset(
            job_hash_key(job_id),
            {
                "job_id": job_id,
                "run_id": str(payload.get("run_id", "")),
                "queue": queue_name,
                "status": "pending",
                "backend": "redis",
                "updated_at": _utc_now_iso(),
            },
        )
        return "redis"
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("redis_enqueue_failed fallback_to_file err=%s", exc)
        return "file"


def pop_redis_job_id(queue_name: str) -> str | None:
    client = get_active_redis_client()
    if client is None:
        return None
    try:
        raw = client.rpop(queue_key(queue_name))
        if not raw:
            return None
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and parsed.get("job_id"):
            return str(parsed["job_id"]).strip()
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("redis_pop_failed fallback_to_file err=%s", exc)
    return None


def update_redis_job_state(job_id: str, *, queue_name: str, state: str, run_id: str = "") -> None:
    client = get_active_redis_client()
    if client is None or not job_id:
        return
    try:
        data: dict[str, Any] = {
            "job_id": job_id,
            "queue": queue_name,
            "status": state,
            "updated_at": _utc_now_iso(),
        }
        if run_id:
            data["run_id"] = run_id
        client.hset(job_hash_key(job_id), data)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("redis_state_update_failed job_id=%s err=%s", job_id, exc)


def redis_health_snapshot() -> dict[str, Any]:
    redis_url = get_redis_url()
    mode = get_queue_backend_mode()
    if mode == "file" or not redis_url:
        return {
            "backend": "file",
            "redis_configured": bool(redis_url),
            "redis_connected": False,
            "queue_lengths": {},
        }
    client = get_active_redis_client()
    if client is None:
        return {
            "backend": "file_fallback",
            "redis_configured": True,
            "redis_connected": False,
            "queue_lengths": {},
        }
    try:
        return {
            "backend": "redis",
            "redis_configured": True,
            "redis_connected": True,
            "queue_lengths": {
                "ecg_features": client.llen(queue_key("ecg_features")),
                "report": client.llen(queue_key("report")),
            },
        }
    except Exception:  # noqa: BLE001
        return {
            "backend": "file_fallback",
            "redis_configured": True,
            "redis_connected": False,
            "queue_lengths": {},
        }

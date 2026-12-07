from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.core.redis_client import (
    atomic_write_json,
    ensure_queue_dirs,
    notify_redis_enqueue,
    update_redis_job_state,
)

QUEUE_NAME = "report"


def get_queue_dirs(artifacts_root: Path) -> dict[str, Path]:
    return ensure_queue_dirs(artifacts_root, QUEUE_NAME)


def enqueue_report_job(artifacts_root: Path, payload: dict[str, Any]) -> Path:
    dirs = get_queue_dirs(artifacts_root)
    job_id = str(payload["job_id"])
    job_path = dirs["pending"] / f"{job_id}.json"
    atomic_write_json(job_path, payload)
    notify_redis_enqueue(QUEUE_NAME, payload)
    return job_path


def move_report_job(job_path: Path, *, artifacts_root: Path, state: str) -> Path:
    dirs = get_queue_dirs(artifacts_root)
    if state not in ("running", "done", "failed"):
        raise ValueError(f"Unsupported state: {state}")
    target = dirs[state] / job_path.name
    job_path.replace(target)
    update_redis_job_state(job_path.stem, queue_name=QUEUE_NAME, state=state)
    return target


def load_job_payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.core.redis_client import (
    atomic_write_json,
    ensure_queue_dirs,
    notify_redis_enqueue,
    pop_redis_job_id,
    update_redis_job_state,
)

QUEUE_NAME = "ecg_features"


def get_queue_dirs(artifacts_root: Path) -> dict[str, Path]:
    return ensure_queue_dirs(artifacts_root, QUEUE_NAME)


def enqueue_ecg_feature_job(artifacts_root: Path, payload: dict[str, Any]) -> Path:
    dirs = get_queue_dirs(artifacts_root)
    job_id = str(payload["job_id"])
    job_path = dirs["pending"] / f"{job_id}.json"
    atomic_write_json(job_path, payload)
    notify_redis_enqueue(QUEUE_NAME, payload)
    return job_path


def claim_next_ecg_feature_job(artifacts_root: Path) -> Path | None:
    dirs = get_queue_dirs(artifacts_root)
    redis_job_id = pop_redis_job_id(QUEUE_NAME)
    if redis_job_id:
        candidate = dirs["pending"] / f"{redis_job_id}.json"
        target = dirs["running"] / f"{redis_job_id}.json"
        if candidate.exists():
            try:
                candidate.replace(target)
                update_redis_job_state(redis_job_id, queue_name=QUEUE_NAME, state="running")
                return target
            except FileNotFoundError:
                pass

    for pending_path in sorted(dirs["pending"].glob("*.json")):
        target = dirs["running"] / pending_path.name
        try:
            pending_path.replace(target)
            update_redis_job_state(pending_path.stem, queue_name=QUEUE_NAME, state="running")
            return target
        except FileNotFoundError:
            continue
    return None


def move_ecg_feature_job(job_path: Path, *, artifacts_root: Path, state: str) -> Path:
    dirs = get_queue_dirs(artifacts_root)
    if state not in ("done", "failed"):
        raise ValueError(f"Unsupported state: {state}")
    target = dirs[state] / job_path.name
    job_path.replace(target)
    update_redis_job_state(job_path.stem, queue_name=QUEUE_NAME, state=state)
    return target


def load_job_payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

"""Live end-to-end verification of Async Agent API, Redis Queue + Worker, and Controlled run_sql."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
API_ROOT = PROJECT_ROOT / "services" / "api"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.core.config import ARTIFACTS_DIR, DEMO_DATA_DIR, DEMO_MANIFEST_PATH  # noqa: E402
from app.core.ecg_task_queue import enqueue_ecg_feature_job  # noqa: E402
from app.core.redis_client import get_active_redis_client, job_hash_key  # noqa: E402
from app.db.models import insert_run  # noqa: E402
from app.main import app  # noqa: E402


def main() -> int:
    report: dict[str, object] = {}

    with TestClient(app) as client:
        # 1. Check /tools/worker_status reports live Redis backend
        ws = client.get("/tools/worker_status")
        assert ws.status_code == 200, ws.text
        ws_body = ws.json()
        assert ws_body["queue_backend"]["redis_connected"] is True, ws_body
        report["worker_status_redis_connected"] = True

        # 2. Live controlled run_sql long-tail query via /agent/ask
        t0 = time.perf_counter()
        sql_resp = client.post(
            "/agent/ask",
            json={
                "question": "请统计数据库中各性别（gender）的患者人数及平均年龄（anchor_age）。",
                "constraints": {"max_records_per_run": 50, "no_raw_text_export": True},
            },
        )
        sql_elapsed = round(time.perf_counter() - t0, 3)
        assert sql_resp.status_code == 200, sql_resp.text
        sql_body = sql_resp.json()
        assert sql_body["status"] == "SUCCEEDED", sql_body
        sql_run_id = sql_body["run_id"]
        trace = json.loads((ARTIFACTS_DIR / sql_run_id / "agent_trace.json").read_text("utf-8"))
        facts = json.loads((ARTIFACTS_DIR / sql_run_id / "final_answer_facts.json").read_text("utf-8"))
        report["live_run_sql"] = {
            "run_id": sql_run_id,
            "elapsed_sec": sql_elapsed,
            "tools": [s["tool"] for s in trace.get("steps", [])],
            "planner_mode": (trace.get("planning") or {}).get("planner_mode"),
            "fact_count": facts.get("fact_count"),
            "grounding_verification": facts.get("grounding_verification"),
        }

        # 3. Live async POST /agent/runs + GET /agent/runs/{run_id} polling + Redis state
        t_async = time.perf_counter()
        async_submit = client.post(
            "/agent/runs",
            json={
                "question": "房颤患者住院期间的ECG特征概况，请给出关键数字与限制说明。",
                "constraints": {"max_records_per_run": 20, "no_raw_text_export": True},
            },
        )
        submit_ms = round((time.perf_counter() - t_async) * 1000, 1)
        assert async_submit.status_code == 202, async_submit.text
        sub_body = async_submit.json()
        assert sub_body["status"] == "QUEUED", sub_body
        assert sub_body["execution_mode"] == "async_background", sub_body
        async_run_id = sub_body["run_id"]

        poll_snapshots: list[str] = []
        final_poll = {}
        deadline = time.perf_counter() + 180.0
        while time.perf_counter() < deadline:
            pr = client.get(f"/agent/runs/{async_run_id}")
            assert pr.status_code == 200, pr.text
            final_poll = pr.json()
            st = final_poll["status"]
            if not poll_snapshots or poll_snapshots[-1] != st:
                poll_snapshots.append(st)
            if st in {"SUCCEEDED", "FAILED", "REJECTED"}:
                break
            time.sleep(1.0)

        assert final_poll.get("status") == "SUCCEEDED", final_poll
        report["live_async_agent"] = {
            "run_id": async_run_id,
            "submit_latency_ms": submit_ms,
            "total_completion_sec": round(time.perf_counter() - t_async, 3),
            "observed_states": poll_snapshots,
            "redis_state": final_poll.get("redis_state"),
            "step_count": final_poll.get("step_count"),
        }

    # 4. Live Redis queue + ecg_features_worker.py --once test (using 2 real ECG record_ids)
    import pandas as pd

    sample_rids = (
        pd.read_parquet(DEMO_MANIFEST_PATH, columns=["record_id"])
        .head(2)["record_id"]
        .astype(str)
        .tolist()
    )
    w_run_id = str(uuid.uuid4())
    w_run_dir = ARTIFACTS_DIR / w_run_id
    w_run_dir.mkdir(parents=True, exist_ok=True)
    insert_run(
        uuid.UUID(w_run_id),
        "live redis worker test",
        {"source": "verify_live_async_redis_sql"},
        "CREATED",
        str(w_run_dir),
    )
    job_id = uuid.uuid4().hex
    enqueue_ecg_feature_job(
        ARTIFACTS_DIR,
        {
            "job_id": job_id,
            "run_id": w_run_id,
            "record_ids": sample_rids,
            "params": {
                "limit": 2,
                "artifacts_root": str(ARTIFACTS_DIR),
                "data_dir": str(DEMO_DATA_DIR),
                "global_manifest": str(DEMO_MANIFEST_PATH),
            },
        },
    )
    redis_client = get_active_redis_client()
    assert redis_client is not None
    pre_state = redis_client.hgetall(job_hash_key(job_id)).get("status")

    worker_proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "ecg_features_worker.py"),
            "--artifacts-root",
            str(ARTIFACTS_DIR),
            "--data-dir",
            str(DEMO_DATA_DIR),
            "--global-manifest",
            str(DEMO_MANIFEST_PATH),
            "--once",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert worker_proc.returncode == 0, worker_proc.stderr
    post_state = redis_client.hgetall(job_hash_key(job_id)).get("status")
    assert pre_state == "pending" and post_state == "done", (pre_state, post_state)
    report["live_redis_worker"] = {
        "run_id": w_run_id,
        "job_id": job_id,
        "record_ids": sample_rids,
        "redis_status_before_worker": pre_state,
        "redis_status_after_worker": post_state,
    }

    out_path = PROJECT_ROOT / "eval_runs" / "live_async_redis_sql_summary.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

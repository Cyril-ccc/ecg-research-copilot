import json
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


def test_extract_ecg_features_enqueues_job(tmp_path, monkeypatch):
    run_id = str(uuid.uuid4())
    captured_audits: list[tuple[str, dict]] = []

    def _fake_get_run(_run_uuid):
        return {"run_id": run_id, "status": "CREATED"}

    def _fake_insert_audit(_run_id, _actor, action, payload):
        captured_audits.append((action, payload))

    monkeypatch.setattr("app.routes.tools.ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr("app.routes.tools.get_run", _fake_get_run)
    monkeypatch.setattr("app.routes.tools.insert_audit", _fake_insert_audit)

    client = TestClient(app)
    resp = client.post(
        "/tools/extract_ecg_features",
        json={
            "run_id": run_id,
            "record_ids": ["r1", "r2", "r1"],
            "params": {"feature_version": "v1.0"},
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert body["run_id"] == run_id
    assert body["queue_status"] == "QUEUED"

    pending_dir = Path(tmp_path) / "_queue" / "ecg_features" / "pending"
    queue_files = sorted(pending_dir.glob("*.json"))
    assert len(queue_files) == 1

    payload = json.loads(queue_files[0].read_text("utf-8"))
    assert payload["run_id"] == run_id
    assert payload["record_ids"] == ["r1", "r2"]
    assert payload["params"]["feature_version"] == "v1.0"

    assert any(action == "extract_ecg_features_enqueue" for action, _ in captured_audits)


def test_redis_queue_client_integration_with_fake_redis(tmp_path, monkeypatch):
    from app.core.ecg_task_queue import (
        claim_next_ecg_feature_job,
        enqueue_ecg_feature_job,
        move_ecg_feature_job,
    )

    fake_lists: dict[str, list[str]] = {}
    fake_hashes: dict[str, dict[str, str]] = {}

    class _FakeRedis:
        def ping(self) -> bool:
            return True

        def lpush(self, key: str, value: str) -> int:
            fake_lists.setdefault(key, []).insert(0, value)
            return len(fake_lists[key])

        def rpop(self, key: str):
            lst = fake_lists.get(key, [])
            return lst.pop() if lst else None

        def llen(self, key: str) -> int:
            return len(fake_lists.get(key, []))

        def hset(self, key: str, mapping: dict, **_kw) -> None:
            fake_hashes.setdefault(key, {}).update({str(k): str(v) for k, v in mapping.items()})

        def hgetall(self, key: str) -> dict[str, str]:
            return dict(fake_hashes.get(key, {}))

    fake_client = _FakeRedis()
    monkeypatch.setattr("app.core.redis_client.get_active_redis_client", lambda: fake_client)

    job_id = "job-redis-1"
    enqueue_ecg_feature_job(tmp_path, {"job_id": job_id, "run_id": "run-1", "record_ids": ["r1"]})
    assert fake_client.llen("ecg:queue:ecg_features") == 1
    assert fake_hashes[f"ecg:job:{job_id}"]["status"] == "pending"

    claimed = claim_next_ecg_feature_job(tmp_path)
    assert claimed is not None and claimed.parent.name == "running"
    assert fake_hashes[f"ecg:job:{job_id}"]["status"] == "running"

    done = move_ecg_feature_job(claimed, artifacts_root=tmp_path, state="done")
    assert done.parent.name == "done"
    assert fake_hashes[f"ecg:job:{job_id}"]["status"] == "done"


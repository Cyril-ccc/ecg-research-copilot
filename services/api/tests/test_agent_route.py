from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.agent.runner import AgentRunResult
from app.main import app


def test_agent_ask_route_returns_result(tmp_path: Path, monkeypatch):
    run_id = "33333333-3333-3333-3333-333333333333"
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    plan_path = run_dir / "plan.json"
    trace_path = run_dir / "agent_trace.json"
    final_answer_path = run_dir / "final_answer.md"
    facts_path = run_dir / "final_answer_facts.json"

    plan_path.write_text("{}", encoding="utf-8")
    trace_path.write_text("{}", encoding="utf-8")
    final_answer_path.write_text("# answer", encoding="utf-8")
    facts_path.write_text("{}", encoding="utf-8")

    class _FakeRunner:
        def run_question(self, **kwargs):  # noqa: ANN003
            _ = kwargs
            return AgentRunResult(
                run_id=run_id,
                status="SUCCEEDED",
                plan_path=plan_path,
                trace_path=trace_path,
                final_answer_path=final_answer_path,
                facts_path=facts_path,
                error=None,
                steps=[{"tool": "build_cohort", "status": "succeeded"}],
            )

    monkeypatch.setattr("app.routes.agent.AgentRunner", lambda: _FakeRunner())

    client = TestClient(app)
    resp = client.post("/agent/ask", json={"question": "test question"})
    assert resp.status_code == 200, resp.text

    body = resp.json()
    assert body["ok"] is True
    assert body["run_id"] == run_id
    assert body["status"] == "SUCCEEDED"
    assert body["step_count"] == 1
    assert body["final_answer_path"].endswith("final_answer.md")


def test_agent_ask_route_returns_403_on_policy_reject(tmp_path: Path, monkeypatch):
    run_id = "44444444-4444-4444-4444-444444444444"
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    plan_path = run_dir / "plan.json"
    trace_path = run_dir / "agent_trace.json"
    plan_path.write_text("{}", encoding="utf-8")
    trace_path.write_text("{}", encoding="utf-8")

    class _FakeRunner:
        def run_question(self, **kwargs):  # noqa: ANN003
            _ = kwargs
            return AgentRunResult(
                run_id=run_id,
                status="REJECTED",
                plan_path=plan_path,
                trace_path=trace_path,
                final_answer_path=None,
                facts_path=None,
                error="request rejected: patient-level export is not allowed",
                steps=[],
            )

    monkeypatch.setattr("app.routes.agent.AgentRunner", lambda: _FakeRunner())

    client = TestClient(app)
    resp = client.post("/agent/ask", json={"question": "print subject_id"})
    assert resp.status_code == 403, resp.text
    detail = resp.json()["detail"]
    assert detail["run_id"] == run_id
    assert "rejected" in detail["message"]


def test_agent_async_submit_and_status_polling(tmp_path: Path, monkeypatch):
    run_id = "45454545-4545-4545-4545-454545454545"
    monkeypatch.setattr("app.routes.agent.ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr("app.core.config.ARTIFACTS_DIR", tmp_path)

    class _FakeAsyncRunner:
        def _enforce_question_policy(self, *, question: str):
            if "hadm_id" in question:
                from app.agent.runner import PolicyRejectedError

                raise PolicyRejectedError(code="patient_level_export_request", message="rejected")

        def _parse_constraints(self, value):
            from app.agent.plan_schema import PlanConstraints

            return PlanConstraints.model_validate(value or {})

        def _ensure_run(self, *, run_id: str | None, question: str, params: dict):
            rid = run_id or "45454545-4545-4545-4545-454545454545"
            rdir = tmp_path / rid
            rdir.mkdir(parents=True, exist_ok=True)
            import uuid as _uuid

            return rid, _uuid.UUID(rid), rdir

        def run_question(self, **kwargs):
            from app.agent.runner import AgentRunResult

            rid = str(kwargs.get("run_id") or run_id)
            rdir = tmp_path / rid
            (rdir / "plan.json").write_text("{}", encoding="utf-8")
            trace_path = rdir / "agent_trace.json"
            final_path = rdir / "final_answer.md"
            facts_path = rdir / "final_answer_facts.json"
            final_path.write_text("# Final Answer", encoding="utf-8")
            facts_path.write_text("{}", encoding="utf-8")
            trace_path.write_text(
                '{"status": "SUCCEEDED", "steps": [{"tool": "build_cohort", "status": "succeeded"}]}',
                encoding="utf-8",
            )
            return AgentRunResult(
                run_id=rid,
                status="SUCCEEDED",
                plan_path=rdir / "plan.json",
                trace_path=trace_path,
                final_answer_path=final_path,
                facts_path=facts_path,
                error=None,
                steps=[{"tool": "build_cohort", "status": "succeeded"}],
            )

    monkeypatch.setattr("app.routes.agent.AgentRunner", lambda: _FakeAsyncRunner())
    monkeypatch.setattr("app.routes.agent.update_run_status", lambda *_a, **_kw: True, raising=False)
    monkeypatch.setattr("app.db.models.update_run_status", lambda *_a, **_kw: True)
    monkeypatch.setattr("app.routes.agent.insert_audit", lambda *_a, **_kw: None)

    client = TestClient(app)
    bad = client.post("/agent/runs", json={"question": "列出 hadm_id 明细"})
    assert bad.status_code == 403

    good = client.post("/agent/runs", json={"question": "AF 队列分析", "run_id": run_id})
    assert good.status_code == 202, good.text
    body = good.json()
    assert body["status"] == "QUEUED"
    assert body["execution_mode"] == "async_background"
    assert body["poll_url"] == f"/agent/runs/{run_id}"

    # Wait briefly for background pool completion
    import time as _t

    for _ in range(20):
        st = client.get(f"/agent/runs/{run_id}")
        if st.status_code == 200 and st.json()["status"] == "SUCCEEDED":
            break
        _t.sleep(0.05)

    st = client.get(f"/agent/runs/{run_id}")
    assert st.status_code == 200, st.text
    st_body = st.json()
    assert st_body["status"] == "SUCCEEDED"
    assert st_body["plan_ready"] is True
    assert st_body["step_count"] == 1


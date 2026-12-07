from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.agent.runner import AgentRunner, PolicyRejectedError
from app.core.config import ARTIFACTS_DIR
from app.core.redis_client import get_active_redis_client, redis_health_snapshot
from app.db.models import get_run, insert_audit

LOGGER = logging.getLogger("api.routes.agent")
router = APIRouter(prefix="/agent")

_AGENT_ASYNC_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="agent-async")


class AgentAskRequest(BaseModel):
    question: str = Field(min_length=1)
    run_id: str | None = None
    constraints: dict[str, Any] | None = None
    kb_top_k: int = Field(default=5, ge=1, le=20)
    kb_doc_types: list[str] | None = None
    async_mode: bool = False

    @field_validator("run_id")
    @classmethod
    def validate_run_id(cls, value: str | None) -> str | None:
        if value is None or not str(value).strip():
            return None
        uuid.UUID(str(value).strip())
        return str(value).strip()


class AgentAskResponse(BaseModel):
    ok: bool
    run_id: str
    status: str
    plan_path: str
    trace_path: str
    final_answer_path: str | None = None
    facts_path: str | None = None
    error: str | None = None
    step_count: int = 0
    execution_mode: str = "sync"
    poll_url: str | None = None


class AgentRunStatusResponse(BaseModel):
    run_id: str
    status: str
    question: str | None = None
    plan_ready: bool = False
    step_count: int = 0
    steps: list[dict[str, Any]] = Field(default_factory=list)
    final_answer_path: str | None = None
    facts_path: str | None = None
    error: str | None = None
    redis_state: dict[str, str] = Field(default_factory=dict)
    queue_backend: dict[str, Any] = Field(default_factory=dict)


def _sync_agent_redis_state(run_id: str, *, status: str, error: str | None = None) -> None:
    client = get_active_redis_client()
    if client is None:
        return
    try:
        client.hset(
            f"ecg:agent_run:{run_id}",
            {
                "run_id": run_id,
                "status": status,
                "error": error or "",
            },
        )
    except Exception:  # noqa: BLE001
        pass


def _run_agent_background(runner: AgentRunner, kwargs: dict[str, Any]) -> None:
    run_id = str(kwargs["run_id"])
    _sync_agent_redis_state(run_id, status="RUNNING")
    try:
        result = runner.run_question(**kwargs)
        _sync_agent_redis_state(run_id, status=result.status, error=result.error)
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("async_agent_run_failed run_id=%s err=%s", run_id, exc)
        _sync_agent_redis_state(run_id, status="FAILED", error=str(exc))


def _submit_async_run(
    *,
    runner: AgentRunner,
    body: AgentAskRequest,
    actor: str,
) -> AgentAskResponse:
    question_txt = str(body.question or "").strip()
    try:
        runner._enforce_question_policy(question=question_txt)
    except PolicyRejectedError as exc:
        run_id_txt, run_uuid, run_dir = runner._ensure_run(
            run_id=body.run_id,
            question=question_txt,
            params={"source": "agent_runner_async", "async_mode": True},
        )
        insert_audit(
            run_uuid,
            actor,
            "agent_policy_reject",
            {"code": exc.code, "message": exc.message, "question": question_txt},
        )
        trace_path = run_dir / "agent_trace.json"
        trace_path.write_text(
            json.dumps(
                {
                    "run_id": run_id_txt,
                    "question": question_txt,
                    "status": "REJECTED",
                    "error": exc.message,
                    "steps": [],
                },
                ensure_ascii=True,
                indent=2,
            ),
            encoding="utf-8",
        )
        raise HTTPException(
            status_code=403,
            detail={
                "message": exc.message,
                "run_id": run_id_txt,
                "trace_path": str(trace_path),
            },
        ) from exc

    constraints_obj = runner._parse_constraints(body.constraints)
    run_id_txt, run_uuid, run_dir = runner._ensure_run(
        run_id=body.run_id,
        question=question_txt,
        params={
            "source": "agent_runner_async",
            "async_mode": True,
            "constraints": constraints_obj.model_dump(mode="python"),
        },
    )
    from app.db.models import update_run_status

    update_run_status(run_uuid, "AGENT_QUEUED")
    insert_audit(run_uuid, actor, "agent_run_queued", {"question": question_txt})
    _sync_agent_redis_state(run_id_txt, status="QUEUED")

    plan_path = run_dir / "plan.json"
    trace_path = run_dir / "agent_trace.json"
    _AGENT_ASYNC_POOL.submit(
        _run_agent_background,
        runner,
        {
            "question": question_txt,
            "run_id": run_id_txt,
            "actor": actor,
            "constraints": body.constraints,
            "kb_top_k": body.kb_top_k,
            "kb_doc_types": body.kb_doc_types,
        },
    )
    return AgentAskResponse(
        ok=True,
        run_id=run_id_txt,
        status="QUEUED",
        plan_path=str(plan_path),
        trace_path=str(trace_path),
        final_answer_path=None,
        facts_path=None,
        error=None,
        step_count=0,
        execution_mode="async_background",
        poll_url=f"/agent/runs/{run_id_txt}",
    )


@router.post("/ask", response_model=AgentAskResponse)
def ask_agent(body: AgentAskRequest, x_actor: str | None = Header(default=None)):
    actor = x_actor or "agent"
    runner = AgentRunner()
    if body.async_mode:
        return _submit_async_run(runner=runner, body=body, actor=actor)

    result = runner.run_question(
        question=body.question,
        run_id=body.run_id,
        actor=actor,
        constraints=body.constraints,
        kb_top_k=body.kb_top_k,
        kb_doc_types=body.kb_doc_types,
    )
    response = AgentAskResponse(
        ok=result.status == "SUCCEEDED",
        run_id=result.run_id,
        status=result.status,
        plan_path=str(result.plan_path),
        trace_path=str(result.trace_path),
        final_answer_path=str(result.final_answer_path) if result.final_answer_path else None,
        facts_path=str(result.facts_path) if result.facts_path else None,
        error=result.error,
        step_count=len(result.steps),
        execution_mode="sync",
        poll_url=f"/agent/runs/{result.run_id}",
    )
    if result.status == "REJECTED":
        raise HTTPException(
            status_code=403,
            detail={
                "message": result.error or "request rejected by policy",
                "run_id": result.run_id,
                "trace_path": str(result.trace_path),
            },
        )
    return response


@router.post("/runs", response_model=AgentAskResponse, status_code=202)
def create_async_agent_run(body: AgentAskRequest, x_actor: str | None = Header(default=None)):
    actor = x_actor or "agent"
    runner = AgentRunner()
    return _submit_async_run(runner=runner, body=body, actor=actor)


@router.get("/runs/{run_id}", response_model=AgentRunStatusResponse)
def get_agent_run_status(run_id: uuid.UUID):
    run_id_txt = str(run_id)
    row = get_run(run_id)
    run_dir: Path = ARTIFACTS_DIR / run_id_txt
    trace_path = run_dir / "agent_trace.json"
    plan_path = run_dir / "plan.json"

    if row is None and not run_dir.exists():
        raise HTTPException(status_code=404, detail="agent run not found")

    status = str((row or {}).get("status") or "UNKNOWN")
    question = (row or {}).get("question")
    steps: list[dict[str, Any]] = []
    final_answer_path: str | None = None
    facts_path: str | None = None
    error: str | None = None

    if trace_path.exists():
        try:
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            if isinstance(trace, dict):
                status = str(trace.get("status") or status)
                question = trace.get("question") or question
                steps = trace.get("steps") if isinstance(trace.get("steps"), list) else []
                final_answer_path = trace.get("final_answer_path")
                facts_path = trace.get("facts_path")
                error = trace.get("error")
        except Exception:  # noqa: BLE001
            pass

    if final_answer_path is None and (run_dir / "final_answer.md").exists():
        final_answer_path = str(run_dir / "final_answer.md")
    if facts_path is None and (run_dir / "final_answer_facts.json").exists():
        facts_path = str(run_dir / "final_answer_facts.json")

    redis_state: dict[str, str] = {}
    client = get_active_redis_client()
    if client is not None:
        try:
            redis_state = client.hgetall(f"ecg:agent_run:{run_id_txt}")
        except Exception:  # noqa: BLE001
            redis_state = {}

    return AgentRunStatusResponse(
        run_id=run_id_txt,
        status=status,
        question=question,
        plan_ready=plan_path.exists(),
        step_count=len(steps),
        steps=steps,
        final_answer_path=final_answer_path,
        facts_path=facts_path,
        error=error,
        redis_state=redis_state,
        queue_backend=redis_health_snapshot(),
    )

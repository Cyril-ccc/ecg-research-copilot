"use client";

import type {
  AgentTrace,
  CohortSummary,
  FinalAnswerFacts,
  SqlQuerySummary,
} from "@/lib/types";
import { ShieldAlertIcon, ShieldCheckIcon, SparkPlanIcon } from "@/components/Icons";

interface Props {
  trace: AgentTrace | null;
  facts: FinalAnswerFacts | null;
  cohort: CohortSummary | null;
  sqlSummary: SqlQuerySummary | null;
  plotCount: number;
  status?: string | null;
}

function plannerLabel(mode?: string): { label: string; tone: string } {
  if (mode === "llm_direct") return { label: "Planner: llm_direct", tone: "ok" };
  if (mode === "llm_repaired") return { label: "Planner: llm_repaired", tone: "running" };
  if (mode === "template_fallback") return { label: "Planner: template_fallback", tone: "warn" };
  return { label: `Planner: ${mode || "-"}`, tone: "" };
}

export function TrustTelemetryBar({
  trace,
  facts,
  cohort,
  sqlSummary,
  plotCount,
  status,
}: Props) {
  const gv = facts?.grounding_verification;
  const rag = trace?.rag_filter;
  const planner = trace?.planning;
  const privacy = facts?.privacy;

  const plannerBadge = plannerLabel(planner?.planner_mode);
  const subjectsCount = cohort?.distinct_subjects;
  const rowsCount = cohort?.total_rows ?? sqlSummary?.row_count;
  const durationSec = trace?.duration_seconds;

  const groundingPassed =
    gv?.enabled && !gv.fallback_used && (gv.rejected_lines?.length ?? 0) === 0;

  return (
    <div className="stack" style={{ gap: 10 }}>
      <div className="trust-strip">
        {planner?.planner_mode ? (
          <span className={`status-pill ${plannerBadge.tone}`}>
            <SparkPlanIcon size={13} />
            <span>{plannerBadge.label}</span>
          </span>
        ) : null}

        {gv ? (
          <span className={`status-pill ${groundingPassed ? "ok" : "warn"}`}>
            {groundingPassed ? <ShieldCheckIcon size={13} /> : <ShieldAlertIcon size={13} />}
            <span>
              {groundingPassed
                ? `数值校验 ${gv.verified_line_count}/${gv.raw_line_count} 行通过 (0 幻觉 · Attempt ${gv.attempts})`
                : `触发兜底模板 (${gv.rejected_lines?.length ?? 0} 行未通过核验)`}
            </span>
          </span>
        ) : null}

        {rag ? (
          <span className={`status-pill ${rag.rejected_count > 0 ? "warn" : ""}`}>
            <ShieldCheckIcon size={13} />
            <span>
              RAG 过滤: 保留 {rag.kept}/{rag.retrieved}
              {rag.rejected_count > 0 ? ` · 已拦截 ${rag.rejected_count} 条注入` : ""}
            </span>
          </span>
        ) : null}

        {privacy &&
        ((privacy.small_group_rows_hidden ?? 0) > 0 ||
          (privacy.small_compare_rows_hidden ?? 0) > 0) ? (
          <span className="status-pill warn">
            <span>
              小样本脱敏隐藏: {(privacy.small_group_rows_hidden ?? 0) + (privacy.small_compare_rows_hidden ?? 0)} 组 (n&lt;10)
            </span>
          </span>
        ) : null}

        {status ? <span className="status-pill">{status}</span> : null}
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">独立患者 / 分组</div>
          <div className="kpi-val">{subjectsCount !== undefined ? subjectsCount : sqlSummary ? `${sqlSummary.row_count} 组` : "-"}</div>
          <div className="kpi-sub">{cohort ? "来自 cohort_summary" : sqlSummary ? "来自受限聚合 SQL" : "等待队列统计"}</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">入选记录 / 返回行</div>
          <div className="kpi-val">{rowsCount !== undefined ? rowsCount : "-"}</div>
          <div className="kpi-sub">{sqlSummary ? `${sqlSummary.column_count} 列受审输出` : "受 caller 上限夹紧约束"}</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">事实依据 / 图表</div>
          <div className="kpi-val">
            {facts?.fact_count ?? 0} <span className="muted" style={{ fontSize: "0.78rem" }}>/ {plotCount} 图</span>
          </div>
          <div className="kpi-sub">final_answer_facts.json</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">端到端耗时</div>
          <div className="kpi-val">{durationSec !== undefined ? `${durationSec.toFixed(1)}s` : "-"}</div>
          <div className="kpi-sub">
            {planner?.duration_seconds !== undefined ? `规划 ${planner.duration_seconds.toFixed(1)}s` : "包含工具执行与总结"}
          </div>
        </div>
      </div>
    </div>
  );
}

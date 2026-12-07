"use client";

import { statusCategory } from "@/lib/api";
import type { AgentTrace, SqlQuerySummary } from "@/lib/types";
import { ClockIcon, DatabaseIcon, SqlCodeIcon } from "@/components/Icons";

interface Props {
  trace: AgentTrace | null;
  liveStatus?: string;
  liveSteps?: AgentTrace["steps"];
  redisState?: Record<string, string>;
  sqlSummary: SqlQuerySummary | null;
}

export function ExecutionTimeline({
  trace,
  liveStatus,
  liveSteps,
  redisState,
  sqlSummary,
}: Props) {
  const steps = trace?.steps?.length ? trace.steps : liveSteps ?? [];
  const effectiveStatus = trace?.status || liveStatus || "-";

  return (
    <div className="stack">
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">
            <ClockIcon size={16} />
            <span>Agent 执行流水线</span>
          </h3>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            {redisState?.status ? (
              <span className="status-pill ok">
                <DatabaseIcon size={12} />
                <span>Redis: {redisState.status}</span>
              </span>
            ) : null}
            <span className={`status-pill ${statusCategory(effectiveStatus)}`}>{effectiveStatus}</span>
          </div>
        </div>

        {trace?.planning?.tools?.length ? (
          <p className="muted" style={{ marginTop: 0, marginBottom: 10 }}>
            规划工具链：
            {trace.planning.tools.map((t, idx) => (
              <span key={`${t}-${idx}`} className="mono" style={{ marginLeft: idx === 0 ? 4 : 6, fontSize: "0.78rem", color: "#0f766e" }}>
                {idx > 0 ? "→ " : ""}
                {t}
              </span>
            ))}
          </p>
        ) : null}

        {steps.length === 0 ? (
          <p className="muted" style={{ margin: 0 }}>
            {effectiveStatus.includes("QUEUED") || effectiveStatus.includes("RUNNING")
              ? "任务已入队，正在等待规划与首步工具完成..."
              : "暂无执行步骤记录"}
          </p>
        ) : (
          <div className="step-list">
            {steps.map((step) => {
              const cat = statusCategory(step.status);
              return (
                <div key={`${step.index}-${step.tool}`} className="step-card">
                  <div className="step-left">
                    <span className="step-index">{step.index}</span>
                    <div>
                      <div style={{ fontWeight: 600, fontSize: "0.86rem" }} className="mono">
                        {step.tool}
                      </div>
                      {step.output_paths?.length ? (
                        <div className="muted mono" style={{ fontSize: "0.73rem" }}>
                          产出: {step.output_paths.join(", ")}
                        </div>
                      ) : null}
                      {step.error ? <div className="err-text">{step.error}</div> : null}
                    </div>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    <span className="muted mono" style={{ fontSize: "0.77rem" }}>
                      {Number(step.duration_seconds || 0).toFixed(2)}s
                    </span>
                    <span className={`status-pill ${cat}`}>{step.status}</span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {sqlSummary ? (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              <SqlCodeIcon size={16} />
              <span>SQL AST 安全审计与受限查询结果</span>
            </h3>
            <span className="status-pill ok">ecg_ro Read-Only · AST Verified</span>
          </div>
          <div className="muted mono" style={{ fontSize: "0.73rem" }}>
            SHA-256: {sqlSummary.sql_sha256}
          </div>
          <pre className="sql-box">{sqlSummary.limited_sql}</pre>

          {sqlSummary.rows?.length ? (
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    {Object.keys(sqlSummary.rows[0]).map((col) => (
                      <th key={col} className="mono">
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {sqlSummary.rows.slice(0, 20).map((row, idx) => (
                    <tr key={`sql-r-${idx}`}>
                      {Object.keys(sqlSummary.rows[0]).map((col) => {
                        const val = row[col];
                        const formatted =
                          typeof val === "number" && !Number.isInteger(val)
                            ? val.toFixed(3)
                            : val === null || val === undefined
                              ? "-"
                              : String(val);
                        return (
                          <td key={`${idx}-${col}`} className="mono">
                            {formatted}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

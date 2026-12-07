"use client";

import type { EcgWindowSummary } from "@/lib/types";
import { ChartBarIcon } from "@/components/Icons";

function pct(part: number, total: number): string {
  if (!Number.isFinite(total) || total <= 0) return "0.0%";
  return `${((part / total) * 100).toFixed(1)}%`;
}

function pctNum(part: number, total: number): number {
  if (!Number.isFinite(total) || total <= 0) return 0;
  return Math.max(0, Math.min(100, (part / total) * 100));
}

export function WindowCoverageCard({ data }: { data: EcgWindowSummary | null }) {
  if (!data) {
    return (
      <div className="card">
        <h3 className="card-title">
          <ChartBarIcon size={16} />
          <span>24h 用药窗口匹配率</span>
        </h3>
        <p className="muted" style={{ marginTop: 8, marginBottom: 0 }}>
          当前 run 没有生成 `ecg_window_summary.json`（仅在用药前后窗口对比场景产出）。
        </p>
      </div>
    );
  }

  const both = Number(data.event_counts?.both ?? 0);
  const preOnly = Number(data.event_counts?.pre_only ?? 0);
  const postOnly = Number(data.event_counts?.post_only ?? 0);
  const totalEvents = both + preOnly + postOnly;

  return (
    <div className="card">
      <div className="card-header">
        <h3 className="card-title">
          <ChartBarIcon size={16} />
          <span>24h 用药窗口配对覆盖率</span>
        </h3>
        <span className="status-pill">mode: {data.main_analysis_mode}</span>
      </div>

      <div style={{ marginBottom: 12 }}>
        <div className="progress-track" aria-label="窗口配对占比条">
          <div className="progress-seg-both" style={{ width: `${pctNum(both, totalEvents)}%` }} title={`前后都匹配: ${both}`} />
          <div className="progress-seg-pre" style={{ width: `${pctNum(preOnly, totalEvents)}%` }} title={`仅前窗口: ${preOnly}`} />
          <div className="progress-seg-post" style={{ width: `${pctNum(postOnly, totalEvents)}%` }} title={`仅后窗口: ${postOnly}`} />
        </div>
        <div style={{ display: "flex", gap: 14, marginTop: 6, fontSize: "0.74rem", color: "#64748b", flexWrap: "wrap" }}>
          <span>● 前后配对 ({pct(both, totalEvents)})</span>
          <span>● 仅前窗口 ({pct(preOnly, totalEvents)})</span>
          <span>● 仅后窗口 ({pct(postOnly, totalEvents)})</span>
        </div>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">时间窗设置</div>
          <div className="kpi-val" style={{ fontSize: "0.98rem" }}>
            pre {data.pre_hours}h / post {data.post_hours}h
          </div>
          <div className="kpi-sub">总曝光事件 {totalEvents}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">前后配对事件</div>
          <div className="kpi-val">{both}</div>
          <div className="kpi-sub">占比 {pct(both, totalEvents)}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">单侧缺口 (仅前 / 仅后)</div>
          <div className="kpi-val">
            {preOnly} / {postOnly}
          </div>
          <div className="kpi-sub">合计 {pct(preOnly + postOnly, totalEvents)}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">入选 ECG 记录</div>
          <div className="kpi-val">{data.selected_records}</div>
          <div className="kpi-sub">配对记录 {data.paired_record_count}</div>
        </div>
      </div>

      {data.no_paired_fallback ? (
        <div className="warn-box">
          当前 run 触发了 `no_paired_fallback`：前后配对样本数不足，结论自动切换为非配对窗口对比视角。
        </div>
      ) : null}
    </div>
  );
}

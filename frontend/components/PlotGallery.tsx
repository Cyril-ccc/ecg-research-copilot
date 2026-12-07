"use client";

import { useState } from "react";

import { artifactUrl, formatBytes } from "@/lib/api";
import type { ArtifactMeta } from "@/lib/types";
import { ChartBarIcon, CloseIcon } from "@/components/Icons";

function friendlyPlotTitle(path: string): string {
  const file = path.split("/").pop() || path;
  if (file.includes("hr_distribution")) return "心率 (Mean HR) 分布直方图";
  if (file.includes("feature_boxplot")) return "QTc / RR Std 箱线图分布";
  if (file.includes("pre_post_hr")) return "用药前后 24h 心率对比";
  if (file.includes("window_coverage")) return "24h 窗口匹配覆盖率";
  if (file.includes("qc_rate")) return "波形导联与 QC 质控通过率";
  if (file.includes("missing")) return "特征缺失率概览";
  return file.replace(/\.[^.]+$/, "").replace(/_/g, " ");
}

export function PlotGallery({ runId, plots }: { runId: string; plots: ArtifactMeta[] }) {
  const [activePlot, setActivePlot] = useState<ArtifactMeta | null>(null);

  if (plots.length === 0) return null;

  return (
    <div style={{ marginTop: 14 }}>
      <div className="card-header" style={{ marginBottom: 10 }}>
        <h3 className="card-title">
          <ChartBarIcon size={16} />
          <span>临床分析图表 ({plots.length})</span>
        </h3>
        <span className="muted">点击任意图表放大查看高清原图</span>
      </div>

      <div className="plot-grid">
        {plots.map((item) => {
          const src = artifactUrl(runId, item.name);
          const title = friendlyPlotTitle(item.name);
          return (
            <div
              key={item.name}
              className="plot-card"
              onClick={() => setActivePlot(item)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") setActivePlot(item);
              }}
            >
              <div className="plot-img-wrap">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={src} alt={title} loading="lazy" />
              </div>
              <div className="plot-meta">
                <span className="plot-title" title={item.name}>
                  {title}
                </span>
                <span className="muted">{formatBytes(item.size_bytes)}</span>
              </div>
            </div>
          );
        })}
      </div>

      {activePlot ? (
        <div className="modal-backdrop" onClick={() => setActivePlot(null)} role="dialog" aria-modal="true">
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <div>
                <strong style={{ fontSize: "0.95rem" }}>{friendlyPlotTitle(activePlot.name)}</strong>
                <div className="muted mono" style={{ fontSize: "0.75rem" }}>
                  {activePlot.name} · {formatBytes(activePlot.size_bytes)}
                </div>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <a
                  href={artifactUrl(runId, activePlot.name)}
                  target="_blank"
                  rel="noreferrer"
                  className="btn btn-secondary btn-sm"
                >
                  新窗口打开
                </a>
                <button type="button" className="btn btn-secondary btn-sm" onClick={() => setActivePlot(null)} aria-label="关闭弹窗">
                  <CloseIcon size={15} />
                </button>
              </div>
            </div>
            <div className="modal-body">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={artifactUrl(runId, activePlot.name)} alt={activePlot.name} />
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}

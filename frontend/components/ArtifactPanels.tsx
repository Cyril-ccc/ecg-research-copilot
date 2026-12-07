"use client";

import Link from "next/link";

import { artifactUrl, classifyArtifact, formatBytes } from "@/lib/api";
import type { ArtifactMeta } from "@/lib/types";
import { FileDocIcon } from "@/components/Icons";

interface Props {
  runId: string;
  artifacts: ArtifactMeta[];
  showDetailLink?: boolean;
}

export function ArtifactPanels({ runId, artifacts, showDetailLink = true }: Props) {
  const groups = {
    report: artifacts.filter((x) => classifyArtifact(x.name) === "report"),
    plot: artifacts.filter((x) => classifyArtifact(x.name) === "plot"),
    table: artifacts.filter((x) => classifyArtifact(x.name) === "table"),
    other: artifacts.filter((x) => classifyArtifact(x.name) === "other"),
  };

  return (
    <div className="card">
      <div className="card-header">
        <h3 className="card-title">
          <FileDocIcon size={16} />
          <span>归档产物下载 ({artifacts.length})</span>
        </h3>
        {showDetailLink ? (
          <Link href={`/runs/${encodeURIComponent(runId)}`} className="btn btn-secondary btn-sm">
            打开独立复现报告页 →
          </Link>
        ) : null}
      </div>

      <div className="artifact-grid">
        <ArtifactGroup runId={runId} title={`Markdown 报告 (${groups.report.length})`} items={groups.report} />
        <ArtifactGroup runId={runId} title={`统计图表 (${groups.plot.length})`} items={groups.plot} />
        <ArtifactGroup runId={runId} title={`聚合数据表 (${groups.table.length})`} items={groups.table} />
        <ArtifactGroup runId={runId} title={`事实与日志 (${groups.other.length})`} items={groups.other} />
      </div>
    </div>
  );
}

function ArtifactGroup({ runId, title, items }: { runId: string; title: string; items: ArtifactMeta[] }) {
  return (
    <div className="artifact-group">
      <h4>{title}</h4>
      {items.length === 0 ? <div className="muted">暂无</div> : null}
      {items.map((item) => (
        <a
          key={item.name}
          className="artifact-link"
          href={artifactUrl(runId, item.name)}
          target="_blank"
          rel="noreferrer"
        >
          <span className="mono" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
            {item.name}
          </span>
          <span className="muted" style={{ flexShrink: 0 }}>
            {formatBytes(item.size_bytes)}
          </span>
        </a>
      ))}
    </div>
  );
}

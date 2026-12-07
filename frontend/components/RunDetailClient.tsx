"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";

import {
  artifactUrl,
  classifyArtifact,
  fetchArtifactText,
  fetchFacts,
  fetchRun,
  fetchRunArtifacts,
  fetchRunSummary,
  fetchSqlSummary,
  fetchTrace,
  fetchWindowSummary,
  formatDate,
  statusCategory,
} from "@/lib/api";
import type {
  AgentTrace,
  ArtifactMeta,
  CohortSummary,
  EcgWindowSummary,
  FinalAnswerFacts,
  RunOut,
  SqlQuerySummary,
} from "@/lib/types";
import { ArtifactPanels } from "@/components/ArtifactPanels";
import { ExecutionTimeline } from "@/components/ExecutionTimeline";
import { CopyIcon, FileDocIcon, ShieldCheckIcon } from "@/components/Icons";
import { MarkdownReport } from "@/components/MarkdownReport";
import { PlotGallery } from "@/components/PlotGallery";
import { TrustTelemetryBar } from "@/components/TrustTelemetryBar";
import { WindowCoverageCard } from "@/components/WindowCoverageCard";

export function RunDetailClient({ runId }: { runId: string }) {
  const [run, setRun] = useState<RunOut | null>(null);
  const [summary, setSummary] = useState<CohortSummary | null>(null);
  const [windowSummary, setWindowSummary] = useState<EcgWindowSummary | null>(null);
  const [trace, setTrace] = useState<AgentTrace | null>(null);
  const [facts, setFacts] = useState<FinalAnswerFacts | null>(null);
  const [sqlSummary, setSqlSummary] = useState<SqlQuerySummary | null>(null);
  const [artifacts, setArtifacts] = useState<ArtifactMeta[]>([]);
  const [finalAnswerMd, setFinalAnswerMd] = useState("");
  const [reportMd, setReportMd] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const [
          runData,
          summaryData,
          artifactData,
          winData,
          traceData,
          factsData,
          sqlData,
          answerText,
          reportText,
        ] = await Promise.all([
          fetchRun(runId),
          fetchRunSummary(runId),
          fetchRunArtifacts(runId),
          fetchWindowSummary(runId),
          fetchTrace(runId),
          fetchFacts(runId),
          fetchSqlSummary(runId),
          fetchArtifactText(runId, "final_answer.md"),
          fetchArtifactText(runId, "report.md"),
        ]);

        if (!active) return;
        setRun(runData);
        setSummary(summaryData);
        setArtifacts(artifactData);
        setWindowSummary(winData);
        setTrace(traceData);
        setFacts(factsData);
        setSqlSummary(sqlData);
        setFinalAnswerMd(answerText || "");
        setReportMd(reportText || "");
      } catch (err) {
        if (!active) return;
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (active) setLoading(false);
      }
    }
    void load();
    return () => {
      active = false;
    };
  }, [runId]);

  const plots = useMemo(
    () => artifacts.filter((x) => classifyArtifact(x.name) === "plot"),
    [artifacts],
  );

  async function copyShare() {
    if (typeof window === "undefined") return;
    const shareLink = `${window.location.origin}/runs/${encodeURIComponent(runId)}`;
    await navigator.clipboard.writeText(shareLink);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  }

  if (loading) {
    return (
      <div className="card">
        <p className="muted">正在加载可复现分析报告 ({runId}) ...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="card">
        <p className="err-text">读取失败：{error}</p>
        <Link href="/" className="btn btn-secondary btn-sm">
          ← 返回工作台
        </Link>
      </div>
    );
  }

  const effectiveStatus = trace?.status || run?.status || "-";

  return (
    <div className="stack">
      <section className="card">
        <div className="card-header">
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <Link href={`/?run_id=${encodeURIComponent(runId)}`} className="btn btn-secondary btn-sm">
                ← 在工作台打开
              </Link>
              <span className={`status-pill ${statusCategory(effectiveStatus)}`}>{effectiveStatus}</span>
              <span className="muted mono" style={{ fontSize: "0.75rem" }}>
                {runId} · {formatDate(run?.created_at)}
              </span>
            </div>
            <h2 style={{ margin: "10px 0 0", fontSize: "1.1rem" }}>
              {run?.question || trace?.question || "未记录问题"}
            </h2>
          </div>

          <button type="button" className="btn btn-primary btn-sm" onClick={() => void copyShare()}>
            <CopyIcon size={14} />
            <span>{copied ? "已复制链接 ✓" : "复制分享链接"}</span>
          </button>
        </div>
      </section>

      <TrustTelemetryBar
        trace={trace}
        facts={facts}
        cohort={summary}
        sqlSummary={sqlSummary}
        plotCount={plots.length}
        status={effectiveStatus}
      />

      {finalAnswerMd ? (
        <section className="card">
          <div className="card-header">
            <h3 className="card-title">
              <FileDocIcon size={16} />
              <span>核验后结论报告 (final_answer.md)</span>
            </h3>
          </div>
          <MarkdownReport content={finalAnswerMd} />
          <PlotGallery runId={runId} plots={plots} />
        </section>
      ) : null}

      {facts?.facts?.length ? (
        <section className="card">
          <div className="card-header">
            <h3 className="card-title">
              <ShieldCheckIcon size={16} />
              <span>数值事实溯源清单 ({facts.fact_count})</span>
            </h3>
          </div>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>指标</th>
                  <th>实测值</th>
                  <th>来源文件</th>
                </tr>
              </thead>
              <tbody>
                {facts.facts.map((f, idx) => (
                  <tr key={`${f.label}-${idx}`}>
                    <td className="mono" style={{ fontWeight: 600 }}>
                      {f.label}
                    </td>
                    <td className="mono" style={{ color: "#0f766e", fontWeight: 600 }}>
                      {typeof f.value === "number" && !Number.isInteger(f.value)
                        ? f.value.toFixed(4)
                        : String(f.value ?? "-")}
                    </td>
                    <td className="mono">{f.source}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}

      {windowSummary ? <WindowCoverageCard data={windowSummary} /> : null}

      <ExecutionTimeline trace={trace} liveStatus={effectiveStatus} sqlSummary={sqlSummary} />

      {reportMd ? (
        <section className="card">
          <div className="card-header">
            <h3 className="card-title">完整统计报告 (report.md)</h3>
            <a
              href={artifactUrl(runId, "report.md")}
              target="_blank"
              rel="noreferrer"
              className="btn btn-secondary btn-sm"
            >
              新窗口打开原文
            </a>
          </div>
          <MarkdownReport content={reportMd} />
        </section>
      ) : null}

      <ArtifactPanels runId={runId} artifacts={artifacts} showDetailLink={false} />
    </div>
  );
}

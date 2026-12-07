"use client";

import { useEffect, useState } from "react";

import { fetchRuns, fetchWindowSummary } from "@/lib/api";
import type { EcgWindowSummary, RunOut } from "@/lib/types";
import { ChartBarIcon } from "@/components/Icons";
import { WindowCoverageCard } from "@/components/WindowCoverageCard";

export default function ComparePage() {
  const [runId, setRunId] = useState("");
  const [recentRuns, setRecentRuns] = useState<RunOut[]>([]);
  const [data, setData] = useState<EcgWindowSummary | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetchRuns(30, 0)
      .then((list) => {
        setRecentRuns(list);
        const preferred = list.find(
          (r) => r.status === "SUCCEEDED" && (r.question || "").includes("24h"),
        );
        if (preferred) {
          setRunId(preferred.run_id);
          void loadById(preferred.run_id);
        }
      })
      .catch(() => setRecentRuns([]));
  }, []);

  async function loadById(target: string) {
    const id = target.trim();
    if (!id) {
      setError("请选择或输入 run_id");
      return;
    }
    setError("");
    setLoading(true);
    try {
      const result = await fetchWindowSummary(id);
      setData(result);
      if (!result) {
        setError("该 run 没有产出 ecg_window_summary.json（仅用药前后 24h 对比分析会产生此文件）");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setData(null);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="stack">
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">
            <ChartBarIcon size={17} />
            <span>用药前后 24h ECG 窗口配对分析</span>
          </h2>
        </div>

        <div className="grid-3">
          <label className="field-label">
            <span>从近期运行中选择</span>
            <select
              className="field-input"
              value={runId}
              onChange={(e) => {
                setRunId(e.target.value);
                if (e.target.value) void loadById(e.target.value);
              }}
            >
              <option value="">-- 请选择一次分析 Run --</option>
              {recentRuns.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  [{r.status}] {r.run_id.slice(0, 8)} — {(r.question || "无标题").slice(0, 36)}
                </option>
              ))}
            </select>
          </label>

          <label className="field-label">
            <span>或手动输入 Run ID</span>
            <input
              className="field-input mono"
              value={runId}
              onChange={(e) => setRunId(e.target.value)}
              placeholder="例如 ee405b87-9ec4-48fd-..."
            />
          </label>

          <div style={{ display: "flex", alignItems: "flex-end" }}>
            <button
              className="btn btn-primary"
              type="button"
              onClick={() => void loadById(runId)}
              disabled={loading}
              style={{ width: "100%" }}
            >
              {loading ? "读取中..." : "查看匹配统计"}
            </button>
          </div>
        </div>

        {error ? <p className="err-text" style={{ marginTop: 10 }}>{error}</p> : null}
      </section>

      <WindowCoverageCard data={data} />
    </div>
  );
}

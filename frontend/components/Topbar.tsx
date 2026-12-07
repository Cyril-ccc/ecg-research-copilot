"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";

import { fetchWorkerStatus } from "@/lib/api";
import type { WorkerStatusResponse } from "@/lib/types";
import { ChartBarIcon, DatabaseIcon, EcgBrandLogo, PulseActivityIcon } from "@/components/Icons";

export function Topbar() {
  const pathname = usePathname();
  const [workerStatus, setWorkerStatus] = useState<WorkerStatusResponse | null>(null);

  useEffect(() => {
    let mounted = true;
    const refresh = async () => {
      const data = await fetchWorkerStatus();
      if (mounted) setWorkerStatus(data);
    };
    void refresh();
    const timer = setInterval(() => void refresh(), 20000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  const redisConnected = workerStatus?.queue_backend?.redis_connected;
  const workerOnline = workerStatus?.ecg_worker?.online;
  const isWorkActive = pathname === "/" || pathname.startsWith("/ask") || pathname.startsWith("/runs");
  const isCompareActive = pathname.startsWith("/compare");

  return (
    <header className="topbar">
      <Link href="/" className="brand-wrap" style={{ textDecoration: "none" }}>
        <EcgBrandLogo size={36} />
        <div>
          <h1 className="brand-title">ECG Research Copilot</h1>
          <p className="brand-sub">MIMIC-IV/ECG 私有化科研智能体 · 可信事实核验与 SQL 护栏工作台</p>
        </div>
      </Link>

      <div className="topbar-right">
        <div
          className={`infra-pill ${redisConnected ? "online" : workerStatus ? "offline" : ""}`}
          title={
            workerStatus
              ? `Redis: ${redisConnected ? "Connected" : "Fallback"} | ECG Worker: ${workerOnline ? "Online" : "Idle"}`
              : "正在检查后端连接状态"
          }
        >
          <span className={`dot ${redisConnected ? "pulse" : ""}`} />
          <DatabaseIcon size={13} />
          <span>
            {workerStatus
              ? redisConnected
                ? "Redis + ecg_ro 在线"
                : "本地降级队列"
              : "连接检测中"}
          </span>
        </div>

        <nav className="nav-pills" aria-label="主导航">
          <Link href="/" className={`nav-pill ${isWorkActive ? "active" : ""}`}>
            <PulseActivityIcon size={15} />
            <span>科研工作台</span>
          </Link>
          <Link href="/compare" className={`nav-pill ${isCompareActive ? "active" : ""}`}>
            <ChartBarIcon size={15} />
            <span>24h 匹配对照</span>
          </Link>
        </nav>
      </div>
    </header>
  );
}

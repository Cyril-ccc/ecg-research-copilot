import type { Metadata } from "next";

import "@/app/globals.css";
import { Topbar } from "@/components/Topbar";

export const metadata: Metadata = {
  title: "ECG Research Copilot | 私有化临床心电科研智能体",
  description: "Auditable local-first ECG research workbench powered by Qwen3-14B, PostgreSQL, and Redis",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-CN">
      <body>
        <div className="app-shell">
          <Topbar />
          <main className="main-area">{children}</main>
        </div>
      </body>
    </html>
  );
}

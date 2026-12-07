# Frontend (Next.js)

Clinical Research Workbench built with Next.js 14, React 18, TypeScript, and custom clinical SVG iconography.

## Run

```bash
cd frontend
npm install
npm run dev
```

默认前端会通过 Next `rewrites` 代理到 `http://127.0.0.1:8000`：

- `/backend/agent/runs` & `/backend/agent/runs/{run_id}`（真异步入队与状态轮询）
- `/backend/agent/ask`（同步兼容器）
- `/backend/runs/*`（run 详情、产物下载与图表预览）
- `/backend/tools/worker_status`（Redis 与 worker 在线状态）

如果后端地址不是这个，启动前设置环境变量：

```bash
set API_BASE_URL=http://127.0.0.1:8000
```

## Pages

- `/`: 主科研工作台（左侧历史 Runs 抽屉、快捷示例、异步执行流水线、Markdown 报告、内联图表画廊、Numeric Grounding 与 SQL 审计）
- `/ask`: 工作台兼容路径
- `/runs/[runId]`: 独立可复现详情页（数值溯源清单、图表画廊与链接复制）
- `/compare`: 用药前后 24h ECG 窗口配对率对比查看

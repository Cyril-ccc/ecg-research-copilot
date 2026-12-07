import type {
  AgentAskRequest,
  AgentAskResponse,
  AgentRunStatusResponse,
  AgentTrace,
  ArtifactMeta,
  CohortSummary,
  EcgWindowSummary,
  FinalAnswerFacts,
  RunOut,
  SqlQuerySummary,
  WorkerStatusResponse,
} from "@/lib/types";

const BACKEND_PREFIX = "/backend";

export class ApiError extends Error {
  status: number;
  payload: unknown;

  constructor(message: string, status: number, payload: unknown) {
    super(message);
    this.status = status;
    this.payload = payload;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BACKEND_PREFIX}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });

  const text = await response.text();
  let payload: unknown = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = text;
    }
  }

  if (!response.ok) {
    const detail =
      typeof payload === "object" && payload !== null && "detail" in payload
        ? (payload as { detail?: unknown }).detail
        : payload;
    const message =
      typeof detail === "string"
        ? detail
        : typeof detail === "object" && detail !== null && "message" in detail
          ? String((detail as { message?: unknown }).message)
          : `HTTP ${response.status}`;
    throw new ApiError(message, response.status, payload);
  }

  return payload as T;
}

export function artifactUrl(runId: string, artifactPath: string): string {
  const encodedPath = artifactPath
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/");
  return `${BACKEND_PREFIX}/runs/${encodeURIComponent(runId)}/artifact/${encodedPath}`;
}

export function classifyArtifact(name: string): "report" | "plot" | "table" | "other" {
  const lower = name.toLowerCase();
  if (lower.includes("report") || lower.endsWith("final_answer.md")) return "report";
  if (/\.(png|jpg|jpeg|svg|webp)$/i.test(lower)) return "plot";
  if (lower.startsWith("analysis_tables/") || /\.(parquet|csv)$/i.test(lower)) return "table";
  return "other";
}

export async function askAgent(payload: AgentAskRequest): Promise<AgentAskResponse> {
  return requestJson<AgentAskResponse>("/agent/ask", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function createAsyncRun(payload: AgentAskRequest): Promise<AgentAskResponse> {
  return requestJson<AgentAskResponse>("/agent/runs", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function fetchAgentRunStatus(runId: string): Promise<AgentRunStatusResponse> {
  return requestJson<AgentRunStatusResponse>(`/agent/runs/${encodeURIComponent(runId)}`);
}

export async function fetchWorkerStatus(): Promise<WorkerStatusResponse | null> {
  try {
    return await requestJson<WorkerStatusResponse>("/tools/worker_status");
  } catch {
    return null;
  }
}

export async function fetchRun(runId: string): Promise<RunOut> {
  return requestJson<RunOut>(`/runs/${encodeURIComponent(runId)}`);
}

export async function fetchRuns(limit = 20, offset = 0): Promise<RunOut[]> {
  return requestJson<RunOut[]>(`/runs?limit=${limit}&offset=${offset}`);
}

export async function fetchRunArtifacts(runId: string): Promise<ArtifactMeta[]> {
  return requestJson<ArtifactMeta[]>(`/runs/${encodeURIComponent(runId)}/artifacts`);
}

export async function fetchRunSummary(runId: string): Promise<CohortSummary | null> {
  try {
    return await requestJson<CohortSummary>(`/runs/${encodeURIComponent(runId)}/summary`);
  } catch {
    return null;
  }
}

export async function fetchArtifactJson<T>(runId: string, artifactPath: string): Promise<T | null> {
  try {
    const response = await fetch(artifactUrl(runId, artifactPath), { cache: "no-store" });
    if (!response.ok) return null;
    return (await response.json()) as T;
  } catch {
    return null;
  }
}

export async function fetchArtifactText(runId: string, artifactPath: string): Promise<string | null> {
  try {
    const response = await fetch(artifactUrl(runId, artifactPath), { cache: "no-store" });
    if (!response.ok) return null;
    return await response.text();
  } catch {
    return null;
  }
}

export async function fetchTrace(runId: string): Promise<AgentTrace | null> {
  return fetchArtifactJson<AgentTrace>(runId, "agent_trace.json");
}

export async function fetchFacts(runId: string): Promise<FinalAnswerFacts | null> {
  return fetchArtifactJson<FinalAnswerFacts>(runId, "final_answer_facts.json");
}

export async function fetchSqlSummary(runId: string): Promise<SqlQuerySummary | null> {
  return fetchArtifactJson<SqlQuerySummary>(runId, "sql_query_summary.json");
}

export async function fetchWindowSummary(runId: string): Promise<EcgWindowSummary | null> {
  return fetchArtifactJson<EcgWindowSummary>(runId, "ecg_window_summary.json");
}

export function statusCategory(status?: string | null): "ok" | "running" | "warn" | "danger" | "neutral" {
  const s = (status || "").toUpperCase();
  if (s.includes("SUCCEEDED") || s === "DONE") return "ok";
  if (s.includes("RUNNING") || s.includes("QUEUED") || s.includes("CREATED")) return "running";
  if (s.includes("REJECTED") || s.includes("FAILED") || s.includes("ERROR")) return "danger";
  if (!s || s === "UNKNOWN") return "neutral";
  return "warn";
}

export function formatBytes(size: number): string {
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / 1024 / 1024).toFixed(1)} MB`;
}

export function formatDate(value?: string | null): string {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}

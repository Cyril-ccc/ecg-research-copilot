export type RunStatus =
  | "CREATED"
  | "AGENT_CREATED"
  | "AGENT_QUEUED"
  | "AGENT_RUNNING"
  | "AGENT_SUCCEEDED"
  | "AGENT_FAILED"
  | "AGENT_REJECTED"
  | "QUEUED"
  | "RUNNING"
  | "SUCCEEDED"
  | "FAILED"
  | "REJECTED"
  | "REPORT_RUNNING"
  | "REPORT_SUCCEEDED"
  | "REPORT_FAILED"
  | string;

export interface RunOut {
  run_id: string;
  created_at: string | null;
  question: string | null;
  params: Record<string, unknown>;
  status: RunStatus;
  artifacts_path: string | null;
}

export interface ArtifactMeta {
  name: string;
  size_bytes: number;
}

export interface AgentAskRequest {
  question: string;
  run_id?: string;
  constraints?: Record<string, unknown>;
  kb_top_k?: number;
  kb_doc_types?: string[];
  async_mode?: boolean;
}

export interface AgentAskResponse {
  ok: boolean;
  run_id: string;
  status: string;
  plan_path: string;
  trace_path: string;
  final_answer_path?: string | null;
  facts_path?: string | null;
  error?: string | null;
  step_count: number;
  execution_mode?: string;
  poll_url?: string | null;
}

export interface AgentRunStatusResponse {
  run_id: string;
  status: string;
  question?: string | null;
  plan_ready: boolean;
  step_count: number;
  steps: AgentTraceStep[];
  final_answer_path?: string | null;
  facts_path?: string | null;
  error?: string | null;
  redis_state?: Record<string, string>;
  queue_backend?: QueueBackendInfo;
}

export interface QueueBackendInfo {
  redis_connected?: boolean;
  mode?: string;
  redis_url?: string;
  error?: string | null;
}

export interface WorkerStatusResponse {
  ok: boolean;
  ecg_worker?: {
    online?: boolean;
    state?: string;
    last_seen?: string | null;
    age_seconds?: number | null;
  };
  queues?: {
    ecg_features?: Record<string, number>;
    report?: Record<string, number>;
  };
  queue_backend?: QueueBackendInfo;
}

export interface AgentTraceStep {
  index: number;
  tool: string;
  status: "running" | "succeeded" | "failed" | string;
  duration_seconds: number;
  output_paths?: string[];
  validated_args?: Record<string, unknown>;
  output?: Record<string, unknown>;
  error?: string | null;
}

export interface AgentTrace {
  run_id: string;
  question: string;
  status: string;
  error?: string | null;
  started_at?: string;
  finished_at?: string;
  duration_seconds?: number;
  plan_path?: string;
  final_answer_path?: string | null;
  facts_path?: string | null;
  rag_filter?: {
    retrieved: number;
    kept: number;
    rejected_count: number;
    rejected?: string[];
  };
  planning?: {
    planner_mode?: "llm_direct" | "llm_repaired" | "template_fallback" | string;
    attempts?: number;
    repaired?: boolean;
    tools?: string[];
    duration_seconds?: number;
  };
  steps: AgentTraceStep[];
}

export interface GroundingVerification {
  enabled: boolean;
  attempts: number;
  raw_line_count: number;
  verified_line_count: number;
  rejected_lines: string[];
  fallback_used: boolean;
}

export interface FactItem {
  label: string;
  value: string | number | boolean | null;
  source: string;
  note?: string | null;
}

export interface FinalAnswerFacts {
  run_id: string;
  fact_count: number;
  privacy?: {
    small_group_rows_hidden?: number;
    small_compare_rows_hidden?: number;
  };
  grounding_verification?: GroundingVerification;
  facts: FactItem[];
}

export interface SqlQuerySummary {
  run_id: string;
  sql_sha256: string;
  limited_sql: string;
  row_count: number;
  column_count: number;
  rows: Record<string, unknown>[];
}

export interface CohortSummary {
  distinct_subjects?: number;
  total_rows?: number;
  gender_distribution?: Record<string, number>;
  age_distribution?: {
    min?: number;
    max?: number;
    mean?: number;
  };
  index_time_range?: {
    min?: string;
    max?: string;
  };
  missing_rates?: Record<string, number>;
}

export interface EcgWindowSummary {
  selected_records: number;
  window_group_counts: Record<string, number>;
  window_group_counts_all: Record<string, number>;
  event_counts: Record<string, number>;
  selected_event_counts: Record<string, number>;
  subject_counts: Record<string, number>;
  paired_event_count: number;
  paired_record_count: number;
  main_analysis_mode: string;
  no_paired_fallback?: boolean;
  pre_hours: number;
  post_hours: number;
  manifest_path: string;
  candidate_restricted: boolean;
}

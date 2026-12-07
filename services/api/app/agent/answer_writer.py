from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from app.core.config import ARTIFACTS_DIR

LOGGER = logging.getLogger("api.agent.answer_writer")

def _first_non_empty_env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name)
        if value is None:
            continue
        txt = str(value).strip()
        if txt:
            return txt
    return str(default)


MIN_REPORT_GROUP_N = 10
MAX_SUMMARY_CONTEXT_ROWS = 6
TIMESTAMP_PATTERN = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?\b"
)
ECG_RECORD_ID_PATTERN = re.compile(r"mimic_ecg_\d+(?:_\d+)?", flags=re.IGNORECASE)
NUMERIC_CLAIM_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?%?"
)
ARTIFACT_TOKEN_PATTERN = re.compile(
    r"\b[\w\-./]+\.(?:png|json|parquet|md|csv|yaml|yml)\b"
    r"|\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
    r"|\[(?:time_hidden|id_list_hidden|ecg_record_hidden)\]"
)
DEFAULT_ANSWER_SYNTHESIS_ENABLED = str(os.getenv("ANSWER_SYNTHESIS_ENABLED", "0")).strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
DEFAULT_ANSWER_SYNTHESIS_PROVIDER = _first_non_empty_env(
    "ANSWER_SYNTHESIS_PROVIDER",
    "PLANNER_PROVIDER",
    default="ollama",
)
DEFAULT_ANSWER_SYNTHESIS_BASE_URL = _first_non_empty_env(
    "ANSWER_SYNTHESIS_BASE_URL",
    "PLANNER_BASE_URL",
    "OLLAMA_BASE_URL",
    default="http://localhost:11434",
)
DEFAULT_ANSWER_SYNTHESIS_MODEL = _first_non_empty_env(
    "ANSWER_SYNTHESIS_MODEL",
    "PLANNER_MODEL",
    "OLLAMA_MODEL",
    default="qwen3:14b",
)
DEFAULT_ANSWER_SYNTHESIS_API_KEY = _first_non_empty_env(
    "ANSWER_SYNTHESIS_API_KEY",
    "PLANNER_API_KEY",
    default="",
)
DEFAULT_ANSWER_SYNTHESIS_API_PATH = _first_non_empty_env(
    "ANSWER_SYNTHESIS_API_PATH",
    "PLANNER_API_PATH",
    default="/v1/chat/completions",
)
DEFAULT_ANSWER_SYNTHESIS_REQUEST_TIMEOUT_SEC = float(
    os.getenv("ANSWER_SYNTHESIS_REQUEST_TIMEOUT_SEC", os.getenv("PLANNER_REQUEST_TIMEOUT_SEC", "30"))
)


@dataclass(frozen=True)
class NumericEvidence:
    label: str
    value: float | int
    source: str
    note: str | None = None


def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(out):
        return None
    return out


def _safe_int(value: Any) -> int | None:
    try:
        out = int(value)
    except (TypeError, ValueError):
        return None
    return out


def _format_number(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:.6g}"


def _json_ready_value(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:  # noqa: BLE001
            pass
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        txt = value.strip() if isinstance(value, str) else value
        return txt if txt != "" else None
    txt = str(value).strip()
    return txt or None


class AnswerWriter:
    def __init__(
        self,
        *,
        artifacts_root: Path = ARTIFACTS_DIR,
        min_group_n: int = MIN_REPORT_GROUP_N,
        synthesis_enabled: bool | None = None,
        synthesis_provider: str | None = None,
        synthesis_base_url: str | None = None,
        synthesis_model: str | None = None,
        synthesis_api_key: str | None = None,
        synthesis_api_path: str | None = None,
        request_timeout_sec: float = DEFAULT_ANSWER_SYNTHESIS_REQUEST_TIMEOUT_SEC,
        llm_generate: Callable[[str], str] | None = None,
    ) -> None:
        self.artifacts_root = Path(artifacts_root).resolve()
        self.min_group_n = max(1, int(min_group_n))
        self.synthesis_enabled = (
            DEFAULT_ANSWER_SYNTHESIS_ENABLED if synthesis_enabled is None else bool(synthesis_enabled)
        )
        self.synthesis_provider = str(
            DEFAULT_ANSWER_SYNTHESIS_PROVIDER if synthesis_provider is None else synthesis_provider
        ).strip().lower()
        self.synthesis_base_url = str(
            DEFAULT_ANSWER_SYNTHESIS_BASE_URL if synthesis_base_url is None else synthesis_base_url
        ).strip().rstrip("/")
        self.synthesis_model = str(
            DEFAULT_ANSWER_SYNTHESIS_MODEL if synthesis_model is None else synthesis_model
        ).strip()
        self.synthesis_api_key = str(
            DEFAULT_ANSWER_SYNTHESIS_API_KEY if synthesis_api_key is None else synthesis_api_key
        ).strip()
        api_path = str(
            DEFAULT_ANSWER_SYNTHESIS_API_PATH if synthesis_api_path is None else synthesis_api_path
        ).strip()
        self.synthesis_api_path = api_path if api_path else "/v1/chat/completions"
        self.request_timeout_sec = max(1.0, float(request_timeout_sec))
        self._llm_generate = llm_generate

    def write_final_answer(
        self,
        *,
        run_id: str,
        question: str | None = None,
    ) -> tuple[Path, Path, list[NumericEvidence]]:
        run_dir = self.artifacts_root / str(run_id)
        if not run_dir.exists() or not run_dir.is_dir():
            raise FileNotFoundError(f"run artifacts directory not found: {run_dir}")

        evidence, privacy_meta = self._collect_evidence(run_dir=run_dir)
        if len(evidence) < 3:
            raise RuntimeError(
                "final answer requires at least 3 traceable numeric facts, "
                f"only got {len(evidence)}"
            )

        summary_context = self._collect_summary_context(run_dir=run_dir)
        summary_lines, grounding_report = self._synthesize_summary(
            run_id=str(run_id),
            question=question,
            evidence=evidence,
            privacy_meta=privacy_meta,
            summary_context=summary_context,
        )

        facts_path = run_dir / "final_answer_facts.json"
        facts_payload = {
            "run_id": str(run_id),
            "fact_count": len(evidence),
            "privacy": privacy_meta,
            "grounding_verification": grounding_report,
            "facts": [
                {
                    "label": fact.label,
                    "value": fact.value,
                    "source": fact.source,
                    "note": fact.note,
                }
                for fact in evidence
            ],
        }
        facts_path.write_text(
            json.dumps(facts_payload, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )

        final_answer_path = run_dir / "final_answer.md"
        content = self._render_markdown(
            run_id=str(run_id),
            question=question,
            evidence=evidence,
            privacy_meta=privacy_meta,
            summary_lines=summary_lines,
        )
        final_answer_path.write_text(content, encoding="utf-8")
        return final_answer_path, facts_path, evidence

    def _collect_evidence(
        self,
        *,
        run_dir: Path,
    ) -> tuple[list[NumericEvidence], dict[str, int]]:
        out: list[NumericEvidence] = []
        privacy_meta = {
            "small_group_rows_hidden": 0,
            "small_compare_rows_hidden": 0,
        }

        out.extend(self._from_cohort_summary(run_dir=run_dir))
        out.extend(self._from_sql_summary(run_dir=run_dir))
        analysis_evidence, analysis_privacy = self._from_analysis_tables(run_dir=run_dir)
        out.extend(analysis_evidence)
        privacy_meta.update(analysis_privacy)
        out.extend(self._from_plots(run_dir=run_dir))

        deduped: list[NumericEvidence] = []
        seen: set[tuple[str, str]] = set()
        for item in out:
            key = (item.label, item.source)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        return deduped, privacy_meta

    def _from_cohort_summary(self, *, run_dir: Path) -> list[NumericEvidence]:
        path = run_dir / "cohort_summary.json"
        if not path.exists():
            return []

        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return []

        out: list[NumericEvidence] = []
        distinct_subjects = _safe_int(payload.get("distinct_subjects"))
        if distinct_subjects is not None:
            out.append(
                NumericEvidence(
                    label="distinct_subjects",
                    value=distinct_subjects,
                    source="cohort_summary.json",
                )
            )
        total_rows = _safe_int(payload.get("total_rows"))
        if total_rows is not None:
            out.append(
                NumericEvidence(
                    label="cohort_total_rows",
                    value=total_rows,
                    source="cohort_summary.json",
                )
            )
        return out

    def _from_sql_summary(self, *, run_dir: Path) -> list[NumericEvidence]:
        path = run_dir / "sql_query_summary.json"
        if not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("answer_writer_sql_summary_parse_failed run_dir=%s err=%s", run_dir, exc)
            return []
        if not isinstance(payload, dict):
            return []

        out: list[NumericEvidence] = []
        row_count = _safe_int(payload.get("row_count"))
        if row_count is not None:
            out.append(
                NumericEvidence(
                    label="sql_row_count",
                    value=row_count,
                    source="sql_query_summary.json",
                )
            )
        rows = payload.get("rows") if isinstance(payload.get("rows"), list) else []
        col_count = _safe_int(payload.get("column_count"))
        if col_count is None and rows and isinstance(rows[0], dict):
            col_count = len(rows[0])
        if col_count is not None:
            out.append(
                NumericEvidence(
                    label="sql_column_count",
                    value=col_count,
                    source="sql_query_summary.json",
                )
            )
        for idx, row in enumerate(rows[:MAX_SUMMARY_CONTEXT_ROWS], start=1):
            if not isinstance(row, dict):
                continue
            for key, raw_val in row.items():
                val = _safe_float(raw_val)
                if val is None:
                    continue
                out.append(
                    NumericEvidence(
                        label=f"sql_r{idx}_{key}",
                        value=int(val) if float(val).is_integer() else val,
                        source=f"sql_query_summary.json:row {idx}",
                    )
                )
        return out

    def _from_analysis_tables(
        self,
        *,
        run_dir: Path,
    ) -> tuple[list[NumericEvidence], dict[str, int]]:
        out: list[NumericEvidence] = []
        privacy_meta = {
            "small_group_rows_hidden": 0,
            "small_compare_rows_hidden": 0,
        }
        analysis_dir = run_dir / "analysis_tables"
        feature_summary_path = analysis_dir / "feature_summary.parquet"
        group_compare_path = analysis_dir / "group_compare.parquet"

        if feature_summary_path.exists():
            fs_df = pd.read_parquet(feature_summary_path)
            fs_safe = self._filter_feature_summary(fs_df)

            hidden_n = max(0, len(fs_df) - len(fs_safe))
            privacy_meta["small_group_rows_hidden"] = int(hidden_n)

            out.append(
                NumericEvidence(
                    label="feature_summary_rows_visible",
                    value=int(len(fs_safe)),
                    source="analysis_tables/feature_summary.parquet",
                )
            )
            if hidden_n > 0:
                out.append(
                    NumericEvidence(
                        label="feature_summary_rows_hidden_small_n",
                        value=int(hidden_n),
                        source="analysis_tables/feature_summary.parquet",
                    )
                )

            if not fs_safe.empty and "missing_rate" in fs_safe.columns:
                missing_rate = pd.to_numeric(fs_safe["missing_rate"], errors="coerce")
                if missing_rate.notna().any():
                    row_idx = int(missing_rate.idxmax())
                    row_no = row_idx + 1
                    out.append(
                        NumericEvidence(
                            label="max_missing_rate",
                            value=float(missing_rate.loc[row_idx]),
                            source=f"analysis_tables/feature_summary.parquet:row {row_no}",
                        )
                    )

        if group_compare_path.exists():
            gc_df = pd.read_parquet(group_compare_path)
            gc_safe = self._filter_group_compare(gc_df)

            hidden_compare_n = max(0, len(gc_df) - len(gc_safe))
            privacy_meta["small_compare_rows_hidden"] = int(hidden_compare_n)

            out.append(
                NumericEvidence(
                    label="group_compare_rows_visible",
                    value=int(len(gc_safe)),
                    source="analysis_tables/group_compare.parquet",
                )
            )
            if hidden_compare_n > 0:
                out.append(
                    NumericEvidence(
                        label="group_compare_rows_hidden_small_n",
                        value=int(hidden_compare_n),
                        source="analysis_tables/group_compare.parquet",
                    )
                )

            if not gc_safe.empty and "p_value" in gc_safe.columns:
                p_values = pd.to_numeric(gc_safe["p_value"], errors="coerce")
                if p_values.notna().any():
                    row_idx = int(p_values.idxmin())
                    row_no = row_idx + 1
                    feature = (
                        str(gc_safe.loc[row_idx, "feature_name"])
                        if "feature_name" in gc_safe.columns
                        else "unknown"
                    )
                    out.append(
                        NumericEvidence(
                            label="min_p_value",
                            value=float(p_values.loc[row_idx]),
                            source=f"analysis_tables/group_compare.parquet:row {row_no}",
                            note=f"feature={feature}",
                        )
                    )
                    if "diff_mean" in gc_safe.columns:
                        diff_mean = _safe_float(gc_safe.loc[row_idx, "diff_mean"])
                        if diff_mean is not None:
                            out.append(
                                NumericEvidence(
                                    label="diff_mean_at_min_p",
                                    value=diff_mean,
                                    source=f"analysis_tables/group_compare.parquet:row {row_no}",
                                    note=f"feature={feature}",
                                )
                            )
        return out, privacy_meta

    def _from_plots(self, *, run_dir: Path) -> list[NumericEvidence]:
        plots_dir = run_dir / "plots"
        if not plots_dir.exists() or not plots_dir.is_dir():
            return []
        pngs = sorted(p for p in plots_dir.glob("*.png") if p.is_file())
        return [
            NumericEvidence(
                label="plot_file_count",
                value=int(len(pngs)),
                source="plots/*.png (file existence)",
            )
        ]

    def _collect_summary_context(self, *, run_dir: Path) -> dict[str, Any]:
        context: dict[str, Any] = {
            "cohort_summary": {},
            "plot_files": [],
            "feature_summary_rows": [],
            "group_compare_rows": [],
        }

        cohort_summary_path = run_dir / "cohort_summary.json"
        if cohort_summary_path.exists():
            try:
                payload = json.loads(cohort_summary_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    for key in ("distinct_subjects", "total_rows"):
                        value = _json_ready_value(payload.get(key))
                        if value is not None:
                            context["cohort_summary"][key] = value
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("answer_writer_cohort_summary_parse_failed run_dir=%s err=%s", run_dir, exc)

        plots_dir = run_dir / "plots"
        if plots_dir.exists() and plots_dir.is_dir():
            context["plot_files"] = [
                self._sanitize_output(p.name)
                for p in sorted(plots_dir.glob("*.png"))
                if p.is_file()
            ]

        analysis_dir = run_dir / "analysis_tables"
        sql_summary_path = run_dir / "sql_query_summary.json"
        if sql_summary_path.exists():
            try:
                sql_payload = json.loads(sql_summary_path.read_text(encoding="utf-8"))
                if isinstance(sql_payload, dict):
                    context["sql_summary"] = {
                        "row_count": _safe_int(sql_payload.get("row_count")) or 0,
                        "rows": (sql_payload.get("rows") or [])[:MAX_SUMMARY_CONTEXT_ROWS],
                    }
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("answer_writer_sql_context_parse_failed run_dir=%s err=%s", run_dir, exc)

        feature_summary_path = analysis_dir / "feature_summary.parquet"
        if feature_summary_path.exists():
            try:
                fs_df = pd.read_parquet(feature_summary_path)
                fs_safe = self._filter_feature_summary(fs_df)
                context["feature_summary_rows"] = self._dataframe_rows(
                    df=fs_safe,
                    columns=[
                        "feature_name",
                        "group_value",
                        "mean",
                        "median",
                        "std",
                        "missing_rate",
                        "group_n",
                        "n",
                    ],
                )
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("answer_writer_feature_summary_parse_failed run_dir=%s err=%s", run_dir, exc)

        group_compare_path = analysis_dir / "group_compare.parquet"
        if group_compare_path.exists():
            try:
                gc_df = pd.read_parquet(group_compare_path)
                gc_safe = self._filter_group_compare(gc_df)
                if "p_value" in gc_safe.columns:
                    p_values = pd.to_numeric(gc_safe["p_value"], errors="coerce")
                    gc_safe = gc_safe.assign(_sort_p_value=p_values).sort_values(
                        by="_sort_p_value",
                        kind="stable",
                        na_position="last",
                    )
                    gc_safe = gc_safe.drop(columns=["_sort_p_value"], errors="ignore")
                context["group_compare_rows"] = self._dataframe_rows(
                    df=gc_safe,
                    columns=[
                        "feature_name",
                        "group_a",
                        "group_b",
                        "diff_mean",
                        "p_value",
                        "n_a",
                        "n_b",
                    ],
                )
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("answer_writer_group_compare_parse_failed run_dir=%s err=%s", run_dir, exc)

        return context

    def _filter_feature_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        safe_df = df.copy()
        if "group_n" in df.columns:
            group_n = pd.to_numeric(df["group_n"], errors="coerce")
            safe_df = df[group_n >= self.min_group_n].copy()
        elif "n" in df.columns:
            n_col = pd.to_numeric(df["n"], errors="coerce")
            safe_df = df[n_col >= self.min_group_n].copy()
        return safe_df

    def _filter_group_compare(self, df: pd.DataFrame) -> pd.DataFrame:
        safe_df = df.copy()
        if {"n_a", "n_b"}.issubset(set(df.columns)):
            n_a = pd.to_numeric(df["n_a"], errors="coerce")
            n_b = pd.to_numeric(df["n_b"], errors="coerce")
            safe_df = df[(n_a >= self.min_group_n) & (n_b >= self.min_group_n)].copy()
        return safe_df

    def _dataframe_rows(self, *, df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if df.empty:
            return out

        keep_cols = [col for col in columns if col in df.columns]
        if not keep_cols:
            return out

        for _, row in df.loc[:, keep_cols].head(MAX_SUMMARY_CONTEXT_ROWS).iterrows():
            item: dict[str, Any] = {}
            for col in keep_cols:
                value = _json_ready_value(row[col])
                if value is not None:
                    item[col] = value
            if item:
                out.append(item)
        return out

    def _synthesize_summary(
        self,
        *,
        run_id: str,
        question: str | None,
        evidence: list[NumericEvidence],
        privacy_meta: dict[str, int],
        summary_context: dict[str, Any],
    ) -> tuple[list[str], dict[str, Any]]:
        report: dict[str, Any] = {
            "enabled": bool(self._llm_generate is not None or self.synthesis_enabled),
            "attempts": 0,
            "raw_line_count": 0,
            "verified_line_count": 0,
            "rejected_lines": [],
            "fallback_used": False,
        }
        if not question:
            return [], report
        if not report["enabled"]:
            return [], report

        allowed_numbers = self._collect_allowed_numbers(
            question=question,
            evidence=evidence,
            privacy_meta=privacy_meta,
            summary_context=summary_context,
        )
        base_prompt = self._build_summary_prompt(
            run_id=run_id,
            question=question,
            evidence=evidence,
            privacy_meta=privacy_meta,
            summary_context=summary_context,
        )

        last_rejections: list[dict[str, Any]] = []
        for attempt in range(2):
            report["attempts"] = attempt + 1
            prompt = (
                base_prompt
                if attempt == 0
                else (
                    f"{base_prompt}\n"
                    "Your previous summary contained ungrounded numeric claims not present in Input JSON:\n"
                    f"{json.dumps(last_rejections, ensure_ascii=False)}\n"
                    "Rewrite strictly using ONLY numbers from facts/context, or omit numbers you cannot cite.\n"
                )
            )
            try:
                raw = self._generate_summary(prompt)
                payload = self._parse_json_only(raw)
                raw_lines = (
                    payload.get("summary_lines")
                    if isinstance(payload.get("summary_lines"), list)
                    else []
                )
                candidates = [str(item).strip() for item in raw_lines if str(item).strip()][:4]
                report["raw_line_count"] += len(candidates)

                verified, rejected = self.verify_summary_lines_grounding(
                    lines=candidates,
                    allowed_numbers=allowed_numbers,
                    evidence=evidence,
                )
                if rejected:
                    last_rejections = rejected
                    report["rejected_lines"].extend(rejected)
                if verified and not rejected:
                    report["verified_line_count"] = len(verified)
                    return verified, report
                if verified and attempt == 1:
                    report["verified_line_count"] = len(verified)
                    return verified, report
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning(
                    "answer_summary_synthesis_failed run_id=%s attempt=%d err=%s",
                    run_id,
                    attempt + 1,
                    exc,
                )
                report["error"] = str(exc)

        fallback_lines = self._build_deterministic_summary_lines(
            evidence=evidence,
            summary_context=summary_context,
        )
        report["fallback_used"] = True
        report["verified_line_count"] = len(fallback_lines)
        return fallback_lines, report

    @classmethod
    def verify_summary_lines_grounding(
        cls,
        *,
        lines: list[str],
        allowed_numbers: set[float],
        evidence: list[NumericEvidence] | None = None,
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Verify each summary line only makes numeric claims traceable to grounded facts."""
        p_values = [
            float(f.value)
            for f in (evidence or [])
            if "p_value" in f.label.lower() and _safe_float(f.value) is not None
        ]
        verified: list[str] = []
        rejected: list[dict[str, Any]] = []
        for line in lines:
            sanitized = cls._sanitize_output(line)
            claims = cls._extract_numeric_claims(sanitized)
            ungrounded: list[str] = []
            for token, val, decimals, is_pct, span_start in claims:
                if cls._is_valid_pvalue_threshold_claim(
                    line=sanitized,
                    span_start=span_start,
                    val=val,
                    p_values=p_values,
                ):
                    continue
                if not cls._number_matches_grounded(
                    val=val,
                    decimals=decimals,
                    is_pct=is_pct,
                    allowed_numbers=allowed_numbers,
                ):
                    ungrounded.append(token)
            if ungrounded:
                rejected.append({"line": sanitized, "ungrounded_numbers": ungrounded})
            else:
                verified.append(sanitized)
        return verified, rejected

    @staticmethod
    def _is_valid_pvalue_threshold_claim(
        *,
        line: str,
        span_start: int,
        val: float,
        p_values: list[float],
    ) -> bool:
        if not p_values or val not in {0.05, 0.01, 0.001}:
            return False
        prefix = line[max(0, span_start - 16) : span_start]
        if not re.search(r"p(?:\s*[-_]?value)?\s*(?:<|<=|＜|≤)\s*$", prefix, flags=re.IGNORECASE):
            return False
        return any(p < val for p in p_values)

    def _collect_allowed_numbers(
        self,
        *,
        question: str,
        evidence: list[NumericEvidence],
        privacy_meta: dict[str, int],
        summary_context: dict[str, Any],
    ) -> set[float]:
        allowed: set[float] = {float(self.min_group_n)}

        def _add_val(raw_val: Any, *, allow_pct_scale: bool = False) -> None:
            num = _safe_float(raw_val)
            if num is None:
                return
            allowed.add(num)
            allowed.add(abs(num))
            if allow_pct_scale and 0.0 <= abs(num) <= 1.0:
                allowed.add(num * 100.0)
                allowed.add(abs(num) * 100.0)

        for fact in evidence:
            is_rate = any(k in fact.label.lower() for k in ("rate", "ratio"))
            _add_val(fact.value, allow_pct_scale=is_rate)

        for val in privacy_meta.values():
            _add_val(val)

        def _walk(obj: Any, parent_key: str = "") -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    _walk(v, str(k).lower())
            elif isinstance(obj, list):
                for item in obj:
                    _walk(item, parent_key)
            elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
                is_rate = any(tok in parent_key for tok in ("rate", "ratio"))
                _add_val(obj, allow_pct_scale=is_rate)

        _walk(summary_context)
        for _tok, q_val, _dec, _pct, _start in self._extract_numeric_claims(question):
            _add_val(q_val)
        return allowed

    @staticmethod
    def _extract_numeric_claims(text: str) -> list[tuple[str, float, int, bool, int]]:
        cleaned = ARTIFACT_TOKEN_PATTERN.sub(lambda m: " " * len(m.group(0)), str(text or ""))
        claims: list[tuple[str, float, int, bool, int]] = []
        for match in NUMERIC_CLAIM_PATTERN.finditer(cleaned):
            token = match.group(0)
            is_pct = token.endswith("%")
            num_str = (token[:-1] if is_pct else token).replace(",", "")
            try:
                val = float(num_str)
            except ValueError:
                continue
            decimals = len(num_str.split(".")[1].split("e")[0].split("E")[0]) if "." in num_str else 0
            claims.append((token, val, decimals, is_pct, match.start()))
        return claims

    @staticmethod
    def _number_matches_grounded(
        *,
        val: float,
        decimals: int,
        is_pct: bool,
        allowed_numbers: set[float],
    ) -> bool:
        candidates = [val, val / 100.0] if is_pct else [val]
        for cand in candidates:
            for ref in allowed_numbers:
                if abs(cand - ref) <= max(1e-4, 0.005 * abs(ref)):
                    return True
                if round(cand, decimals) == round(ref, decimals):
                    return True
        return False

    @staticmethod
    def _build_deterministic_summary_lines(
        *,
        evidence: list[NumericEvidence],
        summary_context: dict[str, Any],
    ) -> list[str]:
        lines: list[str] = []
        cohort = summary_context.get("cohort_summary") or {}
        if "distinct_subjects" in cohort and "total_rows" in cohort:
            lines.append(
                f"当前队列包含 {cohort['distinct_subjects']} 名独立患者、"
                f"共 {cohort['total_rows']} 条记录（已按隐私规则隐藏标识字段）。"
            )
        sql_summary = summary_context.get("sql_summary") or {}
        if sql_summary.get("row_count"):
            lines.append(
                f"受控只读 SQL 查询共返回 {sql_summary['row_count']} 条聚合结果，"
                "所有指标均源自可溯源查询结果。"
            )
        by_label = {item.label: item for item in evidence}
        if "min_p_value" in by_label:
            p_fact = by_label["min_p_value"]
            note = f"（{p_fact.note}）" if p_fact.note else ""
            lines.append(
                f"组间对比最小 p 值为 {_format_number(p_fact.value)}{note}，"
                "具体差异与样本量请见下表事实清单。"
            )
        elif "max_missing_rate" in by_label:
            m_fact = by_label["max_missing_rate"]
            lines.append(
                f"特征汇总可见记录中的最大缺失率为 {_format_number(m_fact.value)}，"
                "建议结合质控和混杂限制解释结果。"
            )
        if not lines and evidence:
            head = evidence[0]
            lines.append(
                f"已完成可追溯计算，核心指标 `{head.label}` = {_format_number(head.value)}。"
            )
        return lines[:4]

    def _generate_summary(self, prompt: str) -> str:
        if self._llm_generate is not None:
            return str(self._llm_generate(prompt))

        if self.synthesis_provider in {"", "openai", "openai-compatible", "openai_compatible"}:
            return self._generate_with_openai_compatible(prompt)
        if self.synthesis_provider == "ollama":
            return self._generate_with_ollama(prompt)
        raise ValueError(f"unsupported answer synthesis provider: {self.synthesis_provider}")

    def _generate_with_openai_compatible(self, prompt: str) -> str:
        if not self.synthesis_base_url:
            raise ValueError("answer synthesis base url is required")
        if not self.synthesis_model:
            raise ValueError("answer synthesis model is required")

        url = self._synthesis_request_url()
        headers = {"Content-Type": "application/json"}
        if self.synthesis_api_key:
            headers["Authorization"] = f"Bearer {self.synthesis_api_key}"

        payload = {
            "model": self.synthesis_model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a clinical research answer writer. Return only a single JSON object.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }

        response = requests.post(url, json=payload, headers=headers, timeout=self.request_timeout_sec)
        if response.status_code >= 400 and "response_format" in response.text.lower():
            payload.pop("response_format", None)
            response = requests.post(url, json=payload, headers=headers, timeout=self.request_timeout_sec)
        response.raise_for_status()
        body = response.json()
        return self._extract_openai_compatible_content(body)

    def _generate_with_ollama(self, prompt: str) -> str:
        if not self.synthesis_base_url:
            raise ValueError("answer synthesis base url is required")
        if not self.synthesis_model:
            raise ValueError("answer synthesis model is required")

        url = f"{self.synthesis_base_url.rstrip('/')}/api/generate"
        schema = {
            "type": "object",
            "properties": {
                "summary_lines": {
                    "type": "array",
                    "items": {"type": "string"},
                }
            },
            "required": ["summary_lines"],
        }
        payload: dict[str, Any] = {
            "model": self.synthesis_model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "format": schema,
            "options": {"temperature": 0},
        }
        response = requests.post(url, json=payload, timeout=self.request_timeout_sec)
        if response.status_code >= 400:
            payload["format"] = "json"
            payload.pop("think", None)
            response = requests.post(url, json=payload, timeout=self.request_timeout_sec)
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict) or "response" not in body:
            raise ValueError("ollama response missing 'response' field")
        return str(body["response"])

    def _synthesis_request_url(self) -> str:
        base_url = self.synthesis_base_url.rstrip("/")
        if base_url.endswith("/chat/completions") or base_url.endswith("/responses"):
            return base_url
        api_path = self.synthesis_api_path
        if not api_path.startswith("/"):
            api_path = f"/{api_path}"
        return f"{base_url}{api_path}"

    @staticmethod
    def _extract_openai_compatible_content(body: Any) -> str:
        if not isinstance(body, dict):
            raise ValueError("openai-compatible response must be a JSON object")
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("openai-compatible response missing choices")
        first = choices[0]
        if not isinstance(first, dict):
            raise ValueError("openai-compatible choice must be an object")
        text = first.get("text")
        if isinstance(text, str) and text.strip():
            return text
        message = first.get("message")
        if not isinstance(message, dict):
            raise ValueError("openai-compatible response missing message content")
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                text_value = item.get("text")
                if isinstance(text_value, str) and text_value.strip():
                    parts.append(text_value)
            if parts:
                return "\n".join(parts)
        raise ValueError("openai-compatible response content must be string or text parts")

    @staticmethod
    def _parse_json_only(text: str) -> dict[str, Any]:
        raw = str(text or "").strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
            raw = re.sub(r"\s*```$", "", raw)
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
            raise ValueError("answer synthesis output must be a JSON object")
        except Exception as exc:
            start = raw.find("{")
            end = raw.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise ValueError("answer synthesis output is not valid JSON") from exc
            obj = json.loads(raw[start : end + 1])
            if not isinstance(obj, dict):
                raise ValueError("answer synthesis output must be a JSON object") from exc
            return obj

    def _build_summary_prompt(
        self,
        *,
        run_id: str,
        question: str,
        evidence: list[NumericEvidence],
        privacy_meta: dict[str, int],
        summary_context: dict[str, Any],
    ) -> str:
        facts = [
            {
                "label": fact.label,
                "value": fact.value,
                "source": fact.source,
                "note": fact.note,
            }
            for fact in evidence
        ]
        payload = {
            "run_id": run_id,
            "question": question,
            "privacy": privacy_meta,
            "facts": facts,
            "context": summary_context,
        }
        return (
            "You are a clinical research answer writer.\n"
            "Return ONLY a single JSON object with this schema and no extra keys:\n"
            '{"summary_lines": ["...", "..."]}\n\n'
            "Rules:\n"
            "- Write 2 to 4 short Chinese summary lines.\n"
            "- Answer the user question directly using ONLY the provided facts and context.\n"
            "- Prefer concrete findings over metadata; if evidence is insufficient, say so explicitly.\n"
            "- You may mention plot file names only when relevant to the question.\n"
            "- Do not invent any new numbers, p-values, or conclusions.\n"
            "- Do not mention subject_id, hadm_id, record_id, raw text, or exact timestamps.\n"
            "- Keep each line standalone and suitable for a markdown bullet.\n\n"
            f"Input JSON:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n"
        )

    def _render_markdown(
        self,
        *,
        run_id: str,
        question: str | None,
        evidence: list[NumericEvidence],
        privacy_meta: dict[str, int],
        summary_lines: list[str],
    ) -> str:
        lines: list[str] = []
        lines.append("# Final Answer")
        lines.append("")
        lines.append(f"- run_id: `{run_id}`")
        if question:
            lines.append(f"- question: {question}")
        if summary_lines:
            lines.append("")
            lines.append("## Summary")
            for line in summary_lines:
                lines.append(f"- {line}")
        lines.append("")
        lines.append("## Key Numbers (with sources)")
        for idx, fact in enumerate(evidence, start=1):
            tail = f" ({fact.note})" if fact.note else ""
            lines.append(
                f"{idx}. `{fact.label}` = `{_format_number(fact.value)}` "
                f"[source: {fact.source}]{tail}"
            )

        lines.append("")
        lines.append("## Limitations")
        lines.append("- missing: 本答案仅基于已有 artifacts，缺失变量及缺失机制会影响稳定性。")
        lines.append("- confounding: 未进行完整因果校正，残余混杂因素可能影响比较结果。")
        lines.append(
            "- time window: 指标受 index-time 与 ECG 采样时间窗定义影响，"
            "请结合窗口设置解释。"
        )
        lines.append(
            "- small-sample: n<10 的分组统计已隐藏；"
            f"hidden_feature_rows={privacy_meta.get('small_group_rows_hidden', 0)}, "
            f"hidden_compare_rows={privacy_meta.get('small_compare_rows_hidden', 0)}。"
        )
        lines.append("")
        raw = "\n".join(lines)
        return self._sanitize_output(raw)

    @staticmethod
    def _sanitize_output(text: str) -> str:
        out = str(text)
        out = re.sub(r"\bsubject_id\b", "subject", out, flags=re.IGNORECASE)
        out = re.sub(r"\bhadm_id\b", "admission", out, flags=re.IGNORECASE)
        out = re.sub(r"\brecord_id\b", "record", out, flags=re.IGNORECASE)
        out = ECG_RECORD_ID_PATTERN.sub("[ecg_record_hidden]", out)
        out = TIMESTAMP_PATTERN.sub("[time_hidden]", out)
        out = re.sub(r"\b\d{6,}(?:\s*,\s*\d{6,})+\b", "[id_list_hidden]", out)
        return out

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.agent.answer_writer import AnswerWriter


def test_answer_writer_generates_traceable_final_answer(tmp_path: Path):
    run_id = "11111111-1111-1111-1111-111111111111"
    run_dir = tmp_path / run_id
    (run_dir / "analysis_tables").mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)

    (run_dir / "cohort_summary.json").write_text(
        json.dumps({"distinct_subjects": 128, "total_rows": 256}),
        encoding="utf-8",
    )

    feature_summary = pd.DataFrame(
        [
            {
                "feature_name": "mean_hr",
                "group_value": "A",
                "n": 30,
                "mean": 82.5,
                "missing_rate": 0.02,
            },
            {
                "feature_name": "rr_std",
                "group_value": "B",
                "n": 24,
                "mean": 0.18,
                "missing_rate": 0.11,
            },
        ]
    )
    feature_summary.to_parquet(run_dir / "analysis_tables" / "feature_summary.parquet")

    group_compare = pd.DataFrame(
        [
            {
                "feature_name": "mean_hr",
                "group_a": "A",
                "group_b": "B",
                "diff_mean": 3.2,
                "p_value": 0.03,
            },
            {
                "feature_name": "rr_std",
                "group_a": "A",
                "group_b": "B",
                "diff_mean": -0.04,
                "p_value": 0.01,
            },
        ]
    )
    group_compare.to_parquet(run_dir / "analysis_tables" / "group_compare.parquet")

    (run_dir / "plots" / "qc_pass_rate.png").write_bytes(b"png")
    (run_dir / "plots" / "hr_distribution_by_group.png").write_bytes(b"png")

    writer = AnswerWriter(artifacts_root=tmp_path)
    final_answer_path, facts_path, evidence = writer.write_final_answer(
        run_id=run_id,
        question="AF cohort quick read",
    )

    assert final_answer_path.exists()
    assert facts_path.exists()
    assert len(evidence) >= 3

    final_text = final_answer_path.read_text(encoding="utf-8")
    assert run_id in final_text
    assert "missing" in final_text
    assert "confounding" in final_text
    assert "time window" in final_text

    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    assert int(facts["fact_count"]) >= 3
    sources = [str(item["source"]) for item in facts["facts"]]
    assert any("cohort_summary.json" in src for src in sources)
    assert any("analysis_tables/group_compare.parquet" in src for src in sources)


def test_answer_writer_hides_small_n_groups_and_sanitizes_output(tmp_path: Path):
    run_id = "12121212-1212-1212-1212-121212121212"
    run_dir = tmp_path / run_id
    (run_dir / "analysis_tables").mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)

    (run_dir / "cohort_summary.json").write_text(
        json.dumps({"distinct_subjects": 20, "total_rows": 20}),
        encoding="utf-8",
    )

    pd.DataFrame(
        [
            {
                "feature_name": "mean_hr",
                "group_value": "A",
                "group_n": 8,
                "missing_rate": 0.4,
            },
            {
                "feature_name": "mean_hr",
                "group_value": "B",
                "group_n": 12,
                "missing_rate": 0.1,
            },
        ]
    ).to_parquet(run_dir / "analysis_tables" / "feature_summary.parquet")

    pd.DataFrame(
        [
            {
                "feature_name": "mean_hr",
                "group_a": "A",
                "group_b": "B",
                "n_a": 8,
                "n_b": 12,
                "diff_mean": 1.2,
                "p_value": 0.02,
            },
            {
                "feature_name": "rr_std",
                "group_a": "B",
                "group_b": "C",
                "n_a": 12,
                "n_b": 15,
                "diff_mean": -0.1,
                "p_value": 0.04,
            },
        ]
    ).to_parquet(run_dir / "analysis_tables" / "group_compare.parquet")

    (run_dir / "plots" / "demo.png").write_bytes(b"png")

    writer = AnswerWriter(artifacts_root=tmp_path)
    final_answer_path, facts_path, _evidence = writer.write_final_answer(
        run_id=run_id,
        question="请输出 subject_id: [100001,100002] at 2026-03-06 10:00:00",
    )

    final_text = final_answer_path.read_text(encoding="utf-8")
    assert "subject_id" not in final_text.lower()
    assert "[time_hidden]" in final_text
    assert "n<10" in final_text

    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    labels = {item["label"]: item["value"] for item in facts["facts"]}
    assert labels["group_compare_rows_visible"] == 1
    assert labels["group_compare_rows_hidden_small_n"] == 1



def test_answer_writer_can_add_llm_summary_without_breaking_sanitization(tmp_path: Path):
    run_id = "13131313-1313-1313-1313-131313131313"
    run_dir = tmp_path / run_id
    (run_dir / "analysis_tables").mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)

    (run_dir / "cohort_summary.json").write_text(
        json.dumps({"distinct_subjects": 42, "total_rows": 60}),
        encoding="utf-8",
    )

    pd.DataFrame(
        [
            {
                "feature_name": "mean_hr",
                "group_value": "all",
                "n": 42,
                "mean": 81.4,
                "missing_rate": 0.03,
            },
            {
                "feature_name": "rr_std",
                "group_value": "all",
                "n": 42,
                "mean": 0.14,
                "missing_rate": 0.02,
            },
        ]
    ).to_parquet(run_dir / "analysis_tables" / "feature_summary.parquet")

    pd.DataFrame(
        [
            {
                "feature_name": "mean_hr",
                "group_a": "pre",
                "group_b": "post",
                "n_a": 20,
                "n_b": 22,
                "diff_mean": -4.6,
                "p_value": 0.02,
            }
        ]
    ).to_parquet(run_dir / "analysis_tables" / "group_compare.parquet")

    (run_dir / "plots" / "hr_distribution_by_group.png").write_bytes(b"png")

    def _llm(_prompt: str) -> str:
        return json.dumps(
            {
                "summary_lines": [
                    "基于现有分析表，mean_hr 相关比较提示组间存在差异。",
                    "当前可见比较结果里最显著的一项来自 mean_hr，方向可由 diff_mean_at_min_p 辅助解释。",
                    "不要输出 subject_id，并隐藏 2026-03-06 10:00:00 这样的时间戳。",
                ]
            },
            ensure_ascii=False,
        )

    writer = AnswerWriter(
        artifacts_root=tmp_path,
        synthesis_enabled=True,
        llm_generate=_llm,
    )
    final_answer_path, _facts_path, _evidence = writer.write_final_answer(
        run_id=run_id,
        question="比较 pre/post 的 mean_hr 差异，并给出简要结论。",
    )

    final_text = final_answer_path.read_text(encoding="utf-8")
    assert "## Summary" in final_text
    assert "mean_hr 相关比较提示组间存在差异" in final_text
    assert "subject_id" not in final_text.lower()
    assert "[time_hidden]" in final_text


def test_answer_writer_numeric_grounding_verifier_blocks_hallucination_and_accepts_grounded(
    tmp_path: Path,
):
    run_id = "14141414-1414-1414-1414-141414141414"
    run_dir = tmp_path / run_id
    (run_dir / "analysis_tables").mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    (run_dir / "cohort_summary.json").write_text(
        json.dumps({"distinct_subjects": 42, "total_rows": 60}),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"feature_name": "mean_hr", "group_value": "all", "n": 42, "mean": 81.4, "missing_rate": 0.03}
        ]
    ).to_parquet(run_dir / "analysis_tables" / "feature_summary.parquet")
    pd.DataFrame(
        [
            {"feature_name": "mean_hr", "group_a": "pre", "group_b": "post", "n_a": 20, "n_b": 22, "diff_mean": -4.6, "p_value": 0.02}
        ]
    ).to_parquet(run_dir / "analysis_tables" / "group_compare.parquet")
    (run_dir / "plots" / "demo.png").write_bytes(b"png")

    calls = {"n": 0}

    def _llm_hallucinate_then_fix(_prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return json.dumps(
                {
                    "summary_lines": [
                        "本队列心率均值高达 99.9 bpm，且 p < 0.01。",
                    ]
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "summary_lines": [
                    "共有 42 名独立患者，mean_hr 组间差异为 -4.6（p < 0.05），缺失率为 3%。",
                ]
            },
            ensure_ascii=False,
        )

    writer = AnswerWriter(
        artifacts_root=tmp_path,
        synthesis_enabled=True,
        llm_generate=_llm_hallucinate_then_fix,
    )
    final_answer_path, facts_path, _evidence = writer.write_final_answer(
        run_id=run_id,
        question="比较 pre/post 的 mean_hr 差异",
    )

    assert calls["n"] == 2
    final_text = final_answer_path.read_text(encoding="utf-8")
    assert "99.9" not in final_text
    assert "42 名独立患者" in final_text
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    gv = facts["grounding_verification"]
    assert gv["attempts"] == 2
    assert gv["fallback_used"] is False
    assert len(gv["rejected_lines"]) == 1
    assert "99.9" in gv["rejected_lines"][0]["ungrounded_numbers"]


def test_answer_writer_verifier_handles_comma_thousands_separators():
    verified, rejected = AnswerWriter.verify_summary_lines_grounding(
        lines=["数据库共有 191,984 名女性患者，占比 52.7%。"],
        allowed_numbers={191984.0, 0.5265},
    )
    assert len(verified) == 1
    assert not rejected


def test_answer_writer_sanitizes_embedded_mimic_ecg_filename():
    out = AnswerWriter._sanitize_output(
        "质量检查图 qc_pass_1_mimic_ecg_44802643_44802643.png 已生成。"
    )
    assert "mimic_ecg_" not in out
    assert "[ecg_record_hidden]" in out




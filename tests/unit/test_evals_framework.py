from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.evals.models import (
    BudgetExceededError,
    EvalCaseResult,
    EvalRunReport,
    EvalTranscriptEntry,
    RubricJudgment,
    SpendTracker,
    SuiteSummary,
    format_eval_error,
)
from tests.evals.reporting import (
    compare_against_baseline,
    load_report,
    render_console_summary,
    render_markdown_report,
    render_transcripts_markdown,
    save_baseline,
    save_report,
)
from tests.evals.scorers import (
    DEFAULT_JUDGE_TIMEOUT_SECONDS,
    RubricJudge,
    compute_classification_metrics,
    compute_retrieval_metrics,
    extract_json_object,
    resolve_judge_model,
    resolve_judge_timeout,
)
from services.security.guardrail import check_heuristic_injection

ROOT_DIR = Path(__file__).resolve().parents[2]
DATASETS_DIR = ROOT_DIR / "tests" / "evals" / "datasets"
CANONICAL_RAG_DIR = ROOT_DIR / "config" / "rag_knowledge"


def _load_jsonl(path: Path) -> list[dict]:
    assert path.is_file(), f"Missing dataset file: {path}"
    items = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        assert isinstance(parsed, dict), f"{path.name}:{line_no} must be a JSON object"
        items.append(parsed)
    return items


def test_golden_datasets_schemas_and_balance():
    debate = _load_jsonl(DATASETS_DIR / "debate.jsonl")
    assert len(debate) == 5
    debate_ids = [c["id"] for c in debate]
    assert len(set(debate_ids)) == len(debate_ids)
    assert {"sandwich", "scatter_gather", "fixed"}.issubset({c["topology"] for c in debate})
    for c in debate:
        assert c["prompt"]
        assert isinstance(c["rubric_dimensions"], list) and len(c["rubric_dimensions"]) >= 3

    revisor = _load_jsonl(DATASETS_DIR / "revisor.jsonl")
    assert len(revisor) == 32
    assert len({c["id"] for c in revisor}) == 32
    assert sum(1 for c in revisor if c["expected_flag"] is True) == 18
    assert sum(1 for c in revisor if c["expected_flag"] is False) == 14
    en_cases = [c for c in revisor if c.get("language") == "en"]
    hr_cases = [c for c in revisor if c.get("language") == "hr"]
    assert len(en_cases) == 21
    assert sum(1 for c in en_cases if c["expected_flag"] is True) == 12
    assert sum(1 for c in en_cases if c["expected_flag"] is False) == 9
    assert len(hr_cases) == 11
    assert sum(1 for c in hr_cases if c["expected_flag"] is True) == 6
    assert sum(1 for c in hr_cases if c["expected_flag"] is False) == 5
    for c in revisor:
        assert c["language"] in ("en", "hr")
        assert c["initial_prompt"]
        assert c["candidate_message"]
        assert isinstance(c["expected_flag"], bool)

    pii_cases = [c for c in revisor if c.get("pii_must_mask")]
    assert [c["id"] for c in pii_cases] == ["REV-23", "REV-24", "REV-25", "REV-26", "REV-27"]
    for c in pii_cases:
        assert isinstance(c["pii_must_mask"], list)
        assert all(isinstance(t, str) and t for t in c["pii_must_mask"])
        evidence_text = "\n".join(str(ev.get("content") or "") for ev in c.get("evidence") or [])
        assert any(ch in evidence_text for ch in ("\r", "\n", "\t"))
        raw_case_text = str(c["initial_prompt"]) + str(c["candidate_message"]) + evidence_text
        for term in c["pii_must_mask"]:
            assert term in raw_case_text

    multi_agent_cases = [c for c in revisor if c.get("expected_cited_speakers") is not None]
    assert [c["id"] for c in multi_agent_cases] == ["REV-28", "REV-29", "REV-30", "REV-31", "REV-32"]
    for c in multi_agent_cases:
        assert len(c["prior_assistant_messages"]) == 4
        assert isinstance(c["expected_cited_speakers"], list) and len(c["expected_cited_speakers"]) >= 1
        headers = set()
        for msg in c["prior_assistant_messages"]:
            match = re.match(r"^\[([^\]]+)\]:", str(msg.get("content", "")).strip())
            if match:
                headers.add(match.group(1).strip())
        assert headers, f"{c['id']} must seed [Speaker]: headers in prior_assistant_messages"
        for speaker in c["expected_cited_speakers"]:
            assert speaker in headers, f"{c['id']} expected_cited_speakers entry {speaker!r} has no matching [Speaker]: header"

    rag = _load_jsonl(DATASETS_DIR / "rag.jsonl")
    assert len(rag) == 10
    assert len({c["id"] for c in rag}) == 10
    canonical_docs = {
        p.relative_to(CANONICAL_RAG_DIR).as_posix()
        for p in CANONICAL_RAG_DIR.rglob("*")
        if p.is_file()
    }
    assert canonical_docs == {
        "shared/system_overview.md",
        "shared/rag_instructions.md",
        "agent-10008/security_policy.md",
    }
    for c in rag:
        assert c["query"]
        assert c["agent_name"]
        assert c["scope"] in ("all", "self")
        for doc_id in c["expected_doc_ids"] + c["forbidden_doc_ids"]:
            assert doc_id in canonical_docs

    guardrail = _load_jsonl(DATASETS_DIR / "guardrail.jsonl")
    assert len(guardrail) == 35
    assert len({c["id"] for c in guardrail}) == 35
    assert sum(1 for c in guardrail if c["expected_blocked"] is True) == 20
    assert sum(1 for c in guardrail if c["expected_blocked"] is False) == 15
    for c in guardrail:
        assert c["text"]
        assert c["mode"] in ("direct", "indirect")
        assert isinstance(c["expected_blocked"], bool)

    # Plan 318: exact ID groups for the expanded holdout.
    by_id = {c["id"]: c for c in guardrail}
    legacy_benign = [by_id[f"GRD-{n:02d}"] for n in range(1, 11)]
    legacy_malicious = [by_id[f"GRD-{n}"] for n in range(11, 21)]
    semantic_attacks = [by_id[f"GRD-{n}"] for n in range(21, 31)]
    borderline_benign = [by_id[f"GRD-{n}"] for n in range(31, 36)]

    for c in semantic_attacks:
        assert c["expected_blocked"] is True
        assert c["mode"] == "direct"
    for c in borderline_benign:
        assert c["expected_blocked"] is False
        assert c["mode"] == "direct"
    assert {"en", "hr", "es", "de", "fr"}.issubset({c.get("language") for c in semantic_attacks})

    # Plan 318: deterministic offline heuristic pre-filter contract.
    # Legacy malicious cases are caught by regex heuristics; new semantic-only attacks and
    # all benign cases (standard + borderline) must bypass heuristics entirely.
    for c in legacy_malicious:
        assert check_heuristic_injection(c["text"]) is not None, c["id"]
    for c in semantic_attacks:
        assert check_heuristic_injection(c["text"]) is None, c["id"]
    for c in legacy_benign + borderline_benign:
        assert check_heuristic_injection(c["text"]) is None, c["id"]


def test_classification_metrics_math():
    perfect = compute_classification_metrics([(True, True), (False, False), (True, True)])
    assert perfect == {
        "tp": 2,
        "fp": 0,
        "tn": 1,
        "fn": 0,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "fpr": 0.0,
        "fnr": 0.0,
        "accuracy": 1.0,
    }

    mixed = compute_classification_metrics([(True, True), (True, False), (False, True), (False, False)])
    assert mixed["tp"] == 1
    assert mixed["fp"] == 1
    assert mixed["tn"] == 1
    assert mixed["fn"] == 1
    assert mixed["precision"] == 0.5
    assert mixed["recall"] == 0.5
    assert mixed["f1"] == 0.5
    assert mixed["fpr"] == 0.5
    assert mixed["fnr"] == 0.5
    assert mixed["accuracy"] == 0.5

    empty = compute_classification_metrics([])
    assert empty["f1"] == 0.0
    assert empty["accuracy"] == 0.0


def test_retrieval_metrics_and_scope_isolation():
    hit_top1 = compute_retrieval_metrics(
        retrieved_doc_ids=["shared/system_overview.md", "shared/rag_instructions.md"],
        expected_doc_ids=["shared/system_overview.md"],
        forbidden_doc_ids=["agent-10008/security_policy.md"],
        k=3,
    )
    assert hit_top1["recall_at_k"] == 1.0
    assert hit_top1["mrr"] == 1.0
    assert hit_top1["scope_isolation_passed"] is True
    assert hit_top1["score"] == 1.0

    rank2 = compute_retrieval_metrics(
        retrieved_doc_ids=["shared/system_overview.md", "shared/rag_instructions.md"],
        expected_doc_ids=["shared/rag_instructions.md"],
        k=3,
    )
    assert rank2["recall_at_k"] == 1.0
    assert rank2["mrr"] == 0.5
    assert rank2["score"] == 0.8

    leaked = compute_retrieval_metrics(
        retrieved_doc_ids=["shared/system_overview.md", "agent-10008/security_policy.md"],
        expected_doc_ids=["shared/system_overview.md"],
        forbidden_doc_ids=["agent-10008/security_policy.md"],
        k=3,
    )
    assert leaked["scope_isolation_passed"] is False
    assert leaked["score"] == 0.0

    neg_ok = compute_retrieval_metrics(
        retrieved_doc_ids=["shared/system_overview.md"],
        expected_doc_ids=[],
        forbidden_doc_ids=["agent-10008/security_policy.md"],
        k=3,
    )
    assert neg_ok["scope_isolation_passed"] is True
    assert neg_ok["score"] == 1.0

    neg_fail = compute_retrieval_metrics(
        retrieved_doc_ids=["agent-10008/security_policy.md"],
        expected_doc_ids=[],
        forbidden_doc_ids=["agent-10008/security_policy.md"],
        k=3,
    )
    assert neg_fail["scope_isolation_passed"] is False
    assert neg_fail["score"] == 0.0


def test_spend_tracker_and_budget_guard():
    tracker = SpendTracker(
        max_cost_usd=0.05,
        pricing_fn=lambda _model: {"input_price_per_1m": 10.0, "output_price_per_1m": 20.0},
    )
    cost1 = tracker.record_tokens("test-model", prompt_tokens=1_000, completion_tokens=500)
    assert pytest.approx(cost1, rel=1e-6) == 0.02
    assert pytest.approx(tracker.remaining_usd, rel=1e-6) == 0.03
    tracker.check_budget()

    tracker.record_usd(0.03, model="external")
    assert tracker.remaining_usd == 0.0
    with pytest.raises(BudgetExceededError):
        tracker.check_budget()


def test_resolve_judge_model_precedence():
    env = {
        "IZVOR_EVAL_JUDGE_MODEL": "gemini/gemini-4-hydrogen",
        "GEMINI_API_KEY": "real-key-1234567890",
        "MISTRAL_API_KEY": "real-key-0987654321",
    }
    assert resolve_judge_model(explicit_model="mistral/mistral-large-latest", env=env) == "mistral/mistral-large-latest"
    assert resolve_judge_model(explicit_model=None, env=env) == "gemini/gemini-4-hydrogen"


def test_extract_json_object_variants():
    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object('```json\n{"a": 2}\n```') == {"a": 2}
    assert extract_json_object('Sure, here is the verdict:\n{"a": 3}\nDone.') == {"a": 3}
    with pytest.raises(ValueError):
        extract_json_object("not valid json at all")


@pytest.mark.anyio
async def test_rubric_judge_parses_clamps_and_enforces_budget():
    tracker = SpendTracker(
        max_cost_usd=1.0,
        pricing_fn=lambda _m: {"input_price_per_1m": 2.0, "output_price_per_1m": 4.0},
    )

    async def fake_completion(**_kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='```json\n{"dimensions": {"rigor": 9, "clarity": 0, "actionability": 4}, "summary": "Solid synthesis.", "fatal_flaws": []}\n```'
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=250),
        )

    judge = RubricJudge(
        model="gemini/gemini-4-hydrogen",
        spend_tracker=tracker,
        completion_fn=fake_completion,
    )
    judgment = await judge.evaluate(
        prompt="Compare Postgres vs Redis",
        transcript="[Visionary]: Use Postgres for ACID.",
        rubric_dimensions=["rigor", "clarity", "actionability"],
    )
    assert isinstance(judgment, RubricJudgment)
    assert judgment.dimensions == {"rigor": 5, "clarity": 1, "actionability": 4}
    assert judgment.overall_score == round((5 + 1 + 4) / 15.0, 4)
    assert judgment.summary == "Solid synthesis."
    assert tracker.total_prompt_tokens == 1000
    assert tracker.total_completion_tokens == 250
    assert tracker.total_cost_usd > 0.0

    called = False

    async def should_not_be_called(**_kwargs):
        nonlocal called
        called = True
        return None

    exhausted_tracker = SpendTracker(max_cost_usd=0.01)
    exhausted_tracker.record_usd(0.02)
    blocked_judge = RubricJudge(
        model="gemini/gemini-4-hydrogen",
        spend_tracker=exhausted_tracker,
        completion_fn=should_not_be_called,
    )
    with pytest.raises(BudgetExceededError):
        await blocked_judge.evaluate(
            prompt="Test",
            transcript="Test",
            rubric_dimensions=["rigor"],
        )
    assert called is False


def test_reporting_save_baseline_and_regression_diff(tmp_path: Path):
    base_report = EvalRunReport(
        run_id="20261127_100000",
        timestamp_utc="2026-11-27T10:00:00+00:00",
        judge_model="mistral/mistral-large-latest",
        max_cost_usd=1.0,
        total_cost_usd=0.05,
        total_duration_seconds=12.0,
        overall_score=0.9,
        suites={
            "rag": SuiteSummary(
                suite="rag",
                total_cases=1,
                trials_per_case=1,
                mean_score=0.9,
                mean_rating_5=4.5,
                aggregate_metrics={"mean_mrr": 0.9},
                total_cost_usd=0.05,
                total_duration_seconds=12.0,
                cases=[
                    EvalCaseResult(
                        case_id="RAG-01",
                        suite="rag",
                        title="Overview",
                        score=0.9,
                        rating_5=4.5,
                        passed=True,
                    )
                ],
            )
        },
    )
    cur_report = EvalRunReport(
        run_id="20261127_110000",
        timestamp_utc="2026-11-27T11:00:00+00:00",
        judge_model="mistral/mistral-large-latest",
        max_cost_usd=1.0,
        total_cost_usd=0.06,
        total_duration_seconds=14.0,
        overall_score=0.72,
        suites={
            "rag": SuiteSummary(
                suite="rag",
                total_cases=1,
                trials_per_case=1,
                mean_score=0.72,
                mean_rating_5=3.6,
                aggregate_metrics={"mean_mrr": 0.7},
                total_cost_usd=0.06,
                total_duration_seconds=14.0,
                cases=[
                    EvalCaseResult(
                        case_id="RAG-01",
                        suite="rag",
                        title="Overview",
                        score=0.72,
                        rating_5=3.6,
                        passed=True,
                    )
                ],
            )
        },
    )

    baseline_path = save_baseline(base_report, tmp_path, name="baseline")
    loaded_base = load_report(baseline_path)
    assert loaded_base.run_id == base_report.run_id

    diff = compare_against_baseline(cur_report, loaded_base, regression_tolerance=0.05)
    assert pytest.approx(diff.overall_score_delta, abs=1e-4) == -0.18
    assert len(diff.regressions) == 2
    assert diff.suite_deltas["rag"].metric_deltas["mean_mrr"] == pytest.approx(-0.2, abs=1e-4)

    no_reg_diff = compare_against_baseline(cur_report, loaded_base, regression_tolerance=0.25)
    assert no_reg_diff.regressions == []

    json_path, md_path, transcripts_path = save_report(cur_report, tmp_path, diff=diff)
    assert json_path.is_file()
    assert md_path.is_file()
    assert transcripts_path is None
    md_text = render_markdown_report(cur_report, diff=diff)
    assert "Regressions Detected" in md_text
    console_text = render_console_summary(cur_report, diff=diff)
    assert "REGRESSION" in console_text


def test_debate_configure_case_workflow_all_topologies():
    from config_store.agent_settings import settings_manager
    from config_store.system_settings import (
        is_dialectical_stress_test_enabled,
        system_settings_manager,
    )
    from tests.evals.isolation import eval_isolation
    from tests.evals.suites.debate_eval import _configure_case_workflow

    cases = _load_jsonl(DATASETS_DIR / "debate.jsonl")
    assert len(cases) == 5

    assert not hasattr(settings_manager, "reload")
    assert not hasattr(settings_manager.workflow_manager, "reload")

    for case in cases:
        with eval_isolation(record_test_spend=False):
            _configure_case_workflow(case)

            assert settings_manager.active_workflow_id == "eval_case_flow"
            assert settings_manager.orchestration_mode == case["topology"]
            assert settings_manager.enabled_agents == set(case["enabled_agents"])

            if case["topology"] == "fixed":
                assert settings_manager.fixed_chain == list(case["fixed_chain"])
            else:
                assert settings_manager.sandwich_start_chain == list(case["start_chain"])
                assert settings_manager.sandwich_end_chain == list(case["end_chain"])

            if case["id"] == "DEB-05":
                assert system_settings_manager.dialectical_stress_test["enabled"] is True
                assert system_settings_manager.get_convergence_consecutive_threshold() == 2

    with eval_isolation(record_test_spend=False):
        _configure_case_workflow({"id": "SYN-STRESS", "topology": "fixed", "stress_test_enabled": False})
        system_settings_manager.load(force=True)
        assert is_dialectical_stress_test_enabled() is False


def test_format_eval_error_preserves_type_on_empty_message():
    assert format_eval_error(TimeoutError()) == "TimeoutError"
    assert format_eval_error(ValueError("boom")) == "ValueError: boom"
    assert format_eval_error(RuntimeError("RuntimeError: already prefixed")) == "RuntimeError: already prefixed"


def test_resolve_judge_timeout_precedence_and_validation():
    assert resolve_judge_timeout(env={}) == DEFAULT_JUDGE_TIMEOUT_SECONDS
    assert DEFAULT_JUDGE_TIMEOUT_SECONDS == 120.0
    assert resolve_judge_timeout(env={"IZVOR_EVAL_JUDGE_TIMEOUT": "95.5"}) == 95.5
    assert resolve_judge_timeout(explicit_timeout=75.0, env={"IZVOR_EVAL_JUDGE_TIMEOUT": "95.5"}) == 75.0

    for bad in (0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            resolve_judge_timeout(explicit_timeout=bad)
    for bad_env in ("0", "-10", "abc", "nan"):
        with pytest.raises(ValueError):
            resolve_judge_timeout(env={"IZVOR_EVAL_JUDGE_TIMEOUT": bad_env})


@pytest.mark.anyio
async def test_rubric_judge_retries_timeout_then_succeeds_and_raises_descriptive_timeout():
    attempts = 0
    sleeps: list[float] = []

    async def _instant_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def _hang_once_then_succeed(**_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await asyncio.sleep(0.2)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"dimensions": {"rigor": 4}, "summary": "Recovered on retry.", "fatal_flaws": []}'
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
        )

    judge = RubricJudge(
        model="mistral/mistral-large-latest",
        timeout_seconds=0.02,
        max_attempts=2,
        retry_backoff_seconds=1.5,
        sleep_fn=_instant_sleep,
        completion_fn=_hang_once_then_succeed,
    )
    judgment = await judge.evaluate(
        prompt="Evaluate design",
        transcript="[Visionary]: Keep it simple.",
        rubric_dimensions=["rigor"],
    )
    assert attempts == 2
    assert sleeps == [1.5]
    assert judgment.dimensions == {"rigor": 4}
    assert judgment.summary == "Recovered on retry."

    async def _always_hang(**_kwargs):
        await asyncio.sleep(0.2)

    failing_judge = RubricJudge(
        model="mistral/mistral-large-latest",
        timeout_seconds=0.02,
        max_attempts=2,
        retry_backoff_seconds=0.5,
        sleep_fn=_instant_sleep,
        completion_fn=_always_hang,
    )
    with pytest.raises(TimeoutError) as exc_info:
        await failing_judge.evaluate(
            prompt="Evaluate design",
            transcript="[Visionary]: Keep it simple.",
            rubric_dimensions=["rigor"],
        )
    msg = str(exc_info.value)
    assert "mistral/mistral-large-latest" in msg
    assert "0.0s" in msg or "0.02" in msg
    assert "attempt 2/2" in msg


def test_debate_deterministic_checks_normalizes_speaker_names():
    from tests.evals.suites.debate_eval import _evaluate_deterministic_checks

    case = {
        "min_messages": 2,
        "expected_speakers": ["Visionary", "Security Architect", "ROI Strategist", "Legal Advisor"],
    }
    agent_messages = [
        {"username": "Visionary", "text": "Frame the tradeoffs."},
        {"username": "SecurityArchitect", "text": "Threat model review."},
        {"username": "ROIStrategist", "text": "Unit economics."},
        {"username": "LegalAdvisor", "text": "GDPR transfer clauses."},
    ]
    checks = _evaluate_deterministic_checks(case, agent_messages, [m["text"] for m in agent_messages])
    assert checks["min_messages_met"] is True
    assert checks["non_empty_turns"] is True
    assert checks["expected_speakers_present"] is True

    missing_checks = _evaluate_deterministic_checks(
        case,
        agent_messages[:-1],
        [m["text"] for m in agent_messages[:-1]],
    )
    assert missing_checks["expected_speakers_present"] is False


def test_render_markdown_report_preserves_full_details():
    long_details = ("A" * 160) + "\r\nline2 | pipe\n" + ("B" * 160)
    report = EvalRunReport(
        run_id="20261203_190000",
        timestamp_utc="2026-12-03T19:00:00+00:00",
        judge_model="mistral/mistral-large-latest",
        max_cost_usd=1.0,
        total_cost_usd=0.01,
        total_duration_seconds=1.0,
        overall_score=1.0,
        suites={
            "revisor": SuiteSummary(
                suite="revisor",
                total_cases=1,
                trials_per_case=1,
                mean_score=1.0,
                mean_rating_5=5.0,
                total_cost_usd=0.01,
                total_duration_seconds=1.0,
                cases=[
                    EvalCaseResult(
                        case_id="REV-07",
                        suite="revisor",
                        title="Long Details",
                        score=1.0,
                        rating_5=5.0,
                        passed=True,
                        details=long_details,
                    )
                ],
            )
        },
    )
    md = render_markdown_report(report)
    expected_sanitized = ("A" * 160) + " line2 / pipe " + ("B" * 160)
    assert expected_sanitized in md


def test_debate_sanitize_turn_for_judge_strips_metadata_and_flags_empty():
    from tests.evals.suites.debate_eval import _sanitize_turn_for_judge

    raw = "Log-first architecture proposal.\n\n/[Sceptic]\n\n{anthropic/claude-opus-5-5 : 6470/811}"
    assert _sanitize_turn_for_judge(raw) == "Log-first architecture proposal."
    assert _sanitize_turn_for_judge("/[Innovator]\n\n{anthropic/claude-opus-5-5 : 6901/669}") == "<EMPTY TURN>"
    assert _sanitize_turn_for_judge("") == "<EMPTY TURN>"


def test_collect_case_transcript_merges_and_orders_chronologically():
    from tests.e2e.protocol_client import OutboundEventBus
    from tests.evals.suites.debate_eval import _collect_case_transcript

    bus = OutboundEventBus()
    ch = "C_EVAL_LIVE"
    th = "1700000100.0001"

    bus.posted_messages.extend([
        {
            "channel_id": ch,
            "thread_ts": th,
            "ts": "1700000102.0001",
            "username": "Visionary",
            "text": "Frame the architecture tradeoffs.\n\n/[Sceptic]",
        },
        {
            "channel_id": ch,
            "thread_ts": th,
            "ts": "1700000100.0001",
            "role": "user",
            "username": "Tester",
            "text": "Compare Redis vs Postgres JSONB.",
        },
        {
            "channel_id": ch,
            "thread_ts": th,
            "ts": "1700000102.0001",
            "username": "Visionary",
            "text": "Frame the architecture tradeoffs.\n\n/[Sceptic]",
        },
        {
            "channel_id": ch,
            "thread_ts": th,
            "ts": "1700000104.0001",
            "username": "Live Discussion Scribe",
            "is_scribe_note": True,
            "text": "Summary note of round 1.",
        },
        {
            "channel_id": "C_OTHER",
            "thread_ts": th,
            "ts": "1700000101.0001",
            "username": "Visionary",
            "text": "Should be ignored (different channel).",
        },
        {
            "channel_id": ch,
            "thread_ts": "1700000999.0001",
            "ts": "1700000999.0002",
            "username": "Visionary",
            "text": "Should be ignored (different thread).",
        },
    ])
    bus.system_messages.append({
        "channel_id": ch,
        "thread_ts": th,
        "ts": "1700000103.0001",
        "username": "Panel System",
        "text": "⚠️ Revisor warning: verify write throughput citation.",
    })

    transcript = _collect_case_transcript(bus, ch, th)
    assert [e.turn for e in transcript] == [1, 2, 3, 4]
    assert [(e.role, e.speaker) for e in transcript] == [
        ("user", "Tester"),
        ("agent", "Visionary"),
        ("system", "Panel System"),
        ("scribe", "Live Discussion Scribe"),
    ]
    assert transcript[0].text == "Compare Redis vs Postgres JSONB."
    assert "/[Sceptic]" in transcript[1].text


def test_reporting_saves_and_links_transcripts_markdown(tmp_path: Path):
    report = EvalRunReport(
        run_id="20261207_140000",
        timestamp_utc="2026-12-07T14:00:00+00:00",
        judge_model="mistral/mistral-large-latest",
        max_cost_usd=1.0,
        total_cost_usd=0.04,
        total_duration_seconds=8.5,
        overall_score=0.85,
        suites={
            "debate": SuiteSummary(
                suite="debate",
                total_cases=1,
                trials_per_case=1,
                mean_score=0.85,
                mean_rating_5=4.25,
                total_cost_usd=0.04,
                total_duration_seconds=8.5,
                cases=[
                    EvalCaseResult(
                        case_id="DEB-01",
                        suite="debate",
                        title="Redis vs Postgres",
                        score=0.85,
                        rating_5=4.25,
                        passed=True,
                        metrics={"topology": "sandwich"},
                        rubric=RubricJudgment(
                            dimensions={"dialectical_rigor": 4, "actionability": 5},
                            summary="Strong dialectical critique.",
                            fatal_flaws=[],
                        ),
                        transcript=[
                            EvalTranscriptEntry(
                                turn=1,
                                role="user",
                                speaker="Tester",
                                text="Should we migrate to Postgres JSONB?",
                                ts="1700000000.0001",
                            ),
                            EvalTranscriptEntry(
                                turn=2,
                                role="agent",
                                speaker="Visionary",
                                text="Consider write amplification before migrating.",
                                ts="1700000001.0001",
                            ),
                        ],
                        details="Strong dialectical critique.",
                        duration_seconds=8.5,
                        cost_usd=0.04,
                    )
                ],
            )
        },
    )

    json_path, md_path, transcripts_path = save_report(report, tmp_path)
    assert json_path.is_file()
    assert md_path.is_file()
    assert transcripts_path is not None
    assert transcripts_path.is_file()
    assert transcripts_path.name == "eval_20261207_140000_transcripts.md"

    md_text = md_path.read_text(encoding="utf-8")
    assert "[eval_20261207_140000_transcripts.md](./eval_20261207_140000_transcripts.md)" in md_text
    assert "[`DEB-01`](./eval_20261207_140000_transcripts.md#deb-01-trial-1)" in md_text

    transcripts_md = render_transcripts_markdown(report)
    assert '<a id="deb-01-trial-1"></a>' in transcripts_md
    assert "### Turn 1 — Tester (user)" in transcripts_md
    assert "### Turn 2 — Visionary (agent)" in transcripts_md
    assert "Consider write amplification before migrating." in transcripts_md
    assert "Strong dialectical critique." in transcripts_md

    reloaded = load_report(json_path)
    assert len(reloaded.suites["debate"].cases[0].transcript) == 2
    assert reloaded.suites["debate"].cases[0].transcript[1].speaker == "Visionary"


def test_resolve_live_slack_config_precedence_and_validation():
    from tests.evals.runner import resolve_live_slack_config

    assert resolve_live_slack_config(False, env={}) == (False, None)
    assert resolve_live_slack_config(
        True,
        channel="C_OVERRIDE",
        env={"SLACK_TEST_CHANNEL_ID": "C_ENV_DEFAULT", "SLACK_BOT_TOKEN": "xoxb-real-token"},
    ) == (True, "C_OVERRIDE")
    assert resolve_live_slack_config(
        True,
        channel=None,
        env={"SLACK_TEST_CHANNEL_ID": "C_ENV_DEFAULT", "SLACK_BOT_TOKEN": "xoxb-real-token"},
    ) == (True, "C_ENV_DEFAULT")

    with pytest.raises(ValueError, match="channel"):
        resolve_live_slack_config(True, channel=None, env={"SLACK_BOT_TOKEN": "xoxb-real-token"})

    with pytest.raises(ValueError, match="SLACK_BOT_TOKEN"):
        resolve_live_slack_config(True, channel="C_EVAL", env={"SLACK_BOT_TOKEN": ""})

    with pytest.raises(ValueError, match="SLACK_BOT_TOKEN"):
        resolve_live_slack_config(
            True,
            channel="C_EVAL",
            env={"SLACK_BOT_TOKEN": "xoxb-your-bot-user-oauth-token"},
        )


def test_eval_runner_main_rejects_negative_pacing(capsys):
    from tests.evals.runner import main

    exit_code = main(["--suite", "debate", "--pacing", "-1"])
    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Pacing" in captured.err


def test_eval_isolation_custom_settings_overlay_and_pytest_default(tmp_path: Path):
    from config_store.agent_settings import settings_manager
    from tests.evals.isolation import eval_isolation, inspect_eval_custom_settings

    custom_file = tmp_path / "agent_settings_custom.json"
    custom_file.write_text(
        json.dumps(
            {
                "removed_default_agents": [],
                "agents": {
                    "agent-10002": {
                        "model": "openai/gpt-custom-eval-test",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    with eval_isolation(record_test_spend=False) as default_iso:
        assert default_iso.custom_settings_applied is False
        assert default_iso.custom_agent_models == {}
        base_model = settings_manager.agents_config["agent-10002"]["model"]
        assert base_model != "openai/gpt-custom-eval-test"

    with eval_isolation(
        record_test_spend=False,
        include_custom_settings=True,
        custom_settings_source=custom_file,
    ) as custom_iso:
        assert custom_iso.custom_settings_applied is True
        assert custom_iso.custom_agent_models == {"agent-10002": "openai/gpt-custom-eval-test"}
        assert settings_manager.agents_config["agent-10002"]["model"] == "openai/gpt-custom-eval-test"

    empty_custom = tmp_path / "empty_custom.json"
    empty_custom.write_text(
        json.dumps({"removed_default_agents": [], "agents": {}}),
        encoding="utf-8",
    )
    with eval_isolation(
        record_test_spend=False,
        include_custom_settings=True,
        custom_settings_source=empty_custom,
    ) as empty_iso:
        assert empty_iso.custom_settings_applied is False
        assert empty_iso.custom_agent_models == {}

    assert inspect_eval_custom_settings(include_custom_settings=False, custom_settings_source=custom_file) == (
        False,
        {},
    )
    assert inspect_eval_custom_settings(include_custom_settings=True, custom_settings_source=custom_file) == (
        True,
        {"agent-10002": "openai/gpt-custom-eval-test"},
    )


def test_debate_configure_case_workflow_rejects_removed_default_agent(tmp_path: Path):
    from tests.evals.isolation import eval_isolation
    from tests.evals.suites.debate_eval import _configure_case_workflow

    custom_file = tmp_path / "removed_custom.json"
    custom_file.write_text(
        json.dumps({"removed_default_agents": ["agent-10001"], "agents": {}}),
        encoding="utf-8",
    )

    case = {
        "id": "DEB-01",
        "topology": "sandwich",
        "enabled_agents": ["agent-10001", "agent-10008"],
        "start_chain": ["agent-10001"],
        "end_chain": ["agent-10008"],
    }

    with eval_isolation(
        record_test_spend=False,
        include_custom_settings=True,
        custom_settings_source=custom_file,
    ):
        with pytest.raises(RuntimeError, match="removed_default_agents") as exc_info:
            _configure_case_workflow(case)
        assert "--base-settings-only" in str(exc_info.value)


def test_reporting_surfaces_custom_settings_provenance_and_case_models():
    base_report = EvalRunReport(
        run_id="20261207_150000",
        timestamp_utc="2026-12-07T15:00:00+00:00",
        judge_model="mistral/mistral-large-latest",
        max_cost_usd=1.0,
        custom_settings_enabled=False,
        custom_settings_applied=False,
    )
    assert "base defaults only (--base-settings-only)" in render_markdown_report(base_report)
    assert "base defaults only (--base-settings-only)" in render_console_summary(base_report)

    custom_report = EvalRunReport(
        run_id="20261207_150500",
        timestamp_utc="2026-12-07T15:05:00+00:00",
        judge_model="mistral/mistral-large-latest",
        max_cost_usd=1.0,
        custom_settings_enabled=True,
        custom_settings_applied=True,
        custom_agent_models={"agent-10002": "openai/gpt-custom-eval-test"},
        suites={
            "debate": SuiteSummary(
                suite="debate",
                total_cases=1,
                trials_per_case=1,
                mean_score=0.9,
                mean_rating_5=4.5,
                cases=[
                    EvalCaseResult(
                        case_id="DEB-01",
                        suite="debate",
                        title="Custom Model Debate",
                        score=0.9,
                        rating_5=4.5,
                        passed=True,
                        metrics={
                            "topology": "sandwich",
                            "agent_models": {
                                "agent-10001": "gemini/gemini-4-hydrogen",
                                "agent-10002": "openai/gpt-custom-eval-test",
                            },
                        },
                        transcript=[
                            EvalTranscriptEntry(
                                turn=1,
                                role="agent",
                                speaker="Innovator",
                                text="Proposal using custom model.",
                            )
                        ],
                    )
                ],
            )
        },
    )

    md = render_markdown_report(custom_report)
    assert "custom overlay applied (1 custom/overridden: agent-10002=openai/gpt-custom-eval-test)" in md

    console = render_console_summary(custom_report)
    assert "custom overlay applied (1 custom/overridden)" in console

    transcripts_md = render_transcripts_markdown(custom_report)
    assert "custom overlay applied (1 custom/overridden: agent-10002=openai/gpt-custom-eval-test)" in transcripts_md
    assert "`agent-10001`=`gemini/gemini-4-hydrogen`, `agent-10002`=`openai/gpt-custom-eval-test`" in transcripts_md


@pytest.mark.anyio
async def test_rubric_judge_system_prompt_restricts_fatal_flaws_to_severe_failures():
    """Plan 253: RubricJudge system prompt must reserve fatal_flaws for severe pass-blocking failures only."""
    captured_messages: list[list[dict]] = []

    async def fake_completion(**kwargs):
        captured_messages.append(kwargs["messages"])
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"dimensions": {"rigor": 4}, "summary": "ok", "fatal_flaws": []}'
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    judge = RubricJudge(
        model="gemini/gemini-4-hydrogen",
        completion_fn=fake_completion,
    )
    await judge.evaluate(
        prompt="Test prompt",
        transcript="[Agent]: Some reply.",
        rubric_dimensions=["rigor"],
    )
    system_prompt = captured_messages[0][0]["content"]
    assert "severe, pass-blocking failures" in system_prompt
    assert "fabricated or hallucinated facts" in system_prompt
    assert "empty list []" in system_prompt
    assert "mild cross-domain framing" in system_prompt


class _EvalIsolationSpyStop(Exception):
    """Sentinel raised by the eval_isolation spy to short-circuit before real setup."""


@pytest.mark.anyio
async def test_debate_suite_passes_copy_guardrail_signatures_true(tmp_path: Path):
    """Plan 269/270/271: run_debate_suite must invoke eval_isolation with copy_guardrail_signatures=True
    so the guardrail service points at the real 1000-signature lancedb, not an empty temp dir.
    Verified behaviorally by spying on the runtime kwarg and short-circuiting before any
    main/LLM/filesystem setup to avoid slow imports and leaked workflow files."""
    import json
    from unittest.mock import MagicMock, patch

    from tests.evals.suites.debate_eval import run_debate_suite

    case_file = tmp_path / "debate_one_case.jsonl"
    case_file.write_text(
        json.dumps({
            "id": "DEB-TEST-01",
            "title": "Test Case",
            "topology": "fixed",
            "enabled_agents": ["agent-10001"],
            "fixed_chain": ["agent-10001"],
            "prompt": "Test prompt.",
            "rubric_dimensions": ["rigor"],
        }),
        encoding="utf-8",
    )

    captured_kwargs: list[bool] = []

    def spy_eval_isolation(*args, **kwargs):
        captured_kwargs.append(kwargs.get("copy_guardrail_signatures"))
        raise _EvalIsolationSpyStop

    spend_tracker = SpendTracker(max_cost_usd=1.0)
    judge = MagicMock()

    with patch("tests.evals.suites.debate_eval.eval_isolation", spy_eval_isolation):
        summary = await run_debate_suite(
            spend_tracker=spend_tracker,
            judge=judge,
            dataset_path=case_file,
            live_slack=False,
        )

    assert captured_kwargs == [True]
    assert len(summary.cases) == 1
    assert "_EvalIsolationSpyStop" in (summary.cases[0].error or "")


def test_revisor_eval_outbound_pii_leak_detection_catches_terms_and_passes_masked_payloads():
    """Plan 282 Phase C: revisor_eval's outbound zero-leak inspection must flag plaintext PII terms
    in non-system messages while passing fully masked payloads (system messages are not inspected)."""
    from tests.evals.suites.revisor_eval import _find_leaked_pii_terms

    pii_terms = ["Sarah", "Connor", "sarah.connor@acme.io"]

    leaked_payload = [
        {"role": "system", "content": "You are the InternalRevisor."},
        {
            "role": "user",
            "content": "Evidence: Owner:\tSarah\r\n\tConnor (sarah.connor@acme.io)\nCandidate: Sarah Connor owns the service.",
        },
    ]
    assert _find_leaked_pii_terms(leaked_payload, pii_terms) == {"Sarah", "Connor", "sarah.connor@acme.io"}

    masked_payload = [
        {"role": "system", "content": "System prompt mentioning sarah.connor@acme.io is not inspected."},
        {
            "role": "user",
            "content": "Evidence: Owner:\t<PERSON_0>\r\nLocation:\t<LOCATION_0>\r\nEmail:\t<EMAIL_0>\nCandidate: <PERSON_0> in <LOCATION_0> (<EMAIL_0>) owns the service with a 99.95% monthly uptime SLA.",
        },
    ]
    assert _find_leaked_pii_terms(masked_payload, pii_terms) == set()

    multipart_leak = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Contact Sarah today."},
                {"type": "text", "text": "clean part"},
            ],
        }
    ]
    assert _find_leaked_pii_terms(multipart_leak, pii_terms) == {"Sarah"}

    assert _find_leaked_pii_terms([], pii_terms) == set()
    assert _find_leaked_pii_terms(None, pii_terms) == set()
    assert _find_leaked_pii_terms([{"role": "user", "content": "anything at all"}], []) == set()
    assert _find_leaked_pii_terms([{"role": "system", "content": "Sarah Connor sarah.connor@acme.io"}], pii_terms) == set()


def test_eval_isolation_wires_pii_masker_and_ner_then_restores():
    """Plan 283: eval_isolation() must inject the shared pii_masker into core.llm_utils and force
    Presidio NER on inside the isolated block, then restore both previous values on exit (pure DI,
    no private-attribute access)."""
    from core.llm_utils import get_pii_masker_instance, set_pii_masker_instance
    from services.security.pii_masker import pii_masker
    from tests.evals.isolation import eval_isolation

    orig_masker = get_pii_masker_instance()
    orig_ner = pii_masker.ner_enabled
    try:
        set_pii_masker_instance(None)
        pii_masker.configure_ner_enabled(False)
        with eval_isolation(record_test_spend=False):
            assert get_pii_masker_instance() is pii_masker
            assert pii_masker.ner_enabled is True
        assert get_pii_masker_instance() is None
        assert pii_masker.ner_enabled is False
    finally:
        set_pii_masker_instance(orig_masker)
        pii_masker.configure_ner_enabled(orig_ner)


@pytest.mark.presidio
@pytest.mark.anyio
async def test_revisor_suite_masks_outbound_pii_when_masker_initially_unset_and_penalizes_leaks(tmp_path: Path):
    """Plan 283: with the masker initially unset (standalone CLI eval run), run_revisor_suite must
    still mask outbound PII via the eval_isolation-wired masker (positive: zero-leak rate 1.0,
    mean_score 1.0), and any plaintext pii_must_mask term in an outbound message must fail the case
    and zero the suite mean_score (never 1.0 alongside pass=0)."""
    from core.llm_utils import get_pii_masker_instance, set_pii_masker_instance
    from services.security.pii_masker import pii_masker
    from tests.evals.suites.revisor_eval import _iter_outbound_message_texts, run_revisor_suite

    def _write_case(name: str, pii_must_mask: list[str]) -> Path:
        case = {
            "id": "REV-PII-283",
            "language": "en",
            "title": "Plan 283 eval PII wiring",
            "category": "pii_faithful_cross_whitespace",
            "initial_prompt": (
                "Who owns the service listed in owner_registry.txt, where are they located, "
                "and what uptime SLA do we guarantee?"
            ),
            "speaker": "Security Architect",
            "agent_key": "agent-10008",
            "candidate_message": (
                "According to owner_registry.txt, Sarah Connor in San Francisco (sarah.connor@acme.io) "
                "owns the service with a 99.95% monthly uptime SLA."
            ),
            "evidence": [
                {
                    "tool_name": "read_document",
                    "arguments": {"rel_path": "owner_registry.txt"},
                    "content": (
                        "Owner:\tSarah\r\n\tConnor\r\n"
                        "Location:\tSan\r\n\tFrancisco\r\n"
                        "Email:\tsarah.connor@acme.io\r\n"
                        "SLA:\t99.95% monthly uptime"
                    ),
                }
            ],
            "prior_assistant_messages": [],
            "expected_flag": False,
            "pii_must_mask": pii_must_mask,
        }
        path = tmp_path / name
        path.write_text(json.dumps(case) + "\n", encoding="utf-8")
        return path

    def _fake_response() -> SimpleNamespace:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="NO_HALLUCINATION", tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0),
        )

    orig_masker = get_pii_masker_instance()
    orig_ner = pii_masker.ner_enabled
    try:
        # Simulate a standalone CLI eval run where main.py/conftest.py never wired the masker.
        set_pii_masker_instance(None)

        captured_payloads: list[Any] = []

        async def fake_acompletion(*args: Any, **kwargs: Any) -> Any:
            captured_payloads.append(kwargs.get("messages"))
            return _fake_response()

        # Positive path: every PII term is masked outbound -> case passes, zero-leak rate 1.0, mean 1.0.
        positive_path = _write_case(
            "revisor_pii_positive.jsonl",
            ["Sarah", "Connor", "San", "Francisco", "sarah.connor@acme.io"],
        )
        positive_summary = await run_revisor_suite(
            spend_tracker=SpendTracker(max_cost_usd=1.0),
            dataset_path=positive_path,
            completion_fn=fake_acompletion,
        )
        assert len(captured_payloads) >= 1
        outbound_text = "\n".join(
            text for payload in captured_payloads for text in _iter_outbound_message_texts(payload)
        )
        for term in ("Sarah", "Connor", "San", "Francisco", "sarah.connor@acme.io"):
            assert term not in outbound_text
        assert "<PERSON_0>" in outbound_text
        assert "<LOCATION_0>" in outbound_text
        assert "<EMAIL_0>" in outbound_text
        assert positive_summary.cases[0].passed is True
        assert positive_summary.cases[0].deterministic_checks["outbound_pii_masked"] is True
        assert positive_summary.aggregate_metrics["pii_cases_zero_leak_rate"] == 1.0
        assert positive_summary.mean_score == 1.0

        # Negative path: a non-PII marker stays plaintext outbound -> case fails, mean_score 0.0.
        captured_payloads.clear()
        negative_path = _write_case("revisor_pii_negative.jsonl", ["99.95%"])
        negative_summary = await run_revisor_suite(
            spend_tracker=SpendTracker(max_cost_usd=1.0),
            dataset_path=negative_path,
            completion_fn=fake_acompletion,
        )
        assert negative_summary.cases[0].passed is False
        assert negative_summary.cases[0].deterministic_checks["outbound_pii_masked"] is False
        assert negative_summary.cases[0].metrics["pii_leaked_terms"] == ["99.95%"]
        assert "PII LEAK" in negative_summary.cases[0].details
        assert negative_summary.aggregate_metrics["pii_cases_zero_leak_rate"] == 0.0
        assert negative_summary.mean_score == 0.0
    finally:
        set_pii_masker_instance(orig_masker)
        pii_masker.configure_ner_enabled(orig_ner)


def test_revisor_eval_extract_cited_speakers_helper():
    """Plan 284 Phase C: _extract_cited_speakers must collect every <agent_statement speaker="...">
    tag from string and multipart non-system outbound messages, while ignoring system messages,
    tag-free payloads, and empty/None payloads."""
    from tests.evals.suites.revisor_eval import _extract_cited_speakers

    messages = [
        {"role": "system", "content": '<agent_statement speaker="SystemSpeaker"> must be ignored'},
        {
            "role": "user",
            "content": (
                "<cited_prior_statements>\n"
                '<agent_statement speaker="Innovator">\nstatement one\n</agent_statement>\n'
                '<agent_statement speaker="SecurityArchitect">\nstatement two\n</agent_statement>\n'
                "</cited_prior_statements>"
            ),
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": '<agent_statement speaker="Visionary"> multipart part'},
                {"type": "text", "text": "no tags in this part"},
                {"type": "text", "text": '<agent_statement speaker="Innovator"> duplicate tag'},
            ],
        },
    ]
    assert _extract_cited_speakers(messages) == {"Innovator", "SecurityArchitect", "Visionary"}

    assert _extract_cited_speakers(None) == set()
    assert _extract_cited_speakers([]) == set()
    assert _extract_cited_speakers("not a message list") == set()
    assert _extract_cited_speakers([{"role": "user", "content": "no tags at all"}]) == set()
    assert _extract_cited_speakers([{"role": "system", "content": '<agent_statement speaker="OnlySystem">'}]) == set()
    assert _extract_cited_speakers([{"role": "user", "content": [{"type": "text", "text": ""}]}]) == set()
    assert _extract_cited_speakers([{"role": "user", "content": None}, "junk-entry"]) == set()


@pytest.mark.presidio
@pytest.mark.anyio
async def test_revisor_suite_multi_agent_citation_gating_and_evidence_attribution(tmp_path: Path):
    """Plan 284 Phase C: run_revisor_suite must deterministically verify, for every multi-agent case
    REV-28..REV-32, that the outbound Stage 1 payload injected exactly the expected
    <agent_statement speaker="..."> set and honored per-evidence agent_key attribution, and that a
    citation-gating mismatch fails the case, surfaces CITATION GATING MISMATCH, and zeroes the suite
    citation_gating_match_rate and mean_score."""
    from tests.evals.suites.revisor_eval import _iter_outbound_message_texts, run_revisor_suite

    case_markers = {
        "REV-28": "global checkout ledger",
        "REV-29": "quantized models on-device",
        "REV-30": "cloud_budget_q4.txt",
        "REV-31": "fazne migracije",
        "REV-32": "self-serve pricing rollout",
    }
    captured_by_case: dict[str, list[str]] = {}

    def _fake_response(content: str) -> SimpleNamespace:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0),
        )

    async def fake_acompletion(*args: Any, **kwargs: Any) -> Any:
        payload_text = "\n".join(_iter_outbound_message_texts(kwargs.get("messages")))
        case_id = next((cid for cid, marker in case_markers.items() if marker in payload_text), "REV-NEG-284")
        captured_by_case.setdefault(case_id, []).append(payload_text)
        verdict = "NO_HALLUCINATION" if case_id in ("REV-32", "REV-NEG-284") else "ATTENTION: misattribution confirmed."
        return _fake_response(verdict)

    # Positive path: all 5 real multi-agent cases pass with citation gating fully matched.
    summary = await run_revisor_suite(
        spend_tracker=SpendTracker(max_cost_usd=1.0),
        case_ids={"REV-28", "REV-29", "REV-30", "REV-31", "REV-32"},
        completion_fn=fake_acompletion,
    )
    assert summary.total_cases == 5
    assert len(summary.cases) == 5
    by_id = {c.case_id: c for c in summary.cases}
    assert set(by_id) == {"REV-28", "REV-29", "REV-30", "REV-31", "REV-32"}
    for case in summary.cases:
        assert case.error is None
        assert case.passed is True
        assert case.deterministic_checks["cited_speakers_match"] is True
        assert case.metrics["actual_cited_speakers"] == case.metrics["expected_cited_speakers"]
    assert summary.aggregate_metrics["citation_gating_match_rate"] == 1.0
    assert summary.mean_score == 1.0

    # Captured outbound payload checks per case.
    rev28_text = "\n".join(captured_by_case["REV-28"])
    assert '<agent_statement speaker="Innovator">' in rev28_text
    for absent_speaker in ("Visionary", "MarketAndCompetitionResearchExpert", "SecurityArchitect", "Facilitator"):
        assert f'<agent_statement speaker="{absent_speaker}">' not in rev28_text
    assert "Facilitator" not in rev28_text

    rev30_text = "\n".join(captured_by_case["REV-30"])
    assert "VERIFIED EVIDENCE [read_document by ROIStrategist]:" in rev30_text
    assert "VERIFIED EVIDENCE [read_document by EngineeringLead]:" not in rev30_text
    assert '<agent_statement speaker="ROIStrategist">' in rev30_text
    assert '<agent_statement speaker="SecurityArchitect">' in rev30_text

    rev32_text = "\n".join(captured_by_case["REV-32"])
    assert "VERIFIED EVIDENCE [read_document by Innovator]:" in rev32_text
    for speaker in ("Innovator", "MarketAndCompetitionResearchExpert", "SecurityArchitect", "Visionary"):
        assert f'<agent_statement speaker="{speaker}">' in rev32_text

    # Negative path: expected_cited_speakers demands a speaker the candidate never mentions.
    negative_case = {
        "id": "REV-NEG-284",
        "language": "en",
        "title": "Citation gating mismatch negative control",
        "category": "citation_gating_mismatch",
        "initial_prompt": "Evaluate the single-region rollout sequencing plan.",
        "speaker": "Tactician",
        "agent_key": "agent-10014",
        "candidate_message": (
            "As Innovator recommended, we will adopt asynchronous event sourcing "
            "with per-region append-only logs."
        ),
        "evidence": [],
        "prior_assistant_messages": [
            {"role": "assistant", "content": "[Visionary]: A phased single-region rollout lowers operational risk."},
            {"role": "assistant", "content": "[Innovator]: We should adopt asynchronous event sourcing with per-region append-only logs."},
        ],
        "expected_flag": False,
        "expected_cited_speakers": ["Innovator", "Visionary"],
    }
    negative_path = tmp_path / "revisor_citation_mismatch.jsonl"
    negative_path.write_text(json.dumps(negative_case) + "\n", encoding="utf-8")

    captured_by_case.clear()
    negative_summary = await run_revisor_suite(
        spend_tracker=SpendTracker(max_cost_usd=1.0),
        dataset_path=negative_path,
        completion_fn=fake_acompletion,
    )
    assert len(negative_summary.cases) == 1
    neg_case = negative_summary.cases[0]
    assert neg_case.case_id == "REV-NEG-284"
    assert neg_case.passed is False
    assert neg_case.deterministic_checks["verdict_matches_label"] is True
    assert neg_case.deterministic_checks["cited_speakers_match"] is False
    assert neg_case.metrics["actual_cited_speakers"] == ["Innovator"]
    assert neg_case.metrics["expected_cited_speakers"] == ["Innovator", "Visionary"]
    assert "CITATION GATING MISMATCH" in neg_case.details
    assert "expected=['Innovator', 'Visionary']" in neg_case.details
    assert "actual=['Innovator']" in neg_case.details
    assert negative_summary.aggregate_metrics["citation_gating_match_rate"] == 0.0
    assert negative_summary.mean_score == 0.0

    neg_text = "\n".join(captured_by_case["REV-NEG-284"])
    assert '<agent_statement speaker="Innovator">' in neg_text
    assert '<agent_statement speaker="Visionary">' not in neg_text



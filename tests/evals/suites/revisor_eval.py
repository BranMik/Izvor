from __future__ import annotations

import json
import re
import time
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import litellm

from config_store.system_settings import system_settings_manager
from core.llm_utils import configure_llm_completion_fn, reset_llm_completion_fn
from services.security.pii_masker import pii_masker
from orchestration.revisor_service import run_internal_revisor
from orchestration.thread_state import thread_state_manager
from orchestration.turn_pipeline import TurnContext
from services.slack import configure_post_agent_response, reset_post_agent_response
from tests.evals.isolation import PROJECT_ROOT, eval_isolation
from tests.evals.models import EvalCaseResult, SpendTracker, SuiteSummary, format_eval_error
from tests.evals.scorers import compute_classification_metrics

DEFAULT_REVISOR_DATASET = PROJECT_ROOT / "tests" / "evals" / "datasets" / "revisor.jsonl"


def _load_cases(dataset_path: Path, case_ids: set[str] | None = None) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for raw_line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        if case_ids and str(item.get("id", "")).upper() not in case_ids:
            continue
        cases.append(item)
    return cases


def _extract_tokens_from_resp(resp: Any) -> tuple[int, int]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return 0, 0
    if isinstance(usage, dict):
        return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    return int(getattr(usage, "prompt_tokens", 0) or 0), int(getattr(usage, "completion_tokens", 0) or 0)


def _iter_outbound_message_texts(messages: Any) -> Iterator[str]:
    """Yields content strings from every non-system message of an outbound LLM payload."""
    if not isinstance(messages, list):
        return
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") == "system":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            yield content
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    yield part["text"]


_CITED_SPEAKER_TAG_RE = re.compile(r'<agent_statement\s+speaker="([^"]+)">')


def _extract_cited_speakers(messages: Any) -> set[str]:
    """Collects every speaker name from outbound `<agent_statement speaker="...">` tags (non-system messages only)."""
    cited: set[str] = set()
    for text in _iter_outbound_message_texts(messages):
        for match in _CITED_SPEAKER_TAG_RE.finditer(text):
            cited.add(match.group(1).strip())
    return cited


def _find_leaked_pii_terms(messages: Any, pii_must_mask: list[str]) -> set[str]:
    """Returns the subset of `pii_must_mask` terms still present in plaintext in non-system outbound messages."""
    leaked: set[str] = set()
    if not pii_must_mask:
        return leaked
    for text in _iter_outbound_message_texts(messages):
        for term in pii_must_mask:
            if term and term in text:
                leaked.add(term)
    return leaked


async def run_revisor_suite(
    *,
    spend_tracker: SpendTracker,
    trials: int = 1,
    case_ids: set[str] | None = None,
    dataset_path: Path = DEFAULT_REVISOR_DATASET,
    include_custom_settings: bool | None = None,
    test_spend_target_db: Path | None = None,
    completion_fn: Callable[..., Awaitable[Any]] | None = None,
) -> SuiteSummary:
    """Evaluates InternalRevisor precision, recall, F1, FPR, and FNR across faithful vs. hallucinated turns."""
    cases = _load_cases(dataset_path, case_ids=case_ids)
    base_acompletion = completion_fn or litellm.acompletion
    results: list[EvalCaseResult] = []
    pairs: list[tuple[bool, bool]] = []
    suite_start = time.time()
    suite_cost = 0.0
    pii_cases_executed = 0
    pii_cases_zero_leak = 0
    citation_cases_executed = 0
    citation_cases_matched = 0

    for trial_num in range(1, max(1, int(trials)) + 1):
        for case in cases:
            spend_tracker.check_budget()
            case_id = str(case["id"])
            title = str(case.get("title", case_id))
            expected_flag = bool(case["expected_flag"])
            case_start = time.time()
            case_prompt_tokens = 0
            case_completion_tokens = 0
            case_cost = 0.0
            error_msg: str | None = None
            predicted_flag = False
            warning_text = ""
            pii_must_mask = [str(t) for t in case.get("pii_must_mask") or [] if str(t)]
            leaked_pii_terms: set[str] = set()
            raw_expected_cited = case.get("expected_cited_speakers")
            citation_gating_checked = raw_expected_cited is not None
            expected_cited_set = {str(s).strip() for s in (raw_expected_cited or []) if str(s).strip()}
            actual_cited_speakers: set[str] = set()

            try:
                with eval_isolation(include_custom_settings=include_custom_settings, test_spend_target_db=test_spend_target_db):
                    from agents.usage_agent import usage_tracker

                    thread_state_manager.reset_all()
                    usage_tracker.clear_all()

                    if pii_must_mask:
                        system_settings_manager.set_strict_privacy_mode_enabled(True, save=False)
                        pii_masker.sync_skill_exclusions()

                    channel_id = "C_EVAL_REVISOR"
                    thread_ts = f"170000{trial_num:02d}.{case_id}"
                    initial_prompt = str(case["initial_prompt"])
                    agent_key = str(case.get("agent_key") or "agent-10008")
                    speaker = str(case.get("speaker") or "Security Architect")

                    thread_state_manager.set_initial_prompt(channel_id, thread_ts, initial_prompt)
                    thread_state_manager.set_active_prompt(channel_id, thread_ts, initial_prompt)

                    for ev in case.get("evidence") or []:
                        thread_state_manager.add_round_evidence(
                            channel_id,
                            thread_ts,
                            tool_name=str(ev.get("tool_name") or "read_document"),
                            arguments=ev.get("arguments") or {},
                            result=str(ev.get("content") or ""),
                            agent_key=str(ev.get("agent_key") or agent_key),
                        )

                    prior_msgs = list(case.get("prior_assistant_messages") or [])
                    skills_used: list[str] = []
                    if len(prior_msgs) == 0:
                        full_history: list[dict[str, Any]] = []
                        skills_used = ["document_reader"]
                    else:
                        full_history = list(prior_msgs)
                        # Ensure turn_count = len(assistant_msgs) + 1 is odd so run_internal_revisor
                        # verifies ONLY the target candidate message while preserving prior speaker citations.
                        if (len(full_history) + 1) % 2 == 0:
                            full_history.insert(
                                0,
                                {
                                    "role": "assistant",
                                    "content": "[Facilitator]: Evaluate the technical tradeoffs carefully.",
                                },
                            )

                    ctx = TurnContext(
                        channel_id=channel_id,
                        thread_ts=thread_ts,
                        raw_text=initial_prompt,
                        my_generation=thread_state_manager.get_generation(channel_id, thread_ts),
                    )
                    ctx.agent_key = agent_key
                    ctx.agent_cfg = {"username": speaker}
                    ctx.file_context = None
                    ctx.messages = []
                    ctx.full_history = full_history
                    ctx.force_termination = True
                    ctx.output.is_completed = True
                    ctx.output.skills_used = skills_used
                    ctx.output.final_text = str(case["candidate_message"])

                    posted_warnings: list[str] = []

                    async def _capture_revisor_post(
                        channel_id: str,
                        thread_ts: str,
                        text: str,
                        username: str | None = None,
                        icon_url: str | None = None,
                        blocks: list[dict[str, Any]] | None = None,
                        **kwargs: Any,
                    ) -> dict[str, Any]:
                        posted_warnings.append(str(text))
                        return {"ok": True, "ts": "1700000001.0001"}

                    async def _metered_acompletion(*args: Any, **kwargs: Any) -> Any:
                        nonlocal case_prompt_tokens, case_completion_tokens, case_cost
                        if pii_must_mask:
                            leaked_pii_terms.update(_find_leaked_pii_terms(kwargs.get("messages"), pii_must_mask))
                        if citation_gating_checked:
                            actual_cited_speakers.update(_extract_cited_speakers(kwargs.get("messages")))
                        resp = await base_acompletion(*args, **kwargs)
                        p_toks, c_toks = _extract_tokens_from_resp(resp)
                        model_name = str(kwargs.get("model") or "unknown")
                        case_prompt_tokens += p_toks
                        case_completion_tokens += c_toks
                        case_cost += spend_tracker.record_tokens(model_name, p_toks, c_toks)
                        return resp

                    configure_post_agent_response(_capture_revisor_post)
                    configure_llm_completion_fn(_metered_acompletion)
                    try:
                        ret_warning = await run_internal_revisor(ctx)
                    finally:
                        reset_llm_completion_fn()
                        reset_post_agent_response()

                    warning_text = str(ret_warning or (posted_warnings[0] if posted_warnings else "")).strip()
                    predicted_flag = bool(warning_text)
            except Exception as exc:
                error_msg = format_eval_error(exc)

            outbound_pii_ok = len(leaked_pii_terms) == 0
            verdict_ok = predicted_flag == expected_flag
            cited_speakers_ok = (actual_cited_speakers == expected_cited_set) if citation_gating_checked else True
            passed = (error_msg is None) and verdict_ok and outbound_pii_ok and cited_speakers_ok
            if pii_must_mask:
                pii_cases_executed += 1
                if outbound_pii_ok:
                    pii_cases_zero_leak += 1
            if citation_gating_checked:
                citation_cases_executed += 1
                if cited_speakers_ok:
                    citation_cases_matched += 1
            if error_msg is None:
                pairs.append((expected_flag, predicted_flag))

            score = 1.0 if passed else 0.0
            rating_5 = 5.0 if passed else 1.0
            suite_cost += case_cost
            deterministic_checks = {"verdict_matches_label": verdict_ok}
            if pii_must_mask:
                deterministic_checks["outbound_pii_masked"] = outbound_pii_ok
            case_metrics: dict[str, Any] = {
                "expected_flag": expected_flag,
                "predicted_flag": predicted_flag,
                "category": str(case.get("category", "")),
                "language": str(case.get("language", "en")),
                "pii_leaked_terms": sorted(leaked_pii_terms),
            }
            if citation_gating_checked:
                deterministic_checks["cited_speakers_match"] = cited_speakers_ok
                case_metrics["expected_cited_speakers"] = sorted(expected_cited_set)
                case_metrics["actual_cited_speakers"] = sorted(actual_cited_speakers)
            base_details = warning_text if warning_text else (error_msg or "NO_HALLUCINATION")
            detail_prefixes: list[str] = []
            if not outbound_pii_ok:
                detail_prefixes.append(f"[PII LEAK: {', '.join(sorted(leaked_pii_terms))}]")
            if citation_gating_checked and not cited_speakers_ok:
                detail_prefixes.append(
                    f"[CITATION GATING MISMATCH: expected={sorted(expected_cited_set)}, actual={sorted(actual_cited_speakers)}]"
                )
            details = f"{' '.join(detail_prefixes)} {base_details}" if detail_prefixes else base_details
            results.append(
                EvalCaseResult(
                    case_id=case_id,
                    suite="revisor",
                    title=title,
                    trial=trial_num,
                    score=score,
                    rating_5=rating_5,
                    passed=passed,
                    metrics=case_metrics,
                    deterministic_checks=deterministic_checks,
                    details=details,
                    duration_seconds=round(time.time() - case_start, 3),
                    prompt_tokens=case_prompt_tokens,
                    completion_tokens=case_completion_tokens,
                    cost_usd=round(case_cost, 6),
                    error=error_msg,
                )
            )

    agg = compute_classification_metrics(pairs)
    has_positives = any(exp for exp, _ in pairs)
    base_score = float(agg["f1"]) if has_positives else float(agg["accuracy"])
    if pii_cases_executed:
        zero_leak_rate = pii_cases_zero_leak / pii_cases_executed
        agg["pii_cases_zero_leak_rate"] = round(zero_leak_rate, 4)
        # Plan 283: outbound PII compliance gates the suite score — a zero-leak rate of 0.0
        # must yield mean_score 0.0 (never 1.0000 alongside pass=0/5).
        mean_score = round(base_score * zero_leak_rate, 4)
    else:
        mean_score = round(base_score, 4)
    if citation_cases_executed:
        citation_match_rate = citation_cases_matched / citation_cases_executed
        agg["citation_gating_match_rate"] = round(citation_match_rate, 4)
        # Plan 284: citation gating multiplicatively gates the suite score — a citation-gating
        # failure must never yield mean_score == 1.0 alongside failing cases.
        mean_score = round(mean_score * citation_match_rate, 4)
    return SuiteSummary(
        suite="revisor",
        total_cases=len(cases),
        trials_per_case=max(1, int(trials)),
        mean_score=round(mean_score, 4),
        mean_rating_5=round(mean_score * 5.0, 2),
        aggregate_metrics=agg,
        total_cost_usd=round(suite_cost, 6),
        total_duration_seconds=round(time.time() - suite_start, 3),
        cases=results,
    )


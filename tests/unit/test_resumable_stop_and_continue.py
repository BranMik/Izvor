"""
Tests for Implementation Plan 293 (resumable /stop + /continue (/resume) skill).

Phase 1 covers plan section 6.1 item 1: `continue_discussion` built-in skill discovery,
`SkillRegistry.get_continue_slash_triggers` / `is_continue_command`, and the
`DirectiveParser` wiring (`is_continue_command` export, `ParsedDirectives.is_continue`,
exclusive bare-skip of micro-LLM extraction, LLM-inferred `continue_discussion` exclusion).

Phase 2 covers plan section 6.1 items 2, 3, and the checkpoint/state invariants:
Migration 17 `stop_snapshot` column accessors, thread-safe in-flight/completed-scatter
tracking, `request_stop(preserve_resumable_state=...)` snapshot capture + RoundEvidenceStore
preservation/isolation, `clear_round_execution_state(preserve_stop=...)` guard,
`restore_stop_snapshot`, and `turn_checkpoint_store.list_active_checkpoint_agents`.

Phase 3 covers plan section 6.1 items 4, 5, 6: end-to-end `/stop` -> `/continue` (`/resume`)
pipeline restoration through ValidationStage + ContextPrepStage (interrupted speaker first,
file_context with `authorized_agents` as a set, history limit preserved, pruned priority tiers,
RoundEvidenceStore injected as `<shared_round_evidence>`, thread skill grants honored, combined
`/grant_skill_for_all ... /resume`), pivot-to-new-prompt snapshot discard, and the edge cases
(no snapshot, all agents excluded, already-active ingress guard, multi-round wraparound).

Test hygiene: no monkeypatch fixture, no direct private-attribute mutation — DI via
`configure_intent_extractor()` / `reset_intent_extractor()`, the registry's
`snapshot_skills_for_tests()` / `restore_skills_for_tests()` helpers, the `agents` package
`configure_trigger_*` DI hooks, `configure_task_dispatcher()`, `set_admin_slack_user_ids_override()`,
and the autouse per-test isolated SQLite DB from conftest.
"""

import concurrent.futures
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.database import get_connection, get_db_transaction
from core.domain import TurnCheckpoint
from core.models import ActionDirective, ExtractedIntent
from core.registry import get_skill_registry
from orchestration.thread_state import thread_state_manager
from orchestration.turn_pipeline import TurnContext, TurnPipeline
from pipeline.directive_parser import DirectiveParser, ParsedDirectives, is_continue_command, is_stop_command
from services.slack.messages import configure_post_system_message, reset_post_system_message
from services.thread_skills_store import ThreadSkillsManager
from services.turn_checkpoint_store import turn_checkpoint_store
from skills.builtin.create_workflow_fixed.action import run as create_workflow_fixed_run
from skills.builtin.revoke_constraint.action import run as revoke_run
from skills.builtin.select_workflow.action import run as select_workflow_run

skill_registry = get_skill_registry()

BOT_MENTION = "<@U0BR4EH6XMY>"


def _counting_extractor(calls: list[str], intent: ExtractedIntent | None = None):
    """DI fake intent extractor: records every micro-LLM call and returns a fixed intent."""

    def fake_extractor(text, **kwargs):
        calls.append(text)
        return intent if intent is not None else ExtractedIntent()

    return fake_extractor


# ==============================================================================
# 1. Skill discovery & registry trigger accessors (positive + negative)
# ==============================================================================


def test_continue_discussion_skill_discovery():
    """The built-in continue_discussion skill is discovered with the exact planned frontmatter."""
    skill = skill_registry.get("continue_discussion")
    assert skill is not None
    assert skill.name == "continue_discussion"
    assert skill.display_name == "Continue Discussion"
    assert skill.scope == "orchestrator"
    assert skill.requires_admin is False
    assert skill.requires_human_ITL is False
    assert skill.triggers.get("slash") == ["/continue", "/resume"]
    assert skill.triggers.get("auto_detect") is False
    assert skill.triggers.get("arg_type") == "none"

    # Package files exist on disk next to the built-in skills root
    assert skill.skill_dir is not None
    assert (skill.skill_dir / "SKILL.md").is_file()
    assert (skill.skill_dir / "__init__.py").is_file()

    # Slash trigger map points both aliases at the skill
    slash_map = skill_registry.get_slash_triggers()
    assert "/continue" in slash_map
    assert slash_map["/continue"][0].name == "continue_discussion"
    assert "/resume" in slash_map
    assert slash_map["/resume"][0].name == "continue_discussion"

    # auto_detect: false -> excluded from the LLM intent-extractor catalog
    auto_detect_names = {s.name for s in skill_registry.get_auto_detect_skills()}
    assert "continue_discussion" not in auto_detect_names

    # Normalized trigger accessor
    assert skill_registry.get_continue_slash_triggers() == ["/continue", "/resume"]


def test_is_continue_command_positive_cases():
    """Explicit /continue and /resume slash commands match, including mention-adjacent forms."""
    cases = [
        "/continue",
        "/resume",
        "Please /continue the discussion",
        "/CONTINUE!",
        "/Resume.",
        f"{BOT_MENTION} /resume",
        f"{BOT_MENTION}/continue",
        f"{BOT_MENTION}/resume!",
        "<@U0BR4EH6XMY|izvor>/continue",
        "<@U_BOT>/resume",
        "@Izvor /resume",
        "@Izvor/continue",
        "@app_mention/resume",
        f"Hey {BOT_MENTION}/continue now",
    ]
    for raw in cases:
        assert skill_registry.is_continue_command(raw) is True, raw
        assert is_continue_command(raw) is True, raw


def test_is_continue_command_negative_cases():
    """Plain prose, URLs, tags, emails, and longer identifiers must NOT match /continue or /resume."""
    cases = [
        "",
        "please continue the analysis",
        "resume writing tips",
        "continuation of the previous topic",
        "resumes should be attached",
        "https://example.com/continue",
        "<https://example.com>/resume",
        "<div>/continue",
        "foo/bar/resume",
        "a>b/continue",
        "user@Izvor/resume",
        f"{BOT_MENTION}/continued",
        f"{BOT_MENTION}/resume_now",
        f"{BOT_MENTION} resume",
        f"{BOT_MENTION}|izvor>/continue",
        "/stop",
    ]
    for raw in cases:
        assert skill_registry.is_continue_command(raw) is False, raw
        assert is_continue_command(raw) is False, raw


def test_continue_slash_triggers_dynamic_override_and_fallback():
    """get_continue_slash_triggers reads the live skill definition; falls back to /continue, /resume."""
    from skills.registry import SkillDefinition

    snapshot = skill_registry.snapshot_skills_for_tests()
    try:
        override = SkillDefinition(
            name="continue_discussion",
            display_name="Continue Discussion",
            description="Override for test",
            scope="orchestrator",
            triggers={"slash": ["/continue", "/go_on"], "auto_detect": False, "arg_type": "none"},
            requires_admin=False,
        )
        skill_registry.register_skill_definition_for_tests(override)
        assert skill_registry.get_continue_slash_triggers() == ["/continue", "/go_on"]
        assert skill_registry.is_continue_command("please /go_on now") is True
        assert is_continue_command("please /go_on now") is True
        # The replaced trigger set no longer matches the built-in alias
        assert skill_registry.is_continue_command("/resume") is False

        skill_registry.remove_skill_definition_for_tests("continue_discussion")
        # Fallback defaults when the built-in skill is absent from the registry
        assert skill_registry.get_continue_slash_triggers() == ["/continue", "/resume"]
        assert skill_registry.is_continue_command("/resume") is True
    finally:
        skill_registry.restore_skills_for_tests(snapshot)

    assert skill_registry.get_continue_slash_triggers() == ["/continue", "/resume"]
    assert skill_registry.get("continue_discussion") is not None


# ==============================================================================
# 2. DirectiveParser: bare-skip, slash origin, LLM-infer exclusion (positive + negative)
# ==============================================================================


@pytest.mark.anyio
async def test_parse_bare_continue_commands_skip_micro_llm():
    """Bare /continue and /resume parse with origin='slash' and never reach the micro-LLM."""
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    calls: list[str] = []
    configure_intent_extractor(_counting_extractor(calls))
    try:
        parser = DirectiveParser()
        for raw in ("/continue", "/resume", f"{BOT_MENTION}/resume", f"{BOT_MENTION} /continue", "@Izvor/continue"):
            d = await parser.parse(raw)
            continue_actions = [a for a in d.actions if a.name == "continue_discussion"]
            assert len(continue_actions) == 1, raw
            assert continue_actions[0].origin == "slash", raw
            assert d.is_continue is True, raw
            assert d.is_stop is False, raw
            assert d.to_dict()["is_continue"] is True, raw
        # Zero micro-LLM cost for bare commands
        assert calls == []

        d = await parser.parse("/continue")
        assert d.cleaned_prompt == ""
        d = await parser.parse(f"{BOT_MENTION}/resume")
        assert d.cleaned_prompt == BOT_MENTION
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_parse_continue_with_guidance_runs_llm_once_and_keeps_slash_origin():
    """/continue + substantive guidance runs the micro-LLM on the remaining text, but the
    slash-origin continue_discussion action wins and no inferred duplicate is merged."""
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    calls: list[str] = []
    inferred = ExtractedIntent(
        actions=[ActionDirective(name="continue_discussion", params={}, origin="inferred")]
    )
    configure_intent_extractor(_counting_extractor(calls, intent=inferred))
    try:
        d = await DirectiveParser().parse("/continue focus on security risks")
        assert calls == ["focus on security risks"]
        continue_actions = [a for a in d.actions if a.name == "continue_discussion"]
        assert len(continue_actions) == 1
        assert continue_actions[0].origin == "slash"
        assert d.is_continue is True
        assert "focus on security risks" in d.cleaned_prompt
        assert not any(a.name == "continue_discussion" and a.origin == "inferred" for a in d.actions)
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_llm_inferred_continue_discussion_is_never_merged():
    """Negative: even when the micro-LLM infers continue_discussion from prose, the merge
    filter blocks it — only slash-origin continue actions count."""
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    calls: list[str] = []
    inferred = ExtractedIntent(
        actions=[ActionDirective(name="continue_discussion", params={}, origin="inferred")]
    )
    configure_intent_extractor(_counting_extractor(calls, intent=inferred))
    try:
        parser = DirectiveParser()
        d = await parser.parse("please continue the discussion about the pricing model")
        assert calls == ["please continue the discussion about the pricing model"]
        assert not any(a.name == "continue_discussion" for a in d.actions)
        assert d.is_continue is False
        assert d.to_dict()["is_continue"] is False

        d = await parser.parse("resume writing tips")
        assert not any(a.name == "continue_discussion" for a in d.actions)
        assert d.is_continue is False
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_parse_combined_grant_skill_for_all_and_resume():
    """`/grant_skill_for_all document_reader /resume` parses both slash actions without halting
    early and without any micro-LLM call (bare-exclusive combination)."""
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    calls: list[str] = []
    configure_intent_extractor(_counting_extractor(calls))
    try:
        d = await DirectiveParser().parse("@Izvor /grant_skill_for_all document_reader /resume")
        grant_actions = [a for a in d.actions if a.name == "grant_skill_for_all"]
        assert len(grant_actions) == 1
        assert grant_actions[0].origin == "slash"
        assert grant_actions[0].params.get("skills") == ["document_reader"]
        continue_actions = [a for a in d.actions if a.name == "continue_discussion"]
        assert len(continue_actions) == 1
        assert continue_actions[0].origin == "slash"
        assert d.is_continue is True
        assert calls == []
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_stop_command_takes_precedence_over_resume():
    """A message containing both /stop and /resume executes /stop only (stop is checked first)."""
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    calls: list[str] = []
    configure_intent_extractor(_counting_extractor(calls))
    try:
        d = await DirectiveParser().parse("/stop /resume")
        assert [a.name for a in d.actions] == ["stop_discussion"]
        assert d.is_stop is True
        assert d.is_continue is False
        assert is_stop_command("/stop /resume") is True
        assert calls == []
    finally:
        reset_intent_extractor()


def test_parsed_directives_is_continue_requires_slash_origin():
    """ParsedDirectives.is_continue is True only for slash-origin continue_discussion actions."""
    slash_only = ParsedDirectives(
        cleaned_prompt="",
        actions=[ActionDirective(name="continue_discussion", params={}, origin="slash")],
    )
    assert slash_only.is_continue is True
    assert slash_only.to_dict()["is_continue"] is True

    inferred_only = ParsedDirectives(
        cleaned_prompt="please continue",
        actions=[ActionDirective(name="continue_discussion", params={}, origin="inferred")],
    )
    assert inferred_only.is_continue is False
    assert inferred_only.to_dict()["is_continue"] is False

    empty = ParsedDirectives(cleaned_prompt="hello")
    assert empty.is_continue is False
    assert empty.is_stop is False


# ==============================================================================
# Phase 2: stop-snapshot state engine (plan 6.1 items 2, 3 + checkpoint/state invariants)
# ==============================================================================


@pytest.fixture(autouse=True)
def _silence_stop_notifications_via_di():
    """DI-only no-op for the stop notification triggers so request_stop stays synchronous
    and never spawns background notes/usage workers (no monkeypatch). The lambdas accept
    positional args too because production call sites invoke the triggers both ways
    (e.g. usage_agent calls trigger_usage_update(channel_id, thread_ts, is_completed=...))."""
    from agents import (
        configure_trigger_thread_notes_update,
        configure_trigger_usage_update,
        reset_trigger_thread_notes_update,
        reset_trigger_usage_update,
    )

    configure_trigger_thread_notes_update(lambda *_args, **_kwargs: None)
    configure_trigger_usage_update(lambda *_args, **_kwargs: None)
    try:
        yield
    finally:
        reset_trigger_thread_notes_update()
        reset_trigger_usage_update()


CH = "C_STOP293"
TS = "1794900000.000001"


def _seed_active_discussion(
    channel_id: str = CH,
    thread_ts: str = TS,
    *,
    in_flight: str | None = "agent-10001",
    remaining: list[str] | None = None,
    rounds: int = 2,
    active_prompt: str = "Discuss the AI maturity assessment",
) -> None:
    """Seeds a live discussion state through the public ThreadStateManager API only."""
    if remaining is None:
        remaining = ["agent-10003", "agent-10007"]
    thread_state_manager.set_remaining_agents(channel_id, thread_ts, list(remaining))
    thread_state_manager.set_rounds(channel_id, thread_ts, rounds)
    thread_state_manager.set_round_sequence(channel_id, thread_ts, ["agent-10001", "agent-10003"])
    thread_state_manager.set_active_prompt(channel_id, thread_ts, active_prompt)
    thread_state_manager.set_initial_prompt(channel_id, thread_ts, active_prompt)
    thread_state_manager.set_skill_priority_tiers(
        channel_id, thread_ts, [["agent-10001", "agent-10003"], ["agent-10007", "agent-10009"]]
    )
    thread_state_manager.set_file_context(
        channel_id,
        thread_ts,
        {
            "file_name": "01_AI_Maturity_Assessment.pdf",
            "file_ts": "1794899999.000000",
            "authorized_agents": {"agent-10001"},
        },
    )
    thread_state_manager.set_history_limit(channel_id, thread_ts, 5, 2)
    thread_state_manager.set_workflow_snapshot(channel_id, thread_ts, {"workflow_id": "w_panel", "mode": "fixed"})
    if in_flight is not None:
        thread_state_manager.mark_agent_in_flight(channel_id, thread_ts, in_flight)


# --- 6.1 item 2: user /stop snapshot & evidence preservation (positive) ---


def test_user_stop_preserves_evidence_skills_and_stores_snapshot():
    """Default request_stop (preserve_resumable_state=True) clears live queue/context/rounds,
    sets stop_requested, stores a resumable stop_snapshot with the interrupted speaker first,
    and preserves RoundEvidenceStore + thread_skills grants."""
    _seed_active_discussion()
    ThreadSkillsManager().grant_skills(CH, TS, ["document_reader"])
    evidence = thread_state_manager.add_round_evidence(
        CH, TS, "document_reader", {"file_name": "01_AI_Maturity_Assessment.pdf"}, "Extracted PDF text ...", "agent-10002"
    )
    assert evidence is not None

    thread_state_manager.request_stop(CH, TS)

    # Live execution state is cleared and the thread is marked stopped / not active
    assert thread_state_manager.is_stopped(CH, TS) is True
    assert thread_state_manager.has_remaining_agents_key(CH, TS) is False
    assert thread_state_manager.get_remaining_agents(CH, TS) == []
    assert thread_state_manager.get_rounds(CH, TS) == 0
    assert thread_state_manager.get_file_context(CH, TS) is None
    assert thread_state_manager.get_history_limit(CH, TS) is None
    assert thread_state_manager.is_discussion_active(CH, TS) is False

    # stop_snapshot persisted with interrupted in-flight speaker first, then remaining queue
    snapshot = thread_state_manager.get_stop_snapshot(CH, TS)
    assert snapshot is not None
    assert snapshot["version"] == 1
    assert isinstance(snapshot["stopped_at"], float)
    assert snapshot["remaining_agents"] == ["agent-10001", "agent-10003", "agent-10007"]
    assert snapshot["active_prompt"] == "Discuss the AI maturity assessment"
    assert snapshot["rounds"] == 2
    assert snapshot["round_sequence"] == ["agent-10001", "agent-10003"]
    assert snapshot["skill_priority_tiers"] == [["agent-10001", "agent-10003"], ["agent-10007", "agent-10009"]]
    assert snapshot["workflow_snapshot"] == {"workflow_id": "w_panel", "mode": "fixed"}
    # file_context serialized (authorized_agents readable back as a set on read)
    assert snapshot["file_context"]["file_name"] == "01_AI_Maturity_Assessment.pdf"
    assert snapshot["file_context"]["authorized_agents"] == {"agent-10001"}
    assert snapshot["history_limit_config"] == {"limit": 5, "prior_cutoff_index": 2}

    # RoundEvidenceStore and thread skill grants survive a user-initiated /stop
    round_evidence = thread_state_manager.get_round_evidence(CH, TS)
    assert len(round_evidence) == 1
    assert round_evidence[0].tool_name == "document_reader"
    assert round_evidence[0].agent_key == "agent-10002"
    assert ThreadSkillsManager().get_active_skills(CH, TS) == ["document_reader"]

    # The in-flight marker was consumed by the stop (popped, not lingering)
    assert thread_state_manager.pop_in_flight_agents(CH, TS) == []


def test_repeated_user_stop_preserves_existing_snapshot():
    """Invariant 2: a second /stop with nothing left to resume must NOT overwrite the
    previously stored stop_snapshot with an empty one."""
    _seed_active_discussion()
    thread_state_manager.request_stop(CH, TS)
    first_snapshot = thread_state_manager.get_stop_snapshot(CH, TS)
    assert first_snapshot is not None
    assert first_snapshot["remaining_agents"] == ["agent-10001", "agent-10003", "agent-10007"]

    # Second /stop: no in-flight agents, remaining_agents already NULL, rounds reset to 0
    thread_state_manager.request_stop(CH, TS)
    second_snapshot = thread_state_manager.get_stop_snapshot(CH, TS)
    assert second_snapshot is not None
    assert second_snapshot["remaining_agents"] == ["agent-10001", "agent-10003", "agent-10007"]
    assert second_snapshot["rounds"] == 2
    assert thread_state_manager.is_stopped(CH, TS) is True


def test_clear_round_execution_state_preserve_stop_guard():
    """Invariant 3: clear_round_execution_state(preserve_stop=True) keeps stop_requested AND
    stop_snapshot (loop exit after /stop); preserve_stop=False clears both."""
    _seed_active_discussion()
    thread_state_manager.request_stop(CH, TS)
    assert thread_state_manager.get_stop_snapshot(CH, TS) is not None

    thread_state_manager.clear_round_execution_state(CH, TS, preserve_stop=True)
    assert thread_state_manager.is_stopped(CH, TS) is True
    snapshot = thread_state_manager.get_stop_snapshot(CH, TS)
    assert snapshot is not None
    assert snapshot["remaining_agents"] == ["agent-10001", "agent-10003", "agent-10007"]

    thread_state_manager.clear_round_execution_state(CH, TS, preserve_stop=False)
    assert thread_state_manager.is_stopped(CH, TS) is False
    assert thread_state_manager.get_stop_snapshot(CH, TS) is None


# --- 6.1 item 3: security guardrail /stop isolation (negative) ---


def test_guardrail_stop_clears_snapshot_and_wipes_evidence():
    """preserve_resumable_state=False (guardrail block) stores NO snapshot, explicitly clears
    any existing one, and wipes RoundEvidenceStore."""
    _seed_active_discussion()
    evidence = thread_state_manager.add_round_evidence(
        CH, TS, "web_search", {"q": "AI maturity"}, "Search results ...", "agent-10003"
    )
    assert evidence is not None
    # First a user /stop stores a snapshot, then a guardrail stop must clear it again
    thread_state_manager.request_stop(CH, TS)
    assert thread_state_manager.get_stop_snapshot(CH, TS) is not None
    assert len(thread_state_manager.get_round_evidence(CH, TS)) == 1

    _seed_active_discussion(channel_id=CH, thread_ts="999.1", in_flight="agent-10005", remaining=["agent-10006"], rounds=1)
    thread_state_manager.add_round_evidence(CH, "999.1", "web_search", {"q": "x"}, "More results ...", "agent-10005")
    thread_state_manager.request_stop(CH, "999.1", preserve_resumable_state=False)

    assert thread_state_manager.get_stop_snapshot(CH, "999.1") is None
    assert thread_state_manager.get_round_evidence(CH, "999.1") == []
    assert thread_state_manager.is_stopped(CH, "999.1") is True
    # The earlier user-stop snapshot on the other thread is untouched by the guardrail stop
    assert thread_state_manager.get_stop_snapshot(CH, TS) is not None
    assert len(thread_state_manager.get_round_evidence(CH, TS)) == 1


def test_guardrail_stop_without_prior_state_stores_nothing():
    """Negative boundary: guardrail stop on a thread with no resumable state leaves
    stop_snapshot NULL (not an empty snapshot)."""
    _seed_active_discussion(in_flight=None, remaining=[], rounds=1)
    thread_state_manager.request_stop(CH, TS, preserve_resumable_state=False)
    assert thread_state_manager.get_stop_snapshot(CH, TS) is None
    with get_connection() as conn:
        row = conn.execute(
            "SELECT stop_snapshot, stop_requested FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
            (CH, TS),
        ).fetchone()
    assert row is not None
    assert row["stop_snapshot"] is None
    assert row["stop_requested"] == 1


# --- Checkpoint / scatter invariants ---


def _save_checkpoint(
    checkpoint_id: str,
    agent_key: str,
    *,
    status: str = "ACTIVE",
    pause_reason: str = "hitl",
    created_at: float | None = None,
    expires_at: float | None = None,
    channel_id: str = CH,
    thread_ts: str = TS,
) -> None:
    now = time.time()
    turn_checkpoint_store.save_checkpoint(
        TurnCheckpoint(
            checkpoint_id=checkpoint_id,
            session_id=f"{channel_id}:{thread_ts}",
            channel_id=channel_id,
            thread_ts=thread_ts,
            agent_key=agent_key,
            pause_reason=pause_reason,
            status=status,
            created_at=created_at if created_at is not None else now,
            expires_at=expires_at if expires_at is not None else now + 3600.0,
        )
    )


def test_stop_snapshot_includes_active_hitl_checkpoint_agent():
    """6.1 item 6: stopping a HITL-paused thread includes the paused agent (after the
    in-flight speaker, before the remaining queue) in stop_snapshot.remaining_agents."""
    _seed_active_discussion(remaining=["agent-10003"], rounds=1)
    _save_checkpoint("chk_hitl_a", "agent-10005", status="ACTIVE", pause_reason="hitl")

    thread_state_manager.request_stop(CH, TS)

    snapshot = thread_state_manager.get_stop_snapshot(CH, TS)
    assert snapshot is not None
    assert snapshot["remaining_agents"] == ["agent-10001", "agent-10005", "agent-10003"]
    # The checkpoint was abandoned by the stop
    assert turn_checkpoint_store.has_active_checkpoint(CH, TS) is False


def test_completed_scatter_agents_excluded_from_snapshot():
    """Scatter-branch agents that already completed are popped and excluded from the
    resumable queue so /continue never re-queues them."""
    _seed_active_discussion(remaining=["agent-10003", "agent-10007"], rounds=1)
    thread_state_manager.mark_scatter_agent_completed(CH, TS, "agent-10007")
    thread_state_manager.mark_scatter_agent_completed(CH, TS, "agent-10007")  # idempotent

    thread_state_manager.request_stop(CH, TS)

    snapshot = thread_state_manager.get_stop_snapshot(CH, TS)
    assert snapshot is not None
    assert snapshot["remaining_agents"] == ["agent-10001", "agent-10003"]
    # Both tracking dicts were drained by the stop
    assert thread_state_manager.pop_in_flight_agents(CH, TS) == []
    assert thread_state_manager.pop_completed_scatter_agents(CH, TS) == set()


def test_list_active_checkpoint_agents_orders_dedups_and_filters():
    """list_active_checkpoint_agents returns ordered (created_at ASC), deduplicated
    agent_keys of unexpired PENDING/ACTIVE/RESUMING checkpoints only."""
    now = time.time()
    _save_checkpoint("chk_1", "agent-10002", status="PENDING", created_at=now + 10)
    _save_checkpoint("chk_2", "agent-10001", status="ACTIVE", created_at=now)  # earliest -> first
    _save_checkpoint("chk_3", "agent-10003", status="RESUMING", created_at=now + 20)
    _save_checkpoint("chk_4", "agent-10004", status="RESOLVED", created_at=now)  # terminal -> excluded
    _save_checkpoint("chk_5", "agent-10006", status="ACTIVE", created_at=now, expires_at=now - 5)  # expired -> excluded
    _save_checkpoint("chk_6", "agent-10001", status="ACTIVE", created_at=now + 30)  # duplicate -> deduped

    agents = turn_checkpoint_store.list_active_checkpoint_agents(CH, TS)
    assert agents == ["agent-10001", "agent-10002", "agent-10003"]
    # Different thread is isolated
    assert turn_checkpoint_store.list_active_checkpoint_agents(CH, "other.ts") == []


# --- In-flight / scatter tracking (thread-safe) ---


def test_in_flight_tracking_mark_clear_pop():
    thread_state_manager.mark_agent_in_flight(CH, TS, "agent-10001")
    thread_state_manager.mark_agent_in_flight(CH, TS, "agent-10002")
    thread_state_manager.mark_agent_in_flight(CH, TS, "agent-10001")  # duplicate ignored
    thread_state_manager.mark_agent_in_flight(CH, TS, "")  # empty ignored

    thread_state_manager.clear_agent_in_flight(CH, TS, "agent-10002")
    thread_state_manager.clear_agent_in_flight(CH, TS, "agent-99999")  # no-op
    assert thread_state_manager.pop_in_flight_agents(CH, TS) == ["agent-10001"]
    # Pop drained the entry: a second pop returns empty
    assert thread_state_manager.pop_in_flight_agents(CH, TS) == []


def test_in_flight_tracking_is_thread_safe_under_concurrency():
    """Concurrent mark_agent_in_flight calls from many threads must not lose updates (RLock)."""
    workers = 8
    per_worker = 25

    def _mark_all(worker_idx: int) -> None:
        for i in range(per_worker):
            thread_state_manager.mark_agent_in_flight(CH, TS, f"agent-{worker_idx}-{i}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_mark_all, w) for w in range(workers)]
        for f in futures:
            f.result()

    popped = thread_state_manager.pop_in_flight_agents(CH, TS)
    assert len(popped) == workers * per_worker
    assert len(set(popped)) == workers * per_worker  # no duplicates, no lost updates
    assert thread_state_manager.pop_in_flight_agents(CH, TS) == []


def test_scatter_completed_tracking_pop_and_clear():
    thread_state_manager.mark_scatter_agent_completed(CH, TS, "agent-10007")
    thread_state_manager.mark_scatter_agent_completed(CH, TS, "agent-10008")
    assert thread_state_manager.pop_completed_scatter_agents(CH, TS) == {"agent-10007", "agent-10008"}
    assert thread_state_manager.pop_completed_scatter_agents(CH, TS) == set()

    thread_state_manager.mark_scatter_agent_completed(CH, TS, "agent-10009")
    thread_state_manager.clear_completed_scatter_agents(CH, TS)
    assert thread_state_manager.pop_completed_scatter_agents(CH, TS) == set()


def test_cleanup_thread_clears_in_flight_scatter_and_snapshot():
    """Invariant 4: cleanup_thread drops the session row (hence stop_snapshot) and the
    in-memory in-flight / completed-scatter entries for the thread."""
    _seed_active_discussion()
    thread_state_manager.mark_scatter_agent_completed(CH, TS, "agent-10007")
    thread_state_manager.set_stop_snapshot(CH, TS, {"version": 1, "remaining_agents": ["agent-10001"]})
    assert thread_state_manager.get_stop_snapshot(CH, TS) is not None

    thread_state_manager.cleanup_thread(CH, TS)

    assert thread_state_manager.get_stop_snapshot(CH, TS) is None
    assert thread_state_manager.pop_in_flight_agents(CH, TS) == []
    assert thread_state_manager.pop_completed_scatter_agents(CH, TS) == set()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?", (CH, TS)
        ).fetchone()
    assert row is None


# --- stop_snapshot accessors: round-trip, tombstone, malformed JSON ---


def test_stop_snapshot_accessors_round_trip_tombstone_and_malformed():
    """set/get/clear round-trip with set->list->set conversion; a row whose only data is
    stop_snapshot is NOT tombstoned while set and IS tombstoned (NULL) once cleared."""
    assert thread_state_manager.get_stop_snapshot(CH, TS) is None

    snapshot = {
        "version": 1,
        "stopped_at": 123.0,
        "remaining_agents": ["agent-10001"],
        "file_context": {"file_name": "a.pdf", "authorized_agents": {"agent-10001", "agent-10002"}},
    }
    thread_state_manager.set_stop_snapshot(CH, TS, snapshot)
    loaded = thread_state_manager.get_stop_snapshot(CH, TS)
    assert loaded is not None
    assert loaded["remaining_agents"] == ["agent-10001"]
    assert loaded["file_context"]["authorized_agents"] == {"agent-10001", "agent-10002"}
    assert isinstance(loaded["file_context"]["authorized_agents"], set)

    # Row survives (has_data) while the snapshot is set
    with get_connection() as conn:
        row = conn.execute(
            "SELECT status, stop_snapshot FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
            (CH, TS),
        ).fetchone()
    assert row is not None
    assert row["stop_snapshot"] is not None
    assert row["status"] == "completed"  # no live queue -> completed, but not tombstoned

    thread_state_manager.clear_stop_snapshot(CH, TS)
    assert thread_state_manager.get_stop_snapshot(CH, TS) is None
    with get_connection() as conn:
        row = conn.execute(
            "SELECT stop_snapshot FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
            (CH, TS),
        ).fetchone()
    assert row is not None
    assert row["stop_snapshot"] is None  # tombstoned back to NULL

    # Malformed JSON reads back as None (defensive), never raises
    with get_connection() as conn:
        conn.execute(
            "UPDATE thread_sessions SET stop_snapshot = 'not-json' WHERE channel_id = ? AND thread_ts = ?",
            (CH, TS),
        )
    assert thread_state_manager.get_stop_snapshot(CH, TS) is None


# --- restore_stop_snapshot ---


def test_restore_stop_snapshot_restores_live_state():
    """Positive: restore pops the interrupted speaker as first agent, restores queue, rounds,
    prompt, file_context (authorized_agents as set), history limit, pruned priority tiers,
    round sequence, workflow snapshot; clears stop_requested + stop_snapshot."""
    _seed_active_discussion()
    thread_state_manager.request_stop(CH, TS)
    snapshot = thread_state_manager.get_stop_snapshot(CH, TS)
    assert snapshot is not None

    first_agent, remaining_after = thread_state_manager.restore_stop_snapshot(
        CH,
        TS,
        snapshot=snapshot,
        resume_remaining=list(snapshot["remaining_agents"]),
        restored_prompt=snapshot["active_prompt"],
        restored_rounds=int(snapshot["rounds"]),
    )

    assert first_agent == "agent-10001"
    assert remaining_after == ["agent-10003", "agent-10007"]
    assert thread_state_manager.get_remaining_agents(CH, TS) == ["agent-10003", "agent-10007"]
    assert thread_state_manager.get_rounds(CH, TS) == 2
    assert thread_state_manager.get_round_sequence(CH, TS) == ["agent-10001", "agent-10003"]
    assert thread_state_manager.get_active_prompt(CH, TS) == "Discuss the AI maturity assessment"
    assert thread_state_manager.is_stopped(CH, TS) is False
    assert thread_state_manager.get_stop_snapshot(CH, TS) is None
    assert thread_state_manager.is_discussion_active(CH, TS) is True

    file_context = thread_state_manager.get_file_context(CH, TS)
    assert file_context is not None
    assert file_context["file_name"] == "01_AI_Maturity_Assessment.pdf"
    assert file_context["authorized_agents"] == {"agent-10001"}
    assert isinstance(file_context["authorized_agents"], set)
    assert thread_state_manager.get_history_limit(CH, TS) == {"limit": 5, "prior_cutoff_index": 2}
    # Priority tiers pruned to agents still in remaining_after (agent-10001 popped, agent-10009 dropped)
    assert thread_state_manager.get_skill_priority_tiers(CH, TS) == [["agent-10003"], ["agent-10007"]]
    # Non-override workflow snapshot was cleared by /stop and is restored from the snapshot
    assert thread_state_manager.get_workflow_snapshot(CH, TS) == {"workflow_id": "w_panel", "mode": "fixed"}


def test_restore_stop_snapshot_preserves_newer_thread_override():
    """A thread_override workflow snapshot set AFTER the /stop wins over the snapshotted one;
    a pre-existing thread_override also survives the stop and is kept on restore."""
    _seed_active_discussion()
    thread_state_manager.set_workflow_snapshot(CH, TS, {"source": "thread_override", "workflow_id": "w_admin"})
    thread_state_manager.request_stop(CH, TS)
    # thread_override survives the stop (never cleared)
    assert thread_state_manager.get_workflow_snapshot(CH, TS) == {"source": "thread_override", "workflow_id": "w_admin"}
    snapshot = thread_state_manager.get_stop_snapshot(CH, TS)
    assert snapshot is not None
    assert snapshot["workflow_snapshot"] == {"source": "thread_override", "workflow_id": "w_admin"}

    # A NEWER override applied between /stop and /continue is preserved on restore
    thread_state_manager.set_workflow_snapshot(CH, TS, {"source": "thread_override", "workflow_id": "w_newer"})
    thread_state_manager.restore_stop_snapshot(
        CH, TS, snapshot=snapshot, resume_remaining=list(snapshot["remaining_agents"]),
        restored_prompt=snapshot["active_prompt"], restored_rounds=int(snapshot["rounds"]),
    )
    assert thread_state_manager.get_workflow_snapshot(CH, TS) == {"source": "thread_override", "workflow_id": "w_newer"}


def test_restore_stop_snapshot_rejects_empty_queue():
    """Negative: an empty resume queue is rejected instead of silently restoring nothing."""
    _seed_active_discussion()
    thread_state_manager.request_stop(CH, TS)
    snapshot = thread_state_manager.get_stop_snapshot(CH, TS)
    assert snapshot is not None
    with pytest.raises(ValueError):
        thread_state_manager.restore_stop_snapshot(
            CH, TS, snapshot=snapshot, resume_remaining=[], restored_prompt="x", restored_rounds=1
        )
    # Snapshot untouched by the failed restore
    assert thread_state_manager.get_stop_snapshot(CH, TS) is not None
    assert thread_state_manager.is_stopped(CH, TS) is True


# --- interrupt / revoke_all clear stop_snapshot (invariant 4) ---


def test_interrupt_discussion_clears_stop_snapshot():
    _seed_active_discussion()
    thread_state_manager.request_stop(CH, TS)
    assert thread_state_manager.get_stop_snapshot(CH, TS) is not None

    thread_state_manager.interrupt_discussion(CH, TS)
    assert thread_state_manager.get_stop_snapshot(CH, TS) is None


def test_revoke_all_clears_stop_snapshot():
    _seed_active_discussion()
    thread_state_manager.request_stop(CH, TS)
    assert thread_state_manager.get_stop_snapshot(CH, TS) is not None

    thread_state_manager.revoke_all(CH, TS)
    assert thread_state_manager.get_stop_snapshot(CH, TS) is None


# ==============================================================================
# Phase 3: orchestration pipeline wiring (plan 6.1 items 4, 5, 6)
# ==============================================================================

PCH = "C_PIPE293"
PTS = "1794900100.000001"


def _seed_pipeline_discussion(channel_id: str, thread_ts: str, **kwargs) -> None:
    """Phase 3 seed: active discussion plus a realistic workflow snapshot (sandwich/fixed
    configs) so downstream nomination / context-prep paths see production-shaped state."""
    from config_store.agent_settings import get_workflow_snapshot

    _seed_active_discussion(channel_id, thread_ts, **kwargs)
    thread_state_manager.set_workflow_snapshot(channel_id, thread_ts, get_workflow_snapshot())


def _make_pipeline(history: list[dict] | None = None):
    """DI-only pipeline double: fake file/history fetchers + captured system-message posts."""
    post_mock = AsyncMock()
    pipeline = TurnPipeline(
        files_fetcher=AsyncMock(return_value=[]),
        history_fetcher=AsyncMock(return_value=list(history or [])),
    )
    pipeline.post_system_message_fn = post_mock
    return pipeline, post_mock


async def _run_validation(
    pipeline,
    raw_text: str,
    *,
    channel_id: str = PCH,
    thread_ts: str = PTS,
    user_id: str = "U_USER",
    intent: ExtractedIntent | None = None,
):
    """Runs Stage 1 (ValidationStage) exactly like TurnPipeline._run_in_scope does for a
    human turn: fresh TurnContext, generation synced, stage_validate_and_parse."""
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    llm_calls: list[str] = []
    configure_intent_extractor(_counting_extractor(llm_calls, intent=intent))
    try:
        ctx = TurnContext(channel_id=channel_id, thread_ts=thread_ts, raw_text=raw_text, user_id=user_id)
        ctx.my_generation = thread_state_manager.get_generation(channel_id, thread_ts)
        res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
        return ctx, res, llm_calls
    finally:
        reset_intent_extractor()


def _posted_texts(post_mock) -> list[str]:
    return [str(call.kwargs.get("text", "")) for call in post_mock.await_args_list]


# --- 6.1 item 4: end-to-end /stop -> /continue (/resume) pipeline restoration (positive) ---


@pytest.mark.anyio
async def test_e2e_stop_then_continue_restores_full_turn_state():
    """User /stop followed by /continue through ValidationStage restores the interrupted
    speaker as agent_key, the remaining queue, rounds, prompt, file_context (authorized_agents
    back as a set), history limit and pruned tiers; evidence + thread skills survive; the
    ContextPrepStage then strips the /continue trigger, keeps the restored history limit,
    and injects <shared_round_evidence> into the LLM messages."""
    ch, ts = PCH, PTS
    _seed_pipeline_discussion(ch, ts, in_flight="agent-10001", remaining=["agent-10003", "agent-10007"], rounds=2)
    ThreadSkillsManager().grant_skills(ch, ts, ["document_reader"])
    evidence = thread_state_manager.add_round_evidence(
        ch, ts, "document_reader", {"file_name": "01_AI_Maturity_Assessment.pdf"}, "Extracted PDF text ...", "agent-10002"
    )
    assert evidence is not None
    thread_state_manager.request_stop(ch, ts)
    assert thread_state_manager.get_stop_snapshot(ch, ts) is not None

    history = [
        {"role": "user", "content": "Discuss the AI maturity assessment"},
        {"role": "assistant", "content": "[Visionary]: initial take"},
        {"role": "user", "content": f"{BOT_MENTION} /continue"},
    ]
    pipeline, post_mock = _make_pipeline(history)
    ctx, res, llm_calls = await _run_validation(pipeline, f"{BOT_MENTION} /continue", channel_id=ch, thread_ts=ts)

    # Bare /continue: zero micro-LLM cost, turn continues into the next stages
    assert res is None
    assert llm_calls == []
    assert ctx.resumed_from_stop is True
    assert ctx.agent_key == "agent-10001"  # interrupted in-flight speaker resumes first
    assert ctx.prompt == "Discuss the AI maturity assessment"
    assert ctx.raw_text_cleaned == "Discuss the AI maturity assessment"
    assert ctx.was_explicit_target is False
    assert ctx.file_context is not None
    assert ctx.file_context["file_name"] == "01_AI_Maturity_Assessment.pdf"
    assert ctx.file_context["authorized_agents"] == {"agent-10001"}
    assert isinstance(ctx.file_context["authorized_agents"], set)
    assert ctx.thread_language  # populated on the resume bypass

    # Live thread state restored atomically by restore_stop_snapshot
    assert thread_state_manager.is_stopped(ch, ts) is False
    assert thread_state_manager.is_discussion_active(ch, ts) is True
    assert thread_state_manager.get_stop_snapshot(ch, ts) is None
    assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10003", "agent-10007"]
    assert thread_state_manager.get_rounds(ch, ts) == 2
    assert thread_state_manager.get_round_sequence(ch, ts) == ["agent-10001", "agent-10003"]
    assert thread_state_manager.get_active_prompt(ch, ts) == "Discuss the AI maturity assessment"
    fc = thread_state_manager.get_file_context(ch, ts)
    assert fc is not None and fc["authorized_agents"] == {"agent-10001"}
    assert thread_state_manager.get_history_limit(ch, ts) == {"limit": 5, "prior_cutoff_index": 2}
    assert thread_state_manager.get_skill_priority_tiers(ch, ts) == [["agent-10003"], ["agent-10007"]]

    # RoundEvidenceStore + thread skill grants survived the user /stop and are visible on resume
    round_evidence = thread_state_manager.get_round_evidence(ch, ts)
    assert len(round_evidence) == 1 and round_evidence[0].result == "Extracted PDF text ..."
    assert ThreadSkillsManager().get_active_skills(ch, ts) == ["document_reader"]

    # User-facing resume notice posted
    assert any("Resuming Discussion" in t for t in _posted_texts(post_mock))

    # ContextPrepStage: trailing /continue trigger stripped, restored history limit preserved
    # (NOT cleared), restored queue picked up, evidence injected into the LLM messages.
    ctx.agent_cfg = {"username": "Visionary", "skills": [], "model": "test-model"}
    halt = await pipeline.context_prep_stage.stage_prepare_context(ctx)
    assert halt is None
    assert ctx.remaining == ["agent-10003", "agent-10007"]
    assert thread_state_manager.get_history_limit(ch, ts) == {"limit": 5, "prior_cutoff_index": 2}
    assert len(ctx.effective_history) == 2  # the two pre-/continue messages only
    assert all("/continue" not in str(m.get("content", "")) for m in ctx.effective_history)
    assert ctx.shared_round_evidence and "Extracted PDF text" in ctx.shared_round_evidence
    assert any("<shared_round_evidence>" in str(m.get("content", "")) for m in ctx.messages)


@pytest.mark.anyio
async def test_e2e_resume_alias_with_continuation_guidance():
    """6.1 item 4: /resume works as an alias and trailing guidance is appended to the
    restored active_prompt as [User Continuation Guidance] (mentions stripped)."""
    ch, ts = PCH, "1794900100.000002"
    _seed_pipeline_discussion(ch, ts)
    thread_state_manager.request_stop(ch, ts)

    pipeline, _post_mock = _make_pipeline()
    ctx, res, llm_calls = await _run_validation(
        pipeline, f"{BOT_MENTION} /resume focus on security", channel_id=ch, thread_ts=ts
    )
    assert res is None
    assert llm_calls == [f"{BOT_MENTION} focus on security"]  # guidance triggers exactly one micro-LLM pass
    assert ctx.resumed_from_stop is True
    assert ctx.agent_key == "agent-10001"
    expected_prompt = "Discuss the AI maturity assessment\n\n[User Continuation Guidance]: focus on security"
    assert ctx.prompt == expected_prompt
    assert thread_state_manager.get_active_prompt(ch, ts) == expected_prompt
    assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10003", "agent-10007"]
    assert thread_state_manager.get_stop_snapshot(ch, ts) is None


@pytest.mark.anyio
async def test_e2e_grant_between_stop_and_resume_preserves_snapshot():
    """6.1 item 4: a command-only /grant_skill_for_all executed BETWEEN /stop and /resume halts
    its own turn but must NOT discard the stop_snapshot; the later /resume still works and the
    newly granted thread skill is active on resume."""
    from core.config import set_admin_slack_user_ids_override

    ch, ts = PCH, "1794900100.000003"
    _seed_pipeline_discussion(ch, ts)
    thread_state_manager.request_stop(ch, ts)
    assert thread_state_manager.get_stop_snapshot(ch, ts) is not None

    set_admin_slack_user_ids_override("U_ADMIN")
    try:
        pipeline, post_mock = _make_pipeline()
        _ctx_g, res_grant, _ = await _run_validation(
            pipeline, "/grant_skill_for_all document_reader", channel_id=ch, thread_ts=ts, user_id="U_ADMIN"
        )
        assert res_grant is not None and res_grant.get("halted") is True
        assert res_grant.get("action") == "grant_skill_for_all"
        assert any("Thread-Global Skills Granted" in t for t in _posted_texts(post_mock))
        # Invariant 5: intervening command-only directive preserved the snapshot
        assert thread_state_manager.get_stop_snapshot(ch, ts) is not None
        assert ThreadSkillsManager().get_active_skills(ch, ts) == ["document_reader"]

        ctx, res, _ = await _run_validation(pipeline, f"{BOT_MENTION} /continue", channel_id=ch, thread_ts=ts, user_id="U_ADMIN")
        assert res is None
        assert ctx.resumed_from_stop is True
        assert ctx.agent_key == "agent-10001"
        assert thread_state_manager.get_stop_snapshot(ch, ts) is None
        assert ThreadSkillsManager().get_active_skills(ch, ts) == ["document_reader"]
    finally:
        set_admin_slack_user_ids_override(None)


@pytest.mark.anyio
async def test_e2e_combined_grant_and_resume_in_one_message():
    """6.1 item 4: `/grant_skill_for_all document_reader /resume` in ONE message grants the
    skill and resumes in the same turn without halting early on the grant."""
    from core.config import set_admin_slack_user_ids_override

    ch, ts = PCH, "1794900100.000004"
    _seed_pipeline_discussion(ch, ts)
    thread_state_manager.request_stop(ch, ts)
    assert thread_state_manager.get_stop_snapshot(ch, ts) is not None

    set_admin_slack_user_ids_override("U_ADMIN")
    try:
        pipeline, post_mock = _make_pipeline()
        ctx, res, llm_calls = await _run_validation(
            pipeline,
            f"{BOT_MENTION} /grant_skill_for_all document_reader /resume",
            channel_id=ch, thread_ts=ts,
            user_id="U_ADMIN",
        )
        assert res is None  # not halted by the grant guard
        assert llm_calls == []  # bare-exclusive combination skips the micro-LLM
        assert ctx.resumed_from_stop is True
        assert ctx.agent_key == "agent-10001"
        assert ThreadSkillsManager().get_active_skills(ch, ts) == ["document_reader"]
        assert thread_state_manager.get_stop_snapshot(ch, ts) is None
        assert thread_state_manager.is_stopped(ch, ts) is False
        texts = _posted_texts(post_mock)
        assert any("Thread-Global Skills Granted" in t for t in texts)
        assert any("Resuming Discussion" in t for t in texts)
    finally:
        set_admin_slack_user_ids_override(None)


# --- 6.1 item 5: pivot to a new prompt discards stop_snapshot (negative/boundary) ---


@pytest.mark.anyio
async def test_pivot_to_new_prompt_discards_snapshot_and_later_resume_halts():
    """After /stop, a normal non-resume prompt clears stop_snapshot (no stale queue/rounds/
    file context leak into the new topic), and a subsequent /resume halts with
    reason='no_stop_snapshot' and a 'Nothing to Resume' notice."""
    ch, ts = PCH, "1794900100.000005"
    _seed_pipeline_discussion(ch, ts)
    thread_state_manager.set_language(ch, ts, "English")
    thread_state_manager.request_stop(ch, ts)
    assert thread_state_manager.get_stop_snapshot(ch, ts) is not None

    pipeline, post_mock = _make_pipeline()
    # Plan 305: per-turn language evaluation runs on every substantive human prompt — provide
    # detected_language from the intent extractor stub so no fallback LLM call is attempted.
    ctx, res, _ = await _run_validation(
        pipeline,
        f"{BOT_MENTION} Let's discuss pricing instead",
        channel_id=ch,
        thread_ts=ts,
        intent=ExtractedIntent(detected_language="English"),
    )
    assert res is None  # normal new-prompt turn proceeds
    assert getattr(ctx, "resumed_from_stop", False) is False
    assert thread_state_manager.get_stop_snapshot(ch, ts) is None  # pivot discarded it
    assert thread_state_manager.get_active_prompt(ch, ts).endswith("Let's discuss pricing instead")

    post_mock.reset_mock()
    _ctx2, res2, _ = await _run_validation(pipeline, f"{BOT_MENTION} /resume", channel_id=ch, thread_ts=ts)
    assert res2 is not None
    assert res2.get("ok") is True
    assert res2.get("halted") is True
    assert res2.get("action") == "continue_discussion"
    assert res2.get("reason") == "no_stop_snapshot"
    assert any("Nothing to Resume" in t for t in _posted_texts(post_mock))


# --- 6.1 item 6: edge / boundary cases ---


@pytest.mark.anyio
async def test_resume_without_snapshot_halts_with_nothing_to_resume():
    """Boundary: /continue on a thread with no stop_snapshot halts cleanly with a
    'Nothing to Resume' notice (reason no_stop_snapshot), never raising."""
    ch, ts = PCH, "1794900100.000006"
    pipeline, post_mock = _make_pipeline()
    ctx, res, _ = await _run_validation(pipeline, f"{BOT_MENTION} /continue", channel_id=ch, thread_ts=ts)
    assert res is not None
    assert res.get("ok") is True
    assert res.get("halted") is True
    assert res.get("action") == "continue_discussion"
    assert res.get("reason") == "no_stop_snapshot"
    assert any("Nothing to Resume" in t for t in _posted_texts(post_mock))
    assert getattr(ctx, "resumed_from_stop", False) is False


@pytest.mark.anyio
async def test_resume_with_all_remaining_agents_excluded_halts():
    """Boundary: /resume when every agent left in the stopped queue has since been /exclude d
    halts with reason='all_agents_excluded', posts 'Cannot Resume', and clears the snapshot."""
    ch, ts = PCH, "1794900100.000007"
    _seed_pipeline_discussion(ch, ts, in_flight="agent-10001", remaining=["agent-10003", "agent-10007"], rounds=2)
    thread_state_manager.request_stop(ch, ts)
    snapshot = thread_state_manager.get_stop_snapshot(ch, ts)
    assert snapshot is not None
    thread_state_manager.set_excluded_agents(ch, ts, list(snapshot["remaining_agents"]))

    pipeline, post_mock = _make_pipeline()
    ctx, res, _ = await _run_validation(pipeline, f"{BOT_MENTION} /continue", channel_id=ch, thread_ts=ts)
    assert res is not None
    assert res.get("halted") is True
    assert res.get("action") == "continue_discussion"
    assert res.get("reason") == "all_agents_excluded"
    assert any("Cannot Resume" in t for t in _posted_texts(post_mock))
    assert getattr(ctx, "resumed_from_stop", False) is False
    # Snapshot discarded; the /continue message itself cleared the stop flag (clear_stop runs
    # for every non-stop human message), so the thread is no longer marked stopped.
    assert thread_state_manager.get_stop_snapshot(ch, ts) is None
    assert thread_state_manager.is_stopped(ch, ts) is False


@pytest.mark.anyio
async def test_resume_multi_round_wraparound_restarts_round_sequence():
    """Boundary: stopping after the last speaker with rounds=2 stores an empty queue;
    /continue wraps around to the snapshotted round_sequence with rounds decremented to 1."""
    ch, ts = PCH, "1794900100.000008"
    _seed_pipeline_discussion(ch, ts, in_flight=None, remaining=[], rounds=2)
    thread_state_manager.request_stop(ch, ts)
    snapshot = thread_state_manager.get_stop_snapshot(ch, ts)
    assert snapshot is not None
    assert snapshot["remaining_agents"] == []
    assert snapshot["rounds"] == 2
    assert snapshot["round_sequence"] == ["agent-10001", "agent-10003"]

    pipeline, _post_mock = _make_pipeline()
    ctx, res, _ = await _run_validation(pipeline, f"{BOT_MENTION} /continue", channel_id=ch, thread_ts=ts)
    assert res is None
    assert ctx.resumed_from_stop is True
    assert ctx.agent_key == "agent-10001"  # first speaker of the wrapped round
    assert thread_state_manager.get_rounds(ch, ts) == 1
    assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10003"]
    assert thread_state_manager.get_stop_snapshot(ch, ts) is None


@pytest.mark.anyio
async def test_continue_while_discussion_active_does_not_interrupt():
    """6.1 item 6: a /resume webhook arriving while a discussion is already active must NOT
    interrupt the running task — events.py records the watermark, schedules a
    'Discussion Already Active' system notice, returns HTTP 200, and dispatches nothing."""
    import hashlib
    import hmac as hmac_mod
    import json as _json
    import os

    from adapters.slack.events import handle_slack_events, reset_thread_ingress_locks
    from core.database import get_db_transaction
    from starlette.requests import Request

    ch, ts = "C_EVT293", "1794900200.000001"
    secret = "test-signing-secret-plan-293"
    old_secret = os.environ.get("SLACK_SIGNING_SECRET")
    os.environ["SLACK_SIGNING_SECRET"] = secret

    dispatched: list = []
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10003", "agent-10007"])
    thread_state_manager.set_rounds(ch, ts, 2)
    assert thread_state_manager.is_discussion_active(ch, ts) is True
    assert thread_state_manager.is_stopped(ch, ts) is False
    thread_state_manager.configure_task_dispatcher(lambda cid, tts, coro: dispatched.append(coro))
    reset_thread_ingress_locks()

    def _req(payload: dict):
        body = _json.dumps(payload).encode("utf-8")
        timestamp = str(int(time.time()))
        sig = "v0=" + hmac_mod.new(secret.encode("utf-8"), f"v0:{timestamp}:".encode("utf-8") + body, hashlib.sha256).hexdigest()
        req = MagicMock(spec=Request)
        req.body = AsyncMock(return_value=body)
        req.json = AsyncMock(return_value=payload)
        req.headers = {"x-slack-request-timestamp": timestamp, "x-slack-signature": sig}
        req.client = None
        return req

    def _payload(text: str, event_ts: str, event_id: str) -> dict:
        return {
            "type": "event_callback",
            "event_id": event_id,
            "event": {
                "type": "app_mention",
                "user": "U_USER",
                "channel": ch,
                "ts": event_ts,
                "thread_ts": ts,
                "text": text,
            },
            "authorizations": [{"user_id": "U_BOT"}],
        }

    try:
        background = MagicMock()
        resp = await handle_slack_events(_req(_payload("<@U_BOT> /resume", "100.5", "Ev_293A")), background)
        assert resp.status_code == 200
        assert dispatched == []  # no new discussion task dispatched
        assert thread_state_manager.is_stopped(ch, ts) is False  # active discussion NOT interrupted
        assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10003", "agent-10007"]
        assert thread_state_manager.get_rounds(ch, ts) == 2
        # Event watermark recorded and the already-active notice scheduled as a background task
        assert thread_state_manager.get_last_user_event_ts(ch, ts) == 100.5
        assert background.add_task.called
        notice = background.add_task.call_args
        assert notice.args[0] is not None
        assert notice.kwargs.get("channel_id") == ch
        assert notice.kwargs.get("thread_ts") == ts
        assert "Discussion Already Active" in notice.kwargs.get("text", "")
    finally:
        thread_state_manager.reset_task_dispatcher()
        reset_thread_ingress_locks()
        if old_secret is None:
            os.environ.pop("SLACK_SIGNING_SECRET", None)
        else:
            os.environ["SLACK_SIGNING_SECRET"] = old_secret
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM event_dedup WHERE channel_id = ?;", (ch,))
        thread_state_manager.cleanup_thread(ch, ts)


# ==============================================================================
# Plan 295 Phase 2 — T-2.1 (DEEP-222): final-speaker /continue resume must persist
# "[]" (not NULL) and force termination instead of re-running the panel.
# ==============================================================================


@pytest.mark.anyio
async def test_da2_t21_final_speaker_resume_persists_empty_queue_and_forces_termination():
    """Positive: stop_snapshot with a single remaining agent + /continue persists
    remaining_agents == "[]" (key present, NOT NULL), get_remaining_agents(default=...) returns
    [] instead of the default panel, ContextPrepStage sets force_termination=True, and
    DiscussionLoop.run terminates cleanly without re-running the panel."""
    from conftest import async_noop_sleep
    from orchestration.discussion_loop import DiscussionLoop
    from services.slack import configure_fetch_thread_history

    ch, ts = "C_DEEP222", "1794900200.000001"
    # Final speaker agent-10007 was in flight when /stop landed; nothing else remains.
    _seed_pipeline_discussion(ch, ts, in_flight="agent-10007", remaining=[], rounds=1)
    thread_state_manager.request_stop(ch, ts)
    snapshot = thread_state_manager.get_stop_snapshot(ch, ts)
    assert snapshot is not None
    assert snapshot["remaining_agents"] == ["agent-10007"]

    pipeline, _post_mock = _make_pipeline()
    ctx, res, _llm = await _run_validation(pipeline, f"{BOT_MENTION} /continue", channel_id=ch, thread_ts=ts)
    assert res is None
    assert ctx.resumed_from_stop is True
    assert ctx.agent_key == "agent-10007"

    # DEEP-222 core invariant: the empty queue is persisted as "[]" with the key present —
    # SQL NULL would make ContextPrepStage fall back to get_initial_agents() (panel re-run).
    assert thread_state_manager.has_remaining_agents_key(ch, ts) is True
    with get_connection() as conn:
        raw = conn.execute(
            "SELECT remaining_agents FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
            (ch, ts),
        ).fetchone()["remaining_agents"]
    assert raw == "[]"
    # The default fallback must NOT kick in anymore
    assert thread_state_manager.get_remaining_agents(ch, ts, default=["agent-10001", "agent-10003"]) == []

    # ContextPrepStage: resumed final speaker with an empty queue forces termination
    ctx.agent_cfg = {"username": "Scribe", "skills": [], "model": "test-model"}
    halt = await pipeline.context_prep_stage.stage_prepare_context(ctx)
    assert halt is None
    assert ctx.remaining == []
    assert ctx.force_termination is True

    # DiscussionLoop.run resumes from the final speaker's turn and terminates cleanly —
    # post_record marks the turn is_completed because force_termination is True, so the
    # loop never re-runs the panel.
    executed: list[str] = []

    async def fake_exec(**kwargs):
        executed.append(str(kwargs.get("target_agent_override")))
        return {"ok": True, "agent_key": "x", "final_text": "must not run", "is_completed": True}

    configure_fetch_thread_history(AsyncMock(return_value=[]))
    turn_res = {
        "ok": True,
        "final_text": "Final word from agent-10007",
        "agent_key": "agent-10007",
        "username": "agent-10007",
        "resumed_from_stop": True,
        # post_record sets is_completed from ctx.force_termination (asserted True above)
        "is_completed": True,
    }
    loop = DiscussionLoop(turn_executor=fake_exec, sleep_fn=async_noop_sleep)
    out = await loop.run(channel_id=ch, thread_ts=ts, initial_turn_res=turn_res, user_id="U_USER")
    assert out.get("agent_key") == "agent-10007"
    assert executed == []  # zero additional speakers — the panel is NOT re-run
    thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_da2_t21_multi_round_final_speaker_does_not_force_termination():
    """Boundary: with rounds=2 and one remaining agent in Round 1, resuming via /continue keeps
    ctx.force_termination False (active_rounds > 1) so the loop transitions cleanly into
    Round 2 instead of terminating early."""
    ch, ts = "C_DEEP222_MR", "1794900200.000002"
    _seed_pipeline_discussion(ch, ts, in_flight="agent-10007", remaining=[], rounds=2)
    thread_state_manager.request_stop(ch, ts)
    snapshot = thread_state_manager.get_stop_snapshot(ch, ts)
    assert snapshot is not None
    assert snapshot["rounds"] == 2

    pipeline, _post_mock = _make_pipeline()
    ctx, res, _llm = await _run_validation(pipeline, f"{BOT_MENTION} /continue", channel_id=ch, thread_ts=ts)
    assert res is None
    assert ctx.agent_key == "agent-10007"
    assert thread_state_manager.get_rounds(ch, ts) == 2
    assert thread_state_manager.has_remaining_agents_key(ch, ts) is True
    assert thread_state_manager.get_remaining_agents(ch, ts) == []

    ctx.agent_cfg = {"username": "Scribe", "skills": [], "model": "test-model"}
    halt = await pipeline.context_prep_stage.stage_prepare_context(ctx)
    assert halt is None
    assert ctx.remaining == []
    # active_rounds == 2 -> the resumed_from_stop clause is gated by `active_rounds <= 1`
    assert ctx.force_termination is False
    thread_state_manager.cleanup_thread(ch, ts)


# ==============================================================================
# DEEP-227 (T-3.1): workflow directives clear stop_snapshot; newer /rounds wins
# on /continue; stopped snapshots exempt from 1h eviction.
# ==============================================================================

def _t31_ctx(ch: str, ts: str):
    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts, "user_id": "U_ADMIN"})()
    ctx.thread_state_manager = None  # fall back to the real global manager
    ctx.raw_text_cleaned = ""
    ctx.actions = []
    ctx.modifiers = None
    return ctx


def _t31_seed_stopped(ch: str, ts: str) -> None:
    _seed_active_discussion(ch, ts)
    thread_state_manager.request_stop(ch, ts)
    assert thread_state_manager.get_stop_snapshot(ch, ts) is not None


async def _t31_run_action(action_run, ctx, params):
    posted: list[str] = []

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    configure_post_system_message(_fake_post)
    try:
        result = await action_run(ctx, params)
    finally:
        reset_post_system_message()
    return result, posted


@pytest.mark.anyio
async def test_da227_select_workflow_off_clears_stop_snapshot():
    ch, ts = PCH, "1794900201.000001"
    _t31_seed_stopped(ch, ts)
    result, _ = await _t31_run_action(select_workflow_run, _t31_ctx(ch, ts), {"workflow": "off"})
    assert result["ok"] is True
    assert thread_state_manager.get_stop_snapshot(ch, ts) is None


@pytest.mark.anyio
async def test_da227_select_workflow_preset_clears_stop_snapshot():
    ch, ts = PCH, "1794900201.000002"
    _t31_seed_stopped(ch, ts)
    result, _ = await _t31_run_action(select_workflow_run, _t31_ctx(ch, ts), {"workflow": "quick_tech_triage"})
    assert result["ok"] is True
    assert thread_state_manager.get_stop_snapshot(ch, ts) is None


@pytest.mark.anyio
async def test_da227_revoke_constraint_workflow_clears_stop_snapshot():
    ch, ts = PCH, "1794900201.000003"
    _t31_seed_stopped(ch, ts)
    result, _ = await _t31_run_action(revoke_run, _t31_ctx(ch, ts), {"target": "workflow"})
    assert result["ok"] is True
    assert thread_state_manager.get_stop_snapshot(ch, ts) is None


@pytest.mark.anyio
async def test_da227_create_workflow_fixed_clears_stop_snapshot():
    ch, ts = PCH, "1794900201.000004"
    _t31_seed_stopped(ch, ts)
    wf_def = {
        "name": "T31 Test Flow",
        "raw_agents": [
            {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
            {"raw": "Sceptic", "clean": "Sceptic", "bracketed": False, "is_slack_token": False},
        ],
        "parse_error": None,
    }
    ctx = _t31_ctx(ch, ts)
    ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
    result, _ = await _t31_run_action(create_workflow_fixed_run, ctx, {"workflow_def": wf_def})
    assert result["ok"] is True
    assert thread_state_manager.get_stop_snapshot(ch, ts) is None


@pytest.mark.anyio
async def test_da227_workflow_mutation_then_continue_reports_nothing_to_resume():
    """After a workflow directive clears the snapshot, /continue must report Nothing to Resume."""
    ch, ts = PCH, "1794900201.000005"
    _t31_seed_stopped(ch, ts)
    await _t31_run_action(select_workflow_run, _t31_ctx(ch, ts), {"workflow": "off"})
    assert thread_state_manager.get_stop_snapshot(ch, ts) is None

    pipeline, post_mock = _make_pipeline()
    ctx, res, _ = await _run_validation(pipeline, f"{BOT_MENTION} /continue", channel_id=ch, thread_ts=ts)
    assert res is not None and res.get("halted") is True
    assert res.get("reason") == "no_stop_snapshot"
    assert any("Nothing to Resume" in t for t in _posted_texts(post_mock))


@pytest.mark.anyio
async def test_da227_continue_honors_newer_rounds_in_same_message():
    """R3-1 positive: /stop then "/rounds 3 /continue" in ONE message does NOT halt on the
    rounds action — it resumes immediately (resumed_from_stop=True, res=None) with rounds == 3."""
    ch, ts = PCH, "1794900202.000001"
    _seed_pipeline_discussion(ch, ts, in_flight="agent-10001", remaining=["agent-10003", "agent-10007"], rounds=2)
    thread_state_manager.request_stop(ch, ts)
    assert thread_state_manager.get_rounds(ch, ts) == 0  # zeroed at stop time
    assert thread_state_manager.get_stop_snapshot(ch, ts)["rounds"] == 2

    pipeline, _post = _make_pipeline()
    ctx, res, _llm = await _run_validation(
        pipeline, f"{BOT_MENTION} /rounds 3 /continue", channel_id=ch, thread_ts=ts
    )
    assert res is None  # resumed into the next stages (NOT halted on the rounds action)
    assert getattr(ctx, "resumed_from_stop", False) is True  # proves the resume path ran
    assert thread_state_manager.get_rounds(ch, ts) == 3  # newer /rounds 3 wins over snapshot's 2
    assert thread_state_manager.get_stop_snapshot(ch, ts) is None


@pytest.mark.anyio
async def test_da227_rounds_then_continue_separately_honors_newer_rounds():
    """R3-1 positive: /stop, then standalone /rounds 3 HALTS (res1 halted, action=="rounds"),
    preserving the stop_snapshot and setting live rounds=3 with a posted confirmation; a later
    /continue then resumes with rounds == 3."""
    ch, ts = PCH, "1794900202.000002"
    _seed_pipeline_discussion(ch, ts, in_flight="agent-10001", remaining=["agent-10003", "agent-10007"], rounds=2)
    thread_state_manager.request_stop(ch, ts)
    assert thread_state_manager.get_stop_snapshot(ch, ts) is not None

    posted: list[str] = []

    async def _cap_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    configure_post_system_message(_cap_post)
    try:
        pipeline, _post = _make_pipeline()
        ctx1, res1, _ = await _run_validation(pipeline, f"{BOT_MENTION} /rounds 3", channel_id=ch, thread_ts=ts)
    finally:
        reset_post_system_message()
    # Standalone /rounds 3 on a stopped thread halts instead of launching a fresh discussion.
    assert res1 is not None and res1.get("halted") is True
    assert res1.get("action") == "rounds"
    assert thread_state_manager.get_rounds(ch, ts) == 3
    # The stop_snapshot is preserved so a later /continue can resume.
    assert thread_state_manager.get_stop_snapshot(ch, ts) is not None
    # A confirmation notice was posted via the system-message channel.
    assert any("Rounds Updated" in t and "/continue" in t for t in posted)

    pipeline, _post = _make_pipeline()
    ctx2, res2, _ = await _run_validation(pipeline, f"{BOT_MENTION} /continue", channel_id=ch, thread_ts=ts)
    assert res2 is None  # resumed into the next stages
    assert getattr(ctx2, "resumed_from_stop", False) is True
    assert thread_state_manager.get_rounds(ch, ts) == 3
    assert thread_state_manager.get_stop_snapshot(ch, ts) is None


@pytest.mark.anyio
async def test_r3_1_rounds_action_halts_on_stopped_thread_but_not_on_live_thread():
    """R3-1 direct unit test of the rounds action run(): on a stopped thread it returns a halted
    result and preserves the snapshot (posting a confirmation); on a live thread it returns None."""
    from skills.builtin.rounds.action import run as rounds_run

    # Positive: stopped thread -> halt, snapshot preserved, rounds persisted, notice posted.
    ch, ts = PCH, "1794900203.000001"
    _t31_seed_stopped(ch, ts)
    ctx = _t31_ctx(ch, ts)
    ctx.actions = [ActionDirective(name="rounds", params={"rounds": 3, "slash_cmd": "/rounds"}, origin="slash")]
    result, posted = await _t31_run_action(rounds_run, ctx, {"rounds": 3, "slash_cmd": "/rounds"})
    assert result is not None and result.get("halted") is True
    assert result.get("action") == "rounds"
    assert thread_state_manager.get_rounds(ch, ts) == 3
    assert thread_state_manager.get_stop_snapshot(ch, ts) is not None
    assert any("Rounds Updated" in t for t in posted)

    # Boundary: live (non-stopped) thread -> no halt, no notice, rounds still persisted.
    ch2, ts2 = PCH, "1794900203.000002"
    _seed_active_discussion(ch2, ts2)
    assert thread_state_manager.get_stop_snapshot(ch2, ts2) is None
    ctx2 = _t31_ctx(ch2, ts2)
    ctx2.actions = [ActionDirective(name="rounds", params={"rounds": 4, "slash_cmd": "/rounds"}, origin="slash")]
    result2, posted2 = await _t31_run_action(rounds_run, ctx2, {"rounds": 4, "slash_cmd": "/rounds"})
    assert result2 is None
    assert thread_state_manager.get_rounds(ch2, ts2) == 4
    assert posted2 == []

    # Boundary: stopped thread but WITH a slash /continue in the same message -> no halt.
    ch3, ts3 = PCH, "1794900203.000003"
    _t31_seed_stopped(ch3, ts3)
    ctx3 = _t31_ctx(ch3, ts3)
    ctx3.actions = [
        ActionDirective(name="rounds", params={"rounds": 5, "slash_cmd": "/rounds"}, origin="slash"),
        ActionDirective(name="continue_discussion", params={}, origin="slash"),
    ]
    result3, posted3 = await _t31_run_action(rounds_run, ctx3, {"rounds": 5, "slash_cmd": "/rounds"})
    assert result3 is None  # does not halt when /continue is present
    assert thread_state_manager.get_rounds(ch3, ts3) == 5
    assert thread_state_manager.get_stop_snapshot(ch3, ts3) is not None
    assert posted3 == []


@pytest.mark.anyio
async def test_r3_1_promptless_first_directive_clears_stop_snapshot_unconditionally():
    """R3-1 negative: a promptless new-turn directive (/first [Visionary]) on a stopped thread
    clears the stop_snapshot unconditionally — the pivot guard is no longer gated on a substantive
    prompt, so stale snapshots cannot leak into the new pivot."""
    ch, ts = PCH, "1794900203.000004"
    _seed_pipeline_discussion(ch, ts, in_flight="agent-10001", remaining=["agent-10003", "agent-10007"], rounds=2)
    thread_state_manager.request_stop(ch, ts)
    assert thread_state_manager.get_stop_snapshot(ch, ts) is not None

    pipeline, _post = _make_pipeline()
    ctx, res, _ = await _run_validation(pipeline, f"{BOT_MENTION} /first [Visionary]", channel_id=ch, thread_ts=ts)
    assert not getattr(ctx, "resumed_from_stop", False)  # this was a new pivot, not a resume
    assert thread_state_manager.get_stop_snapshot(ch, ts) is None  # cleared unconditionally


def test_da227_stopped_snapshot_exempt_from_ttl_eviction_but_retention_prunes():
    """Boundary (Plan 305): a stopped thread's stop_snapshot + thread_sessions row survive
    cleanup_expired_threads(ttl=0) — TTL eviction is RAM-only and never touches SQLite, and a
    bare stop_snapshot no longer grants RAM-eviction exemption — while multi-day retention
    still prunes the persisted row."""
    from services.retention_service import prune_expired_records

    ch, ts = "C_DA227_TTL", "1.0"
    _seed_active_discussion(ch, ts)
    thread_state_manager.request_stop(ch, ts)
    assert thread_state_manager.get_stop_snapshot(ch, ts) is not None
    # Plan 305: is_eviction_protected covers runtime protection only (live task, paused status,
    # active checkpoint, pending HITL) — a bare stop_snapshot no longer exempts RAM eviction.
    assert thread_state_manager.is_eviction_protected(ch, ts) is False

    # Age the DB row beyond the TTL.
    old = time.time() - 7200
    with get_db_transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE thread_sessions SET last_activity = ? WHERE channel_id = ? AND thread_ts = ?",
            (old, ch, ts),
        )

    # 1h TTL cleanup is RAM-only: the SQLite row + stop_snapshot survive untouched.
    thread_state_manager.cleanup_expired_threads(ttl_seconds=0)
    with get_db_transaction() as conn:
        row = conn.execute(
            "SELECT 1 FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?", (ch, ts)
        ).fetchone()
    assert row is not None  # preserved — RAM eviction never deletes SQLite rows
    assert thread_state_manager.get_stop_snapshot(ch, ts) is not None

    # Multi-day retention still prunes it once past retention_thread_sessions_days.
    aged = time.time() - (2 * 86400)
    with get_db_transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE thread_sessions SET last_activity = ? WHERE channel_id = ? AND thread_ts = ?",
            (aged, ch, ts),
        )
    counts = prune_expired_records(retention_thread_sessions_days=1)
    with get_db_transaction() as conn:
        row = conn.execute(
            "SELECT 1 FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?", (ch, ts)
        ).fetchone()
    assert row is None  # pruned by retention
    assert counts.get("thread_sessions", 0) >= 1


# ==============================================================================
# DEEP-228 (T-3.2): mark_agent_in_flight incrementally inside ValidationStage
# before slow Stage-1 file downloads.
# ==============================================================================


@pytest.mark.anyio
async def test_da228_mid_download_stop_captures_in_flight_agent_first():
    """Positive: a /stop arriving while Stage-1 is blocked downloading a file captures the
    active speaker first in the resumable stop_snapshot."""
    import asyncio

    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    ch, ts = PCH, "1794900203.000001"
    thread_state_manager.cleanup_thread(ch, ts)
    thread_state_manager.set_language(ch, ts, "English")
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10003", "agent-10007"])
    thread_state_manager.set_rounds(ch, ts, 1)
    thread_state_manager.set_active_prompt(ch, ts, "analyze the report")
    thread_state_manager.set_initial_prompt(ch, ts, "analyze the report")

    download_started = asyncio.Event()
    release_download = asyncio.Event()

    async def files_fetcher(c, t):
        return [{"name": "report.pdf", "id": "F1", "file_ts": "1", "size": 10, "is_resource_file": False}]

    async def download_file_fn(f):
        download_started.set()
        await release_download.wait()
        return {"ok": True, "content": "pdf text", "file_name": "report.pdf", "size": 10}

    pipeline = TurnPipeline(files_fetcher=files_fetcher, download_file_fn=download_file_fn)
    pipeline.post_system_message_fn = AsyncMock()

    # Plan 305: per-turn language evaluation — pin detected_language via the extractor stub.
    configure_intent_extractor(_counting_extractor([], intent=ExtractedIntent(detected_language="English")))
    try:
        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/[Visionary] /read-file report.pdf summarize", user_id="U_USER")
        ctx.my_generation = thread_state_manager.get_generation(ch, ts)
        stage_task = asyncio.create_task(pipeline.validation_stage.stage_validate_and_parse(ctx))
        await asyncio.wait_for(download_started.wait(), timeout=5.0)
        # agent_key was assigned (and marked in-flight) before the blocking download
        assert ctx.agent_key == "agent-10001"
        # /stop arrives mid-download
        await thread_state_manager.request_stop_async(ch, ts)
        snapshot = thread_state_manager.get_stop_snapshot(ch, ts)
        assert snapshot is not None
        assert snapshot["remaining_agents"][0] == "agent-10001"  # interrupted speaker first
        release_download.set()
        await asyncio.wait_for(stage_task, timeout=5.0)
    finally:
        reset_intent_extractor()


def _wire_real_pipeline_run(ch: str, ts: str, posted: list, inflight_during_llm: list | None = None) -> None:
    """Plan 299 (T-4.3): DI-wires everything needed to drive a REAL TurnPipeline.run from
    this unit file — deterministic LLM completion, agent/system post capture, empty thread
    history, disabled InternalRevisor, no-op guardrail checker and token recorder. When
    `inflight_during_llm` is provided, the in-flight set is sampled inside the LLM call so
    mid-turn duplicate markers are observable. Reset via _reset_real_pipeline_run()."""
    from agents.usage_agent import configure_record_thread_tokens
    from conftest import make_mock_acompletion
    from core.config import set_internal_revisor_enabled_override
    from core.llm_utils import configure_llm_completion_fn
    from orchestration.agent_router import configure_guardrail_checker
    from services.slack.messages import configure_fetch_thread_history, configure_post_agent_response

    async def _post_agent(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
        posted.append({"username": username, "text": text})
        return {"ok": True, "ts": f"9000.{len(posted)}"}

    def _llm_handler(*args, **kwargs):
        if inflight_during_llm is not None:
            inflight_during_llm.append(list(thread_state_manager.get_in_flight_agents(ch, ts)))
        m = MagicMock()
        m.message.content = "Analysis complete."
        m.message.tool_calls = None
        return MagicMock(choices=[m], usage=MagicMock(prompt_tokens=10, completion_tokens=5))

    configure_post_agent_response(_post_agent)
    configure_post_system_message(AsyncMock(return_value={"ok": True}))
    configure_fetch_thread_history(AsyncMock(return_value=[]))
    configure_guardrail_checker(AsyncMock(return_value=False))
    configure_record_thread_tokens(MagicMock())
    set_internal_revisor_enabled_override(False)
    configure_llm_completion_fn(make_mock_acompletion(_llm_handler))


def _reset_real_pipeline_run() -> None:
    """Resets every DI hook installed by _wire_real_pipeline_run (conftest teardown also
    resets these, but explicit reset keeps the test self-contained)."""
    from agents.usage_agent import reset_record_thread_tokens
    from core.config import set_internal_revisor_enabled_override
    from core.llm_utils import reset_llm_completion_fn
    from orchestration.agent_router import reset_guardrail_checker
    from services.slack.messages import reset_fetch_thread_history, reset_post_agent_response

    reset_llm_completion_fn()
    reset_post_agent_response()
    reset_fetch_thread_history()
    reset_post_system_message()
    reset_guardrail_checker()
    reset_record_thread_tokens()
    set_internal_revisor_enabled_override(None)


@pytest.mark.anyio
async def test_da228_normal_turn_leaves_no_duplicate_in_flight_entries():
    """Plan 299 (T-4.3): drive the REAL TurnPipeline.run for a normal completion and verify
    the in-flight set holds the agent exactly once mid-turn (no duplicate markers) and is
    EMPTY afterward via _run_in_scope's post-record clear + finally: safety net. Previously
    this only drove the isolated ValidationStage, never the pipeline's own cleanup paths."""
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    ch, ts = PCH, "1794900203.000002"
    thread_state_manager.cleanup_thread(ch, ts)
    thread_state_manager.set_language(ch, ts, "English")

    posted: list = []
    inflight_during_llm: list = []
    _wire_real_pipeline_run(ch, ts, posted, inflight_during_llm)
    # Plan 305: per-turn language evaluation — pin detected_language via the extractor stub.
    configure_intent_extractor(_counting_extractor([], intent=ExtractedIntent(detected_language="English")))
    try:
        pipeline = TurnPipeline(
            files_fetcher=AsyncMock(return_value=[]),
            history_fetcher=AsyncMock(return_value=[]),
        )
        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/[Visionary] hello", user_id="U_USER")
        ctx.my_generation = thread_state_manager.get_generation(ch, ts)
        res = await pipeline.run(ctx)

        # The turn really ran end-to-end (reached the LLM and posted), so the cleanup
        # assertions below exercise the real post-record + finally paths, not a no-op.
        assert isinstance(res, dict) and res.get("ok") is True
        assert posted, "the agent turn never posted — pipeline run did not reach post_record"
        assert inflight_during_llm, "the LLM never ran — mid-turn probe never fired"
        # Mid-turn: the agent is marked in-flight EXACTLY ONCE (no duplicate markers).
        for snapshot in inflight_during_llm:
            assert snapshot == ["agent-10001"], f"duplicate/missing in-flight marker mid-turn: {snapshot}"
        # After the turn completes, _run_in_scope cleared the marker -> empty.
        assert thread_state_manager.get_in_flight_agents(ch, ts) == []
    finally:
        reset_intent_extractor()
        _reset_real_pipeline_run()
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_t43_stage1_download_exception_clears_in_flight_via_pipeline_finally():
    """Plan 299 (T-4.3) negative: when Stage-1 file download raises inside a REAL
    TurnPipeline.run, the exception is delegated to handle_error and _run_in_scope's finally:
    block still clears the in-flight marker — no leaked in-flight entry after the failed
    turn (previously untested; only the isolated ValidationStage was exercised)."""
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    ch, ts = PCH, "1794900203.000003"
    thread_state_manager.cleanup_thread(ch, ts)
    thread_state_manager.set_language(ch, ts, "English")

    async def files_fetcher(c, t):
        return [{"name": "report.pdf", "id": "F1", "file_ts": "1", "size": 10, "is_resource_file": False}]

    async def failing_download(f):
        raise RuntimeError("simulated Stage-1 download failure")

    posted: list = []
    _wire_real_pipeline_run(ch, ts, posted)
    # Plan 305: per-turn language evaluation — pin detected_language via the extractor stub.
    configure_intent_extractor(_counting_extractor([], intent=ExtractedIntent(detected_language="English")))
    try:
        pipeline = TurnPipeline(files_fetcher=files_fetcher, download_file_fn=failing_download)
        ctx = TurnContext(
            channel_id=ch,
            thread_ts=ts,
            raw_text="/[Visionary] /read-file report.pdf summarize",
            user_id="U_USER",
        )
        ctx.my_generation = thread_state_manager.get_generation(ch, ts)
        # Must not propagate: _run_in_scope delegates stage exceptions to handle_error.
        res = await pipeline.run(ctx)
        assert isinstance(res, dict)
        # The finally: block cleared the in-flight marker despite the Stage-1 exception.
        assert thread_state_manager.get_in_flight_agents(ch, ts) == []
    finally:
        reset_intent_extractor()
        _reset_real_pipeline_run()
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_t25_stopped_rounds_directive_keeps_completed_status_and_retention_prunable():
    """Plan 299 (T-2.5) positive: /stop then /rounds 3 must leave thread_sessions.status ==
    'completed' (pre-fix it flipped back to 'active', making the abandoned thread permanently
    immune to retention pruning). The 1h TTL cleanup still preserves the resumable snapshot,
    while multi-day retention pruning past retention_thread_sessions_days deletes it cleanly."""
    from core.config import set_admin_slack_user_ids_override
    from services.retention_service import prune_expired_records

    ch, ts = "C_T25_ROUNDS_STATUS", "1794900200.000001"
    set_admin_slack_user_ids_override({"U_ADMIN"})
    try:
        _seed_pipeline_discussion(ch, ts, in_flight="agent-10001", remaining=["agent-10003"], rounds=2)
        thread_state_manager.request_stop(ch, ts)
        assert thread_state_manager.get_stop_snapshot(ch, ts) is not None

        pipeline, _post_mock = _make_pipeline()
        _ctx, res, _llm_calls = await _run_validation(
            pipeline, f"{BOT_MENTION} /rounds 3", channel_id=ch, thread_ts=ts, user_id="U_ADMIN"
        )
        assert res is not None and res.get("halted") is True
        assert thread_state_manager.get_rounds(ch, ts) == 3
        assert thread_state_manager.get_stop_snapshot(ch, ts) is not None  # snapshot survives

        with get_connection() as conn:
            row = conn.execute(
                "SELECT status, rounds, stop_snapshot FROM thread_sessions "
                "WHERE channel_id = ? AND thread_ts = ?",
                (ch, ts),
            ).fetchone()
        assert row is not None
        assert row["status"] == "completed", "post-stop /rounds must not flip status back to 'active'"
        assert row["rounds"] == 3
        assert row["stop_snapshot"] is not None

        # 1h TTL cleanup still preserves the stopped thread (stop_snapshot IS NOT NULL exempt).
        thread_state_manager.cleanup_expired_threads(ttl_seconds=0)
        assert thread_state_manager.get_stop_snapshot(ch, ts) is not None
        with get_connection() as conn:
            row = conn.execute(
                "SELECT status FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
                (ch, ts),
            ).fetchone()
        assert row is not None

        # Multi-day retention pruning past retention_thread_sessions_days deletes it cleanly.
        with get_db_transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE thread_sessions SET last_activity = ? WHERE channel_id = ? AND thread_ts = ?",
                (time.time() - 10 * 86400.0, ch, ts),
            )
        pruned = prune_expired_records(retention_thread_sessions_days=1)
        assert pruned.get("thread_sessions", 0) >= 1
        with get_connection() as conn:
            row = conn.execute(
                "SELECT status FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
                (ch, ts),
            ).fetchone()
        assert row is None, "aged stopped thread must be pruned by multi-day retention"
    finally:
        set_admin_slack_user_ids_override(None)
        thread_state_manager.cleanup_thread(ch, ts)


def test_t25_check_capacity_bounded_with_stopped_threads():
    """Plan 299 (T-2.5) boundary: with max_tracked_threads=5, eight stopped threads holding
    resumable stop_snapshots plus a 9th touch must keep len(thread_last_activity) <= 5 while
    all eight SQLite rows + stop_snapshots remain fully intact and resumable via /continue
    (pre-fix the protected stopped threads pinned the in-memory registry unboundedly)."""
    keys = [(f"C_T25_CAP_{i}", f"1794900300.{i:04d}") for i in range(8)]
    extra = ("C_T25_CAP_9", "1794900300.0009")
    thread_state_manager.configure_capacity(max_tracked_threads=5)
    try:
        for ch, ts in keys:
            _seed_active_discussion(ch, ts, in_flight="agent-10001", remaining=["agent-10003"], rounds=2)
            thread_state_manager.request_stop(ch, ts)
            assert thread_state_manager.get_stop_snapshot(ch, ts) is not None

        # 9th distinct thread touch pushes the registry over capacity.
        thread_state_manager.set_remaining_agents(extra[0], extra[1], ["agent-10001"])

        assert len(thread_state_manager.thread_last_activity) <= 5

        # Every stopped thread keeps its SQLite row + resumable snapshot fully intact.
        for ch, ts in keys:
            snap = thread_state_manager.get_stop_snapshot(ch, ts)
            assert snap is not None, f"stop_snapshot lost for {ch}:{ts}"
            with get_connection() as conn:
                row = conn.execute(
                    "SELECT status, stop_snapshot FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
                    (ch, ts),
                ).fetchone()
            assert row is not None and row["stop_snapshot"] is not None

        # A thread evicted from the in-memory registry is still resumable via /continue.
        ch0, ts0 = keys[0]
        snap0 = thread_state_manager.get_stop_snapshot(ch0, ts0)
        assert snap0 is not None
        first_agent, remaining_after = thread_state_manager.restore_stop_snapshot(
            ch0,
            ts0,
            snapshot=snap0,
            resume_remaining=list(snap0["remaining_agents"]),
            restored_prompt=snap0.get("active_prompt") or "Discuss the AI maturity assessment",
            restored_rounds=int(snap0.get("rounds", 0) or 0),
        )
        assert first_agent == "agent-10001"
        assert thread_state_manager.get_stop_snapshot(ch0, ts0) is None
    finally:
        thread_state_manager.reset_capacity()
        for ch, ts in keys + [extra]:
            thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_t25_combined_rounds_and_max_words_on_stopped_thread():
    """Plan 299 (T-2.5) positive: '/rounds 3 /max_words 50' on a stopped thread must persist
    BOTH rounds == 3 AND max_words == 50 (pre-fix the rounds action halted immediately and
    silently dropped the sibling /max_words modifier), keep the stop_snapshot intact, and
    halt cleanly with the rounds confirmation notice."""
    from core.config import set_admin_slack_user_ids_override

    ch, ts = "C_T25_COMBINED", "1794900400.000001"
    set_admin_slack_user_ids_override({"U_ADMIN"})
    try:
        _seed_pipeline_discussion(ch, ts, in_flight="agent-10001", remaining=["agent-10003"], rounds=2)
        thread_state_manager.request_stop(ch, ts)
        assert thread_state_manager.get_stop_snapshot(ch, ts) is not None

        pipeline, post_mock = _make_pipeline()
        # The rounds action posts its confirmation via services.slack.messages directly.
        with patch(
            "services.slack.messages.post_system_message", new_callable=AsyncMock
        ) as rounds_notice_mock:
            _ctx, res, _llm_calls = await _run_validation(
                pipeline,
                f"{BOT_MENTION} /rounds 3 /max_words 50",
                channel_id=ch,
                thread_ts=ts,
                user_id="U_ADMIN",
            )
        assert res is not None and res.get("halted") is True
        assert res.get("action") == "rounds"
        # BOTH directives persisted before the halt.
        assert thread_state_manager.get_rounds(ch, ts) == 3
        assert thread_state_manager.get_max_words(ch, ts) == 50
        # Snapshot survives for a later /continue, and status stays 'completed'.
        assert thread_state_manager.get_stop_snapshot(ch, ts) is not None
        with get_connection() as conn:
            row = conn.execute(
                "SELECT status FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
                (ch, ts),
            ).fetchone()
        assert row is not None and row["status"] == "completed"
        # The rounds confirmation notice was posted.
        notice_texts = [str(c.kwargs.get("text", "")) for c in rounds_notice_mock.call_args_list]
        assert any("Rounds Updated" in t for t in notice_texts)
    finally:
        set_admin_slack_user_ids_override(None)
        thread_state_manager.cleanup_thread(ch, ts)


# ==============================================================================
# Plan 299 (T-3.1): /continue marks the resumed speaker in-flight BEFORE the
# resume-notice Slack I/O, so a /stop landing mid-notice still captures it first.
# ==============================================================================


@pytest.mark.anyio
async def test_t31_stop_during_continue_notice_preserves_resumed_speaker_first():
    """Plan 299 (T-3.1) positive: a /stop arriving while the /continue resume notice is
    blocked in Slack I/O must capture the resumed first_agent as in-flight, landing it
    FIRST in the new stop_snapshot's remaining_agents. Pre-fix, restore_stop_snapshot had
    already popped the speaker from the queue but validation had not yet marked it
    in-flight, so the mid-notice /stop dropped it from the resumable queue entirely."""
    import asyncio

    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    ch, ts = PCH, "1794900203.000010"
    thread_state_manager.cleanup_thread(ch, ts)
    _seed_pipeline_discussion(
        ch, ts, in_flight="agent-10001", remaining=["agent-10003", "agent-10007"], rounds=2
    )
    thread_state_manager.request_stop(ch, ts)
    assert thread_state_manager.get_stop_snapshot(ch, ts) is not None

    notice_started = asyncio.Event()
    release_notice = asyncio.Event()

    async def blocking_post(**kwargs):
        notice_started.set()
        await release_notice.wait()

    pipeline = TurnPipeline(
        files_fetcher=AsyncMock(return_value=[]),
        history_fetcher=AsyncMock(return_value=[]),
    )
    pipeline.post_system_message_fn = blocking_post

    configure_intent_extractor(_counting_extractor([]))
    try:
        ctx = TurnContext(
            channel_id=ch, thread_ts=ts, raw_text=f"{BOT_MENTION} /continue", user_id="U_USER"
        )
        ctx.my_generation = thread_state_manager.get_generation(ch, ts)
        stage_task = asyncio.create_task(pipeline.validation_stage.stage_validate_and_parse(ctx))
        await asyncio.wait_for(notice_started.wait(), timeout=5.0)
        # Non-hollow guard: the resume notice is posted only AFTER restore_stop_snapshot,
        # which clears the previous snapshot — so the /stop below lands inside the window.
        assert thread_state_manager.get_stop_snapshot(ch, ts) is None
        assert ctx.agent_key == "agent-10001"  # resumed speaker already assigned
        # /stop lands while the resume notice is blocked in Slack I/O.
        await thread_state_manager.request_stop_async(ch, ts)
        snapshot = thread_state_manager.get_stop_snapshot(ch, ts)
        assert snapshot is not None
        # Pre-fix this list started at "agent-10003" (agent-10001 was lost); post-fix the
        # resumed speaker was marked in-flight before the I/O and is captured first.
        assert snapshot["remaining_agents"] == ["agent-10001", "agent-10003", "agent-10007"]
        release_notice.set()
        res = await asyncio.wait_for(stage_task, timeout=5.0)
        assert res is None
        assert ctx.resumed_from_stop is True
    finally:
        reset_intent_extractor()
        release_notice.set()
        thread_state_manager.cleanup_thread(ch, ts)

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

Phase 3 (pipeline/ingress wiring) tests land with that phase.

Test hygiene: no monkeypatch fixture, no direct private-attribute mutation — DI via
`configure_intent_extractor()` / `reset_intent_extractor()`, the registry's
`snapshot_skills_for_tests()` / `restore_skills_for_tests()` helpers, the `agents` package
`configure_trigger_*` DI hooks, and the autouse per-test isolated SQLite DB from conftest.
"""

import concurrent.futures
import time

import pytest

from core.database import get_connection
from core.domain import TurnCheckpoint
from core.models import ActionDirective, ExtractedIntent
from core.registry import get_skill_registry
from orchestration.thread_state import thread_state_manager
from pipeline.directive_parser import DirectiveParser, ParsedDirectives, is_continue_command, is_stop_command
from services.thread_skills_store import ThreadSkillsManager
from services.turn_checkpoint_store import turn_checkpoint_store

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
    and never spawns background notes/usage workers (no monkeypatch)."""
    from agents import (
        configure_trigger_thread_notes_update,
        configure_trigger_usage_update,
        reset_trigger_thread_notes_update,
        reset_trigger_usage_update,
    )

    configure_trigger_thread_notes_update(lambda **_kwargs: None)
    configure_trigger_usage_update(lambda **_kwargs: None)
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

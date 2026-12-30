"""Tests verifying conftest.py state-reset isolation across consecutive tests (TKT-1239)."""

from __future__ import annotations

import asyncio
import threading

from config_store.app_settings import app_settings_manager
from core import slack_security
from services.readiness import readiness_registry
from services.telemetry import get_telemetry_stats, record_turn_trace


_OBSERVED_ORIG_FLAGS: dict[str, bool] = {}

# Seeded by test_t4_6_conftest_isolation_seed_locks_claims_and_csrf_tracker; the verify test
# asserts the conftest teardown replaced both registry entries (read-only comparison, no mutation).
_T46_SEEDED_IO_LOCK: threading.RLock | None = None
_T46_SEEDED_INGRESS_LOCK: asyncio.Lock | None = None


def test_conftest_isolation_seed_mutations() -> None:
    """Mutates app flags, auth failure tracker, readiness, telemetry, and DA1-24 overrides."""
    orig_ff = app_settings_manager.convergence_fast_forward_enabled
    orig_fu = app_settings_manager.filter_unauthorized_skill_agents_enabled
    _OBSERVED_ORIG_FLAGS["convergence_fast_forward_enabled"] = orig_ff
    _OBSERVED_ORIG_FLAGS["filter_unauthorized_skill_agents_enabled"] = orig_fu

    app_settings_manager.convergence_fast_forward_enabled = not orig_ff
    app_settings_manager.filter_unauthorized_skill_agents_enabled = not orig_fu

    slack_security.seed_auth_failure_tracker_for_tests(
        {
            "10.0.0.99": {
                "window_start": 9999999999.0,
                "logged_count": 3,
                "suppressed_count": 2,
            }
        }
    )
    readiness_registry.mark_component("pricing_cache", "failed", detail="injected", critical=False)
    readiness_registry.mark_startup_complete(True)
    record_turn_trace("C:1", "C", "1", "agent-1", "validation", 12.5)

    # DA1-24: leaked global overrides that the next test must observe as clean defaults
    from core import config as core_config
    from services import audit_logger as audit_logger_mod
    from services.security.pii_masker import pii_masker
    from skills.registry import SkillDefinition
    from skills.registry import skill_registry

    core_config.set_production_override(True)
    slack_security.set_trust_proxy_headers_override(True)
    slack_security.set_trusted_proxy_cidrs_override("10.0.0.0/8")
    slack_security.set_trusted_ip_header_override("cf-connecting-ip")
    audit_logger_mod.set_main_event_loop(object())
    skill_registry.register_skill_definition_for_tests(
        SkillDefinition(name="leaked_test_skill", display_name="Leaked", description="leak", tools=[])
    )
    # local_tools / RAG / security settings path isolation is asserted via their public getters
    from services.local_tools import get_agents_resources_dir
    from services.rag.vector_store import vector_store
    from core.paths import AGENTS_RESOURCES_DIR as CANONICAL_RES, LANCEDB_DIR as CANONICAL_LANCEDB

    _OBSERVED_ORIG_FLAGS["agents_resources_isolated"] = get_agents_resources_dir().resolve() != CANONICAL_RES.resolve()
    _OBSERVED_ORIG_FLAGS["vector_store_isolated"] = vector_store.db_dir.resolve() != CANONICAL_LANCEDB.resolve()
    _OBSERVED_ORIG_FLAGS["security_settings_isolated"] = (
        pii_masker is not None
        and __import__("services.security", fromlist=["_settings_file_override"])._settings_file_override is not None
    )

    # DA-403: in-memory thread-state and spend reservations must also be reset between tests
    from unittest.mock import MagicMock
    from orchestration.thread_state import thread_state_manager
    from pipeline.spend_governance import spend_governance

    thread_state_manager.retry.add_to_retry_queue("C_LEAK", "1", "agent-10001")
    thread_state_manager.set_active_task("C_LEAK", "1", MagicMock())
    spend_governance.reserve_budget("C_LEAK:1", "res_leak", 1.5, threshold_usd=1000.0, daily_budget_usd=1000.0)


def test_conftest_isolation_verifies_clean_slate() -> None:
    """Confirms every mutated global state was cleanly reset before the next test."""
    assert (
        app_settings_manager.convergence_fast_forward_enabled
        == _OBSERVED_ORIG_FLAGS["convergence_fast_forward_enabled"]
    )
    assert (
        app_settings_manager.filter_unauthorized_skill_agents_enabled
        == _OBSERVED_ORIG_FLAGS["filter_unauthorized_skill_agents_enabled"]
    )
    assert slack_security._auth_failure_tracker == {}
    summary = readiness_registry.get_summary()
    assert summary["startup_complete"] is False
    assert summary["components"] == {}
    assert get_telemetry_stats()["buffer_depth"] == 0

    # DA-403: leaked retry queue / spend reservation from the previous test must be gone
    from orchestration.thread_state import thread_state_manager
    from pipeline.spend_governance import spend_governance

    assert thread_state_manager.retry.get_retry_queue("C_LEAK", "1") == []
    assert thread_state_manager.discussion.active_thread_tasks == {}
    assert spend_governance.get_active_reservations_usd() == 0.0

    # DA1-24: all leaked overrides from the previous test must be reset to clean defaults
    from core import config as core_config
    from services import audit_logger as audit_logger_mod
    from skills.registry import skill_registry

    assert core_config.is_production() is False
    assert slack_security._trust_proxy_headers_override is None
    assert slack_security._trusted_proxy_cidrs_override is None
    assert slack_security._trusted_ip_header_override is None
    assert audit_logger_mod._main_event_loop is None
    assert skill_registry.get("leaked_test_skill") is None

    # DA1-24: filesystem isolation — this test observes per-test isolated dirs, not canonical paths
    from services.local_tools import get_agents_resources_dir
    from services.rag.vector_store import vector_store
    from core.paths import AGENTS_RESOURCES_DIR as CANONICAL_RES, LANCEDB_DIR as CANONICAL_LANCEDB
    import services.security as security_mod
    from core.paths import SYSTEM_SETTINGS_FILE as CANONICAL_SYS_SETTINGS

    assert _OBSERVED_ORIG_FLAGS["agents_resources_isolated"] is True
    assert get_agents_resources_dir().resolve() != CANONICAL_RES.resolve()
    assert _OBSERVED_ORIG_FLAGS["vector_store_isolated"] is True
    assert vector_store.db_dir.resolve() != CANONICAL_LANCEDB.resolve()
    assert _OBSERVED_ORIG_FLAGS["security_settings_isolated"] is True
    assert security_mod._settings_file_override is not None
    assert security_mod._settings_file_override.resolve() != CANONICAL_SYS_SETTINGS.resolve()


async def _run_unmocked_llm_call():
    import litellm
    from core.llm_utils import execute_llm_with_retry

    await execute_llm_with_retry(
        func=litellm.acompletion,
        kwargs={"model": "gemini/gemini-3.8-flash", "messages": [{"role": "user", "content": "ping"}]},
        agent_key="isolation_probe",
        thread_key=("C_ISO", "1"),
    )


def test_guard_blocks_unmocked_llm_calls(guard_unmocked_llm_calls_for_tests) -> None:
    """Confirms fail-closed LLM guard blocks unmocked litellm calls immediately,
    recording the call-site context in the hit string (Plan 307 Phase 1)."""
    import asyncio
    import pytest

    with pytest.raises(RuntimeError, match="Real LLM API call blocked"):
        asyncio.run(_run_unmocked_llm_call())

    assert len(guard_unmocked_llm_calls_for_tests) == 1
    assert "isolation_probe" in guard_unmocked_llm_calls_for_tests[0]
    # Plan 307 Phase 1: the hit must include call-site context (" at <file>:<line> in <func>").
    assert " at " in guard_unmocked_llm_calls_for_tests[0], (
        f"hit missing caller-site context: {guard_unmocked_llm_calls_for_tests[0]!r}"
    )
    guard_unmocked_llm_calls_for_tests.clear()


def test_make_mock_acompletion_intercepts_discussion_scribe() -> None:
    """Confirms make_mock_acompletion intercepts Discussion Scribe without calling agent_turn_handler."""
    import asyncio
    from unittest.mock import MagicMock

    from conftest import make_mock_acompletion
    from prompts.builder import load_system_prompt

    handler = MagicMock(
        return_value=MagicMock(
            choices=[MagicMock(message=MagicMock(content="Persona reply", tool_calls=None))],
            usage=None,
        )
    )
    mock_fn = make_mock_acompletion(handler)

    async def _run() -> None:
        live_prompt = load_system_prompt("Discussion_Scribe_Live")
        conc_prompt = load_system_prompt("Discussion_Scribe_Conclusion")

        live_resp = await mock_fn(
            messages=[{"role": "system", "content": live_prompt}, {"role": "user", "content": "synth"}]
        )
        conc_resp = await mock_fn(
            messages=[{"role": "system", "content": conc_prompt}, {"role": "user", "content": "conclude"}]
        )
        assert "Mock synthesis" in live_resp.choices[0].message.content
        assert "Mock synthesis" in conc_resp.choices[0].message.content
        handler.assert_not_called()

        persona_resp = await mock_fn(
            messages=[
                {"role": "system", "content": '<agent_specification id="agent-10001">...</agent_specification>'},
                {"role": "user", "content": "hello"},
            ]
        )
        assert persona_resp.choices[0].message.content == "Persona reply"
        handler.assert_called_once()

    asyncio.run(_run())





def test_make_mock_acompletion_routes_every_persona_to_agent_turn_handler() -> None:
    """DA1-19 (DEEP-408): every config/personas/agent-*.md prompt (incl. agent-10007, whose
    persona mentions 'intent') must reach agent_turn_handler — never be hijacked by a bare
    'intent' substring into the IntentExtractor branch."""
    import asyncio
    from pathlib import Path
    from unittest.mock import MagicMock

    from conftest import make_mock_acompletion
    from prompts.builder import build_agent_prompt

    personas_dir = Path(__file__).resolve().parents[2] / "config" / "personas"
    persona_files = sorted(personas_dir.glob("agent-*.md"))
    assert persona_files, "no persona files found"

    handler = MagicMock(
        return_value=MagicMock(
            choices=[MagicMock(message=MagicMock(content="Persona reply", tool_calls=None))],
            usage=None,
        )
    )
    mock_fn = make_mock_acompletion(handler)

    async def _run() -> None:
        for pf in persona_files:
            agent_key = pf.stem
            prompt = build_agent_prompt(agent_key)
            resp = await mock_fn(
                messages=[{"role": "system", "content": prompt}, {"role": "user", "content": "hello"}]
            )
            assert resp.choices[0].message.content == "Persona reply", (
                f"{agent_key} was not routed to agent_turn_handler"
            )

    asyncio.run(_run())
    assert handler.call_count == len(persona_files)


def test_config_singletons_are_isolated_from_canonical_paths() -> None:
    """Plan 279: under pytest, all three config singletons must run on non-canonical
    (per-test temp) settings/backup paths — never the tracked repo files."""
    from config_store.agent_settings import settings_manager
    from config_store.app_settings import app_settings_manager
    from config_store.system_settings import system_settings_manager
    from core.paths import (
        AGENT_BACKUP_FILE,
        AGENT_CUSTOM_BACKUP_FILE,
        AGENT_SETTINGS_CUSTOM_FILE,
        AGENT_SETTINGS_FILE,
        AGENT_STATE_BACKUP_FILE,
        AGENT_STATE_FILE,
        APP_BACKUP_FILE,
        APP_SETTINGS_FILE,
        SYSTEM_AGENT_BACKUP_FILE,
        SYSTEM_AGENT_SETTINGS_FILE,
        SYSTEM_BACKUP_FILE,
        SYSTEM_SETTINGS_FILE,
    )

    assert app_settings_manager.active_settings_file.resolve() != APP_SETTINGS_FILE.resolve()
    _app_bak = app_settings_manager.active_backup_file
    assert _app_bak is not None and _app_bak.resolve() != APP_BACKUP_FILE.resolve()

    assert system_settings_manager.active_settings_file.resolve() != SYSTEM_SETTINGS_FILE.resolve()
    _sys_bak = system_settings_manager.active_backup_file
    assert _sys_bak is not None and _sys_bak.resolve() != SYSTEM_BACKUP_FILE.resolve()

    assert settings_manager.active_settings_file.resolve() != AGENT_SETTINGS_FILE.resolve()
    assert settings_manager.active_backup_file.resolve() != AGENT_BACKUP_FILE.resolve()
    assert settings_manager.active_custom_settings_file.resolve() != AGENT_SETTINGS_CUSTOM_FILE.resolve()
    assert settings_manager.active_custom_backup_file.resolve() != AGENT_CUSTOM_BACKUP_FILE.resolve()
    assert settings_manager.active_agent_state_file.resolve() != AGENT_STATE_FILE.resolve()
    assert settings_manager.active_agent_state_backup_file.resolve() != AGENT_STATE_BACKUP_FILE.resolve()
    assert settings_manager.active_system_agent_settings_file.resolve() != SYSTEM_AGENT_SETTINGS_FILE.resolve()
    assert settings_manager.active_system_agent_backup_file.resolve() != SYSTEM_AGENT_BACKUP_FILE.resolve()


def test_system_settings_snapshot_restore_paths_roundtrip(tmp_path) -> None:
    """Plan 279: SystemSettingsManager.snapshot_paths()/restore_paths() round-trips cleanly,
    including the backup_file Path -> None -> Path transition."""
    from config_store.system_settings import system_settings_manager

    snap = system_settings_manager.snapshot_paths()

    system_settings_manager.configure_paths(
        settings_file=tmp_path / "sys.json",
        backup_file=tmp_path / "sys_bak.json",
    )
    assert system_settings_manager.active_settings_file == tmp_path / "sys.json"
    assert system_settings_manager.active_backup_file == tmp_path / "sys_bak.json"

    # Omitting backup_file on a settings_file override drops the backup to None.
    system_settings_manager.configure_paths(settings_file=tmp_path / "sys2.json")
    assert system_settings_manager.active_backup_file is None

    # Restore the original (conftest-isolated) snapshot: backup_file Path is restored.
    system_settings_manager.restore_paths(snap)
    assert system_settings_manager.active_settings_file == snap["settings_file"]
    assert system_settings_manager.active_backup_file == snap["backup_file"]


def test_make_mock_acompletion_extractor_catalog_prompt_returns_valid_schema_and_usage() -> None:
    """DA1-19 (DEEP-408): the runtime extractor catalog prompt must be detected as
    IntentExtractor (valid new-schema JSON) and carry non-zero token usage."""
    import asyncio
    import json
    from unittest.mock import MagicMock

    from conftest import make_mock_acompletion
    from skills.registry import skill_registry

    handler = MagicMock(
        return_value=MagicMock(
            choices=[MagicMock(message=MagicMock(content="Persona reply", tool_calls=None))],
            usage=None,
        )
    )
    mock_fn = make_mock_acompletion(handler)

    async def _run():
        catalog_prompt = skill_registry.build_extractor_catalog_prompt()
        resp = await mock_fn(
            messages=[{"role": "system", "content": catalog_prompt}, {"role": "user", "content": "hi"}]
        )
        return resp

    resp = asyncio.run(_run())
    handler.assert_not_called()
    payload = json.loads(resp.choices[0].message.content)
    assert set(payload.keys()) == {"language", "modifiers", "actions", "is_pure_skill_task"}
    assert payload["language"] == "English"
    assert resp.usage is not None
    assert resp.usage.prompt_tokens > 0
    assert resp.usage.completion_tokens > 0
    assert resp.usage.total_tokens == resp.usage.prompt_tokens + resp.usage.completion_tokens


def test_make_mock_acompletion_system_agents_have_exact_markers_and_nonzero_usage() -> None:
    """DA1-19: system-agent branches key off exact id= markers and attach realistic usage."""
    import asyncio
    from unittest.mock import MagicMock

    from conftest import make_mock_acompletion
    from prompts.builder import load_system_prompt

    mock_fn = make_mock_acompletion(MagicMock())

    async def _run():
        lang = await mock_fn(messages=[{"role": "system", "content": load_system_prompt("Language_Detector")}])
        assert lang.choices[0].message.content == "English"
        assert lang.usage.prompt_tokens == 15 and lang.usage.completion_tokens == 3

        intent = await mock_fn(messages=[{"role": "system", "content": load_system_prompt("Intent_Extractor")}])
        assert '"is_pure_skill_task": false' in intent.choices[0].message.content
        assert intent.usage.prompt_tokens == 40 and intent.usage.completion_tokens == 18

        rev = await mock_fn(messages=[{"role": "system", "content": load_system_prompt("InternalRevisor")}])
        assert rev.choices[0].message.content == "NO_HALLUCINATION"
        assert rev.usage.prompt_tokens == 50 and rev.usage.completion_tokens == 5

        scribe = await mock_fn(messages=[{"role": "system", "content": load_system_prompt("Discussion_Scribe_Live")}])
        assert "Mock synthesis" in scribe.choices[0].message.content
        assert scribe.usage.prompt_tokens == 60 and scribe.usage.completion_tokens == 20

    asyncio.run(_run())


def test_pii_masker_exclusions_isolated_and_synced_from_oob_skills() -> None:
    """Plan 285: under pytest the singleton pii_masker must run on a per-test isolated
    exclusions file seeded from the deterministically synthesized OOB skill baseline —
    never the canonical git-ignored data/state/presidio_skill_exclusions.json (absent on
    clean CI checkouts)."""
    from core.paths import PRESIDIO_SKILL_EXCLUSIONS_FILE
    from services.security.pii_masker import pii_masker

    assert pii_masker.active_exclusions_file.resolve() != PRESIDIO_SKILL_EXCLUSIONS_FILE.resolve()
    assert pii_masker.active_exclusions_file.exists()
    # Positive: OOB auto-detect skill keywords are present in the sentence-start allowlist.
    assert "max" in pii_masker._sentence_start_allowlist
    assert "exclude" in pii_masker._sentence_start_allowlist
    # Negative: non-auto-detect skill stems must never leak into the allowlist.
    assert "grant" not in pii_masker._sentence_start_allowlist
    assert "rounds" not in pii_masker._sentence_start_allowlist


def test_t4_6_conftest_isolation_seed_locks_claims_and_csrf_tracker() -> None:
    """DEEP-420 (T-4.6) seed: holds a sibling-resume lock, seeds a thread-IO lock + ingress lock
    entry plus a bumped erasure epoch, marks a live checkpoint claim, and records a CSRF
    burst-tracker entry — all state the conftest teardown (reset_router_and_llm_di_for_tests)
    must clear before the next test."""
    from core.thread_locks import (
        bump_thread_erasure_epoch,
        get_sibling_resume_lock,
        get_thread_erasure_epoch,
        get_thread_ingress_lock,
        get_thread_io_lock,
    )
    from services.turn_checkpoint_store import turn_checkpoint_store

    global _T46_SEEDED_IO_LOCK, _T46_SEEDED_INGRESS_LOCK

    sib_lock = get_sibling_resume_lock("C_T46", "1")
    asyncio.run(sib_lock.acquire())  # leave held; reset must drop the whole entry
    # asyncio.Lock.locked() is stdlib since Python 3.4 — safe on 3.11+ (threading.RLock.locked()
    # is 3.14-only and must never be called here).
    assert sib_lock.locked() is True
    io_lock = get_thread_io_lock("C_T46", "1")
    _T46_SEEDED_IO_LOCK = io_lock
    io_lock.acquire()
    io_lock.release()  # acquired and released cleanly — no leaked RLock ownership
    _T46_SEEDED_INGRESS_LOCK = get_thread_ingress_lock("C_T46", "1")
    assert bump_thread_erasure_epoch("C_T46", "1") == 1
    assert get_thread_erasure_epoch("C_T46", "1") == 1

    turn_checkpoint_store.mark_claim_live("chk_t46_leak")
    assert turn_checkpoint_store.has_live_claim("chk_t46_leak") is True

    # CSRF burst tracker entry via the real record path (no private-state mutation).
    from starlette.requests import Request

    from api.dependencies import _record_csrf_blocked_audit

    req = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/probe",
            "headers": [(b"origin", b"https://evil.example")],
            "query_string": b"",
            "client": ("10.9.9.9", 5555),
        }
    )
    _record_csrf_blocked_audit(
        req, "10.9.9.9", "cross_origin", "cross-site", "https://evil.example", ""
    )
    import api.dependencies as api_deps

    assert "10.9.9.9" in api_deps._csrf_audit_tracker  # read-only observation of seeded state


def test_t4_6_conftest_isolation_verifies_locks_claims_and_csrf_tracker_cleared() -> None:
    """DEEP-420 (T-4.6) verify: reset_sibling_resume_locks(), reset_thread_ingress_locks(),
    reset_thread_io_locks(), turn_checkpoint_store.reset_live_claims(), and
    reset_csrf_audit_tracker() (all invoked from tests/conftest.py teardown) cleared the seeded
    cross-test state."""
    from core.thread_locks import (
        get_sibling_resume_lock,
        get_thread_erasure_epoch,
        get_thread_ingress_lock,
        get_thread_io_lock,
    )
    from services.turn_checkpoint_store import turn_checkpoint_store

    # After reset, the getters return fresh lock objects (seeded entries are gone). Identity
    # comparison replaces the Python-3.14-only threading.RLock.locked() call.
    assert get_sibling_resume_lock("C_T46", "1").locked() is False  # asyncio.Lock: stdlib since 3.4
    assert get_thread_io_lock("C_T46", "1") is not _T46_SEEDED_IO_LOCK
    assert get_thread_erasure_epoch("C_T46", "1") == 0
    assert get_thread_ingress_lock("C_T46", "1") is not _T46_SEEDED_INGRESS_LOCK
    assert turn_checkpoint_store.has_live_claim("chk_t46_leak") is False

    import api.dependencies as api_deps

    assert api_deps._csrf_audit_tracker == {}  # read-only assertion (no mutation)


# --- Plan 307 Phase 1 (Complaint #1): unmocked LLM guard call-phase surfacing tests ---


def test_unmocked_llm_guard_surfaces_as_call_failure_not_teardown_error() -> None:
    """Plan 307 Phase 1: when the test body swallows the RuntimeError (outcome.excinfo is None)
    and unmocked hits are stashed, report_unmocked_llm_hits_after_call must call pytest.fail
    (surfacing as a call-phase FAILED) and clear the hits to prevent a duplicate teardown ERROR."""
    from unittest.mock import MagicMock

    import pytest

    from tests._llm_guard_helper import report_unmocked_llm_hits_after_call

    hits = [
        "isolation_probe(model=gemini/gemini-3.8-flash) at "
        "tests/unit/test_conftest_isolation.py:200 in test_some_test"
    ]
    item = MagicMock()
    item.stash.get.return_value = hits
    outcome = MagicMock()
    outcome.excinfo = None  # test body appeared to pass (swallowed the RuntimeError)

    with pytest.raises(pytest.fail.Exception) as exc_info:
        report_unmocked_llm_hits_after_call(item, outcome)

    assert "unmocked live LLM call" in str(exc_info.value)
    assert "isolation_probe" in str(exc_info.value)
    assert hits == [], "hits must be cleared to prevent a duplicate teardown ERROR"
    item.add_report_section.assert_not_called()


def test_unmocked_llm_guard_preserves_primary_call_exception_without_teardown_error() -> None:
    """Plan 307 Phase 1: when the test body already failed (outcome.excinfo is set),
    report_unmocked_llm_hits_after_call must clear the hits and attach them as a report
    section WITHOUT raising (preserving the primary failure, no teardown ERROR)."""
    from unittest.mock import MagicMock

    from tests._llm_guard_helper import report_unmocked_llm_hits_after_call

    hits = ["agent-1(model=gpt-4) at tests/unit/test_some.py:42 in test_func"]
    item = MagicMock()
    item.stash.get.return_value = hits
    outcome = MagicMock()
    outcome.excinfo = MagicMock()  # non-None: the test already failed for another reason

    # Must NOT raise — just attach the report section and clear hits.
    report_unmocked_llm_hits_after_call(item, outcome)

    assert hits == [], "hits must be cleared to prevent a duplicate teardown ERROR"
    item.add_report_section.assert_called_once()
    call_args = item.add_report_section.call_args
    assert call_args[0][0] == "call"
    assert call_args[0][1] == "unmocked_llm_calls"
    assert "agent-1" in call_args[0][2]


def test_unmocked_llm_guard_no_hits_noop() -> None:
    """Plan 307 Phase 1 boundary: when no hits are stashed, report_unmocked_llm_hits_after_call
    is a no-op (no pytest.fail, no report section, no exception)."""
    from unittest.mock import MagicMock

    from tests._llm_guard_helper import report_unmocked_llm_hits_after_call

    item = MagicMock()
    item.stash.get.return_value = []  # empty hits list
    outcome = MagicMock()
    outcome.excinfo = None

    report_unmocked_llm_hits_after_call(item, outcome)

    item.add_report_section.assert_not_called()


def test_fail_closed_llm_guard_scope_standalone_asserts_on_uncleared_hits() -> None:
    """Plan 307 Phase 1 boundary: standalone fail_closed_llm_guard_scope() without the
    hookwrapper clearing hits still raises AssertionError on context exit (fail-closed)."""
    import pytest

    from tests._llm_guard_helper import fail_closed_llm_guard_scope

    with pytest.raises(AssertionError, match="unmocked live LLM call"):
        with fail_closed_llm_guard_scope() as hits:
            hits.append("manual_probe(model=test) at fake.py:1 in fake_func")
            # Deliberately do NOT clear — simulates a swallowed-RuntimeError scenario
            # where the hookwrapper did not run (e.g. standalone non-hook usage).


def test_is_rlock_unheld_probe() -> None:
    """Plan 307 Phase 1: _is_rlock_unheld returns True only when NO thread holds the RLock —
    False when held by the current thread, False when held by a background worker thread."""
    import threading

    from core.thread_locks import _is_rlock_unheld

    # Positive: unheld lock returns True.
    lock = threading.RLock()
    assert _is_rlock_unheld(lock) is True

    # Negative: held by the current thread returns False.
    lock.acquire()
    try:
        assert _is_rlock_unheld(lock) is False
    finally:
        lock.release()
    assert _is_rlock_unheld(lock) is True

    # Negative: held by a background worker thread returns False.
    lock2 = threading.RLock()
    acquired_event = threading.Event()
    release_event = threading.Event()

    def _worker() -> None:
        lock2.acquire()
        acquired_event.set()
        release_event.wait(timeout=10)
        lock2.release()

    worker_thread = threading.Thread(target=_worker)
    worker_thread.start()
    assert acquired_event.wait(timeout=10), "worker thread failed to acquire the lock"
    try:
        assert _is_rlock_unheld(lock2) is False
    finally:
        release_event.set()
        worker_thread.join(timeout=10)

    # Positive: after the worker releases, the lock is unheld again.
    assert _is_rlock_unheld(lock2) is True

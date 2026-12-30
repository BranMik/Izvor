"""DA1-21 (DEEP-410) unit tests: live E2E CLI isolation contracts and pytest E2E/Eval
spend-ledger isolation from the canonical data/izvor.db."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest


def test_da1_21_standalone_cli_isolation_live_mode_uses_real_embeddings_and_stops_writer_first(
    isolate_database_for_tests,
) -> None:
    """_standalone_cli_isolation(mock=False) must NOT install deterministic_embeddings_fn
    (live E2E exercises real embeddings), while mock=True must; and teardown stops the
    off-loop writer before restoring the db_manager path."""
    from core.database import db_manager
    from core.paths import DB_PATH
    from config_store.agent_settings import settings_manager
    from config_store.app_settings import app_settings_manager
    from config_store.system_settings import system_settings_manager
    from services.rag.embeddings import EmbeddingService
    from tests.e2e.runner import _standalone_cli_isolation

    prev_env = os.environ.pop("PYTEST_CURRENT_TEST", None)
    # Snapshot the settings-manager paths: _standalone_cli_isolation() calls reset_paths()
    # on all three when PYTEST_CURRENT_TEST is popped, so restore them in finally.
    prev_agent_paths = settings_manager.snapshot_paths()
    prev_app_paths = app_settings_manager.snapshot_paths()
    prev_sys_paths = system_settings_manager.snapshot_paths()
    try:
        # Live mode (mock=False): deterministic embeddings override must NOT be installed.
        with _standalone_cli_isolation(mock=False):
            assert EmbeddingService.get_embeddings_fn() is None
            assert db_manager.db_path.resolve() != DB_PATH.resolve()  # isolated temp db inside
        # Teardown: writer stopped and db path restored (reset to canonical) without error.
        assert db_manager._writer_thread is None or not db_manager._writer_thread.is_alive()
        assert db_manager.db_path.resolve() == DB_PATH.resolve()

        # Mock mode (mock=True): deterministic embeddings ARE installed inside the context.
        with _standalone_cli_isolation(mock=True):
            assert EmbeddingService.get_embeddings_fn() is not None
    finally:
        if prev_env is not None:
            os.environ["PYTEST_CURRENT_TEST"] = prev_env
        EmbeddingService.reset_embeddings_fn()
        # Restore the conftest-isolated per-test DB so the leak guard stays green.
        db_manager.configure_paths(db_path=isolate_database_for_tests)
        # Restore the settings-manager paths reset by _standalone_cli_isolation().
        settings_manager.restore_paths(prev_agent_paths)
        app_settings_manager.restore_paths(prev_app_paths)
        system_settings_manager.restore_paths(prev_sys_paths)


def test_da1_21_eval_isolation_never_syncs_spend_into_canonical_db_under_pytest(tmp_path) -> None:
    """Under pytest (PYTEST_CURRENT_TEST set) with test_spend_target_db=None, eval_isolation
    must never invoke sync_spend_ledger_to_test_ledger against the canonical data/izvor.db;
    with an explicit target DB it must be invoked with exactly that target."""
    from tests.evals.isolation import eval_isolation

    assert os.environ.get("PYTEST_CURRENT_TEST"), "this test must run under pytest"

    with patch("pipeline.spend_governance.sync_spend_ledger_to_test_ledger") as spy:
        with eval_isolation(record_test_spend=True, test_spend_target_db=None):
            pass
        spy.assert_not_called()

    target = tmp_path / "test_spend.db"
    with patch("pipeline.spend_governance.sync_spend_ledger_to_test_ledger") as spy2:
        with eval_isolation(record_test_spend=True, test_spend_target_db=target):
            pass
        spy2.assert_called_once()
        assert spy2.call_args.kwargs.get("target_db_path") == target


def test_eval_isolation_restores_active_exclusions_file_and_syncs_when_missing() -> None:
    """Plan 285: eval_isolation must point pii_masker at the eval temp dir, synthesize the OOB
    skill-exclusions baseline there when the canonical file is absent (clean CI checkout), and
    on exit restore the exact prior active_exclusions_file — still isolated from the canonical
    repo file under pytest."""
    from core.paths import PRESIDIO_SKILL_EXCLUSIONS_FILE
    from services.security.pii_masker import pii_masker
    from tests.evals.isolation import eval_isolation

    prev = pii_masker.active_exclusions_file
    # Under pytest the conftest autouse fixture already isolated the masker off the canonical file.
    assert prev.resolve() != PRESIDIO_SKILL_EXCLUSIONS_FILE.resolve()

    with eval_isolation(record_test_spend=False) as iso:
        active = pii_masker.active_exclusions_file
        assert active == iso.root / "presidio_skill_exclusions.json"
        assert active.resolve() != prev.resolve()
        # Synthesized OOB baseline exists and feeds the sentence-start allowlist.
        assert active.exists()
        assert "max" in pii_masker._sentence_start_allowlist

    assert pii_masker.active_exclusions_file == prev
    assert pii_masker.active_exclusions_file.resolve() != PRESIDIO_SKILL_EXCLUSIONS_FILE.resolve()


def test_t4_1_eval_isolation_teardown_restores_conftest_snapshot_paths_under_pytest() -> None:
    """DEEP-415 (T-4.1) Positive: entering and exiting eval_isolation() under pytest restores
    the exact pre-entry overrides via the public snapshot APIs — llm settings file (pointing
    at an EXISTING temp file, never a deleted one), security settings file, local_tools
    workspace/agents_resources, thread notes, and flat histories — back to the per-test
    _conftest_iso paths, NOT live repo dirs and NOT the deleted eval temp dir."""
    from core.llm_utils import get_default_llm_guard, get_llm_settings_file_override
    from core.paths import (
        AGENTS_RESOURCES_DIR as CANONICAL_RES,
        FLAT_HISTORIES_DIR as CANONICAL_FLAT,
        SYSTEM_SETTINGS_FILE as CANONICAL_SYS_SETTINGS,
        THREAD_NOTES_DIR as CANONICAL_NOTES,
    )
    from services import flat_history_recorder, local_tools, thread_notes_writer
    from services.security import get_security_settings_file_override
    from tests.evals.isolation import eval_isolation

    assert os.environ.get("PYTEST_CURRENT_TEST"), "this test must run under pytest"

    prev_llm = get_llm_settings_file_override()
    prev_sec = get_security_settings_file_override()
    prev_lt = local_tools.snapshot_paths()
    prev_notes = thread_notes_writer.snapshot_paths()
    prev_flat = flat_history_recorder.snapshot_paths()
    # The conftest fail-closed LLM guard is wired under pytest; eval_isolation must reset it
    # on entry and restore this exact guard object on exit.
    prev_guard = get_default_llm_guard()
    assert prev_guard is not None, "conftest must wire the default LLM guard under pytest"

    # Pre-entry: conftest autouse isolation points every override at an existing per-test temp dir.
    assert prev_llm is not None and prev_llm.exists()
    assert prev_llm.resolve() != CANONICAL_SYS_SETTINGS.resolve()
    assert prev_sec is not None and prev_sec.exists()
    assert prev_sec.resolve() != CANONICAL_SYS_SETTINGS.resolve()
    assert prev_lt[1] is not None and prev_lt[1].exists()
    assert prev_lt[1].resolve() != CANONICAL_RES.resolve()
    assert prev_notes is not None and prev_notes.exists()
    assert prev_notes.resolve() != CANONICAL_NOTES.resolve()
    assert prev_flat is not None and prev_flat.exists()
    assert prev_flat.resolve() != CANONICAL_FLAT.resolve()

    with eval_isolation(record_test_spend=False) as iso:
        # Inside: everything points at the isolated eval temp dir (which exists while inside).
        assert get_llm_settings_file_override() == iso.root / "system_settings.json"
        assert get_llm_settings_file_override().exists()
        assert get_security_settings_file_override() == iso.root / "system_settings.json"
        assert local_tools.get_agents_resources_dir() == iso.agents_resources_dir
        assert thread_notes_writer.get_thread_notes_dir() == iso.root / "thread_notes"
        assert flat_history_recorder.get_flat_histories_dir() == iso.root / "flat-histories"
        assert get_default_llm_guard() is None  # reset on entry

    # After exit: exact pre-entry restoration via snapshot APIs (no reset to live repo dirs,
    # no leftover deleted eval temp path).
    assert get_llm_settings_file_override() == prev_llm
    assert get_llm_settings_file_override() is not None and get_llm_settings_file_override().exists()
    assert get_security_settings_file_override() == prev_sec
    assert get_default_llm_guard() is prev_guard  # exact pre-entry guard restored on exit
    assert local_tools.snapshot_paths() == prev_lt
    assert local_tools.get_agents_resources_dir() == prev_lt[1]
    assert local_tools.get_agents_resources_dir().resolve() != CANONICAL_RES.resolve()
    assert thread_notes_writer.snapshot_paths() == prev_notes
    assert thread_notes_writer.get_thread_notes_dir().resolve() != CANONICAL_NOTES.resolve()
    assert flat_history_recorder.snapshot_paths() == prev_flat
    assert flat_history_recorder.get_flat_histories_dir().resolve() != CANONICAL_FLAT.resolve()


def test_t4_1_eval_isolation_standalone_mode_wires_production_ioc_hooks(
    isolate_database_for_tests,
) -> None:
    """DEEP-415 (T-4.1) Positive: entering eval_isolation() in simulated standalone CLI mode
    (PYTEST_CURRENT_TEST popped) wires the full production IoC hook set (main.py:55-73), so
    the secret_scanner_hook is installed and sanitize_slack_blocks flags an embedded Slack token."""
    from core.slack_security import sanitize_slack_blocks, set_secret_scanner_hook
    from services.security import scan_output_for_secrets
    from tests.evals.isolation import eval_isolation

    prev_env = os.environ.pop("PYTEST_CURRENT_TEST", None)

    # Snapshot every path the standalone teardown branch reset_paths()s, so the conftest
    # per-test isolation can be restored in finally.
    from core.database import db_manager
    from core.llm_utils import configure_llm_settings_file, get_llm_settings_file_override
    from config_store.agent_settings import settings_manager
    from config_store.app_settings import app_settings_manager
    from config_store.system_settings import system_settings_manager
    from services import flat_history_recorder, local_tools, thread_notes_writer
    from services.audit_logger import audit_logger
    from services.pricing_service import pricing_service
    from services.security.guardrail import guardrail_service
    from services.security.pii_masker import pii_masker

    prev_audit_dir = audit_logger.audit_dir
    prev_pricing = pricing_service.active_cache_file
    prev_agent = settings_manager.snapshot_paths()
    prev_app = app_settings_manager.snapshot_paths()
    prev_sys = system_settings_manager.snapshot_paths()
    prev_excl = pii_masker.active_exclusions_file
    prev_guardrail = guardrail_service.db_dir
    prev_llm = get_llm_settings_file_override()
    prev_lt = local_tools.snapshot_paths()
    prev_notes = thread_notes_writer.snapshot_paths()
    prev_flat = flat_history_recorder.snapshot_paths()

    # Prove eval_isolation re-wires the hook in standalone mode: unset it first (public DI API).
    set_secret_scanner_hook(None)
    try:
        with eval_isolation(record_test_spend=False):
            _sanitized, rule = sanitize_slack_blocks(
                [{"type": "section", "text": {"type": "mrkdwn", "text": "leak xoxb-1234567890-abcdefghijkl"}}]
            )
            assert rule == "slack_token"
    finally:
        if prev_env is not None:
            os.environ["PYTEST_CURRENT_TEST"] = prev_env
        # Restore the conftest wiring + every per-test isolated path the standalone branch reset.
        set_secret_scanner_hook(scan_output_for_secrets)
        db_manager.configure_paths(db_path=isolate_database_for_tests)
        audit_logger.configure_paths(audit_dir=prev_audit_dir)
        pricing_service.configure_paths(cache_file=prev_pricing)
        settings_manager.restore_paths(prev_agent)
        app_settings_manager.restore_paths(prev_app)
        system_settings_manager.restore_paths(prev_sys)
        pii_masker.configure_paths(exclusions_file=prev_excl)
        guardrail_service.configure_paths(db_dir=prev_guardrail)
        configure_llm_settings_file(prev_llm)
        local_tools.restore_paths(prev_lt)
        thread_notes_writer.restore_paths(prev_notes)
        flat_history_recorder.restore_paths(prev_flat)


def test_t41_eval_isolation_restores_env_provider_and_embeddings_fn_under_pytest() -> None:
    """Plan 299 (T-4.1) Positive: eval_isolation() resets the env_provider and
    EmbeddingService override on entry and restores the exact pre-entry objects (identity)
    on pytest exit via the public get_env_provider()/get_embeddings_fn() DI getters."""
    from core.model_catalog import configure_env_provider, get_env_provider
    from services.rag.embeddings import EmbeddingService
    from tests.evals.isolation import eval_isolation

    assert os.environ.get("PYTEST_CURRENT_TEST"), "this test must run under pytest"

    prev_env_provider = get_env_provider()
    prev_embeddings_fn = EmbeddingService.get_embeddings_fn()

    def _sentinel_env_provider():
        return {"SENTINEL_KEY": "sentinel"}

    def _sentinel_embeddings_fn(texts):
        return [[0.0] for _ in texts]

    # Install distinct sentinels via the public DI APIs so the restore assertions below are
    # non-hollow (identity against a known pre-entry object, not a coincidental None == None).
    configure_env_provider(_sentinel_env_provider)
    EmbeddingService.configure_embeddings_fn(_sentinel_embeddings_fn)
    try:
        with eval_isolation(record_test_spend=False):
            # Entry resets both overrides inside the isolated context.
            assert get_env_provider() is None
            assert EmbeddingService.get_embeddings_fn() is None
        # Exit restores the exact pre-entry objects.
        assert get_env_provider() is _sentinel_env_provider
        assert EmbeddingService.get_embeddings_fn() is _sentinel_embeddings_fn
    finally:
        configure_env_provider(prev_env_provider)
        EmbeddingService.configure_embeddings_fn(prev_embeddings_fn)


def test_t41_eval_isolation_mid_setup_failure_restores_everything(tmp_path) -> None:
    """Plan 299 (T-4.1) Negative: a setup exception inside eval_isolation() (a directory
    passed as custom_settings_source makes shutil.copy2 raise before yield) must still run
    the outer finally, restoring the default LLM guard, env_provider, EmbeddingService
    override, llm settings file override (existing file), and db_manager.db_path back to
    the exact pre-entry conftest-isolated state — no leaked resets or deleted temp paths."""
    from core.database import db_manager
    from core.llm_utils import get_default_llm_guard, get_llm_settings_file_override
    from core.model_catalog import get_env_provider
    from services.rag.embeddings import EmbeddingService
    from tests.evals.isolation import eval_isolation

    assert os.environ.get("PYTEST_CURRENT_TEST"), "this test must run under pytest"

    prev_guard = get_default_llm_guard()
    prev_env_provider = get_env_provider()
    prev_embeddings_fn = EmbeddingService.get_embeddings_fn()
    prev_llm_settings_file = get_llm_settings_file_override()
    prev_db_path = db_manager.db_path
    # Pre-entry conftest isolation must be live for the restore assertions to be meaningful.
    assert prev_guard is not None, "conftest must wire the default LLM guard under pytest"
    assert prev_llm_settings_file is not None and prev_llm_settings_file.exists()

    # A DIRECTORY as custom_settings_source: shutil.copy2(dir, file) raises OSError mid-setup
    # (after the entry resets, before any yield), exercising the failure exit path.
    bad_source = tmp_path / "unreadable_custom_settings"
    bad_source.mkdir()

    with pytest.raises(OSError):
        with eval_isolation(
            record_test_spend=False,
            include_custom_settings=True,
            custom_settings_source=bad_source,
        ):
            pass  # never reached — setup fails before yield

    # The outer finally restored the exact pre-entry state despite the mid-setup failure.
    assert get_default_llm_guard() is prev_guard
    assert get_env_provider() is prev_env_provider
    assert EmbeddingService.get_embeddings_fn() is prev_embeddings_fn
    assert get_llm_settings_file_override() == prev_llm_settings_file
    restored_llm_file = get_llm_settings_file_override()
    assert restored_llm_file is not None and restored_llm_file.exists()
    assert db_manager.db_path == prev_db_path


def test_t2_2_e2e_runner_parser_accepts_canonical_flag_rejects_typo_alias():
    """T-2.2 Positive + Negative: build_arg_parser() accepts the canonical
    --hybrid-mocked-llm flag and rejects the legacy --hybrid--mocked-llm typo
    alias with SystemExit code 2 (argparse unrecognized argument)."""
    from tests.e2e.runner import build_arg_parser

    # Positive: canonical flag parses cleanly and sets hybrid_mocked_llm=True.
    args = build_arg_parser().parse_args(["--hybrid-mocked-llm"])
    assert args.hybrid_mocked_llm is True

    # Negative: the legacy double-dash typo alias is rejected (SystemExit code 2).
    with pytest.raises(SystemExit) as exc_info:
        build_arg_parser().parse_args(["--hybrid--mocked-llm"])
    assert exc_info.value.code == 2

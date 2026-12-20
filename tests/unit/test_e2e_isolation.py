"""DA1-21 (DEEP-410) unit tests: live E2E CLI isolation contracts and pytest E2E/Eval
spend-ledger isolation from the canonical data/izvor.db."""

from __future__ import annotations

import os
from unittest.mock import patch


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
            assert EmbeddingService._get_embeddings_override is None
            assert db_manager.db_path.resolve() != DB_PATH.resolve()  # isolated temp db inside
        # Teardown: writer stopped and db path restored (reset to canonical) without error.
        assert db_manager._writer_thread is None or not db_manager._writer_thread.is_alive()
        assert db_manager.db_path.resolve() == DB_PATH.resolve()

        # Mock mode (mock=True): deterministic embeddings ARE installed inside the context.
        with _standalone_cli_isolation(mock=True):
            assert EmbeddingService._get_embeddings_override is not None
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

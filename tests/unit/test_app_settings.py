"""
Tests for AppSettingsManager and data/state/app_settings.json.
Only covers application settings changeable via the Slack UI.
"""

import json
import tempfile
from pathlib import Path

from config_store.app_settings import (
    AppSettingsManager,
    get_thread_skill_expiration_time,
    is_circuit_breaker_enabled,
    is_scribe_enabled,
    is_weekly_pricing_update_enabled,
    set_circuit_breaker_enabled,
    set_circuit_breaker_threshold,
    set_scribe_enabled,
    set_thread_skill_expiration_time,
    set_weekly_pricing_update_enabled,
)


def test_app_settings_defaults():
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings_file = Path(tmp_dir) / "app_settings.json"
        backup_file = Path(tmp_dir) / "app_settings_backup.json"
        mgr = AppSettingsManager(settings_file=settings_file, backup_file=backup_file, auto_load=True)

        assert mgr.thread_skill_expiration_time == 12.0
        assert mgr.circuit_breaker_enabled is True
        assert mgr.circuit_breaker_threshold_usd == 1.5
        assert mgr.daily_budget_usd == 10.0
        assert mgr.scribe_enabled is True
        assert mgr.weekly_pricing_update_enabled is True
        assert mgr.is_weekly_pricing_update_enabled() is True


def test_app_settings_custom_persistence():
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings_file = Path(tmp_dir) / "app_settings.json"
        backup_file = Path(tmp_dir) / "app_settings_backup.json"
        mgr = AppSettingsManager(settings_file=settings_file, backup_file=backup_file, auto_load=True)

        mgr.set_thread_skill_expiration_time(6.0)
        mgr.set_circuit_breaker_enabled(True)
        mgr.set_circuit_breaker_threshold(2.5)
        mgr.set_scribe_enabled(False)
        mgr.set_weekly_pricing_update_enabled(False)

        # Reload from disk
        mgr2 = AppSettingsManager(settings_file=settings_file, backup_file=backup_file, auto_load=True)
        assert mgr2.get_thread_skill_expiration_time() == 6.0
        assert mgr2.is_circuit_breaker_enabled() is True
        assert mgr2.get_circuit_breaker_threshold() == 2.5
        assert mgr2.is_scribe_enabled() is False
        assert mgr2.is_weekly_pricing_update_enabled() is False


def test_app_settings_circuit_breaker_independent():
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings_file = Path(tmp_dir) / "app_settings.json"
        backup_file = Path(tmp_dir) / "app_settings_backup.json"
        mgr = AppSettingsManager(settings_file=settings_file, backup_file=backup_file, auto_load=True)

        mgr.set_circuit_breaker_enabled(False)
        assert mgr.is_circuit_breaker_enabled() is False

        mgr.set_circuit_breaker_threshold(3.0)
        assert mgr.get_circuit_breaker_threshold() == 3.0
        assert mgr.is_circuit_breaker_enabled() is False


def test_app_settings_backup_resilience():
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings_file = Path(tmp_dir) / "app_settings.json"
        backup_file = Path(tmp_dir) / "app_settings_backup.json"

        # Write valid backup
        with open(backup_file, "w", encoding="utf-8") as f:
            json.dump({
                "thread_skill_expiration_time": 4.0,
                "circuit_breaker_enabled": True,
                "circuit_breaker_threshold_usd": 2.0,
                "scribe_enabled": True,
                "weekly_pricing_update_enabled": False,
            }, f)

        # Corrupt main file
        with open(settings_file, "w", encoding="utf-8") as f:
            f.write("corrupted json content")

        mgr = AppSettingsManager(settings_file=settings_file, backup_file=backup_file, auto_load=True)
        assert mgr.thread_skill_expiration_time == 4.0
        assert mgr.circuit_breaker_threshold_usd == 2.0
        assert mgr.is_weekly_pricing_update_enabled() is False


def test_app_settings_module_convenience(tmp_path):
    settings_file = tmp_path / "app_settings.json"
    backup_file = tmp_path / "app_settings_backup.json"
    from config_store.app_settings import app_settings_manager

    app_settings_manager.configure_paths(settings_file=settings_file, backup_file=backup_file)

    assert is_weekly_pricing_update_enabled() is True
    set_weekly_pricing_update_enabled(False)
    assert is_weekly_pricing_update_enabled() is False
    set_weekly_pricing_update_enabled(True)
    assert is_weekly_pricing_update_enabled() is True

    set_thread_skill_expiration_time(8.0)
    assert get_thread_skill_expiration_time() == 8.0

    set_circuit_breaker_enabled(True)
    assert is_circuit_breaker_enabled() is True

    set_circuit_breaker_threshold(1.25)
    assert app_settings_manager.get_circuit_breaker_threshold() == 1.25

    set_scribe_enabled(False)
    assert is_scribe_enabled() is False


def test_app_settings_snapshot_returns_deep_copy(tmp_path):
    from config_store.app_settings import AppSettingsManager, get_app_settings_snapshot

    mgr = AppSettingsManager(
        settings_file=tmp_path / "app_settings.json",
        backup_file=tmp_path / "app_backup.json",
        auto_load=True,
    )
    mgr.set_workspace_context("Initial project context")
    snap = mgr.get_snapshot()
    assert snap.workspace_context == "Initial project context"
    snap.workspace_context = "Mutated external copy"
    assert mgr.get_snapshot().workspace_context == "Initial project context"

    global_snap = get_app_settings_snapshot()
    original_ctx = global_snap.workspace_context
    global_snap.workspace_context = "Mutated"
    assert get_app_settings_snapshot().workspace_context == original_ctx


def _fs_sig(p: Path) -> tuple[bool, int | None, int | None]:
    try:
        st = p.stat()
        return (True, st.st_mtime_ns, st.st_size)
    except OSError:
        return (False, None, None)


def test_app_settings_custom_settings_file_isolates_backup(tmp_path):
    """Plan 279: a custom settings_file without backup_file must NOT bind the canonical backup."""
    from core.paths import APP_BACKUP_FILE

    mgr = AppSettingsManager(settings_file=tmp_path / "app.json", auto_load=True)
    assert mgr.active_backup_file is None

    app_backup_before = _fs_sig(APP_BACKUP_FILE)
    mgr.set_circuit_breaker_enabled(False)

    # Persisted to the custom primary, no backup file created in tmp_path ...
    assert (tmp_path / "app.json").exists()
    saved = json.loads((tmp_path / "app.json").read_text(encoding="utf-8"))
    assert saved["circuit_breaker_enabled"] is False
    assert not (tmp_path / "app_settings_backup.json").exists()
    assert list(tmp_path.glob("*backup*")) == []
    # ... and the canonical repo backup was not touched.
    assert _fs_sig(APP_BACKUP_FILE) == app_backup_before


def test_app_settings_configure_paths_does_not_leak_stale_or_canonical_backup(tmp_path):
    """Plan 279: re-pointing settings_file without backup_file drops the backup (None), never
    leaking the previous backup path or the canonical APP_BACKUP_FILE."""
    from core.paths import APP_BACKUP_FILE

    mgr = AppSettingsManager(settings_file=tmp_path / "a.json", backup_file=tmp_path / "a_bak.json", auto_load=False)
    assert mgr.active_backup_file == tmp_path / "a_bak.json"

    mgr.configure_paths(settings_file=tmp_path / "b.json")  # backup_file omitted
    assert mgr.active_backup_file is None
    assert mgr.active_backup_file != APP_BACKUP_FILE
    assert mgr.active_backup_file != tmp_path / "a_bak.json"


def test_app_settings_snapshot_restore_paths_roundtrip(tmp_path):
    """Plan 279: snapshot_paths()/restore_paths() restore settings_file and backup_file,
    including None -> Path and Path -> None transitions."""
    mgr = AppSettingsManager(settings_file=tmp_path / "a.json", backup_file=tmp_path / "a_bak.json", auto_load=False)
    snap_path = mgr.snapshot_paths()
    assert snap_path["settings_file"] == tmp_path / "a.json"
    assert snap_path["backup_file"] == tmp_path / "a_bak.json"

    mgr.configure_paths(settings_file=tmp_path / "b.json")  # backup -> None
    assert mgr.active_backup_file is None
    snap_none = mgr.snapshot_paths()
    assert snap_none["backup_file"] is None
    assert snap_none["settings_file"] == tmp_path / "b.json"

    # None -> Path
    mgr.restore_paths(snap_path)
    assert mgr.active_settings_file == tmp_path / "a.json"
    assert mgr.active_backup_file == tmp_path / "a_bak.json"

    # Path -> None
    mgr.restore_paths(snap_none)
    assert mgr.active_settings_file == tmp_path / "b.json"
    assert mgr.active_backup_file is None


def test_app_settings_corrupted_primary_with_no_backup_ignores_canonical_backup(tmp_path):
    """Plan 279 (negative): a corrupted primary with backup_file=None falls back to
    AppSettingsModel() defaults and must NOT load the canonical data/backups/app_settings_backup.json."""
    from core.paths import APP_BACKUP_FILE

    bad = tmp_path / "app.json"
    bad.write_text("{ not valid json", encoding="utf-8")
    mgr = AppSettingsManager(settings_file=bad, auto_load=True)  # backup_file omitted -> None
    assert mgr.active_backup_file is None
    # Defaults, not the canonical backup's custom values.
    assert mgr.workspace_context == ""
    assert mgr.circuit_breaker_enabled is True
    assert mgr.filter_unauthorized_skill_agents_enabled is True

    # Prove the canonical backup actually carries a different workspace_context, so the
    # default fallback above is meaningful (i.e. the canonical backup was NOT loaded).
    canon = json.loads(APP_BACKUP_FILE.read_text(encoding="utf-8"))
    canon_ws = canon.get("workspace_context", "")
    if canon_ws:
        assert mgr.workspace_context != canon_ws



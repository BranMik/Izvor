import inspect
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from config_store.agent_settings import (
    BACKUP_FILE as REAL_BACKUP_FILE,
    SETTINGS_FILE as REAL_SETTINGS_FILE,
    SYSTEM_AGENT_BACKUP_FILE as REAL_SYSTEM_AGENT_BACKUP_FILE,
    SYSTEM_AGENT_SETTINGS_FILE as REAL_SYSTEM_AGENT_SETTINGS_FILE,
    register_on_agents_changed,
    set_prompt_builder_hook,
    settings_manager,
)
from config_store.startup_diagnostics import startup_diagnostics
from core.llm_utils import (
    configure_llm_settings_file,
    get_llm_settings_file_override,
    llm_providers_are_set,
    llm_settings_file_is_overridden,
    reset_llm_completion_fn,
    reset_llm_settings_file,
    reset_llm_sleep_fn,
    set_pii_masker_instance,
)
from core.paths import (
    AGENT_CUSTOM_BACKUP_FILE as REAL_AGENT_CUSTOM_BACKUP_FILE,
    AGENT_SETTINGS_CUSTOM_FILE as REAL_AGENT_SETTINGS_CUSTOM_FILE,
    AGENT_STATE_BACKUP_FILE as REAL_AGENT_STATE_BACKUP_FILE,
    AGENT_STATE_FILE as REAL_AGENT_STATE_FILE,
    APP_BACKUP_FILE as REAL_APP_BACKUP_FILE,
    APP_SETTINGS_FILE as REAL_APP_SETTINGS_FILE,
    PRICING_CACHE_FILE as REAL_PRICING_CACHE_FILE,
    SYSTEM_BACKUP_FILE as REAL_SYS_BACKUP_FILE,
    SYSTEM_SETTINGS_FILE as REAL_SYS_SETTINGS_FILE,
    WORKFLOWS_DIR as REAL_WORKFLOWS_DIR,
)
from core.registry import (
    register_token_recorder,
    set_default_workspace_adapter_factory,
    set_initial_agents_provider,
    set_thread_state_provider,
)
from core.slack_security import set_audit_logger_hook, set_secret_scanner_hook
from prompts.builder import build_agent_prompt
from services.audit_logger import audit_logger, log_audit_event
from services.retention_service import register_thread_purge_hook
from services.security import configure_security_settings_file, scan_output_for_secrets
from services.security.pii_masker import pii_masker
from skills.registry import skill_registry


def _lazy_record_thread_tokens(*args, **kwargs):
    from agents.usage_agent import record_thread_tokens

    return record_thread_tokens(*args, **kwargs)


def _lazy_cleanup_thread_usage(*args, **kwargs):
    from agents.usage_agent import cleanup_thread_usage

    return cleanup_thread_usage(*args, **kwargs)


def _lazy_clear_thread_note(*args, **kwargs):
    from agents.thread_notes_agent import clear_thread_note

    return clear_thread_note(*args, **kwargs)


def _lazy_get_initial_agents(*args, **kwargs):
    from orchestration.nomination import get_initial_agents

    return get_initial_agents(*args, **kwargs)


def _lazy_thread_state_provider():
    from orchestration.thread_state import thread_state_manager

    return thread_state_manager


def _lazy_workspace_adapter(*args, **kwargs):
    from adapters.slack.workspace_adapter import SlackWorkspaceAdapter

    return SlackWorkspaceAdapter(*args, **kwargs)


def _lazy_cleanup_thread_state(channel_id: str, thread_ts: str, *, skip_task=None):
    from orchestration.thread_state import thread_state_manager

    return thread_state_manager.cleanup_thread(channel_id, thread_ts, skip_task=skip_task)


def _lazy_drain_thread_state(channel_id: str, thread_ts: str, caller_task=None):
    from orchestration.thread_state import thread_state_manager

    return thread_state_manager.drain_thread_task(channel_id, thread_ts, caller_task)


def _lazy_drain_thread_note(channel_id: str, thread_ts: str, caller_task=None):
    from agents.thread_notes_agent import drain_thread_note_task

    return drain_thread_note_task(channel_id, thread_ts, caller_task)


def _lazy_drain_thread_usage(channel_id: str, thread_ts: str, caller_task=None):
    from agents.usage_agent import usage_tracker

    return usage_tracker.drain_thread_usage_task(channel_id, thread_ts, caller_task)


def _wire_default_ioc_hooks() -> None:
    """Wires default IoC hooks for tests without eagerly importing heavy runtime modules."""
    from services.retention_service import register_thread_drain_hook

    set_audit_logger_hook(log_audit_event)
    set_secret_scanner_hook(scan_output_for_secrets)
    set_pii_masker_instance(pii_masker)
    set_prompt_builder_hook(build_agent_prompt)
    register_on_agents_changed(pii_masker.refresh_allowlist)
    set_default_workspace_adapter_factory(_lazy_workspace_adapter)
    register_token_recorder(_lazy_record_thread_tokens)
    set_initial_agents_provider(_lazy_get_initial_agents)
    set_thread_state_provider(_lazy_thread_state_provider)
    register_thread_purge_hook("usage_tracker", _lazy_cleanup_thread_usage)
    register_thread_purge_hook("thread_notes", _lazy_clear_thread_note)
    register_thread_purge_hook("thread_state", _lazy_cleanup_thread_state)
    # DEEP-230 (T-2.6): causal drain order mirroring main.py — thread_state (10) before
    # thread_notes (20) before usage_tracker (30).
    register_thread_drain_hook("thread_state", _lazy_drain_thread_state, order=10)
    register_thread_drain_hook("thread_notes", _lazy_drain_thread_note, order=20)
    register_thread_drain_hook("usage_tracker", _lazy_drain_thread_usage, order=30)
    skill_registry.ensure_loaded()


_wire_default_ioc_hooks()


# All 12 canonical config/state/backup files tracked in the repo. The per-test canary
# guard below fails any test that mutates any of these on disk.
CANONICAL_CONFIG_FILES: tuple[Path, ...] = (
    REAL_SETTINGS_FILE,
    REAL_BACKUP_FILE,
    REAL_AGENT_SETTINGS_CUSTOM_FILE,
    REAL_AGENT_CUSTOM_BACKUP_FILE,
    REAL_AGENT_STATE_FILE,
    REAL_AGENT_STATE_BACKUP_FILE,
    REAL_SYSTEM_AGENT_SETTINGS_FILE,
    REAL_SYSTEM_AGENT_BACKUP_FILE,
    REAL_SYS_SETTINGS_FILE,
    REAL_SYS_BACKUP_FILE,
    REAL_APP_SETTINGS_FILE,
    REAL_APP_BACKUP_FILE,
)


def _stat_sig(path: Path) -> tuple[bool, int | None, int | None]:
    """Returns (exists, st_mtime_ns, st_size) for path, or (False, None, None) if absent/unreadable."""
    try:
        st = path.stat()
        return (True, st.st_mtime_ns, st.st_size)
    except OSError:
        return (False, None, None)


def _read_optional_template(path: Path) -> tuple[bytes, int, int] | None:
    if not path.exists():
        return None
    st = path.stat()
    return path.read_bytes(), st.st_atime_ns, st.st_mtime_ns


def _write_template(dest: Path, template: tuple[bytes, int, int] | None) -> None:
    if template is None:
        return
    data, atime_ns, mtime_ns = template
    dest.write_bytes(data)
    os.utime(dest, ns=(atime_ns, mtime_ns))


@pytest.fixture(scope="session")
def _session_config_templates(tmp_path_factory):
    """
    Reads immutable baseline config/state JSON files (and timestamps) once per pytest
    worker session, seeds clean OOB baseline state (ignoring local gitignored custom/state
    overlays on disk), and restores canonical manager paths once at session teardown.
    """
    from config_store.app_settings import (
        APP_BACKUP_FILE as REAL_APP_BACKUP_FILE,
        APP_SETTINGS_FILE as REAL_APP_SETTINGS_FILE,
        app_settings_manager,
    )
    from config_store.system_settings import (
        SYSTEM_BACKUP_FILE as REAL_SYS_BACKUP_FILE,
        SYSTEM_SETTINGS_FILE as REAL_SYS_SETTINGS_FILE,
        system_settings_manager,
    )
    from config_store.workflow_manager import workflow_manager
    from services.pricing_service import pricing_service

    sys_agent_settings_tpl = _read_optional_template(REAL_SYSTEM_AGENT_SETTINGS_FILE)
    sys_agent_backup_tpl = _read_optional_template(REAL_SYSTEM_AGENT_BACKUP_FILE)

    workflow_files: dict[str, tuple[bytes, int, int]] = {}
    wf_dir = REAL_WORKFLOWS_DIR
    if wf_dir.exists():
        for wf_file in wf_dir.glob("*.json"):
            tpl = _read_optional_template(wf_file)
            if tpl is not None:
                workflow_files[wf_file.name] = tpl

    templates = {
        "pricing_cache": _read_optional_template(REAL_PRICING_CACHE_FILE),
        "agent_settings": _read_optional_template(REAL_SETTINGS_FILE),
        "agent_backup": _read_optional_template(REAL_BACKUP_FILE),
        "sys_agent_settings": sys_agent_settings_tpl,
        "sys_agent_backup": sys_agent_backup_tpl,
        "workflows": workflow_files,
        "app_settings": _read_optional_template(REAL_APP_SETTINGS_FILE),
        "app_backup": _read_optional_template(REAL_APP_BACKUP_FILE),
        "system_settings": _read_optional_template(REAL_SYS_SETTINGS_FILE),
        "system_backup": _read_optional_template(REAL_SYS_BACKUP_FILE),
    }

    # Ensure tests always start from the clean tracked OOB catalog regardless of local custom/state files on disk.
    baseline_dir = tmp_path_factory.mktemp("session_agent_baseline")
    _write_template(baseline_dir / "agent_settings.json", templates["agent_settings"])
    _write_template(baseline_dir / "agent_settings_backup.json", templates["agent_backup"])
    _write_template(baseline_dir / "system_agent_settings.json", templates["sys_agent_settings"])
    _write_template(baseline_dir / "system_agent_settings_backup.json", templates["sys_agent_backup"])
    baseline_wf_dir = baseline_dir / "workflows"
    baseline_wf_dir.mkdir(parents=True, exist_ok=True)
    for wf_name, wf_tpl in workflow_files.items():
        _write_template(baseline_wf_dir / wf_name, wf_tpl)

    workflow_manager.configure_paths(workflows_dir=baseline_wf_dir)
    settings_manager.configure_paths(
        settings_file=baseline_dir / "agent_settings.json",
        backup_file=baseline_dir / "agent_settings_backup.json",
        custom_settings_file=baseline_dir / "agent_settings_custom.json",
        custom_backup_file=baseline_dir / "agent_settings_custom_backup.json",
        agent_state_file=baseline_dir / "agent_state.json",
        agent_state_backup_file=baseline_dir / "agent_state_backup.json",
        system_agent_settings_file=baseline_dir / "system_agent_settings.json",
        system_agent_backup_file=baseline_dir / "system_agent_settings_backup.json",
        workflows_dir=baseline_wf_dir,
    )
    settings_manager.load()
    startup_diagnostics.begin_startup_session()

    # Plan 285: synthesize a deterministic OOB skill-exclusions baseline from the loaded
    # skill registry. Never read the git-ignored data/state/presidio_skill_exclusions.json:
    # it is absent on clean CI checkouts and may carry local dirty overrides on dev machines.
    from services.security.pii_masker import PIIMasker

    baseline_exclusions = baseline_dir / "presidio_skill_exclusions.json"
    baseline_masker = PIIMasker(enable_ner=False)
    baseline_masker.configure_paths(exclusions_file=baseline_exclusions)
    baseline_masker.sync_skill_exclusions(force=True)
    templates["exclusions"] = _read_optional_template(baseline_exclusions)

    yield templates

    audit_logger.reset_paths()
    audit_logger.invalidate_cache()
    pricing_service.reset_paths()
    settings_manager.reset_paths()
    startup_diagnostics.reset_paths()
    app_settings_manager.reset_paths()
    system_settings_manager.reset_paths()
    reset_llm_settings_file()  # DA-406: restore llm_utils fallback to the canonical settings file
    pii_masker.reset_paths()
    if "services.security.guardrail" in sys.modules:
        from services.security.guardrail import guardrail_service

        guardrail_service.reset_paths()


@pytest.fixture(autouse=True)
def guard_canonical_config_files_immutable():
    """
    Defense-in-depth canary: stats all 12 canonical config/state/backup files before and
    after each test and fails immediately (naming every changed file) if any code path —
    even a brand-new local manager instance — mutated a canonical repo file on disk.
    """
    before = {p: _stat_sig(p) for p in CANONICAL_CONFIG_FILES}
    yield
    changed: list[str] = []
    for path, sig_before in before.items():
        sig_after = _stat_sig(path)
        if sig_after != sig_before:
            changed.append(f"  {path}\n    before={sig_before}\n    after ={sig_after}")
    if changed:
        raise AssertionError(
            "Test mutated canonical config/state/backup files on disk:\n" + "\n".join(changed)
        )


@pytest.fixture(autouse=True)
def scope_presidio_ner_for_tests(request):
    """
    Disables heavy spaCy/Presidio NER model loading by default for unit/integration tests,
    enabling it automatically for tests marked with `@pytest.mark.presidio`.
    """
    use_ner = request.node.get_closest_marker("presidio") is not None
    pii_masker.configure_ner_enabled(use_ner)
    try:
        yield
    finally:
        pii_masker.configure_ner_enabled(False)


@pytest.fixture(autouse=True)
def isolate_audit_logger_for_tests(tmp_path):
    """
    Bulletproof isolation of the AuditLogger.
    Forces all audit logging during pytest runs to write to a temporary directory.
    """
    test_audit_dir = tmp_path / "audit"
    test_audit_dir.mkdir(parents=True, exist_ok=True)

    audit_logger.configure_paths(audit_dir=test_audit_dir)
    audit_logger.invalidate_cache()

    yield

    audit_logger.invalidate_cache()


@pytest.fixture(autouse=True)
def isolate_pricing_cache_for_tests(tmp_path, _session_config_templates):
    """
    Prevents tests from modifying or overwriting production data/pricing/model_pricing_cache.json.
    Each test gets an isolated copy in tmp_path / "_conftest_iso".
    """
    from services.pricing_service import pricing_service

    iso_dir = tmp_path / "_conftest_iso"
    iso_dir.mkdir(parents=True, exist_ok=True)
    temp_pricing_cache = iso_dir / "model_pricing_cache.json"
    _write_template(temp_pricing_cache, _session_config_templates["pricing_cache"])

    pricing_service.configure_paths(cache_file=temp_pricing_cache)
    yield


@pytest.fixture(autouse=True)
def isolate_agent_settings_for_tests(tmp_path, _session_config_templates):
    """
    Prevents tests from modifying or overwriting config/settings/agent_settings.json,
    engine/settings/system_agent_settings.json, and config/workflows/*.json.
    Each test gets an isolated copy in tmp_path / "_conftest_iso".
    """
    iso_dir = tmp_path / "_conftest_iso"
    iso_dir.mkdir(parents=True, exist_ok=True)
    temp_settings = iso_dir / "agent_settings.json"
    temp_backup = iso_dir / "agent_settings_backup.json"
    temp_custom_settings = iso_dir / "agent_settings_custom.json"
    temp_custom_backup = iso_dir / "agent_settings_custom_backup.json"
    temp_state = iso_dir / "agent_state.json"
    temp_state_backup = iso_dir / "agent_state_backup.json"
    temp_sys_settings = iso_dir / "system_agent_settings.json"
    temp_sys_backup = iso_dir / "system_agent_settings_backup.json"

    _write_template(temp_settings, _session_config_templates["agent_settings"])
    _write_template(temp_backup, _session_config_templates["agent_backup"])
    _write_template(temp_sys_settings, _session_config_templates["sys_agent_settings"])
    _write_template(temp_sys_backup, _session_config_templates["sys_agent_backup"])

    temp_workflows_dir = iso_dir / "workflows"
    temp_workflows_dir.mkdir(parents=True, exist_ok=True)
    for wf_name, wf_tpl in _session_config_templates["workflows"].items():
        _write_template(temp_workflows_dir / wf_name, wf_tpl)

    orig_state = settings_manager.snapshot_state()

    from config_store.workflow_manager import workflow_manager

    workflow_manager.configure_paths(workflows_dir=temp_workflows_dir)
    settings_manager.configure_paths(
        settings_file=temp_settings,
        backup_file=temp_backup,
        custom_settings_file=temp_custom_settings,
        custom_backup_file=temp_custom_backup,
        agent_state_file=temp_state,
        agent_state_backup_file=temp_state_backup,
        system_agent_settings_file=temp_sys_settings,
        system_agent_backup_file=temp_sys_backup,
        workflows_dir=temp_workflows_dir,
    )

    yield

    # Leak guard (checked BEFORE restore_state): a test must never leave the global
    # settings_manager bound to canonical repo paths — use snapshot_paths()/restore_paths().
    _leaked: list[str] = []
    _canonical_pairs = (
        ("active_settings_file", settings_manager.active_settings_file, REAL_SETTINGS_FILE),
        ("active_backup_file", settings_manager.active_backup_file, REAL_BACKUP_FILE),
        ("active_custom_settings_file", settings_manager.active_custom_settings_file, REAL_AGENT_SETTINGS_CUSTOM_FILE),
        ("active_custom_backup_file", settings_manager.active_custom_backup_file, REAL_AGENT_CUSTOM_BACKUP_FILE),
        ("active_agent_state_file", settings_manager.active_agent_state_file, REAL_AGENT_STATE_FILE),
        ("active_agent_state_backup_file", settings_manager.active_agent_state_backup_file, REAL_AGENT_STATE_BACKUP_FILE),
        ("active_system_agent_settings_file", settings_manager.active_system_agent_settings_file, REAL_SYSTEM_AGENT_SETTINGS_FILE),
        ("active_system_agent_backup_file", settings_manager.active_system_agent_backup_file, REAL_SYSTEM_AGENT_BACKUP_FILE),
    )
    for _label, _active, _canon in _canonical_pairs:
        if _active is not None and _active.resolve() == _canon.resolve():
            _leaked.append(_label)
    if _leaked:
        settings_manager.configure_paths(
            settings_file=temp_settings,
            backup_file=temp_backup,
            custom_settings_file=temp_custom_settings,
            custom_backup_file=temp_custom_backup,
            agent_state_file=temp_state,
            agent_state_backup_file=temp_state_backup,
            system_agent_settings_file=temp_sys_settings,
            system_agent_backup_file=temp_sys_backup,
            workflows_dir=temp_workflows_dir,
        )
        raise AssertionError(
            f"Test left settings_manager on canonical repo paths ({', '.join(_leaked)}); "
            "restore the isolated paths via snapshot_paths()/restore_paths() instead of reset_paths()."
        )

    settings_manager.restore_state(orig_state)


@pytest.fixture(autouse=True)
def isolate_startup_diagnostics_for_tests(tmp_path):
    """
    Prevents tests from writing into real data/invalid_settings/ or data/startup_warnings.md.
    """
    iso_dir = tmp_path / "_conftest_iso"
    startup_diagnostics.configure_paths(
        invalid_settings_dir=iso_dir / "invalid_settings",
        warnings_file=iso_dir / "startup_warnings.md",
    )
    yield
    startup_diagnostics.begin_startup_session()


@pytest.fixture(autouse=True)
def isolate_app_settings_for_tests(tmp_path, _session_config_templates):
    """
    Prevents tests from modifying or overwriting production data/state/app_settings.json.
    Each test gets an isolated copy in tmp_path / "_conftest_iso".
    """
    from config_store.app_settings import app_settings_manager

    iso_dir = tmp_path / "_conftest_iso"
    iso_dir.mkdir(parents=True, exist_ok=True)
    temp_app_settings = iso_dir / "app_settings.json"
    temp_app_backup = iso_dir / "app_settings_backup.json"

    _write_template(temp_app_settings, _session_config_templates["app_settings"])
    _write_template(temp_app_backup, _session_config_templates["app_backup"])

    orig_expiration = app_settings_manager.thread_skill_expiration_time
    orig_cb_enabled = app_settings_manager.circuit_breaker_enabled
    orig_cb_threshold = app_settings_manager.circuit_breaker_threshold_usd
    orig_daily_budget = app_settings_manager.daily_budget_usd
    orig_scribe_enabled = app_settings_manager.scribe_enabled
    orig_weekly_pricing = app_settings_manager.weekly_pricing_update_enabled
    orig_workspace_context = app_settings_manager.workspace_context
    orig_convergence_ff = app_settings_manager.convergence_fast_forward_enabled
    orig_filter_unauth = app_settings_manager.filter_unauthorized_skill_agents_enabled

    app_settings_manager.configure_paths(
        settings_file=temp_app_settings,
        backup_file=temp_app_backup,
    )

    yield

    # Leak guard: a test must never leave the global app_settings_manager on canonical paths.
    _leaked_app: list[str] = []
    if app_settings_manager.active_settings_file.resolve() == REAL_APP_SETTINGS_FILE.resolve():
        _leaked_app.append("active_settings_file")
    _app_bak = app_settings_manager.active_backup_file
    if _app_bak is not None and _app_bak.resolve() == REAL_APP_BACKUP_FILE.resolve():
        _leaked_app.append("active_backup_file")
    if _leaked_app:
        app_settings_manager.configure_paths(
            settings_file=temp_app_settings,
            backup_file=temp_app_backup,
        )
        raise AssertionError(
            f"Test left app_settings_manager on canonical repo paths ({', '.join(_leaked_app)}); "
            "restore the isolated paths via snapshot_paths()/restore_paths() instead of reset_paths()."
        )

    app_settings_manager.thread_skill_expiration_time = orig_expiration
    app_settings_manager.circuit_breaker_enabled = orig_cb_enabled
    app_settings_manager.circuit_breaker_threshold_usd = orig_cb_threshold
    app_settings_manager.daily_budget_usd = orig_daily_budget
    app_settings_manager.scribe_enabled = orig_scribe_enabled
    app_settings_manager.weekly_pricing_update_enabled = orig_weekly_pricing
    app_settings_manager.workspace_context = orig_workspace_context
    app_settings_manager.convergence_fast_forward_enabled = orig_convergence_ff
    app_settings_manager.filter_unauthorized_skill_agents_enabled = orig_filter_unauth


class _UnmockedSlackClientGuard:
    """Fail-closed guard preventing unmocked Slack SDK calls during unit/integration pytest runs."""

    def __getattr__(self, name: str):
        raise RuntimeError(
            f"Real Slack API call '{name}' blocked during pytest run: "
            "call configure_slack_async_client(...) with a mock first."
        )


@pytest.fixture(scope="session")
def _session_template_db(tmp_path_factory):
    """
    Creates ONE pre-migrated SQLite WAL template database once per pytest worker session
    so individual tests copy a ready-to-use schema instead of executing all DDL migrations.
    """
    from core.database import db_manager

    template_dir = tmp_path_factory.mktemp("db_template")
    template_path = template_dir / "template_izvor.db"
    db_manager.configure_paths(db_path=template_path)
    with db_manager.get_connection() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    db_manager.close_all_connections()

    yield template_path

    db_manager.reset_paths()


@pytest.fixture(autouse=True)
def isolate_database_for_tests(tmp_path, _session_template_db):
    """
    Bulletproof SQLite database isolation for tests.
    Each test gets a dedicated temporary SQLite database copied from the session template.
    """
    from core.database import db_manager

    iso_dir = tmp_path / "_conftest_iso"
    iso_dir.mkdir(parents=True, exist_ok=True)
    test_db_path = iso_dir / "test_izvor.db"
    shutil.copy2(_session_template_db, test_db_path)
    db_manager.configure_paths(db_path=test_db_path)

    yield test_db_path

    db_manager.stop_writer()
    db_manager.close_all_connections()


@pytest.fixture(autouse=True)
def isolate_thread_state_files_for_tests(isolate_database_for_tests):
    """
    Ensures clean thread skills state and thread usage state in SQLite,
    cancels dangling background notes/usage tasks, and guards against wiping production data/izvor.db.
    """
    from core.database import db_manager
    from core.paths import DB_PATH as REAL_DB_PATH
    if "agents.usage_agent" in sys.modules:
        sys.modules["agents.usage_agent"].usage_tracker.clear_all()

    yield

    if "agents.thread_notes_agent" in sys.modules:
        sys.modules["agents.thread_notes_agent"].reset_thread_notes()

    leaked_prod_db = db_manager.db_path.resolve() == REAL_DB_PATH.resolve()
    if leaked_prod_db:
        db_manager.configure_paths(db_path=isolate_database_for_tests)

    if "agents.usage_agent" in sys.modules:
        sys.modules["agents.usage_agent"].usage_tracker.clear_all()

    if leaked_prod_db:
        raise AssertionError(
            "Test reset db_manager back to production data/izvor.db; "
            "restore the isolated test db path instead of calling db_manager.reset_paths()."
        )


@pytest.fixture(autouse=True)
def isolate_mcp_client_for_tests():
    """
    Prevents tests from leaking custom MCP transport factories,
    cached tool discoveries, or custom MCP servers.
    """
    from config_store.system_settings import system_settings_manager

    old_mcp_servers = dict(system_settings_manager.mcp_servers)
    if "services.mcp.client_manager" in sys.modules:
        sys.modules["services.mcp.client_manager"].mcp_client_manager.reset_transport_factory()

    yield

    if "services.mcp.client_manager" in sys.modules:
        sys.modules["services.mcp.client_manager"].mcp_client_manager.reset_transport_factory()
    system_settings_manager.mcp_servers = old_mcp_servers


@pytest.fixture(autouse=True)
def mock_embedding_service_for_tests():
    from services.rag.embeddings import EmbeddingService
    from tests.e2e.guardrail_stub import deterministic_embeddings_fn

    EmbeddingService.configure_embeddings_fn(deterministic_embeddings_fn())
    try:
        yield
    finally:
        EmbeddingService.reset_embeddings_fn()


@pytest.fixture(scope="session")
def _session_guardrail_lancedb_template(tmp_path_factory) -> Path:
    """Builds one pre-seeded LanceDB guardrail template per test session (<2 ms copy per test)."""
    from tests.e2e.guardrail_stub import seed_guardrail_lancedb_dir

    tpl_dir = tmp_path_factory.mktemp("guardrail_lancedb_tpl")
    return seed_guardrail_lancedb_dir(tpl_dir)


@pytest.fixture(autouse=True)
def isolate_guardrail_for_tests(tmp_path, _session_guardrail_lancedb_template: Path):
    """Isolates guardrail LanceDB path with a pre-seeded table so heuristic and semantic checks stay active."""
    from services.security.guardrail import guardrail_service

    iso_dir = tmp_path / "_conftest_iso" / "lancedb"
    shutil.copytree(_session_guardrail_lancedb_template, iso_dir, dirs_exist_ok=True)
    guardrail_service.configure_paths(db_dir=iso_dir)
    guardrail_service.clear_cache()
    yield
    guardrail_service.clear_cache()


@pytest.fixture(autouse=True)
def isolate_system_settings_for_tests(tmp_path, _session_config_templates):
    """
    Prevents tests from modifying config/settings/system_settings.json
    and data/backups/system_settings_backup.json.
    """
    from config_store.system_settings import system_settings_manager

    iso_dir = tmp_path / "_conftest_iso"
    iso_dir.mkdir(parents=True, exist_ok=True)
    temp_sys_settings = iso_dir / "system_settings.json"
    temp_sys_backup = iso_dir / "system_settings_backup.json"

    _write_template(temp_sys_settings, _session_config_templates["system_settings"])
    _write_template(temp_sys_backup, _session_config_templates["system_backup"])

    system_settings_manager.configure_paths(
        settings_file=temp_sys_settings,
        backup_file=temp_sys_backup,
    )
    # DA1-24: services.security must also read the isolated settings file so guardrail /
    # security settings never leak from the tracked production system_settings.json.
    configure_security_settings_file(temp_sys_settings)
    # DA-406: llm_utils fallback file reads must point at the isolated settings file too,
    # so tests never read the tracked production config/settings/system_settings.json.
    configure_llm_settings_file(temp_sys_settings)

    yield

    # Leak guard: a test must never leave the global system_settings_manager on canonical paths.
    _leaked_sys: list[str] = []
    if system_settings_manager.active_settings_file.resolve() == REAL_SYS_SETTINGS_FILE.resolve():
        _leaked_sys.append("active_settings_file")
    _sys_bak = system_settings_manager.active_backup_file
    if _sys_bak is not None and _sys_bak.resolve() == REAL_SYS_BACKUP_FILE.resolve():
        _leaked_sys.append("active_backup_file")
    if _leaked_sys:
        system_settings_manager.configure_paths(
            settings_file=temp_sys_settings,
            backup_file=temp_sys_backup,
        )
        raise AssertionError(
            f"Test left system_settings_manager on canonical repo paths ({', '.join(_leaked_sys)}); "
            "restore the isolated paths via snapshot_paths()/restore_paths() instead of reset_paths()."
        )

    configure_security_settings_file(None)


@pytest.fixture(autouse=True)
def assert_llm_settings_reads_stay_isolated():
    """DA-406 guard: while system_settings_manager runs on custom (test) paths, llm_utils must
    either have its DI providers registered or an overridden settings file — otherwise its
    fallback reads would silently hit the tracked production system_settings.json."""
    yield
    from config_store.system_settings import SYSTEM_SETTINGS_FILE as REAL_SYS_SETTINGS_FILE
    from config_store.system_settings import system_settings_manager

    if system_settings_manager.active_settings_file != REAL_SYS_SETTINGS_FILE:
        override_path = get_llm_settings_file_override()
        assert llm_providers_are_set() or (
            llm_settings_file_is_overridden()
            and override_path is not None
            and override_path.exists()
            and override_path.resolve() != REAL_SYS_SETTINGS_FILE.resolve()
        ), (
            "DA-406 guard tripped: system_settings_manager is isolated to a temp file but "
            "core.llm_utils fallback reads would use the tracked production "
            "config/settings/system_settings.json. Register the DI providers or call "
            "configure_llm_settings_file() in the test/fixture that unsets them. "
            "DEEP-415 (T-4.1): an override pointing at a deleted temp path also trips this guard."
        )


@pytest.fixture(autouse=True)
def isolate_pii_masker_exclusions_for_tests(tmp_path, _session_config_templates):
    """
    Prevents tests from modifying or overwriting production data/state/presidio_skill_exclusions.json.
    Each test gets an isolated copy in tmp_path / "_conftest_iso" of the deterministically
    synthesized OOB skill-exclusions baseline (see _session_config_templates), so results
    are identical on clean CI checkouts and local dev machines.
    """
    iso_dir = tmp_path / "_conftest_iso"
    iso_dir.mkdir(parents=True, exist_ok=True)
    temp_exclusions = iso_dir / "presidio_skill_exclusions.json"

    _write_template(temp_exclusions, _session_config_templates["exclusions"])

    pii_masker.configure_paths(exclusions_file=temp_exclusions)

    yield


@pytest.fixture(autouse=True)
def isolate_downloads_dir_for_tests(request, tmp_path):
    """
    Prevents tests from leaking downloaded test files into data/downloads.
    """
    if "test_paths" in request.node.nodeid:
        yield
        return
    from core.paths import set_downloads_dir_override

    iso_dir = tmp_path / "_conftest_iso"
    iso_dir.mkdir(parents=True, exist_ok=True)
    temp_downloads = iso_dir / "downloads"
    temp_downloads.mkdir(parents=True, exist_ok=True)

    set_downloads_dir_override(temp_downloads)
    yield
    set_downloads_dir_override(None)


@pytest.fixture(autouse=True)
def isolate_flat_histories_and_notes_for_tests(tmp_path):
    """
    Prevents tests from creating flat history and thread note files in real directories.
    Provides fast pacing for multi-turn execution without production test seams.
    """
    from config_store.system_settings import system_settings_manager
    from services.flat_history_recorder import configure_paths as configure_flat_paths, reset_paths as reset_flat_paths
    from services.thread_notes_writer import configure_paths as configure_note_paths, reset_paths as reset_note_paths

    iso_dir = tmp_path / "_conftest_iso"
    iso_dir.mkdir(parents=True, exist_ok=True)
    temp_flat = iso_dir / "flat-histories"
    temp_flat.mkdir(parents=True, exist_ok=True)
    temp_notes = iso_dir / "thread_notes"
    temp_notes.mkdir(parents=True, exist_ok=True)

    orig_pacing = system_settings_manager.debate_turn_pacing_seconds
    orig_pause = system_settings_manager.slack_post_pause_seconds

    system_settings_manager.set_debate_turn_pacing_seconds(0.01, save=False)
    system_settings_manager.set_slack_post_pause_seconds(0.01, save=False)

    configure_flat_paths(temp_flat)
    configure_note_paths(temp_notes)

    yield

    reset_flat_paths()
    reset_note_paths()
    system_settings_manager.set_debate_turn_pacing_seconds(orig_pacing, save=False)
    system_settings_manager.set_slack_post_pause_seconds(orig_pause, save=False)


@pytest.fixture(scope="session")
def _session_skill_registry_baseline():
    """Captures the canonical loaded skill registry once per worker session (DA1-24)."""
    return skill_registry.snapshot_skills_for_tests()


@pytest.fixture(autouse=True)
def isolate_local_tools_and_rag_for_tests(tmp_path):
    """
    DA1-24: isolates services.local_tools (workspace + agents_resources) and the RAG
    singletons (vector_store LanceDB dir, manifest, rag_sync_engine knowledge dir) into
    a per-test temporary directory so tests never dirty the repository workspace or the
    canonical data/.rag_cache.
    """
    from services.local_tools import configure_paths as configure_local_tools_paths, reset_paths as reset_local_tools_paths
    from services.rag.sync_engine import rag_sync_engine

    iso_dir = tmp_path / "_conftest_iso"
    iso_dir.mkdir(parents=True, exist_ok=True)
    temp_ws = iso_dir / "workspace"
    temp_ws.mkdir(parents=True, exist_ok=True)
    temp_res = iso_dir / "agents_resources"
    temp_res.mkdir(parents=True, exist_ok=True)
    temp_rag = iso_dir / "rag"
    temp_rag.mkdir(parents=True, exist_ok=True)

    configure_local_tools_paths(workspace_dir=temp_ws, agents_resources_dir=temp_res)
    rag_sync_engine.configure_paths(
        knowledge_dir=temp_rag / "rag_knowledge",
        db_dir=temp_rag / "lancedb",
        manifest_path=temp_rag / "file_manifest.json",
    )

    yield

    rag_sync_engine.reset_paths()
    reset_local_tools_paths()


@pytest.fixture(scope="session", autouse=True)
def isolate_workspace_tests_for_tests():
    """
    Cleans up any scratch or temporary test files written into agents_resources or workspace
    once per worker session (avoiding cross-worker unlink races under pytest-xdist).
    """
    yield
    from core.paths import AGENTS_RESOURCES_DIR, PROJECT_ROOT

    for base_d in (AGENTS_RESOURCES_DIR, PROJECT_ROOT):
        t_dir = base_d / "tests"
        if t_dir.exists():
            for f in t_dir.glob("*.tmp"):
                try:
                    f.unlink(missing_ok=True)
                except OSError:
                    pass
            for f in t_dir.glob("*scratch*"):
                try:
                    f.unlink(missing_ok=True)
                except OSError:
                    pass


def _mock_usage(prompt: int = 20, completion: int = 10) -> Any:
    """Builds a realistic non-zero token usage object for mocked system-agent LLM calls."""
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
    )


def make_mock_acompletion(agent_turn_handler=None, default_content="Response text"):
    """
    Creates an AsyncMock for litellm.acompletion that automatically handles
    system agent calls (Language Detector, Intent Extractor, Internal Revisor, Discussion Scribe)
    while routing debate agent calls to `agent_turn_handler` or returning a standard mock choice.

    System agents are detected via exact `<system_agent_specification id="...">` markers
    (or the extractor catalog intro phrase) so a bare "intent" substring inside a persona
    prompt (e.g. agent-10007) can never hijack the call away from `agent_turn_handler`.
    Each system-agent branch returns a realistic non-zero `usage` object.
    """
    async def _mock_acompletion(*args, **kwargs):
        messages = kwargs.get("messages") or (
            args[0].get("messages")
            if args and isinstance(args[0], dict)
            else (args[2] if len(args) > 2 else [])
        )
        sys_content = ""
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "system":
                sys_content += str(m.get("content", ""))
        sys_lower = sys_content.lower()

        if 'id="language_detector"' in sys_lower:
            m = MagicMock()
            m.message.content = "English"
            m.message.tool_calls = None
            return MagicMock(choices=[m], usage=_mock_usage(15, 3))

        if 'id="intent_extractor"' in sys_lower or "intent, directive, and parameter extractor" in sys_lower:
            m = MagicMock()
            m.message.content = '{"language": "English", "modifiers": {}, "actions": [], "is_pure_skill_task": false}'
            m.message.tool_calls = None
            return MagicMock(choices=[m], usage=_mock_usage(40, 18))

        if 'id="internalrevisor"' in sys_lower:
            m = MagicMock()
            m.message.content = "NO_HALLUCINATION"
            m.message.tool_calls = None
            return MagicMock(choices=[m], usage=_mock_usage(50, 5))

        if 'id="discussion_scribe_live"' in sys_lower or 'id="discussion_scribe_conclusion"' in sys_lower:
            m = MagicMock()
            m.message.content = "*Core Objective & Problem Statement*\nMock synthesis."
            m.message.tool_calls = None
            return MagicMock(choices=[m], usage=_mock_usage(60, 20))

        if agent_turn_handler is not None:
            res = agent_turn_handler(*args, **kwargs)
            if inspect.isawaitable(res):
                return await res
            return res

        m = MagicMock()
        m.message.content = default_content
        m.message.tool_calls = None
        return MagicMock(choices=[m], usage=_mock_usage())

    return _mock_acompletion


async def async_noop_sleep(*args, **kwargs):
    """Fast async no-op sleep helper for tests."""
    return None


async def noop_intent_extractor(*args, **kwargs):
    """Deterministic no-op IntentExtractor stub for slash/directive parser tests."""
    from core.models import ExtractedIntent

    return ExtractedIntent()


@pytest.fixture(autouse=True)
def guard_unmocked_llm_calls_for_tests(request):
    """
    Fail-closed guard preventing unmocked live LLM API calls during unit/integration tests.
    Records hits so silent exception fallbacks (e.g. IntentExtractor / LanguageDetector)
    cannot mask accidental live API calls. Shared implementation lives in
    tests/_llm_guard_helper.py so tests/e2e/conftest.py can reuse it under --mock (DEEP-416).
    Hits are stashed on the test item so the pytest_runtest_call hookwrapper can surface
    them as a call-phase FAILED (Plan 307 Phase 1) instead of a teardown ERROR.
    """
    from tests._llm_guard_helper import UNMOCKED_LLM_HITS_KEY, fail_closed_llm_guard_scope

    with fail_closed_llm_guard_scope() as unmocked_hits:
        request.node.stash[UNMOCKED_LLM_HITS_KEY] = unmocked_hits
        try:
            yield unmocked_hits
        finally:
            request.node.stash[UNMOCKED_LLM_HITS_KEY] = []


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item):
    """Plan 307 Phase 1: after the call phase, surface any recorded unmocked LLM hits
    as a clean FAILED (when the test body swallowed the RuntimeError) or as a report
    section (when the test already failed), clearing the stash to prevent a duplicate
    teardown ERROR from the fixture's finally-block assert."""
    from tests._llm_guard_helper import report_unmocked_llm_hits_after_call

    outcome = yield
    report_unmocked_llm_hits_after_call(item, outcome)


@pytest.fixture(autouse=True)
def reset_router_and_llm_di_for_tests(_session_skill_registry_baseline):
    """Guarantees that all in-memory DI overrides for router, LLM, slack messages, and usage tracking are cleanly reset."""
    from core.config import (
        configure_token,
        reset_report_timezone,
        reset_token,
        set_admin_credentials_override,
        set_admin_slack_user_ids_override,
        set_internal_revisor_enabled_override,
        set_production_override,
    )
    from core.model_catalog import configure_env_provider, reset_env_provider
    from core.registry import register_llm_attempted_call_recorder
    from core.slack_security import (
        reset_auth_failure_tracker,
        set_trust_proxy_headers_override,
        set_trusted_ip_header_override,
        set_trusted_proxy_cidrs_override,
    )
    from pipeline.spend_governance import spend_governance
    from services.pricing_feeds import (
        clear_feed_cache,
        configure_feed_fetcher,
        reset_feed_fetcher,
    )
    from services.rate_limiter import ip_rate_limiter

    # DA-301: register the real attempted-call recorder so spend-ledger marker tests behave
    # like production (main.py registers the same recorder at startup).
    register_llm_attempted_call_recorder(spend_governance.record_attempted_call)
    from services.readiness import reset_readiness_state
    from services.slack.client_core import (
        configure_slack_async_client,
        reset_slack_async_client,
        reset_slack_caches,
    )
    from services.telemetry import reset_telemetry_state

    async def _noop_feed_fetcher(_url: str):
        return None

    # Isolate model catalog key checks from developer .env during unit/integration tests;
    # tests verifying missing-key fallback explicitly inject their own env via configure_env_provider().
    configure_env_provider(lambda: {})
    clear_feed_cache()
    configure_feed_fetcher(_noop_feed_fetcher)

    # Hard-isolate Slack credentials, admin credentials, async client, caches, and report timezone for every test
    configure_token("")
    set_admin_credentials_override("admin", "")
    configure_slack_async_client(_UnmockedSlackClientGuard())
    reset_slack_caches()
    reset_report_timezone()
    reset_auth_failure_tracker()
    reset_readiness_state()
    reset_telemetry_state()

    yield

    set_internal_revisor_enabled_override(None)
    set_admin_credentials_override(None, None)
    set_admin_slack_user_ids_override(None)
    # DA1-24: reset all leaked global overrides so the next test observes clean defaults
    set_production_override(None)
    set_trust_proxy_headers_override(None)
    set_trusted_proxy_cidrs_override(None)
    set_trusted_ip_header_override(None)
    reset_report_timezone()
    reset_token()
    reset_slack_async_client()
    reset_slack_caches()
    reset_auth_failure_tracker()
    reset_readiness_state()
    reset_telemetry_state()
    reset_llm_completion_fn()
    reset_llm_sleep_fn()
    register_llm_attempted_call_recorder(None)
    reset_env_provider()
    reset_feed_fetcher()
    clear_feed_cache()
    ip_rate_limiter.reset()

    # DEEP-420 (T-4.6): clear the remaining cross-test singletons via public reset helpers —
    # ingress + sibling-resume + thread-IO locks (core.thread_locks, T-2.6; ingress locks moved
    # out of adapters.slack.events, so reset unconditionally rather than gating on the module
    # being imported), live checkpoint claims, and the CSRF burst tracker (api.dependencies, T-1.3).
    from core.thread_locks import (
        reset_sibling_resume_locks,
        reset_thread_ingress_locks,
        reset_thread_io_locks,
    )

    reset_sibling_resume_locks()
    reset_thread_ingress_locks()
    reset_thread_io_locks()
    if "services.turn_checkpoint_store" in sys.modules:
        sys.modules["services.turn_checkpoint_store"].turn_checkpoint_store.reset_live_claims()
    if "api.dependencies" in sys.modules:
        sys.modules["api.dependencies"].reset_csrf_audit_tracker()
    if "services.hitl" in sys.modules:
        # Plan 299 (T-4.3): reset the HITL prune throttle so one test's prune timestamp never
        # suppresses another test's deterministic prune.
        sys.modules["services.hitl"].reset_hitl_prune_throttle()
    if "services.audit_logger" in sys.modules:
        sys.modules["services.audit_logger"].set_main_event_loop(None)
        # Plan 299 (T-4.3): cancel/clear stray background audit alert tasks between tests.
        sys.modules["services.audit_logger"].reset_background_audit_tasks()
    skill_registry.restore_skills_for_tests(_session_skill_registry_baseline)
    if "orchestration.agent_router" in sys.modules:
        router_mod = sys.modules["orchestration.agent_router"]
        router_mod.reset_router_sleep_fn()
        router_mod.reset_router_deps()
        router_mod.reset_guardrail_checker()
    if "services.web_tools" in sys.modules:
        web_mod = sys.modules["services.web_tools"]
        web_mod.reset_web_search_fn()
        web_mod.reset_web_fetch_fn()
    if "orchestration.thread_state" in sys.modules:
        tsm = sys.modules["orchestration.thread_state"].thread_state_manager
        tsm.reset_capacity()
        tsm.reset_task_dispatcher()
        tsm.reset_all()  # DA-403: also clears retry queue/generations/tasks + runs reset hooks
    if "pipeline.spend_governance" in sys.modules:
        sys.modules["pipeline.spend_governance"].spend_governance.clear_all_sessions()
    if "services.slack.messages" in sys.modules:
        msg_mod = sys.modules["services.slack.messages"]
        msg_mod.reset_post_agent_response()
        msg_mod.reset_fetch_thread_history()
        msg_mod.reset_post_system_message()
    if "services.slack.files" in sys.modules:
        sys.modules["services.slack.files"].reset_fetch_thread_files()
    if "services.slack.views" in sys.modules:
        sys.modules["services.slack.views"].reset_app_home_publish_cache()
    if "agents" in sys.modules:
        agents_mod = sys.modules["agents"]
        agents_mod.reset_record_thread_tokens()
        agents_mod.reset_calculate_thread_costs()
        agents_mod.reset_trigger_usage_update()
        agents_mod.reset_trigger_thread_notes_update()
    if "nlp.intent_extractor" in sys.modules:
        sys.modules["nlp.intent_extractor"].reset_intent_extractor()
    if "services.rag.embeddings" in sys.modules:
        sys.modules["services.rag.embeddings"].EmbeddingService.reset_embeddings_fn()

    from services.audit_logger import reset_audit_hmac_keyring_override, set_audit_hmac_secret_override

    set_audit_hmac_secret_override(None)
    reset_audit_hmac_keyring_override()
    _wire_default_ioc_hooks()

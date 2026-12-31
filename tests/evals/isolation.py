from __future__ import annotations

import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = PROJECT_ROOT / "engine"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))


@dataclass(frozen=True)
class EvalIsolationPaths:
    """Isolated temporary directory layout yielded by eval_isolation()."""

    root: Path
    lancedb_dir: Path
    agents_resources_dir: Path
    guardrail_seeded: bool
    custom_settings_applied: bool = False
    custom_agent_models: dict[str, str] = field(default_factory=dict)


@contextmanager
def eval_isolation(
    copy_guardrail_signatures: bool = False,
    *,
    record_test_spend: bool = True,
    run_id: str | None = None,
    test_spend_target_db: Path | None = None,
    include_custom_settings: bool | None = None,
    custom_settings_source: Path | None = None,
) -> Iterator[EvalIsolationPaths]:
    """
    Isolates all mutable Izvor singletons (SQLite DB, settings, backups, audit logs,
    flat histories, thread notes, local_tools sandbox, LanceDB guardrail) into a temporary
    directory while preserving real LLM/embedding API access and remaining safe under pytest.

    Plan 299 (T-4.1): every mutation (LLM guard / completion fn / env provider /
    EmbeddingService overrides, TemporaryDirectory setup, all configure_paths()/.load()/
    IoC-hook wiring, and the yield itself) is wrapped in try/finally — the exact pre-entry
    state is snapshotted before any mutation and restored on every exit path, including
    mid-setup failures.
    """
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file)
    else:
        load_dotenv()

    from config_store.agent_settings import (
        BACKUP_FILE as REAL_BACKUP_FILE,
        SETTINGS_FILE as REAL_SETTINGS_FILE,
        SYSTEM_AGENT_BACKUP_FILE as REAL_SYS_AGENT_BACKUP_FILE,
        SYSTEM_AGENT_SETTINGS_FILE as REAL_SYS_AGENT_SETTINGS_FILE,
        settings_manager,
    )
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
    from core.database import db_manager
    from core.llm_utils import (
        configure_default_llm_guard,
        configure_llm_settings_file,
        get_default_llm_guard,
        get_llm_settings_file_override,
        get_pii_masker_instance,
        reset_default_llm_guard,
        reset_llm_completion_fn,
        reset_llm_settings_file,
        set_pii_masker_instance,
    )
    from core.model_catalog import configure_env_provider, get_env_provider, reset_env_provider
    from core.paths import (
        AGENT_CUSTOM_BACKUP_FILE as REAL_CUSTOM_BACKUP_FILE,
        AGENT_SETTINGS_CUSTOM_FILE as REAL_CUSTOM_SETTINGS_FILE,
        PRESIDIO_SKILL_EXCLUSIONS_FILE,
        WORKFLOWS_DIR as REAL_WORKFLOWS_DIR,
    )
    from services.audit_logger import audit_logger
    from services.flat_history_recorder import (
        configure_paths as configure_flat_paths,
        reset_paths as reset_flat_paths,
        restore_paths as restore_flat_paths,
        snapshot_paths as snapshot_flat_paths,
    )
    from services.local_tools import (
        configure_paths as configure_local_tools_paths,
        reset_paths as reset_local_tools_paths,
        restore_paths as restore_local_tools_paths,
        snapshot_paths as snapshot_local_tools_paths,
    )
    from services.pricing_service import (
        PRICING_CACHE_FILE as REAL_PRICING_CACHE_FILE,
        pricing_service,
    )
    from services.rag.config import LANCEDB_DIR as REAL_LANCEDB_DIR
    from services.rag.embeddings import EmbeddingService
    from services.security import configure_security_settings_file, get_security_settings_file_override
    from services.security.guardrail import GUARDRAIL_META_FILENAME, guardrail_service
    from services.security.pii_masker import pii_masker
    from services.thread_notes_writer import (
        configure_paths as configure_note_paths,
        reset_paths as reset_note_paths,
        restore_paths as restore_note_paths,
        snapshot_paths as snapshot_note_paths,
    )
    from skills.registry import skill_registry

    in_pytest = bool(os.getenv("PYTEST_CURRENT_TEST"))
    effective_include_custom = (
        (not in_pytest) if include_custom_settings is None else bool(include_custom_settings)
    )
    # Plan 299 (T-4.1 / CHK-295-06): snapshot EVERY mutable singleton/path BEFORE mutating
    # anything, so the outer finally restores the exact pre-entry state on every exit path
    # (normal exit, exception inside the isolated run, or mid-setup failure).
    prev_default_llm_guard = get_default_llm_guard()
    prev_env_provider = get_env_provider()
    prev_embeddings_fn = EmbeddingService.get_embeddings_fn()
    prev_db_path = db_manager.db_path
    prev_audit_dir = audit_logger.audit_dir
    prev_pricing_cache = pricing_service.active_cache_file
    prev_settings_file = settings_manager.default_settings_file
    prev_backup_file = settings_manager.default_backup_file
    prev_custom_settings_file = settings_manager.default_custom_settings_file
    prev_custom_backup_file = settings_manager.default_custom_backup_file
    prev_state_file = settings_manager.default_agent_state_file
    prev_state_backup_file = settings_manager.default_agent_state_backup_file
    prev_sys_agent_file = settings_manager.default_system_agent_settings_file
    prev_sys_agent_backup = settings_manager.default_system_agent_backup_file
    prev_workflows_dir = settings_manager.workflow_manager.workflows_dir
    prev_app_settings = app_settings_manager.default_settings_file
    prev_app_backup = app_settings_manager.default_backup_file
    prev_sys_settings = system_settings_manager.default_settings_file
    prev_sys_backup = system_settings_manager.default_backup_file
    prev_exclusions_file = pii_masker.active_exclusions_file
    # Plan 283: snapshot the injected PII masker + NER flag so eval_isolation can wire the
    # shared masker into core.llm_utils (standalone eval runs never import main/conftest) and
    # restore both on exit.
    prev_pii_masker = get_pii_masker_instance()
    prev_ner_enabled = pii_masker.ner_enabled
    prev_guardrail_dir = guardrail_service.db_dir
    # DEEP-415 (T-4.1): snapshot every path override via public snapshot/getter APIs so the
    # finally block can restore the exact pre-entry state — never leaving a deleted temp
    # path behind and never reverting conftest isolation back to live repo directories.
    prev_llm_settings_file = get_llm_settings_file_override()
    prev_security_settings_file = get_security_settings_file_override()
    prev_local_tools_paths = snapshot_local_tools_paths()
    prev_note_paths = snapshot_note_paths()
    prev_flat_paths = snapshot_flat_paths()

    try:
        reset_default_llm_guard()
        reset_llm_completion_fn()
        reset_env_provider()
        EmbeddingService.reset_embeddings_fn()
        with tempfile.TemporaryDirectory(prefix="izvor_eval_", ignore_cleanup_errors=True) as tmp_str:
            iso = Path(tmp_str)
            audit_dir = iso / "audit"
            audit_dir.mkdir(parents=True, exist_ok=True)
            temp_flat = iso / "flat-histories"
            temp_flat.mkdir(parents=True, exist_ok=True)
            temp_notes = iso / "thread_notes"
            temp_notes.mkdir(parents=True, exist_ok=True)
            temp_res = iso / "agents_resources"
            temp_res.mkdir(parents=True, exist_ok=True)
            temp_lancedb = iso / "lancedb"
            temp_lancedb.mkdir(parents=True, exist_ok=True)

            temp_pricing = iso / "model_pricing_cache.json"
            if REAL_PRICING_CACHE_FILE.exists():
                shutil.copy2(REAL_PRICING_CACHE_FILE, temp_pricing)

            temp_settings = iso / "agent_settings.json"
            temp_backup = iso / "agent_settings_backup.json"
            temp_custom = iso / "agent_settings_custom.json"
            temp_custom_bak = iso / "agent_settings_custom_backup.json"
            temp_sys_ag = iso / "system_agent_settings.json"
            temp_sys_ag_bak = iso / "system_agent_settings_backup.json"
            if REAL_SETTINGS_FILE.exists():
                shutil.copy2(REAL_SETTINGS_FILE, temp_settings)
            if REAL_BACKUP_FILE.exists():
                shutil.copy2(REAL_BACKUP_FILE, temp_backup)
            if effective_include_custom:
                src_custom = (
                    Path(custom_settings_source)
                    if custom_settings_source is not None
                    else REAL_CUSTOM_SETTINGS_FILE
                )
                if src_custom.exists():
                    shutil.copy2(src_custom, temp_custom)
                if custom_settings_source is None and REAL_CUSTOM_BACKUP_FILE.exists():
                    shutil.copy2(REAL_CUSTOM_BACKUP_FILE, temp_custom_bak)
            if REAL_SYS_AGENT_SETTINGS_FILE.exists():
                shutil.copy2(REAL_SYS_AGENT_SETTINGS_FILE, temp_sys_ag)
            if REAL_SYS_AGENT_BACKUP_FILE.exists():
                shutil.copy2(REAL_SYS_AGENT_BACKUP_FILE, temp_sys_ag_bak)

            temp_wf = iso / "workflows"
            temp_wf.mkdir(parents=True, exist_ok=True)
            wf_source_dir = prev_workflows_dir if prev_workflows_dir.exists() else REAL_WORKFLOWS_DIR
            if wf_source_dir.exists():
                for wf_file in wf_source_dir.glob("*.json"):
                    shutil.copy2(wf_file, temp_wf / wf_file.name)

            temp_app = iso / "app_settings.json"
            temp_app_bak = iso / "app_settings_backup.json"
            if REAL_APP_SETTINGS_FILE.exists():
                shutil.copy2(REAL_APP_SETTINGS_FILE, temp_app)
            if REAL_APP_BACKUP_FILE.exists():
                shutil.copy2(REAL_APP_BACKUP_FILE, temp_app_bak)

            temp_sys = iso / "system_settings.json"
            temp_sys_bak = iso / "system_settings_backup.json"
            if REAL_SYS_SETTINGS_FILE.exists():
                shutil.copy2(REAL_SYS_SETTINGS_FILE, temp_sys)
            if REAL_SYS_BACKUP_FILE.exists():
                shutil.copy2(REAL_SYS_BACKUP_FILE, temp_sys_bak)

            temp_excl = iso / "presidio_skill_exclusions.json"
            if PRESIDIO_SKILL_EXCLUSIONS_FILE.exists():
                shutil.copy2(PRESIDIO_SKILL_EXCLUSIONS_FILE, temp_excl)

            guardrail_seeded = False
            if copy_guardrail_signatures:
                real_guardrail_table = REAL_LANCEDB_DIR / "guardrail_signatures.lance"
                if real_guardrail_table.exists():
                    shutil.copytree(
                        real_guardrail_table,
                        temp_lancedb / "guardrail_signatures.lance",
                        dirs_exist_ok=True,
                    )
                    guardrail_seeded = True
                    real_guardrail_meta = REAL_LANCEDB_DIR / GUARDRAIL_META_FILENAME
                    if real_guardrail_meta.exists():
                        shutil.copy2(
                            real_guardrail_meta, temp_lancedb / GUARDRAIL_META_FILENAME
                        )

            audit_logger.configure_paths(audit_dir=audit_dir)
            pricing_service.configure_paths(cache_file=temp_pricing)
            settings_manager.configure_paths(
                settings_file=temp_settings,
                backup_file=temp_backup,
                custom_settings_file=temp_custom,
                custom_backup_file=temp_custom_bak,
                agent_state_file=iso / "agent_state.json",
                agent_state_backup_file=iso / "agent_state_backup.json",
                system_agent_settings_file=temp_sys_ag,
                system_agent_backup_file=temp_sys_ag_bak,
                workflows_dir=temp_wf,
            )
            settings_manager.load()
            agent_sources = settings_manager.get_agent_sources()
            removed_defaults = settings_manager.get_removed_default_agents()
            custom_agent_models = {
                aid: str(settings_manager.agents_config[aid].get("model") or "")
                for aid in sorted(agent_sources)
                if agent_sources[aid] in ("custom", "custom_override")
                and aid in settings_manager.agents_config
            }
            custom_settings_applied = bool(removed_defaults) or bool(custom_agent_models)
            app_settings_manager.configure_paths(settings_file=temp_app, backup_file=temp_app_bak)
            app_settings_manager.load()
            system_settings_manager.configure_paths(settings_file=temp_sys, backup_file=temp_sys_bak)
            system_settings_manager.load()
            # DA1-24: services.security and llm_utils fallback reads must follow the isolated
            # settings file too, never the tracked production config/settings/system_settings.json.
            configure_security_settings_file(temp_sys)
            configure_llm_settings_file(temp_sys)
            pii_masker.configure_paths(exclusions_file=temp_excl)
            # Plan 285: on a clean checkout the canonical exclusions file is absent — synthesize
            # the OOB skill-exclusions baseline into the isolated temp file before use.
            skill_registry.ensure_loaded()
            if not temp_excl.exists():
                pii_masker.sync_skill_exclusions()
            # Plan 283: standalone eval runs must mask outbound PII exactly like the app — inject the
            # shared masker into core.llm_utils and force Presidio NER on for the isolated run.
            set_pii_masker_instance(pii_masker)
            pii_masker.configure_ner_enabled(True)
            db_manager.configure_paths(db_path=iso / "eval_izvor.db")
            configure_flat_paths(temp_flat)
            configure_note_paths(temp_notes)
            configure_local_tools_paths(workspace_dir=PROJECT_ROOT, agents_resources_dir=temp_res)
            guardrail_service.clear_cache()
            guardrail_service.configure_paths(db_dir=temp_lancedb)
            if not in_pytest:
                # DEEP-415 (T-4.1): standalone eval CLI runs never import main.py/conftest, so
                # wire the same production IoC hooks here (main.py:55-73) with lazy imports.
                _wire_standalone_ioc_hooks()

            try:
                yield EvalIsolationPaths(
                    root=iso,
                    lancedb_dir=temp_lancedb,
                    agents_resources_dir=temp_res,
                    guardrail_seeded=guardrail_seeded,
                    custom_settings_applied=custom_settings_applied,
                    custom_agent_models=custom_agent_models,
                )
            finally:
                # Inner finally runs while the isolated temp dir still exists: flush/stop the
                # DB writer and sync test spend BEFORE TemporaryDirectory cleanup deletes the
                # eval DB. All override restoration happens in the outer finally below.
                db_manager.stop_writer()
                db_manager.close_all_connections()
                # DA1-21: never sync spend into the canonical data/izvor.db when running under
                # pytest without an explicit isolated test_spend_target_db.
                if record_test_spend and not (in_pytest and test_spend_target_db is None):
                    try:
                        from pipeline.spend_governance import sync_spend_ledger_to_test_ledger

                        sync_spend_ledger_to_test_ledger(
                            iso / "eval_izvor.db",
                            target_db_path=test_spend_target_db,
                            source="eval",
                            run_id=run_id,
                        )
                    except Exception:  # noqa: BLE001
                        pass
    finally:
        # Plan 299 (T-4.1 / CHK-295-06): the outer finally runs on EVERY exit path — normal
        # exit, exception inside the isolated run, or mid-setup failure — after
        # TemporaryDirectory cleanup, restoring the exact pre-entry singleton/path state.
        set_pii_masker_instance(prev_pii_masker)
        pii_masker.configure_ner_enabled(prev_ner_enabled)
        guardrail_service.clear_cache()
        db_manager.stop_writer()
        configure_security_settings_file(prev_security_settings_file)
        if in_pytest:
            # Restore the exact pre-entry overrides (snapshot APIs), never reset_paths()
            # which would drop back to live repo directories.
            configure_llm_settings_file(prev_llm_settings_file)
            db_manager.configure_paths(db_path=prev_db_path)
            audit_logger.configure_paths(audit_dir=prev_audit_dir)
            pricing_service.configure_paths(cache_file=prev_pricing_cache)
            settings_manager.configure_paths(
                settings_file=prev_settings_file,
                backup_file=prev_backup_file,
                custom_settings_file=prev_custom_settings_file,
                custom_backup_file=prev_custom_backup_file,
                agent_state_file=prev_state_file,
                agent_state_backup_file=prev_state_backup_file,
                system_agent_settings_file=prev_sys_agent_file,
                system_agent_backup_file=prev_sys_agent_backup,
                workflows_dir=prev_workflows_dir,
            )
            app_settings_manager.configure_paths(
                settings_file=prev_app_settings,
                backup_file=prev_app_backup,
            )
            system_settings_manager.configure_paths(
                settings_file=prev_sys_settings,
                backup_file=prev_sys_backup,
            )
            # Restore the pre-entry default LLM guard, env provider, and embeddings override,
            # then reload each settings manager's in-memory config from its restored (per-test
            # isolated) settings file, so no config loaded from the deleted eval temp dir leaks
            # into the next test.
            configure_default_llm_guard(prev_default_llm_guard)
            configure_env_provider(prev_env_provider)
            EmbeddingService.configure_embeddings_fn(prev_embeddings_fn)
            if prev_settings_file.exists():
                settings_manager.load()
            if prev_app_settings.exists():
                app_settings_manager.load()
            if prev_sys_settings.exists():
                system_settings_manager.load()
            pii_masker.configure_paths(exclusions_file=prev_exclusions_file)
            guardrail_service.configure_paths(db_dir=prev_guardrail_dir)
            restore_local_tools_paths(prev_local_tools_paths)
            restore_note_paths(prev_note_paths)
            restore_flat_paths(prev_flat_paths)
        else:
            guardrail_service.reset_paths()
            reset_llm_settings_file()
            reset_env_provider()
            EmbeddingService.reset_embeddings_fn()
            reset_local_tools_paths()
            reset_note_paths()
            reset_flat_paths()
            db_manager.reset_paths()
            pii_masker.reset_paths()
            system_settings_manager.reset_paths()
            app_settings_manager.reset_paths()
            settings_manager.reset_paths()
            pricing_service.reset_paths()
            audit_logger.reset_paths()
        db_manager.close_all_connections()


def inspect_eval_custom_settings(
    include_custom_settings: bool | None = True,
    custom_settings_source: Path | None = None,
) -> tuple[bool, dict[str, str]]:
    """Probes effective custom overlay application and agent model overrides in an isolated temp dir."""
    if include_custom_settings is False:
        return False, {}
    with eval_isolation(
        record_test_spend=False,
        include_custom_settings=include_custom_settings,
        custom_settings_source=custom_settings_source,
    ) as iso:
        return iso.custom_settings_applied, dict(iso.custom_agent_models)


def _wire_standalone_ioc_hooks() -> None:
    """DEEP-415 (T-4.1): wires the production IoC hooks (mirroring main.py:55-73) for
    standalone eval CLI runs that never import main.py or tests/conftest.py. All imports
    are lazy so loading this module stays cheap."""
    from config_store.agent_settings import register_on_agents_changed, set_prompt_builder_hook
    from core.llm_utils import set_pii_masker_instance
    from core.registry import (
        register_llm_attempted_call_recorder,
        register_token_recorder,
        set_default_workspace_adapter_factory,
        set_initial_agents_provider,
        set_thread_state_provider,
    )
    from core.slack_security import set_audit_logger_hook, set_secret_scanner_hook
    from prompts.builder import build_agent_prompt
    from services.audit_logger import log_audit_event
    from services.retention_service import register_thread_drain_hook, register_thread_purge_hook
    from services.security import scan_output_for_secrets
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

    from pipeline.spend_governance import spend_governance

    set_audit_logger_hook(log_audit_event)
    set_secret_scanner_hook(scan_output_for_secrets)
    set_pii_masker_instance(pii_masker)
    set_prompt_builder_hook(build_agent_prompt)
    register_on_agents_changed(pii_masker.refresh_allowlist)
    set_default_workspace_adapter_factory(_lazy_workspace_adapter)
    register_token_recorder(_lazy_record_thread_tokens)
    register_llm_attempted_call_recorder(spend_governance.record_attempted_call)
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


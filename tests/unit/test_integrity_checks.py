"""
Tests for the centralized AppIntegrityValidator in core/integrity_checks.py.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from config_store.agent_settings import AgentSettingsManager
from config_store.startup_diagnostics import StartupDiagnosticsManager, startup_diagnostics
from config_store.system_settings import SystemSettingsManager
from orchestration.integrity_checks import AppIntegrityValidator
from skills.registry import SkillRegistry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_payload(*agent_ids: str, names: dict[str, str] | None = None) -> dict:
    """Build a minimal valid payload with the given agent IDs."""
    agents = {}
    for aid in agent_ids:
        label = (names or {}).get(aid, aid)
        agents[aid] = {
            "name": label,
            "displayname": f"Display {label}",
            "model": "anthropic/claude-opus-5-5",
            "username": label,
            "icon_url": "avatars/img.png",
            "is_short_output": False,
            "skills": [],
        }
    return {"agents": agents}


def _write_persona(personas_dir: Path, agent_id: str) -> None:
    """Create a dummy persona .md file."""
    (personas_dir / f"{agent_id}.md").write_text(f"# {agent_id}", encoding="utf-8")


def _write_workflow(workflows_dir: Path, name: str, chain_refs: list[str], mode: str = "sandwich") -> None:
    """Create a minimal workflow JSON file."""
    if mode == "fixed":
        wf = {"id": name, "mode": "fixed", "fixed_config": {"chain": chain_refs}, "sandwich_config": {}}
    else:
        wf = {"id": name, "mode": "sandwich", "sandwich_config": {"start_chain": chain_refs, "end_chain": []}, "fixed_config": {"chain": []}}
    (workflows_dir / f"{name}.json").write_text(json.dumps(wf), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. check_agent_id_format
# ---------------------------------------------------------------------------

class TestAgentIdFormat:
    def test_valid_ids_pass(self):
        payload = _make_payload("agent-10001", "agent-99999")
        result = AppIntegrityValidator.check_agent_id_format(payload)
        assert set(result["agents"].keys()) == {"agent-10001", "agent-99999"}

    def test_malformed_ids_removed(self):
        payload = _make_payload("agent-10001")
        payload["agents"]["BadAgent"] = {"name": "Bad"}
        payload["agents"]["agent_no_dash"] = {"name": "NoDash"}
        payload["agents"]["agent-"] = {"name": "Empty"}
        result = AppIntegrityValidator.check_agent_id_format(payload)
        assert list(result["agents"].keys()) == ["agent-10001"]

    def test_no_agents_key_is_noop(self):
        payload = {"some_other_key": "value"}
        result = AppIntegrityValidator.check_agent_id_format(payload)
        assert result == payload

    def test_arbitrary_digit_length(self):
        payload = _make_payload("agent-1", "agent-123456789")
        result = AppIntegrityValidator.check_agent_id_format(payload)
        assert set(result["agents"].keys()) == {"agent-1", "agent-123456789"}


# ---------------------------------------------------------------------------
# 2. check_duplicate_agent_names
# ---------------------------------------------------------------------------

class TestDuplicateAgentNames:
    def test_unique_names_no_warning(self, caplog):
        payload = _make_payload("agent-10001", "agent-10002")
        payload["agents"]["agent-10001"]["name"] = "Alpha"
        payload["agents"]["agent-10002"]["name"] = "Beta"
        AppIntegrityValidator.check_duplicate_agent_names(payload)
        assert "Duplicate agent name" not in caplog.text

    def test_duplicate_names_warn(self, caplog):
        payload = _make_payload("agent-10001", "agent-10002")
        payload["agents"]["agent-10001"]["username"] = "SameName"
        payload["agents"]["agent-10002"]["username"] = "samename"
        result = AppIntegrityValidator.check_duplicate_agent_names(payload)
        assert "Duplicate agent username" in caplog.text
        # Both agents are kept (warning only)
        assert len(result["agents"]) == 2

    def test_duplicate_displaynames_and_system_collision_warn(self, caplog):
        payload = _make_payload("agent-10001", "agent-10002", "agent-10003")
        payload["agents"]["agent-10001"]["displayname"] = "Shared Display"
        payload["agents"]["agent-10002"]["displayname"] = "shared display"
        payload["agents"]["agent-10003"]["username"] = "challenger"
        sys_agents = {"Challenger": {"username": "Challenger", "displayname": "Dialectical Challenger"}}
        AppIntegrityValidator.check_duplicate_agent_names(payload, system_agents_config=sys_agents)
        assert "Duplicate agent displayname" in caplog.text
        assert "collides (case-insensitive) with system agent 'Challenger'" in caplog.text

    def test_missing_name_ignored(self, caplog):
        payload = _make_payload("agent-10001")
        del payload["agents"]["agent-10001"]["name"]
        AppIntegrityValidator.check_duplicate_agent_names(payload)
        assert "Duplicate agent name" not in caplog.text


# ---------------------------------------------------------------------------
# 3. check_missing_prompt_files
# ---------------------------------------------------------------------------

class TestMissingPromptFiles:
    def test_all_files_present(self, tmp_path):
        personas = tmp_path / "personas"
        personas.mkdir()
        _write_persona(personas, "agent-10001")
        _write_persona(personas, "agent-10002")
        payload = _make_payload("agent-10001", "agent-10002")
        result = AppIntegrityValidator.check_missing_prompt_files(payload, personas)
        assert len(result["agents"]) == 2

    def test_missing_file_removes_agent(self, tmp_path):
        personas = tmp_path / "personas"
        personas.mkdir()
        _write_persona(personas, "agent-10001")
        # agent-10002 has no file
        payload = _make_payload("agent-10001", "agent-10002")
        result = AppIntegrityValidator.check_missing_prompt_files(payload, personas)
        assert list(result["agents"].keys()) == ["agent-10001"]


# ---------------------------------------------------------------------------
# 4. check_workflow_references
# ---------------------------------------------------------------------------

class TestWorkflowReferences:
    def test_valid_references_no_warning(self, tmp_path, caplog):
        wf_dir = tmp_path / "workflows"
        wf_dir.mkdir()
        _write_workflow(wf_dir, "test_wf", ["agent-10001", "agent-10002"])
        payload = _make_payload("agent-10001", "agent-10002")
        AppIntegrityValidator.check_workflow_references(payload, wf_dir)
        assert "not present in agent_settings" not in caplog.text

    def test_dangling_reference_warns(self, tmp_path, caplog):
        wf_dir = tmp_path / "workflows"
        wf_dir.mkdir()
        _write_workflow(wf_dir, "test_wf", ["agent-10001", "agent-99999"])
        payload = _make_payload("agent-10001")
        AppIntegrityValidator.check_workflow_references(payload, wf_dir)
        assert "agent-99999" in caplog.text
        assert "not present in agent_settings" in caplog.text

    def test_fixed_mode_references(self, tmp_path, caplog):
        wf_dir = tmp_path / "workflows"
        wf_dir.mkdir()
        _write_workflow(wf_dir, "fixed_wf", ["agent-10001", "agent-55555"], mode="fixed")
        payload = _make_payload("agent-10001")
        AppIntegrityValidator.check_workflow_references(payload, wf_dir)
        assert "agent-55555" in caplog.text

    def test_missing_workflows_dir_noop(self, tmp_path):
        payload = _make_payload("agent-10001")
        result = AppIntegrityValidator.check_workflow_references(payload, tmp_path / "nonexistent")
        assert len(result["agents"]) == 1

    def test_engine_workflows_dir_dangling_reference_warns(self, tmp_path, caplog):
        wf_dir = tmp_path / "workflows"
        wf_dir.mkdir()
        eng_dir = tmp_path / "engine_workflows"
        eng_dir.mkdir()
        _write_workflow(eng_dir, "default_review_flow", ["agent-10001", "agent-10017"], mode="fixed")
        payload = _make_payload("agent-10001")
        AppIntegrityValidator.check_workflow_references(payload, wf_dir, engine_workflows_dir=eng_dir)
        assert "agent-10017" in caplog.text
        assert "not present in agent_settings" in caplog.text

    def test_engine_workflows_dir_scanned_even_when_user_workflows_dir_missing(self, tmp_path, caplog):
        eng_dir = tmp_path / "engine_workflows"
        eng_dir.mkdir()
        _write_workflow(eng_dir, "default_review_flow", ["agent-10001", "agent-10017"], mode="fixed")
        payload = _make_payload("agent-10001")
        AppIntegrityValidator.check_workflow_references(
            payload,
            tmp_path / "missing_user_workflows",
            engine_workflows_dir=eng_dir,
        )
        assert "agent-10017" in caplog.text


# ---------------------------------------------------------------------------
# 5. check_orphaned_persona_files
# ---------------------------------------------------------------------------

class TestOrphanedPersonaFiles:
    def test_no_orphans(self, tmp_path, caplog):
        personas = tmp_path / "personas"
        personas.mkdir()
        _write_persona(personas, "agent-10001")
        payload = _make_payload("agent-10001")
        AppIntegrityValidator.check_orphaned_persona_files(payload, personas)
        assert "Orphaned persona file" not in caplog.text

    def test_orphan_detected(self, tmp_path, caplog):
        personas = tmp_path / "personas"
        personas.mkdir()
        _write_persona(personas, "agent-10001")
        _write_persona(personas, "agent-99999")  # orphan
        payload = _make_payload("agent-10001")
        AppIntegrityValidator.check_orphaned_persona_files(payload, personas)
        assert "agent-99999.md" in caplog.text

    def test_stray_non_agent_persona_flagged(self, tmp_path, caplog):
        """Stray non-agent-*.md files inside config/personas/ must be flagged."""
        personas = tmp_path / "personas"
        personas.mkdir()
        (personas / "Visionary.md").write_text("# Stray", encoding="utf-8")
        payload = _make_payload("agent-10001")
        _write_persona(personas, "agent-10001")
        AppIntegrityValidator.check_orphaned_persona_files(payload, personas)
        assert "Stray or misnamed persona file 'Visionary.md'" in caplog.text


# ---------------------------------------------------------------------------
# 6. check_model_strings
# ---------------------------------------------------------------------------

class TestModelStrings:
    def test_valid_model_no_warning(self, caplog):
        payload = _make_payload("agent-10001")
        AppIntegrityValidator.check_model_strings(payload)
        assert "model" not in caplog.text.lower() or "INTEGRITY" not in caplog.text

    def test_empty_model_warns(self, caplog):
        payload = _make_payload("agent-10001")
        payload["agents"]["agent-10001"]["model"] = ""
        AppIntegrityValidator.check_model_strings(payload)
        assert "empty or missing" in caplog.text

    def test_no_slash_warns(self, caplog):
        payload = _make_payload("agent-10001")
        payload["agents"]["agent-10001"]["model"] = "gpt-4o"
        AppIntegrityValidator.check_model_strings(payload)
        assert "provider/model" in caplog.text


# ---------------------------------------------------------------------------
# 7. check_duplicate_ids_in_raw_json
# ---------------------------------------------------------------------------

class TestDuplicateIdsRawJson:
    def test_no_duplicates(self):
        raw = json.dumps({"agents": {"agent-10001": {}, "agent-10002": {}}})
        dupes = AppIntegrityValidator.check_duplicate_ids_in_raw_json(raw)
        assert dupes == []

    def test_duplicate_detected(self, caplog):
        # Build raw JSON with duplicate key manually
        raw = '{"agents": {"agent-10001": {"name": "A"}, "agent-10001": {"name": "B"}}}'
        dupes = AppIntegrityValidator.check_duplicate_ids_in_raw_json(raw)
        assert "agent-10001" in dupes
        assert "Duplicate JSON key" in caplog.text

    def test_invalid_json_returns_empty(self):
        dupes = AppIntegrityValidator.check_duplicate_ids_in_raw_json("{broken json")
        assert dupes == []


# ---------------------------------------------------------------------------
# run_all_checks integration
# ---------------------------------------------------------------------------

class TestRunAllChecks:
    def test_clean_payload_passes(self, tmp_path):
        personas = tmp_path / "personas"
        personas.mkdir()
        wf_dir = tmp_path / "workflows"
        wf_dir.mkdir()
        avatars = tmp_path / "avatars"
        avatars.mkdir()
        (avatars / "img.png").write_bytes(b"png")
        rag_dir = tmp_path / "rag_knowledge"
        rag_dir.mkdir()

        _write_persona(personas, "agent-10001")
        _write_persona(personas, "agent-10002")
        _write_workflow(wf_dir, "test_wf", ["agent-10001"])

        payload = _make_payload("agent-10001", "agent-10002")
        result = AppIntegrityValidator.run_all_checks(
            payload,
            personas_dir=personas,
            workflows_dir=wf_dir,
            avatars_dir=avatars,
            engine_avatars_dir=tmp_path / "empty_engine_avatars",
            rag_knowledge_dir=rag_dir,
        )
        assert set(result["agents"].keys()) == {"agent-10001", "agent-10002"}

    def test_bad_id_and_missing_file_both_filtered(self, tmp_path):
        personas = tmp_path / "personas"
        personas.mkdir()
        wf_dir = tmp_path / "workflows"
        wf_dir.mkdir()

        _write_persona(personas, "agent-10001")
        # agent-10002 has a persona file but BadAgent does not
        # BadAgent has wrong format, agent-10002 has no persona file
        payload = _make_payload("agent-10001", "agent-10002")
        payload["agents"]["BadAgent"] = {"name": "Bad", "model": "x/y"}

        result = AppIntegrityValidator.run_all_checks(
            payload, personas_dir=personas, workflows_dir=wf_dir
        )
        # BadAgent removed by ID check, agent-10002 removed by missing prompt
        assert list(result["agents"].keys()) == ["agent-10001"]


# ---------------------------------------------------------------------------
# 8. check_system_agent_settings_integrity
# ---------------------------------------------------------------------------

class TestSystemAgentSettingsIntegrity:
    def _write_system_prompts(self, sys_prompts_dir: Path) -> None:
        sys_prompts_dir.mkdir(parents=True, exist_ok=True)
        for fname in (
            "Challenger.md",
            "Arbitrator.md",
            "InternalRevisor.md",
            "Discussion_Scribe_Live.md",
            "Discussion_Scribe_Conclusion.md",
            "Pricing_Agent.md",
        ):
            (sys_prompts_dir / fname).write_text(f"# {fname}", encoding="utf-8")

    def test_valid_system_agents_pass(self, tmp_path, caplog):
        sys_prompts = tmp_path / "system_agents"
        self._write_system_prompts(sys_prompts)
        avatars = tmp_path / "avatars"
        avatars.mkdir()
        (avatars / "image_99.png").write_bytes(b"png")
        payload = {
            "orchestrator": {
                "fast_model": "gemini/gemini-4-hydrogen",
                "reasoning_model": "mistral/mistral-large-latest",
                "icon_url": "avatars/image_99.png",
            },
            "system_agents": {
                "Challenger": {"model": "mistral/mistral-large-latest", "icon_url": "avatars/image_99.png"},
                "Arbitrator": {"model": "mistral/mistral-large-latest", "icon_url": "avatars/image_99.png"},
                "InternalRevisor": {"model": "anthropic/claude-haiku-5-5", "icon_url": "avatars/image_99.png"},
                "DiscussionScribe": {"model": "mistral/mistral-small-latest", "icon_url": "avatars/image_99.png"},
                "PricingAgent": {"model": "gemini/gemini-4-hydrogen", "icon_url": "avatars/image_99.png"},
            },
        }
        AppIntegrityValidator.check_system_agent_settings_integrity(
            payload,
            system_agents_dir=sys_prompts,
            avatars_dir=avatars,
            engine_avatars_dir=tmp_path / "empty_engine_avatars",
        )
        assert "INTEGRITY" not in caplog.text

    def test_missing_orchestrator_warns(self, tmp_path, caplog):
        sys_prompts = tmp_path / "system_agents"
        self._write_system_prompts(sys_prompts)
        payload = {
            "system_agents": {
                "Challenger": {"model": "mistral/mistral-large-latest"},
                "Arbitrator": {"model": "mistral/mistral-large-latest"},
                "InternalRevisor": {"model": "anthropic/claude-haiku-5-5"},
                "DiscussionScribe": {"model": "mistral/mistral-small-latest"},
                "PricingAgent": {"model": "gemini/gemini-4-hydrogen"},
            },
        }
        AppIntegrityValidator.check_system_agent_settings_integrity(
            payload, system_agents_dir=sys_prompts, avatars_dir=tmp_path / "a", engine_avatars_dir=tmp_path / "b"
        )
        assert "Required setting 'orchestrator' is missing" in caplog.text

    def test_missing_system_agents_warns(self, tmp_path, caplog):
        payload = {
            "orchestrator": {
                "fast_model": "gemini/gemini-4-hydrogen",
                "reasoning_model": "mistral/mistral-large-latest",
            }
        }
        AppIntegrityValidator.check_system_agent_settings_integrity(
            payload, system_agents_dir=tmp_path / "s", avatars_dir=tmp_path / "a", engine_avatars_dir=tmp_path / "b"
        )
        assert "Required setting 'system_agents' is missing" in caplog.text

    def test_missing_required_system_agents_and_prompts_warn(self, tmp_path, caplog):
        sys_prompts = tmp_path / "system_agents"
        sys_prompts.mkdir()
        payload = {
            "orchestrator": {"fast_model": "gemini-flash", "reasoning_model": "mistral/mistral-large-latest"},
            "system_agents": {
                "InternalRevisor": {"model": "anthropic/claude-haiku-5-5"},
            },
        }
        AppIntegrityValidator.check_system_agent_settings_integrity(
            payload, system_agents_dir=sys_prompts, avatars_dir=tmp_path / "a", engine_avatars_dir=tmp_path / "b"
        )
        assert "Required system agent 'Challenger' is missing" in caplog.text
        assert "Required system agent 'Arbitrator' is missing" in caplog.text
        assert "Required system agent 'PricingAgent' is missing" in caplog.text
        assert "Missing system prompt file 'InternalRevisor.md'" in caplog.text
        assert "does not follow 'provider/model' format" in caplog.text


# ---------------------------------------------------------------------------
# 9. check_required_settings_keys
# ---------------------------------------------------------------------------

class TestRequiredSettingsKeys:
    def test_all_keys_present_no_warning(self, caplog):
        payload = {
            "agents": {
                "agent-10001": {
                    "username": "agent-10001",
                    "displayname": "Agent 1",
                    "model": "provider/model",
                    "icon_url": "avatars/img.png",
                }
            },
        }
        AppIntegrityValidator.check_required_settings_keys(payload)
        assert "is missing from agent_settings" not in caplog.text
        assert "Deprecated top-level key" not in caplog.text

    def test_missing_keys_warn(self, caplog):
        payload = {}
        AppIntegrityValidator.check_required_settings_keys(payload)
        assert "Required top-level setting 'agents'" in caplog.text
        assert "is missing from agent_settings" in caplog.text

    def test_legacy_keys_in_base_emit_diagnostic_warning(self, caplog):
        payload = {
            "workflow_config": "default_review_flow",
            "enabled_agents": ["agent-10001"],
            "agents": {
                "agent-10001": {
                    "username": "agent-10001",
                    "displayname": "Agent 1",
                    "model": "provider/model",
                    "icon_url": "avatars/img.png",
                }
            },
        }
        AppIntegrityValidator.check_required_settings_keys(payload)
        assert "Deprecated top-level key 'workflow_config' in agent_settings.json is ignored in v0.11.0+" in caplog.text
        assert "Deprecated top-level key 'enabled_agents' in agent_settings.json is ignored in v0.11.0+" in caplog.text


# ---------------------------------------------------------------------------
# 10. check_system_settings_integrity
# ---------------------------------------------------------------------------

class TestSystemSettingsIntegrity:
    def test_validates_required_system_settings_keys(self, tmp_path):
        settings_file = tmp_path / "system_settings.json"
        data = {
            "default_fast_model": "mistral/mistral-small-latest",
            "default_reasoning_model": "deepseek/deepseek-reasoner",
            "max_discussion_turns": 10,
            "max_tool_iterations": 5,
            "strict_privacy_mode_enabled": True,
            "dialectical_stress_test": {
                "enabled": True,
                "consecutive_threshold": 3,
            },
            "debate_turn_pacing_seconds": 1.0,
        }
        settings_file.write_text(json.dumps(data), encoding="utf-8")

        validated = AppIntegrityValidator.check_system_settings_integrity(data)
        assert validated["default_fast_model"] == "mistral/mistral-small-latest"
        assert validated["max_discussion_turns"] == 10
        assert validated["dialectical_stress_test"]["consecutive_threshold"] == 3


# ---------------------------------------------------------------------------
# 11. check_default_workflows_integrity composite lookup & fallback
# ---------------------------------------------------------------------------

class TestDefaultWorkflowsIntegrity:
    def test_composite_lookup_avoids_copying_defaults_to_user_workflows_dir(self, tmp_path):
        wf_dir = tmp_path / "user_workflows"
        engine_dir = tmp_path / "engine_workflows"
        wf_dir.mkdir(parents=True, exist_ok=True)
        engine_dir.mkdir(parents=True, exist_ok=True)

        for wf_id in ("default_sandwich", "default_review_flow", "parallel_dialectic_flow"):
            (engine_dir / f"{wf_id}.json").write_text(
                json.dumps({"id": wf_id, "name": wf_id, "mode": "sandwich"}),
                encoding="utf-8"
            )

        payload = {"agents": {"agent-1": {}, "agent-2": {}}}
        AppIntegrityValidator.check_default_workflows_integrity(
            payload,
            workflows_dir=wf_dir,
            engine_workflows_dir=engine_dir,
        )

        # Built-in defaults must NOT be duplicated into user workflows directory
        assert not (wf_dir / "default_sandwich.json").exists()
        assert not (wf_dir / "default_review_flow.json").exists()
        assert not (wf_dir / "parallel_dialectic_flow.json").exists()

    def test_composite_resolution_does_not_mutate_engine_dir(self, tmp_path):
        wf_dir = tmp_path / "user_workflows"
        engine_dir = tmp_path / "engine_workflows"
        backup_dir = tmp_path / "backups" / "workflows"
        wf_dir.mkdir(parents=True, exist_ok=True)
        engine_dir.mkdir(parents=True, exist_ok=True)
        backup_dir.mkdir(parents=True, exist_ok=True)

        # Write canonical backup
        for wf_id in ("default_sandwich", "default_review_flow", "parallel_dialectic_flow"):
            (backup_dir / f"{wf_id}.json").write_text(
                json.dumps({"id": wf_id, "name": f"Backup {wf_id}", "mode": "sandwich"}),
                encoding="utf-8"
            )

        payload = {"agents": {"agent-1": {}, "agent-2": {}}}
        AppIntegrityValidator.check_default_workflows_integrity(
            payload,
            workflows_dir=wf_dir,
            backups_dir=backup_dir,
            engine_workflows_dir=engine_dir,
        )

        # Engine directory must remain untouched (immutable at runtime)
        assert not (engine_dir / "default_sandwich.json").exists()
        assert not (wf_dir / "default_sandwich.json").exists()

        # WorkflowManager resolves defaults dynamically
        from config_store.workflow_manager import WorkflowManager
        wm = WorkflowManager(workflows_dir=wf_dir, engine_workflows_dir=engine_dir)
        preset = wm.get_workflow("default_sandwich")
        assert preset is not None
        assert preset.id == "default_sandwich"

    def test_falls_back_to_dynamic_in_memory_without_disk_writes(self, tmp_path):
        wf_dir = tmp_path / "user_workflows"
        engine_dir = tmp_path / "engine_workflows"
        backup_dir = tmp_path / "non_existent_backups"
        wf_dir.mkdir(parents=True, exist_ok=True)
        engine_dir.mkdir(parents=True, exist_ok=True)

        payload = {"agents": {"agent-10001": {}, "agent-10002": {}}}
        AppIntegrityValidator.check_default_workflows_integrity(
            payload,
            workflows_dir=wf_dir,
            backups_dir=backup_dir,
            engine_workflows_dir=engine_dir,
        )

        # Zero runtime writes to engine_dir or wf_dir
        assert not (engine_dir / "default_sandwich.json").exists()
        assert not (engine_dir / "default_review_flow.json").exists()
        assert not (engine_dir / "parallel_dialectic_flow.json").exists()
        assert not (wf_dir / "default_sandwich.json").exists()

        # Dynamic resolution succeeds in memory
        from config_store.workflow_manager import WorkflowManager
        wm = WorkflowManager(workflows_dir=wf_dir, engine_workflows_dir=engine_dir)
        assert wm.get_workflow("default_review_flow") is not None
        assert wm.get_workflow("parallel_dialectic_flow") is not None


# ---------------------------------------------------------------------------
# 12. StartupDiagnosticsManager archiving & Markdown warning log
# ---------------------------------------------------------------------------

class TestStartupDiagnosticsManager:
    def test_archive_file_preserves_raw_bytes_and_deduplicates_sha(self, tmp_path):
        invalid_dir = tmp_path / "invalid_settings"
        warnings_md = tmp_path / "startup_warnings.md"
        mgr = StartupDiagnosticsManager(
            invalid_settings_dir=invalid_dir,
            warnings_file=warnings_md,
            max_archives=3,
            max_warning_runs=2,
        )

        src = tmp_path / "agent_settings.json"
        raw_bytes = b'{"agents": {"agent-10001": {}, "agent-10001": {}}}'
        src.write_bytes(raw_bytes)

        first = mgr.archive_file(src, reason="duplicate_json_keys")
        second = mgr.archive_file(src, reason="duplicate_json_keys")
        assert first is not None
        assert second == first
        assert first.read_bytes() == raw_bytes
        assert len(list(invalid_dir.iterdir())) == 1

    def test_archive_file_refuses_dotenv(self, tmp_path):
        mgr = StartupDiagnosticsManager(
            invalid_settings_dir=tmp_path / "invalid_settings",
            warnings_file=tmp_path / "startup_warnings.md",
        )
        env_file = tmp_path / ".env"
        env_file.write_text("SECRET=123", encoding="utf-8")
        assert mgr.archive_file(env_file, reason="test") is None
        assert not (tmp_path / "invalid_settings").exists()

    def test_archive_retention_cap_and_markdown_append_cap(self, tmp_path):
        invalid_dir = tmp_path / "invalid_settings"
        warnings_md = tmp_path / "startup_warnings.md"
        mgr = StartupDiagnosticsManager(
            invalid_settings_dir=invalid_dir,
            warnings_file=warnings_md,
            max_archives=2,
            max_warning_runs=2,
        )

        for idx in range(3):
            f = tmp_path / f"bad_{idx}.json"
            f.write_text(f'{{"idx": {idx}}}', encoding="utf-8")
            mgr.archive_file(f, reason="test")
        assert len(list(invalid_dir.iterdir())) == 2

        # Clean run writes nothing
        mgr.begin_startup_session()
        assert mgr.flush_to_markdown() is None
        assert not warnings_md.exists()

        # Three runs with warnings retain only the latest 2 sections
        for run_idx in range(3):
            mgr.begin_startup_session()
            mgr.record_warning("test", f"Warning run {run_idx}", source="cfg.json")
            mgr.flush_to_markdown()

        content = warnings_md.read_text(encoding="utf-8")
        assert content.count("## ") == 2
        assert "Warning run 0" not in content
        assert "Warning run 1" in content
        assert "Warning run 2" in content


# ---------------------------------------------------------------------------
# 13. Expanded ConfigIntegrityValidator checks
# ---------------------------------------------------------------------------

class TestExpandedIntegrityChecks:
    def test_custom_overlay_integrity_warnings(self, caplog):
        custom_data = {
            "system_agents": {},
            "workflow_config": "default_review_flow",
            "removed_default_agents": ["agent-10002", "agent-10002", "agent-99999"],
            "agents": {
                "agent-10002": {"model": "openai/gpt-6-luna"},
                "bad_id": {"model": "openai/gpt-6-luna"},
            },
        }
        AppIntegrityValidator.check_custom_agent_settings_integrity(
            custom_data, {"agent-10001", "agent-10002"}
        )
        assert "Forbidden key 'system_agents'" in caplog.text
        assert "Forbidden key 'workflow_config'" in caplog.text
        assert "Duplicate agent ID 'agent-10002' in 'removed_default_agents'" in caplog.text
        assert "unknown default agent 'agent-99999'" in caplog.text
        assert "both 'removed_default_agents' and 'agents'" in caplog.text
        assert "Custom agent ID 'bad_id' is malformed" in caplog.text

    def test_agent_state_integrity_warnings(self, caplog, tmp_path):
        wf_dir = tmp_path / "workflows"
        wf_dir.mkdir()
        state_data = {
            "workflow_config": "missing_wf",
            "agent_enabled_overrides": {"agent-10001": "yes", "agent-99999": False},
            "model_overrides": {"agent-10001": "no_slash", "agent-99999": "openai/gpt-6-luna"},
            "skill_overrides": {"agent-99999": ["web_research"]},
        }
        cleaned = AppIntegrityValidator.check_agent_state_integrity(
            state_data,
            {"agent-10001"},
            removed_default_agents={"agent-10002"},
            workflows_dir=wf_dir,
            engine_workflows_dir=tmp_path / "eng_wf",
        )
        assert cleaned["workflow_config"] == "default_review_flow"
        assert "Active workflow 'missing_wf' in agent_state.json does not exist" in caplog.text
        assert "agent_enabled_overrides['agent-10001'] must be a boolean" in caplog.text
        assert "agent_enabled_overrides references unknown agent 'agent-99999'" in caplog.text
        assert "Deprecated key 'model_overrides' in agent_state.json is ignored" in caplog.text
        assert "Deprecated key 'skill_overrides' in agent_state.json is ignored" in caplog.text

    def test_removed_default_agents_suppresses_orphan_and_inactive_engine_wf_warnings(self, tmp_path, caplog):
        personas = tmp_path / "personas"
        personas.mkdir()
        _write_persona(personas, "agent-10001")
        _write_persona(personas, "agent-10002")

        rag_dir = tmp_path / "rag"
        (rag_dir / "agent-10001").mkdir(parents=True)
        (rag_dir / "agent-10002").mkdir(parents=True)

        eng_wf = tmp_path / "eng_wf"
        eng_wf.mkdir()
        _write_workflow(eng_wf, "default_sandwich", ["agent-10001", "agent-10002"])
        _write_workflow(eng_wf, "default_review_flow", ["agent-10001", "agent-10002"], mode="fixed")

        payload = _make_payload("agent-10001")
        AppIntegrityValidator.check_orphaned_persona_files(
            payload, personas, removed_default_agents={"agent-10002"}
        )
        AppIntegrityValidator.check_rag_knowledge_folders(
            payload, rag_knowledge_dir=rag_dir, removed_default_agents={"agent-10002"}
        )
        # Inactive default_sandwich warning suppressed, active default_review_flow still warns
        AppIntegrityValidator.check_workflow_references(
            payload,
            tmp_path / "user_wf",
            engine_workflows_dir=eng_wf,
            removed_default_agents={"agent-10002"},
            active_workflow_id="default_review_flow",
        )
        assert "Orphaned persona file" not in caplog.text
        assert "RAG knowledge folder" not in caplog.text
        assert "Workflow 'default_sandwich'" not in caplog.text
        assert "Workflow 'default_review_flow' references agent 'agent-10002'" in caplog.text

    def test_avatar_files_checked_against_dirs_and_external_urls_allowed(self, tmp_path, caplog):
        avatars = tmp_path / "avatars"
        engine_avatars = tmp_path / "engine_avatars"
        avatars.mkdir()
        engine_avatars.mkdir()
        (avatars / "custom.png").write_bytes(b"png")
        (engine_avatars / "builtin.png").write_bytes(b"png")

        payload = _make_payload("agent-10001", "agent-10002", "agent-10003", "agent-10004")
        payload["agents"]["agent-10001"]["icon_url"] = "avatars/custom.png"
        payload["agents"]["agent-10002"]["icon_url"] = "static/builtin.png"
        payload["agents"]["agent-10003"]["icon_url"] = "https://example.com/a.png"
        payload["agents"]["agent-10004"]["icon_url"] = "avatars/missing.png"

        AppIntegrityValidator.check_avatar_files(
            payload, avatars_dir=avatars, engine_avatars_dir=engine_avatars
        )
        assert "missing.png" in caplog.text
        assert "custom.png" not in caplog.text
        assert "builtin.png" not in caplog.text

    def test_rag_knowledge_folders_warns_on_orphan_only(self, tmp_path, caplog):
        rag_dir = tmp_path / "rag_knowledge"
        (rag_dir / "shared").mkdir(parents=True)
        (rag_dir / "agent-10001").mkdir(parents=True)
        (rag_dir / "agent-99999").mkdir(parents=True)

        payload = _make_payload("agent-10001")
        AppIntegrityValidator.check_rag_knowledge_folders(payload, rag_knowledge_dir=rag_dir)
        assert "agent-99999/" in caplog.text
        assert "shared/" not in caplog.text
        assert "agent-10001/" not in caplog.text

    def test_workflow_extended_checks_and_repeated_fixed_chain_allowed(self, tmp_path, caplog):
        eng_dir = tmp_path / "engine_workflows"
        wf_dir = tmp_path / "workflows"
        eng_dir.mkdir()
        wf_dir.mkdir()

        # Valid engine default
        (eng_dir / "default_review_flow.json").write_text(
            json.dumps({
                "id": "default_review_flow",
                "name": "Default Review",
                "mode": "fixed",
                "fixed_config": {"chain": ["agent-10001"]},
            }),
            encoding="utf-8",
        )
        # Valid custom workflow with intentional repeated agent in fixed chain
        (wf_dir / "repeat_ok.json").write_text(
            json.dumps({
                "id": "repeat_ok",
                "name": "Repeat OK",
                "mode": "fixed",
                "fixed_config": {"chain": ["agent-10001", "agent-10002", "agent-10001"]},
            }),
            encoding="utf-8",
        )
        # Shadowing default, mismatched stem, duplicate name, invalid mode
        (wf_dir / "shadow.json").write_text(
            json.dumps({
                "id": "default_review_flow",
                "name": "Repeat OK",
                "mode": "bogus_mode",
            }),
            encoding="utf-8",
        )
        # Empty fixed chain
        (wf_dir / "empty_fixed.json").write_text(
            json.dumps({
                "id": "empty_fixed",
                "name": "Empty Fixed",
                "mode": "fixed",
                "fixed_config": {"chain": []},
            }),
            encoding="utf-8",
        )
        # Duplicate JSON keys in workflow file -> archived
        (wf_dir / "dupe_keys.json").write_text(
            '{"id": "dupe_keys", "name": "Dupe Keys", "mode": "sandwich", "mode": "sandwich"}',
            encoding="utf-8",
        )

        payload = _make_payload("agent-10001", "agent-10002")
        AppIntegrityValidator.check_workflow_references(payload, wf_dir, engine_workflows_dir=eng_dir)

        assert "differs from filename stem" in caplog.text
        assert "attempts to shadow reserved system default" in caplog.text
        assert "Duplicate workflow name" in caplog.text
        assert "invalid mode 'bogus_mode'" in caplog.text
        assert "empty or missing 'fixed_config.chain'" in caplog.text
        assert "Duplicate JSON key 'mode' detected in dupe_keys.json" in caplog.text
        archived_names = [p.name for p in startup_diagnostics.invalid_settings_dir.iterdir()]
        assert any(n.startswith("shadow_") for n in archived_names)
        assert any(n.startswith("dupe_keys_") for n in archived_names)

    def test_system_settings_logical_bounds_warn(self, caplog):
        data = {
            "default_fast_model": "gemini-flash",
            "default_reasoning_model": "mistral/mistral-large-latest",
            "max_discussion_turns": 10,
            "max_tool_iterations": 3,
            "strict_privacy_mode_enabled": True,
            "dialectical_stress_test": {"enabled": True, "consecutive_threshold": 3},
            "debate_turn_pacing_seconds": 3.0,
            "rag": {"max_chunk_chars": 500, "chunk_overlap_chars": 600, "min_chunk_chars": 500},
            "output_constraints": {"default_max_words": 100, "short_max_words": 150},
            "log_level": "VERBOSE",
            "guardrail_fail_mode": "permissive",
        }
        AppIntegrityValidator.check_system_settings_integrity(data)
        assert "does not follow 'provider/model' format" in caplog.text
        assert "rag.chunk_overlap_chars" in caplog.text
        assert "rag.min_chunk_chars" in caplog.text
        assert "short_max_words" in caplog.text
        assert "Unrecognized log_level" in caplog.text
        assert "Unrecognized guardrail_fail_mode" in caplog.text


# ---------------------------------------------------------------------------
# 14. Raw-file archiving & backup suppression on managers
# ---------------------------------------------------------------------------

class TestArchivingAndBackupProtection:
    def test_agent_settings_archives_duplicate_keys_and_skips_backup_overwrite(self, tmp_path):
        settings_file = tmp_path / "agent_settings.json"
        backup_file = tmp_path / "agent_settings_backup.json"
        sys_file = tmp_path / "system_agent_settings.json"
        sys_backup = tmp_path / "system_agent_settings_backup.json"
        personas = tmp_path / "personas"
        workflows = tmp_path / "workflows"
        avatars = tmp_path / "avatars"
        rag_dir = tmp_path / "rag"
        personas.mkdir()
        workflows.mkdir()
        avatars.mkdir()
        rag_dir.mkdir()
        (avatars / "img.png").write_bytes(b"png")
        (personas / "agent-10001.md").write_text("# A1", encoding="utf-8")
        (workflows / "default_review_flow.json").write_text(
            json.dumps({"id": "default_review_flow", "name": "Default", "mode": "fixed", "fixed_config": {"chain": ["agent-10001"]}}),
            encoding="utf-8",
        )
        sys_file.write_text(json.dumps({"orchestrator": {}, "system_agents": {}}), encoding="utf-8")
        backup_file.write_text('{"sentinel": "clean_backup"}', encoding="utf-8")

        raw_dupe = (
            '{\n'
            '  "agents": {\n'
            '    "agent-10001": {"username": "First", "displayname": "First", "model": "gemini/g", "icon_url": "avatars/img.png"},\n'
            '    "agent-10001": {"username": "Second", "displayname": "Second", "model": "gemini/g", "icon_url": "avatars/img.png"}\n'
            '  }\n'
            '}'
        )
        settings_file.write_text(raw_dupe, encoding="utf-8")

        mgr = AgentSettingsManager(
            settings_file=settings_file,
            backup_file=backup_file,
            system_agent_settings_file=sys_file,
            system_agent_backup_file=sys_backup,
            backup_interval_seconds=0.0,
            auto_load=False,
            workflows_dir=workflows,
        )
        mgr.configure_paths(
            personas_dir=personas,
            avatars_dir=avatars,
            engine_avatars_dir=tmp_path / "empty_eng_av",
            rag_knowledge_dir=rag_dir,
        )
        mgr.load()

        # Raw duplicate file archived untouched
        archives = list(startup_diagnostics.invalid_settings_dir.glob("agent_settings_*.json"))
        assert len(archives) == 1
        assert archives[0].read_text(encoding="utf-8") == raw_dupe
        # Backup was NOT overwritten with degraded/collapsed config
        assert backup_file.read_text(encoding="utf-8") == '{"sentinel": "clean_backup"}'

    def test_system_settings_archives_duplicate_keys_and_skips_backup_overwrite(self, tmp_path):
        sys_file = tmp_path / "system_settings.json"
        sys_backup = tmp_path / "system_settings_backup.json"
        sys_backup.write_text('{"sentinel": "clean_sys_backup"}', encoding="utf-8")
        raw_dupe = (
            '{"default_fast_model": "gemini/a", "default_fast_model": "gemini/b", '
            '"default_reasoning_model": "mistral/m"}'
        )
        sys_file.write_text(raw_dupe, encoding="utf-8")

        mgr = SystemSettingsManager(settings_file=sys_file, backup_file=sys_backup, auto_load=True)
        assert mgr.default_fast_model == "gemini/b"
        archives = list(startup_diagnostics.invalid_settings_dir.glob("system_settings_*.json"))
        assert len(archives) == 1
        assert archives[0].read_text(encoding="utf-8") == raw_dupe
        assert sys_backup.read_text(encoding="utf-8") == '{"sentinel": "clean_sys_backup"}'


# ---------------------------------------------------------------------------
# 15. Skill registry duplicate/trigger checks & cross-reference validation
# ---------------------------------------------------------------------------

class TestSkillAndCrossReferenceIntegrity:
    def _write_skill(self, root: Path, folder: str, name: str, *, scope: str = "agent", slash: list[str] | None = None, mcp_server: str = "") -> None:
        s_dir = root / folder
        s_dir.mkdir(parents=True, exist_ok=True)
        slash_yaml = "\n".join(f"    - {s}" for s in (slash or []))
        triggers_block = f"triggers:\n  auto_detect: false\n  slash:\n{slash_yaml}" if slash else "triggers:\n  auto_detect: false"
        mcp_block = f"\nmcp_server: {mcp_server}\nmcp_tools:\n  - '*'" if mcp_server else ""
        content = (
            f"---\n"
            f"name: {name}\n"
            f"display_name: {name}\n"
            f"description: test skill\n"
            f"scope: {scope}\n"
            f"requires_human_ITL: false\n"
            f"requires_admin: false\n"
            f"{triggers_block}"
            f"{mcp_block}\n"
            f"---\n"
            f"Instructions.\n"
        )
        (s_dir / "SKILL.md").write_text(content, encoding="utf-8")

    def test_duplicate_skill_name_and_slash_triggers_detected_and_archived(self, tmp_path):
        builtin_dir = tmp_path / "builtin"
        custom_dir = tmp_path / "custom"
        self._write_skill(builtin_dir, "ctrl", "control_plane", scope="orchestrator", slash=["/cmd"])
        self._write_skill(custom_dir, "alpha_one", "alpha", scope="agent", slash=["/alpha"])
        self._write_skill(custom_dir, "alpha_two", "alpha", scope="agent", slash=["/other"])
        self._write_skill(custom_dir, "beta", "beta", scope="agent", slash=["/dup"])
        self._write_skill(custom_dir, "gamma", "gamma", scope="agent", slash=["/dup"])
        self._write_skill(custom_dir, "shadow_ctrl", "control_plane", scope="agent", slash=["/shadow"])

        reg = SkillRegistry(root_dir=[builtin_dir, custom_dir], auto_load=True)
        warnings = reg.get_last_reload_warnings()
        assert any("Duplicate skill name 'alpha'" in w for w in warnings)
        assert any("Duplicate slash trigger '/dup'" in w for w in warnings)
        assert any("shadow builtin skill 'control_plane'" in w for w in warnings)
        assert list(startup_diagnostics.invalid_settings_dir.glob("SKILL_*.md"))

    def test_cross_references_flag_unknown_duplicate_non_agent_skill_and_mcp(self, tmp_path):
        custom_dir = tmp_path / "custom"
        self._write_skill(custom_dir, "mod_skill", "mod_skill", scope="prompt_modifier")
        self._write_skill(custom_dir, "mcp_skill", "mcp_skill", scope="agent", mcp_server="missing_srv")
        self._write_skill(custom_dir, "disabled_mcp_skill", "disabled_mcp_skill", scope="agent", mcp_server="disabled_srv")
        self._write_skill(custom_dir, "good_skill", "good_skill", scope="agent")

        reg = SkillRegistry(root_dir=[custom_dir], auto_load=True)
        agents_cfg = {
            "agent-10001": {
                "skills": ["good_skill", "good_skill", "unknown_skill", "mod_skill"],
            }
        }
        mcp_servers = {"disabled_srv": {"enabled": False}}

        warnings = AppIntegrityValidator.validate_skills_and_cross_references(
            agents_config=agents_cfg,
            system_agents_config={},
            skill_registry=reg,
            mcp_servers=mcp_servers,
        )
        joined = "\n".join(warnings)
        assert "duplicate skill 'good_skill'" in joined
        assert "unknown skill 'unknown_skill'" in joined
        assert "non-agent skill 'mod_skill'" in joined
        assert "unconfigured MCP server 'missing_srv'" in joined
        assert "disabled MCP server 'disabled_srv'" in joined


class TestAgentCountVsMaxTurns:
    def test_warns_when_agents_exceed_max_discussion_turns(self, caplog):
        startup_diagnostics.begin_startup_session()
        payload = _make_payload("agent-10001", "agent-10002", "agent-10003")
        with caplog.at_level("WARNING"):
            AppIntegrityValidator.check_agent_count_vs_max_turns(payload, max_discussion_turns=2)
        assert "exceeds max_discussion_turns" in caplog.text
        assert any(
            w["category"] == "agent_settings" and "exceeds max_discussion_turns" in w["message"]
            for w in startup_diagnostics.get_session_warnings()
        )

    def test_no_warning_when_within_max_discussion_turns(self, caplog):
        startup_diagnostics.begin_startup_session()
        payload = _make_payload("agent-10001", "agent-10002")
        with caplog.at_level("WARNING"):
            AppIntegrityValidator.check_agent_count_vs_max_turns(payload, max_discussion_turns=5)
        assert "exceeds max_discussion_turns" not in caplog.text
        assert not any(
            w["category"] == "agent_settings" and "exceeds max_discussion_turns" in w["message"]
            for w in startup_diagnostics.get_session_warnings()
        )


# ---------------------------------------------------------------------------
# DA1-17 (DEEP-317) required tests: credential redaction in invalid_settings
# archives (0o600) while preserving ${VAR} refs and non-secret files.
# ---------------------------------------------------------------------------


class TestDA1_17ArchiveRedaction:
    def test_da1_17_mcp_servers_headers_env_redacted_but_env_ref_preserved(self, tmp_path):
        """Broken system_settings.json with mcp_servers headers/env -> literals [REDACTED], ${VAR} kept."""
        invalid_dir = tmp_path / "invalid_settings"
        mgr = StartupDiagnosticsManager(
            invalid_settings_dir=invalid_dir,
            warnings_file=tmp_path / "warnings.md",
        )
        src = tmp_path / "system_settings.json"
        # Intentionally broken/duplicate-key JSON to prove structure-preserving redaction.
        raw = (
            b'{"mcp_servers": {"crm": {"headers": {"Authorization": "Bearer secret123", '
            b'"X-Custom": "raw-token", "X-Templated": "${CRM_KEY}"}, '
            b'"env": {"API_TOKEN": "literal-key"}}}, "mcp_servers": {"crm": {}}}'
        )
        src.write_bytes(raw)

        archived = mgr.archive_file(src, reason="broken_json")
        assert archived is not None
        text = archived.read_text(encoding="utf-8")

        assert "secret123" not in text
        assert "raw-token" not in text
        assert "literal-key" not in text
        assert "[REDACTED]" in text
        assert "${CRM_KEY}" in text  # env-ref template preserved
        # Archive is written with owner-only 0o600 permissions (POSIX; Windows maps chmod to read-only).
        if os.name == "posix":
            assert (archived.stat().st_mode & 0o777) == 0o600

    def test_da1_17_non_secret_file_stays_byte_identical(self, tmp_path):
        """Non-secret duplicate-key payload is archived byte-identical (no over-redaction)."""
        invalid_dir = tmp_path / "invalid_settings"
        mgr = StartupDiagnosticsManager(
            invalid_settings_dir=invalid_dir,
            warnings_file=tmp_path / "warnings.md",
        )
        src = tmp_path / "agent_settings.json"
        raw = b'{"agents": {"agent-10001": {}, "agent-10001": {}}}'
        src.write_bytes(raw)

        archived = mgr.archive_file(src, reason="duplicate_json_keys")
        assert archived is not None
        assert archived.read_bytes() == raw

    def test_t1_5_truncated_unclosed_headers_value_redacted(self, tmp_path):
        """Plan 299 (T-1.5) negative: a truncated JSON archive whose headers block ends mid-value
        (the literal secret lost its closing quote) must still be redacted — the unclosed
        trailing pair can no longer leak the raw secret into data/invalid_settings/."""
        invalid_dir = tmp_path / "invalid_settings"
        mgr = StartupDiagnosticsManager(
            invalid_settings_dir=invalid_dir,
            warnings_file=tmp_path / "warnings.md",
        )
        src = tmp_path / "system_settings.json"
        raw = b'{"mcp_servers": {"s": {"headers": {"X-API-Key": "raw-secret-12345'
        src.write_bytes(raw)

        archived = mgr.archive_file(src, reason="broken_json")
        assert archived is not None
        text = archived.read_text(encoding="utf-8")

        assert "raw-secret-12345" not in text
        assert '"X-API-Key": "[REDACTED]"' in text

        # Positive control: an unclosed pure ${ENV_VAR} ref is preserved, not redacted.
        src2 = tmp_path / "system_settings2.json"
        raw2 = b'{"mcp_servers": {"s": {"headers": {"X-API-Key": "${MCP_API_KEY}'
        src2.write_bytes(raw2)
        archived2 = mgr.archive_file(src2, reason="broken_json")
        assert archived2 is not None
        text2 = archived2.read_text(encoding="utf-8")
        assert "${MCP_API_KEY}" in text2
        assert "[REDACTED]" not in text2




# ---------- DEEP-324 (T-3.5): unclosed headers/env archive redaction ----------


class TestDA324UnclosedBlockRedaction:
    def test_da324_unclosed_headers_block_redacts_literal_secrets_to_eof(self, tmp_path):
        """A syntax-broken (truncated, unclosed) headers block must still redact literals."""
        invalid_dir = tmp_path / "invalid_settings"
        mgr = StartupDiagnosticsManager(
            invalid_settings_dir=invalid_dir,
            warnings_file=tmp_path / "warnings.md",
        )
        src = tmp_path / "system_settings.json"
        raw = b'{"mcp_servers": {"s": {"headers": {"X-API-Key": "raw-secret-12345", "Cookie": "sid=abc999"'
        src.write_bytes(raw)

        archived = mgr.archive_file(src, reason="broken_json")
        assert archived is not None
        text = archived.read_text(encoding="utf-8")

        assert "raw-secret-12345" not in text
        assert "sid=abc999" not in text
        assert text.count("[REDACTED]") == 2
        # The unclosed block is redacted up to EOF, not skipped entirely.
        assert '"X-API-Key": "[REDACTED]"' in text
        assert '"Cookie": "[REDACTED]"' in text

    def test_da324_balanced_headers_block_preserves_env_ref(self, tmp_path):
        """Balanced headers block keeps ${VAR} refs and redacts only literal values (positive)."""
        invalid_dir = tmp_path / "invalid_settings"
        mgr = StartupDiagnosticsManager(
            invalid_settings_dir=invalid_dir,
            warnings_file=tmp_path / "warnings.md",
        )
        src = tmp_path / "system_settings.json"
        raw = (
            b'{"mcp_servers": {"s": {"headers": {"Authorization": "${MCP_TOKEN}", '
            b'"X-Key": "literal-abc123"}}}}'
        )
        src.write_bytes(raw)

        archived = mgr.archive_file(src, reason="broken_json")
        assert archived is not None
        text = archived.read_text(encoding="utf-8")

        assert "${MCP_TOKEN}" in text  # env-ref template preserved
        assert "literal-abc123" not in text
        assert '"X-Key": "[REDACTED]"' in text


def test_r3_4_redact_archive_bytes_preserves_env_placeholders_on_credential_named_keys():
    """R3-4 / DEEP-324: _redact_archive_bytes preserves pure ${ENV_VAR} placeholders even on
    credential-named env keys (OPENAI_API_KEY / CLIENT_SECRET), while a literal secret on a
    non-credential key (RAW_KEY) is still redacted by the env-block redactor."""
    from config_store.startup_diagnostics import _redact_archive_bytes

    raw = (
        b'{"mcp_servers": {"s": {"env": {"OPENAI_API_KEY": "${OPENAI_API_KEY}", '
        b'"CLIENT_SECRET": "${SECRET}", "RAW_KEY": "raw-secret-999999"}}}}'
    )
    out = _redact_archive_bytes(raw).decode("utf-8")

    # Pure placeholders on credential-named keys survive redact_text + the env-block redactor.
    assert "${OPENAI_API_KEY}" in out
    assert "${SECRET}" in out
    assert "[REDACTED_CREDENTIAL]" not in out  # redact_text no longer clobbers them
    # The literal secret value is redacted (by _redact_secret_blocks).
    assert "raw-secret-999999" not in out
    assert '"RAW_KEY": "[REDACTED]"' in out

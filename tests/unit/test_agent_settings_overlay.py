"""Unit tests for three-layer debate agent configuration (base + agent_settings_custom.json + agent_state.json)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest.mock import patch

from config_store.agent_settings import AgentSettingsManager
from config_store.startup_diagnostics import startup_diagnostics
from services.slack_home import build_app_home_view


def _seed_base_env(tmp_path: Path) -> dict[str, Path]:
    settings_dir = tmp_path / "config" / "settings"
    personas_dir = tmp_path / "config" / "personas"
    avatars_dir = tmp_path / "config" / "avatars"
    eng_avatars_dir = tmp_path / "engine" / "avatars"
    rag_dir = tmp_path / "config" / "rag_knowledge"
    wf_dir = tmp_path / "config" / "workflows"
    eng_wf_dir = tmp_path / "engine" / "workflows"
    state_dir = tmp_path / "data" / "state"
    backups_dir = tmp_path / "data" / "backups"
    sys_agents_dir = tmp_path / "engine" / "prompts" / "system_agents"

    for d in (
        settings_dir,
        personas_dir,
        avatars_dir,
        eng_avatars_dir,
        rag_dir,
        wf_dir,
        eng_wf_dir,
        state_dir,
        backups_dir,
        sys_agents_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    (avatars_dir / "av1.png").write_bytes(b"png")
    (eng_avatars_dir / "image_99.png").write_bytes(b"png")
    for aid in ("agent-10001", "agent-10002", "agent-10003"):
        (personas_dir / f"{aid}.md").write_text(f"# {aid}", encoding="utf-8")

    (eng_wf_dir / "default_review_flow.json").write_text(
        json.dumps(
            {
                "id": "default_review_flow",
                "name": "Default Review Workflow",
                "mode": "fixed",
                "fixed_config": {"chain": ["agent-10001", "agent-10002"]},
            }
        ),
        encoding="utf-8",
    )
    (eng_wf_dir / "default_sandwich.json").write_text(
        json.dumps(
            {
                "id": "default_sandwich",
                "name": "Default Sandwich",
                "mode": "sandwich",
                "sandwich_config": {"start_chain": ["agent-10001"], "end_chain": ["agent-10003"]},
            }
        ),
        encoding="utf-8",
    )

    sys_settings = tmp_path / "engine" / "settings" / "system_agent_settings.json"
    sys_settings.parent.mkdir(parents=True, exist_ok=True)
    for fname in (
        "Challenger.md",
        "Arbitrator.md",
        "InternalRevisor.md",
        "DiscussionScribe.md",
        "Discussion_Scribe_Live.md",
        "Discussion_Scribe_Conclusion.md",
        "PricingAgent.md",
        "Pricing_Agent.md",
    ):
        (sys_agents_dir / fname).write_text(f"# {fname}", encoding="utf-8")
    sys_settings.write_text(
        json.dumps(
            {
                "orchestrator": {
                    "fast_model": "gemini/gemini-4-hydrogen",
                    "reasoning_model": "gemini/gemini-4-hydrogen",
                    "username": "Orchestrator",
                    "icon_url": "avatars/image_99.png",
                },
                "system_agents": {
                    sys_id: {
                        "username": sys_id,
                        "displayname": sys_id,
                        "model": "gemini/gemini-4-hydrogen",
                        "icon_url": "avatars/image_99.png",
                    }
                    for sys_id in (
                        "Challenger",
                        "Arbitrator",
                        "InternalRevisor",
                        "DiscussionScribe",
                        "PricingAgent",
                    )
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    base_file = settings_dir / "agent_settings.json"
    base_payload = {
        "agents": {
            "agent-10001": {
                "username": "Visionary",
                "displayname": "Visionary",
                "model": "gemini/gemini-4-hydrogen",
                "icon_url": "avatars/av1.png",
                "is_short_output": False,
                "skills": ["web_research", "document_reader"],
            },
            "agent-10002": {
                "username": "Innovator",
                "displayname": "Innovator",
                "model": "anthropic/claude-opus-5-5",
                "icon_url": "avatars/av1.png",
                "is_short_output": False,
                "skills": ["document_reader"],
            },
            "agent-10003": {
                "username": "Sceptic",
                "displayname": "Sceptic",
                "model": "mistral/mistral-large-latest",
                "icon_url": "avatars/av1.png",
                "is_short_output": False,
                "skills": [],
            },
        }
    }
    base_file.write_text(json.dumps(base_payload, indent=2), encoding="utf-8")

    return {
        "base_file": base_file,
        "base_backup": backups_dir / "agent_settings_backup.json",
        "custom_file": settings_dir / "agent_settings_custom.json",
        "custom_backup": backups_dir / "agent_settings_custom_backup.json",
        "state_file": state_dir / "agent_state.json",
        "state_backup": backups_dir / "agent_state_backup.json",
        "sys_file": sys_settings,
        "sys_backup": backups_dir / "system_agent_settings_backup.json",
        "personas_dir": personas_dir,
        "avatars_dir": avatars_dir,
        "eng_avatars_dir": eng_avatars_dir,
        "rag_dir": rag_dir,
        "wf_dir": wf_dir,
        "eng_wf_dir": eng_wf_dir,
        "sys_agents_dir": sys_agents_dir,
    }


def _make_manager(paths: dict[str, Path], *, auto_load: bool = True) -> AgentSettingsManager:
    mgr = AgentSettingsManager(
        settings_file=paths["base_file"],
        backup_file=paths["base_backup"],
        custom_settings_file=paths["custom_file"],
        custom_backup_file=paths["custom_backup"],
        agent_state_file=paths["state_file"],
        agent_state_backup_file=paths["state_backup"],
        system_agent_settings_file=paths["sys_file"],
        system_agent_backup_file=paths["sys_backup"],
        workflows_dir=paths["wf_dir"],
        auto_load=False,
    )
    mgr.configure_paths(
        engine_workflows_dir=paths["eng_wf_dir"],
        personas_dir=paths["personas_dir"],
        avatars_dir=paths["avatars_dir"],
        engine_avatars_dir=paths["eng_avatars_dir"],
        rag_knowledge_dir=paths["rag_dir"],
        system_agents_dir=paths["sys_agents_dir"],
    )
    if auto_load:
        mgr.load()
    return mgr


def test_custom_overlay_patch_and_add_custom_agent(tmp_path: Path):
    p = _seed_base_env(tmp_path)
    (p["personas_dir"] / "agent-20001.md").write_text("# DomainArchitect", encoding="utf-8")

    custom_payload = {
        "removed_default_agents": [],
        "agents": {
            "agent-10001": {
                "model": "openai/gpt-6.1-terra",
                "skills": ["document_reader"],  # replaces base skills list
            },
            "agent-20001": {
                "username": "DomainArchitect",
                "displayname": "Domain Architect",
                "model": "anthropic/claude-opus-5-5",
                "icon_url": "avatars/av1.png",
                "is_short_output": True,
                "skills": ["web_research"],
            },
        },
    }
    p["custom_file"].write_text(json.dumps(custom_payload, indent=2), encoding="utf-8")

    mgr = _make_manager(p)
    assert mgr.agents_config["agent-10001"]["model"] == "openai/gpt-6.1-terra"
    assert mgr.agents_config["agent-10001"]["username"] == "Visionary"
    assert mgr.agents_config["agent-10001"]["skills"] == ["document_reader"]
    assert "agent-20001" in mgr.agents_config
    assert mgr.agents_config["agent-20001"]["is_short_output"] is True
    assert "agent-20001" in mgr.get_enabled_agents()
    assert mgr.get_agent_sources()["agent-10001"] == "custom_override"
    assert mgr.get_agent_sources()["agent-20001"] == "custom"


def test_removed_default_agents_hides_from_roster_and_app_home_and_suppresses_warnings(tmp_path: Path):
    p = _seed_base_env(tmp_path)
    (p["rag_dir"] / "agent-10003").mkdir(parents=True)
    p["custom_file"].write_text(
        json.dumps({"removed_default_agents": ["agent-10003"], "agents": {}}),
        encoding="utf-8",
    )

    startup_diagnostics.begin_startup_session()
    mgr = _make_manager(p)

    assert "agent-10003" not in mgr.agents_config
    assert "agent-10003" not in mgr.get_enabled_agents()
    assert mgr.get_removed_default_agents() == {"agent-10003"}
    assert startup_diagnostics.get_session_warnings() == []

    # Slack App Home must not render removed agent blocks
    with patch("config_store.agent_settings.get_agents_config", return_value=mgr.get_agents_config()):
        view = build_app_home_view(enabled_agents=mgr.get_enabled_agents())
    block_ids = [b.get("block_id", "") for b in view["blocks"]]
    assert not any("agent-10003" in bid for bid in block_ids)


def test_active_workflow_referencing_removed_agent_and_empty_fixed_chain_warn(tmp_path: Path):
    p = _seed_base_env(tmp_path)
    p["custom_file"].write_text(
        json.dumps({"removed_default_agents": ["agent-10001", "agent-10002"], "agents": {}}),
        encoding="utf-8",
    )

    startup_diagnostics.begin_startup_session()
    _make_manager(p)
    msgs = [w["message"] for w in startup_diagnostics.get_session_warnings()]
    assert any("default_review_flow" in m and "agent-10001" in m for m in msgs)
    assert any("no remaining agents after applying removed_default_agents" in m for m in msgs)


def test_new_upstream_oob_agents_auto_enable_with_existing_agent_state(tmp_path: Path):
    p = _seed_base_env(tmp_path)
    mgr = _make_manager(p)
    # Admin explicitly disables agent-10002 -> persisted in agent_state.json
    assert mgr.set_agent_enabled("agent-10002", False, save=True) is True

    # Simulate git pull adding agent-10004 (default enabled) and agent-10005 (opt-in enabled_by_default=False)
    (p["personas_dir"] / "agent-10004.md").write_text("# 10004", encoding="utf-8")
    (p["personas_dir"] / "agent-10005.md").write_text("# 10005", encoding="utf-8")
    base_data = json.loads(p["base_file"].read_text(encoding="utf-8"))
    base_data["agents"]["agent-10004"] = {
        "username": "NewDefaultOn",
        "displayname": "New Default On",
        "model": "gemini/gemini-4-hydrogen",
        "icon_url": "avatars/av1.png",
        "is_short_output": False,
        "skills": [],
    }
    base_data["agents"]["agent-10005"] = {
        "username": "NewOptIn",
        "displayname": "New Opt In",
        "model": "gemini/gemini-4-hydrogen",
        "icon_url": "avatars/av1.png",
        "is_short_output": False,
        "enabled_by_default": False,
        "skills": [],
    }
    p["base_file"].write_text(json.dumps(base_data, indent=2), encoding="utf-8")

    mgr.load()
    enabled = mgr.get_enabled_agents()
    assert "agent-10001" in enabled
    assert "agent-10002" not in enabled  # explicit False delta preserved
    assert "agent-10004" in enabled      # auto-enabled!
    assert "agent-10005" not in enabled  # opt-in stays off until enabled


def test_base_is_immutable_ui_model_skills_write_custom_and_prune_and_state_holds_toggles_only(tmp_path: Path):
    p = _seed_base_env(tmp_path)
    (p["personas_dir"] / "agent-20001.md").write_text("# DomainArchitect", encoding="utf-8")
    p["custom_file"].write_text(
        json.dumps(
            {
                "removed_default_agents": [],
                "agents": {
                    "agent-10001": {"model": "openai/gpt-6-luna"},
                    "agent-20001": {
                        "username": "DomainArchitect",
                        "displayname": "Domain Architect",
                        "model": "anthropic/claude-opus-5-5",
                        "icon_url": "avatars/av1.png",
                        "is_short_output": True,
                        "skills": ["web_research"],
                    },
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    base_bytes_before = p["base_file"].read_bytes()
    custom_bytes_before = p["custom_file"].read_bytes()

    mgr = _make_manager(p)
    # Operational toggle & workflow mutations write ONLY to agent_state.json; custom overlay untouched
    mgr.set_agent_enabled("agent-10001", False, save=True)
    mgr.set_workflow_config("default_sandwich", save=True)
    mgr.apply_workflow("default_review_flow", save=True)
    mgr.set_all_agents_enabled(False, save=True)
    mgr.reset(save=True)
    assert p["custom_file"].read_bytes() == custom_bytes_before

    # Model & skill mutations write directly to agent_settings_custom.json
    mgr.set_agent_model("agent-10002", "openai/gpt-6.2-astra", save=True)
    mgr.set_agent_skills("agent-10003", ["web_research"], save=True)
    mgr.set_agent_model("agent-20001", "openai/gpt-6-luna", save=True)

    custom_mid = json.loads(p["custom_file"].read_text(encoding="utf-8"))
    assert custom_mid["agents"]["agent-10002"] == {"model": "openai/gpt-6.2-astra"}
    assert custom_mid["agents"]["agent-10003"] == {"skills": ["web_research"]}
    assert custom_mid["agents"]["agent-20001"]["model"] == "openai/gpt-6-luna"
    assert mgr.get_agent_sources()["agent-10002"] == "custom_override"
    assert mgr.get_agent_sources()["agent-10003"] == "custom_override"
    assert mgr.get_agent_sources()["agent-20001"] == "custom"

    # Revert OOB model and skills back to base catalog values -> keys & empty OOB entries prune
    mgr.set_agent_model("agent-10002", "anthropic/claude-opus-5-5", save=True)
    mgr.set_agent_skills("agent-10003", [], save=True)
    custom_after = json.loads(p["custom_file"].read_text(encoding="utf-8"))
    assert "agent-10002" not in custom_after["agents"]
    assert "agent-10003" not in custom_after["agents"]
    assert mgr.get_agent_sources()["agent-10002"] == "base"
    assert mgr.get_agent_sources()["agent-10003"] == "base"
    assert custom_after["agents"]["agent-20001"]["model"] == "openai/gpt-6-luna"

    assert p["base_file"].read_bytes() == base_bytes_before

    state_on_disk = json.loads(p["state_file"].read_text(encoding="utf-8"))
    assert state_on_disk == {
        "workflow_config": "default_review_flow",
        "agent_enabled_overrides": {},
    }


def test_sync_if_modified_handles_create_modify_and_delete(tmp_path: Path):
    p = _seed_base_env(tmp_path)
    mgr = _make_manager(p)
    assert mgr.agents_config["agent-10001"]["model"] == "gemini/gemini-4-hydrogen"

    # 1. Create custom overlay after startup
    p["custom_file"].write_text(
        json.dumps({"removed_default_agents": ["agent-10003"], "agents": {"agent-10001": {"model": "openai/gpt-6-luna"}}}),
        encoding="utf-8",
    )
    future = time.time() + 5
    os.utime(p["custom_file"], (future, future))
    assert mgr.sync_if_modified() is True
    assert mgr.agents_config["agent-10001"]["model"] == "openai/gpt-6-luna"
    assert "agent-10003" not in mgr.agents_config

    # 2. Delete custom overlay -> reverts to base cleanly
    p["custom_file"].unlink()
    assert mgr.sync_if_modified() is True
    assert mgr.agents_config["agent-10001"]["model"] == "gemini/gemini-4-hydrogen"
    assert "agent-10003" in mgr.agents_config

    # 3. Create & modify state file externally
    p["state_file"].write_text(
        json.dumps({"workflow_config": "default_sandwich", "agent_enabled_overrides": {"agent-10002": False}}),
        encoding="utf-8",
    )
    os.utime(p["state_file"], (future + 5, future + 5))
    assert mgr.sync_if_modified() is True
    assert mgr.get_workflow_config() == "default_sandwich"
    assert "agent-10002" not in mgr.get_enabled_agents()


def test_independent_backup_failover_and_restore_for_custom_and_state(tmp_path: Path):
    p = _seed_base_env(tmp_path)
    p["custom_file"].write_text(
        json.dumps({"removed_default_agents": ["agent-10003"], "agents": {}}),
        encoding="utf-8",
    )
    mgr = _make_manager(p)
    mgr.set_agent_enabled("agent-10002", False, save=True)
    assert p["custom_backup"].exists()
    assert p["state_backup"].exists()

    # Corrupt custom overlay and state file independently while leaving base healthy
    p["custom_file"].write_text("{corrupt custom", encoding="utf-8")
    p["state_file"].write_text("{corrupt state", encoding="utf-8")

    mgr.load()
    assert mgr.is_running_from_backup is True
    assert mgr.get_backup_sources() == {"agent_settings_custom.json", "agent_state.json"}
    assert "agent-10003" not in mgr.agents_config
    assert "agent-10002" not in mgr.get_enabled_agents()

    with patch("config_store.agent_settings.is_running_from_backup", return_value=True), \
         patch("config_store.agent_settings.get_backup_sources", return_value=mgr.get_backup_sources()), \
         patch("config_store.agent_settings.get_backup_error_reason", return_value=mgr.backup_error_reason), \
         patch("config_store.agent_settings.get_agents_config", return_value=mgr.get_agents_config()):
        view = build_app_home_view(enabled_agents=mgr.get_enabled_agents())
    banner_text = next(
        b["text"]["text"] for b in view["blocks"] if b.get("type") == "section" and "EMERGENCY BACKUP" in b.get("text", {}).get("text", "")
    )
    assert "agent_settings_custom.json" in banner_text
    assert "agent_state.json" in banner_text

    assert mgr.restore_from_backup() is True
    assert mgr.is_running_from_backup is False
    assert mgr.get_backup_sources() == set()
    assert json.loads(p["custom_file"].read_text(encoding="utf-8"))["removed_default_agents"] == ["agent-10003"]


def test_ensure_files_scaffold_and_handle_permission_error(tmp_path: Path):
    p = _seed_base_env(tmp_path)
    mgr = _make_manager(p, auto_load=False)
    assert not p["custom_file"].exists()
    assert not p["state_file"].exists()

    assert mgr.ensure_custom_settings_file() is True
    assert mgr.ensure_agent_state_file() is True
    assert json.loads(p["custom_file"].read_text(encoding="utf-8")) == {
        "removed_default_agents": [],
        "agents": {},
    }
    assert json.loads(p["state_file"].read_text(encoding="utf-8")) == {
        "workflow_config": "default_review_flow",
        "agent_enabled_overrides": {},
    }

    p["custom_file"].unlink()

    class _ReadOnlyAgentSettingsManager(AgentSettingsManager):
        def _atomic_write_json(self, target_file: Path, data: dict[str, object]) -> None:
            raise PermissionError("read-only")

    ro_mgr = _ReadOnlyAgentSettingsManager(
        settings_file=p["base_file"],
        backup_file=p["base_backup"],
        custom_settings_file=p["custom_file"],
        custom_backup_file=p["custom_backup"],
        agent_state_file=p["state_file"],
        agent_state_backup_file=p["state_backup"],
        system_agent_settings_file=p["sys_file"],
        system_agent_backup_file=p["sys_backup"],
        workflows_dir=p["wf_dir"],
        auto_load=False,
    )
    assert ro_mgr.ensure_custom_settings_file() is False
    p["state_file"].unlink()
    assert ro_mgr.ensure_agent_state_file() is False

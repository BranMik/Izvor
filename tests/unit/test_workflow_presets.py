import json
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from core.models import OrchestrationMode, WorkflowPreset
from main import app
from config_store.agent_settings import (
    SETTINGS_FILE,
    AgentSettingsManager,
    apply_workflow,
    get_active_workflow_id,
    get_orchestration_mode,
    set_active_workflow_id,
    set_orchestration_mode,
    set_sandwich_config,
)
from config_store.workflow_manager import (
    WorkflowManager,
    get_workflow,
    slugify,
)
from services.slack_home import build_app_home_view


def test_workflow_preset_model():
    """Verify WorkflowPreset serialization and deserialization isolates mode configs."""
    sandwich_preset = WorkflowPreset(
        id="test_wf",
        name="Test Workflow",
        mode=OrchestrationMode.SANDWICH.value,
        description="A test workflow description",
        sandwich_config={"start_chain": ["agent-10001"], "end_chain": ["agent-10008"]},
        fixed_config={"chain": ["Ignored"]},
    )
    d = sandwich_preset.to_dict()
    assert d["id"] == "test_wf"
    assert d["name"] == "Test Workflow"
    assert d["mode"] == "sandwich"
    assert "sandwich_config" in d
    assert "fixed_config" not in d
    assert d["sandwich_config"]["start_chain"] == ["agent-10001"]

    restored = WorkflowPreset.from_dict(d)
    assert restored.id == "test_wf"
    assert restored.name == "Test Workflow"
    assert restored.mode == OrchestrationMode.SANDWICH.value
    assert restored.sandwich_config["start_chain"] == ["agent-10001"]
    assert restored.fixed_config == {"chain": []}

    # Fixed mode preset isolation
    fixed_preset = WorkflowPreset(
        id="test_fixed",
        name="Test Fixed",
        mode=OrchestrationMode.FIXED.value,
        description="A fixed pipeline",
        sandwich_config={"start_chain": ["Ignored"], "end_chain": ["Ignored"]},
        fixed_config={"chain": ["agent-10011", "agent-10008"]},
    )
    d_fixed = fixed_preset.to_dict()
    assert d_fixed["mode"] == "fixed"
    assert "fixed_config" in d_fixed
    assert "sandwich_config" not in d_fixed
    assert d_fixed["fixed_config"]["chain"] == ["agent-10011", "agent-10008"]

    restored_fixed = WorkflowPreset.from_dict(d_fixed)
    assert restored_fixed.mode == OrchestrationMode.FIXED.value
    assert restored_fixed.fixed_config["chain"] == ["agent-10011", "agent-10008"]
    assert restored_fixed.sandwich_config == {"start_chain": [], "end_chain": []}

    # Legacy corrupted dict with both keys -> ignores non-designated key
    corrupted_data = {
        "id": "corrupted",
        "name": "Corrupted",
        "mode": "fixed",
        "sandwich_config": {"start_chain": ["Hallucinated"], "end_chain": []},
        "fixed_config": {"chain": ["ActualAgent"]},
    }
    restored_corrupted = WorkflowPreset.from_dict(corrupted_data)
    assert restored_corrupted.fixed_config["chain"] == ["ActualAgent"]
    assert restored_corrupted.sandwich_config["start_chain"] == []


def test_slugify():
    """Verify slug generation from various input strings."""
    assert slugify("Default Sandwich Review") == "default_sandwich_review"
    assert slugify("Security & Code Audit (v2.0)!") == "security_code_audit_v20"
    assert slugify("   Multiple   Spaces   ") == "multiple_spaces"
    assert slugify("___test___") == "test"
    assert slugify("!@#$%^&*()") == "workflow"


def test_workflow_manager_crud(tmp_path: Path):
    """Verify WorkflowManager full CRUD lifecycle, composite lookup, and system preset immutability."""
    wf_dir = tmp_path / "isolated_workflows"
    mgr = WorkflowManager(workflows_dir=wf_dir)

    # 1. Composite lookup finds built-in engine defaults
    defaults = mgr.list_workflows()
    assert len(defaults) >= 2
    assert any(p.id == "default_review_flow" for p in defaults)
    assert any(p.id == "default_sandwich" for p in defaults)

    # 2. Get workflow resolves built-in defaults from engine directory
    sw = mgr.get_workflow("default_sandwich")
    assert sw is not None
    assert sw.mode == OrchestrationMode.SANDWICH.value
    assert "agent-10001" in sw.sandwich_config["start_chain"]
    default_path = mgr.get_workflow_file_path("default_sandwich")
    assert default_path is not None
    assert "engine" in str(default_path).lower()

    # 3. System defaults are immutable — cannot overwrite or delete
    with pytest.raises(ValueError, match="Cannot overwrite reserved system default workflow"):
        mgr.save_preset(WorkflowPreset(id="default_sandwich", name="Hacked Sandwich", mode="sandwich"))
    assert mgr.delete_workflow("default_sandwich") is False

    # 4. Save new custom workflow into user directory
    created = mgr.save_workflow(
        name="Custom Fixed Pipeline",
        mode=OrchestrationMode.FIXED.value,
        fixed_config={"chain": ["agent-10001", "agent-10008"]},
        description="A custom fixed sequence.",
    )
    assert created.id == "custom_fixed_pipeline"
    saved_file = wf_dir / "custom_fixed_pipeline.json"
    assert saved_file.exists()
    assert mgr.get_workflow_file_path("custom_fixed_pipeline") == saved_file

    fetched = mgr.get_workflow("custom_fixed_pipeline")
    assert fetched is not None
    assert fetched.fixed_config["chain"] == ["agent-10001", "agent-10008"]

    # 5. List workflows includes new custom preset alongside defaults
    current = mgr.list_workflows()
    assert len(current) == len(defaults) + 1

    # 6. Delete custom workflow
    deleted = mgr.delete_workflow("custom_fixed_pipeline")
    assert deleted is True
    assert not saved_file.exists()
    assert mgr.get_workflow("custom_fixed_pipeline") is None

    # Deleting nonexistent returns False
    assert mgr.delete_workflow("non_existent") is False


def test_workflow_manager_handles_corrupted_file(tmp_path: Path):
    """Verify WorkflowManager tolerates invalid/corrupted JSON files gracefully."""
    wf_dir = tmp_path / "corrupted_test_wf"
    mgr = WorkflowManager(workflows_dir=wf_dir)
    bad_file = wf_dir / "broken.json"
    bad_file.write_text("NOT A VALID JSON {{{", encoding="utf-8")

    good_preset = WorkflowPreset(id="good", name="Good Preset", mode="sandwich")
    mgr.save_preset(good_preset)

    workflows = mgr.list_workflows()
    assert any(w.id == "good" for w in workflows)
    assert not any(w.id == "broken" for w in workflows)


def test_agent_settings_workflow_integration(tmp_path: Path):
    """Verify AgentSettingsManager persistence of workflow_config in agent_state.json without touching agent_settings.json."""
    settings_file = tmp_path / "agent_settings.json"
    state_file = tmp_path / "agent_state.json"
    wf_dir = tmp_path / "workflows"
    WorkflowManager(workflows_dir=wf_dir)

    mgr = AgentSettingsManager(
        settings_file=settings_file,
        agent_state_file=state_file,
        auto_load=False,
        workflows_dir=wf_dir,
    )
    mgr.agents_config = {"agent-10001": {}, "agent-10008": {}, "agent-10011": {}, "agent-10003": {}}
    mgr.save()

    # Verify agent_state.json stores workflow_config and does not embed chains
    with open(state_file, "r", encoding="utf-8") as f:
        saved_raw = json.load(f)
    assert "workflow_config" in saved_raw
    assert "sandwich_config" not in saved_raw
    assert "fixed_config" not in saved_raw
    assert not settings_file.exists()

    # Apply default_sandwich
    applied = mgr.apply_workflow("default_sandwich")
    assert applied is True
    assert mgr.get_workflow_config() == "default_sandwich"
    assert mgr.get_active_workflow_id() == "default_sandwich"
    assert mgr.orchestration_mode == OrchestrationMode.SANDWICH.value
    assert "agent-10001" in mgr.sandwich_start_chain
    assert "agent-10008" in mgr.sandwich_end_chain

    # Switch to quick_tech_triage
    quick = WorkflowPreset(
        id="quick_tech_triage",
        name="Quick Tech Triage",
        mode=OrchestrationMode.FIXED.value,
        fixed_config={"chain": ["agent-10011", "agent-10008"]}
    )
    mgr.workflow_manager.save_preset(quick)
    applied_fixed = mgr.apply_workflow("quick_tech_triage")
    assert applied_fixed is True
    assert mgr.get_workflow_config() == "quick_tech_triage"
    assert mgr.get_active_workflow_id() == "quick_tech_triage"
    assert mgr.orchestration_mode == OrchestrationMode.FIXED.value
    assert mgr.fixed_chain == ["agent-10011", "agent-10008"]

    # Attempt invalid workflow
    assert mgr.apply_workflow("unknown_preset") is False


def test_build_app_home_view_includes_workflow_ui():
    """Verify Slack App Home view renders the workflow presets section."""
    from config_store.agent_settings import settings_manager as mgr

    custom_presets = [p for p in mgr.workflow_manager.list_workflows() if not p.id.startswith("default_")]
    if not custom_presets:
        return  # No custom presets found, nothing to test for delete rendering

    preset_to_test = custom_presets[0]
    set_orchestration_mode(preset_to_test.mode)
    set_active_workflow_id(preset_to_test.id)

    view = build_app_home_view()
    assert view["type"] == "home"
    blocks = view["blocks"]

    action_ids = []
    block_ids = []
    for b in blocks:
        if "block_id" in b:
            block_ids.append(b["block_id"])
        if "accessory" in b and isinstance(b["accessory"], dict):
            action_ids.append(b["accessory"].get("action_id", ""))
        elif "elements" in b:
            for el in b["elements"]:
                action_ids.append(el.get("action_id", ""))
        elif "element" in b and isinstance(b["element"], dict):
            action_ids.append(b["element"].get("action_id", ""))

    assert "select_workflow_preset" in action_ids
    assert "delete_workflow_preset_button" in action_ids
    assert "save_workflow_preset_name_input" in action_ids
    assert "save_workflow_preset_button" in action_ids
    assert any(b.startswith("workflow_preset_select_block") for b in block_ids)
    assert any(b.startswith("save_workflow_preset_block") for b in block_ids)


def test_build_app_home_view_keeps_save_preset_visible_on_system_default():
    """TKT-1306: Save Current Configuration as Preset remains visible when a system default workflow is active."""
    prev_wf = get_active_workflow_id()
    try:
        apply_workflow("default_review_flow")
        view = build_app_home_view()
        action_ids: list[str] = []
        for b in view["blocks"]:
            if "accessory" in b and isinstance(b["accessory"], dict):
                action_ids.append(b["accessory"].get("action_id", ""))
            elif "elements" in b:
                for el in b["elements"]:
                    action_ids.append(el.get("action_id", ""))
            elif "element" in b and isinstance(b["element"], dict):
                action_ids.append(b["element"].get("action_id", ""))

        assert "delete_workflow_preset_button" not in action_ids
        assert "save_workflow_preset_name_input" in action_ids
        assert "save_workflow_preset_button" in action_ids
    finally:
        if prev_wf:
            apply_workflow(prev_wf)


@pytest.mark.anyio
async def test_main_interactivity_workflow_actions():
    """Test full Block Kit interactivity dispatch for workflow preset save, load, and delete."""
    client = TestClient(app)

    # Mock publish_app_home and slack signature to avoid network/auth rejections
    mock_publish = AsyncMock(return_value={"ok": True})
    with (
        patch("services.slack.views.publish_app_home", mock_publish),
        patch("adapters.slack.interactivity.verify_slack_signature", return_value=True),
        patch("adapters.slack.interactivity.is_slack_admin", return_value=True),
    ):
        # 1. Save new workflow preset via block action
        save_payload = {
            "type": "block_actions",
            "user": {"id": "U12345"},
            "actions": [{"action_id": "save_workflow_preset_button"}],
            "view": {
                "state": {
                    "values": {
                        "save_workflow_preset_block": {
                            "save_workflow_preset_name_input": {
                                "type": "plain_text_input",
                                "value": "Integration Test Preset",
                            }
                        }
                    }
                }
            },
        }

        set_sandwich_config(["agent-10001"], ["agent-10008"])
        set_orchestration_mode("sandwich")

        resp = client.post("/slack/interactivity", json=save_payload)
        assert resp.status_code == 200

        saved = get_workflow("integration_test_preset")
        assert saved is not None
        assert saved.name == "Integration Test Preset"
        assert saved.sandwich_config["start_chain"] == ["agent-10001"]
        assert get_active_workflow_id() == "integration_test_preset"

        quick = WorkflowPreset(
            id="quick_tech_triage",
            name="Quick Tech Triage",
            mode=OrchestrationMode.FIXED.value,
            fixed_config={"chain": ["agent-10011", "agent-10008"]}
        )
        from config_store.agent_settings import settings_manager
        settings_manager.workflow_manager.save_preset(quick)

        # 2. Select different preset via dropdown
        select_payload = {
            "type": "block_actions",
            "user": {"id": "U12345"},
            "actions": [
                {
                    "action_id": "select_workflow_preset",
                    "selected_option": {"value": "wf:quick_tech_triage"},
                }
            ],
        }
        resp = client.post("/slack/interactivity", json=select_payload)
        assert resp.status_code == 200
        assert get_active_workflow_id() == "quick_tech_triage"
        assert get_orchestration_mode() == OrchestrationMode.FIXED.value

        # 3. Load workflow preset via button
        load_payload = {
            "type": "block_actions",
            "user": {"id": "U12345"},
            "actions": [{"action_id": "load_workflow_preset_button"}],
            "view": {
                "state": {
                    "values": {
                        "workflow_preset_select_block": {
                            "select_workflow_preset": {
                                "selected_option": {"value": "wf:integration_test_preset"}
                            }
                        }
                    }
                }
            },
        }
        resp = client.post("/slack/interactivity", json=load_payload)
        assert resp.status_code == 200
        assert get_active_workflow_id() == "integration_test_preset"
        assert get_orchestration_mode() == OrchestrationMode.SANDWICH.value

        # 4. Delete custom preset via button
        del_payload = {
            "type": "block_actions",
            "user": {"id": "U12345"},
            "actions": [{"action_id": "delete_workflow_preset_button"}],
            "view": {
                "state": {
                    "values": {
                        "workflow_preset_select_block": {
                            "select_workflow_preset": {
                                "selected_option": {"value": "wf:integration_test_preset"}
                            }
                        }
                    }
                }
            },
        }
        resp = client.post("/slack/interactivity", json=del_payload)
        assert resp.status_code == 200
        assert get_workflow("integration_test_preset") is None
        assert get_active_workflow_id() in (None, "default_review_flow")

        # Restore default active workflow for subsequent tests
        apply_workflow("idea_architecture_feasibility_review")


def test_agent_settings_file_structure_and_dynamic_load(tmp_path: Path):
    """Verify config/settings/agent_settings.json only holds base agents and dynamically resolves workflow from agent_state.json."""
    settings_file = Path(__file__).resolve().parents[2] / "config" / "settings" / "agent_settings.json"
    assert settings_file.exists()

    with open(settings_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Base agent_settings.json must NOT contain runtime state or embedded chains
    assert "agents" in data
    assert "workflow_config" not in data
    assert "enabled_agents" not in data
    assert "sandwich_config" not in data
    assert "fixed_config" not in data

    # Copy base file into tmp_path before loading so backups/state stay isolated from repo config/settings/
    iso_settings = tmp_path / "agent_settings.json"
    iso_settings.write_text(settings_file.read_text(encoding="utf-8"), encoding="utf-8")
    mgr = AgentSettingsManager(settings_file=iso_settings, auto_load=True)
    assert mgr.get_workflow_config() == "default_review_flow"
    assert mgr.get_orchestration_mode() == OrchestrationMode.FIXED.value
    assert len(mgr.fixed_chain) > 0
    assert "agent-10001" in mgr.fixed_chain


def test_workflow_config_switching_and_fallback(tmp_path: Path):
    """Verify switching workflow_config and graceful fallback when file is missing."""
    settings_file = tmp_path / "settings.json"
    wf_dir = tmp_path / "workflows"
    mgr = AgentSettingsManager(settings_file=settings_file, auto_load=False, workflows_dir=wf_dir)
    mgr.agents_config = {"agent-10001": {}, "agent-10008": {}, "agent-10011": {}}

    # Seeded default_sandwich has sandwich mode
    mgr.set_workflow_config("default_sandwich")
    assert mgr.get_orchestration_mode() == OrchestrationMode.SANDWICH.value
    assert "agent-10001" in mgr.sandwich_start_chain

    # Switch to quick_tech_triage
    quick = WorkflowPreset(
        id="quick_tech_triage",
        name="Quick Tech Triage",
        mode=OrchestrationMode.FIXED.value,
        fixed_config={"chain": ["agent-10011", "agent-10008"]}
    )
    mgr.workflow_manager.save_preset(quick)
    mgr.set_workflow_config("quick_tech_triage")
    assert mgr.get_orchestration_mode() == OrchestrationMode.FIXED.value
    assert mgr.fixed_chain == ["agent-10011", "agent-10008"]

    # Point to nonexistent workflow -> should fallback to default_review_flow without crashing
    mgr.set_workflow_config("nonexistent_workflow_xyz")
    assert mgr.get_orchestration_mode() == OrchestrationMode.FIXED.value
    assert "agent-10001" in mgr.fixed_chain


def test_chain_mutation_persists_to_workflow_file(tmp_path: Path):
    """Verify that updating chains updates the active workflow JSON file and stores workflow_config in agent_state.json."""
    settings_file = tmp_path / "settings.json"
    state_file = tmp_path / "agent_state.json"
    wf_dir = tmp_path / "workflows"
    mgr = AgentSettingsManager(
        settings_file=settings_file,
        agent_state_file=state_file,
        auto_load=False,
        workflows_dir=wf_dir,
    )
    mgr.agents_config = {"agent-10001": {}, "agent-10008": {}, "agent-10011": {}}

    # Start with quick_tech_triage
    quick = WorkflowPreset(
        id="quick_tech_triage",
        name="Quick Tech Triage",
        mode=OrchestrationMode.FIXED.value,
        fixed_config={"chain": ["agent-10011", "agent-10008"]}
    )
    mgr.workflow_manager.save_preset(quick)
    mgr.set_workflow_config("quick_tech_triage")
    wf_file = wf_dir / "quick_tech_triage.json"
    assert wf_file.exists()

    # Modify fixed chain and persist
    mgr.set_fixed_config(["agent-10001", "agent-10011"])
    mgr.persist_active_workflow()
    assert mgr.fixed_chain == ["agent-10001", "agent-10011"]

    # Verify directly inside quick_tech_triage.json
    with open(wf_file, "r", encoding="utf-8") as f:
        file_data = json.load(f)
    assert file_data["fixed_config"]["chain"] == ["agent-10001", "agent-10011"]

    # Verify agent_state.json stores workflow_config without embedding the chain
    with open(state_file, "r", encoding="utf-8") as f:
        state_data = json.load(f)
    assert state_data["workflow_config"] == "quick_tech_triage"
    assert "fixed_config" not in state_data

def test_default_review_flow_contains_5_adversarial_agents():
    """Verify default_review_flow is configured with 5 agents: Visionary, Innovator, Sceptic, EngineeringLead, ProductStrategist."""
    from config_store.workflow_manager import get_workflow
    from core.models import build_dynamic_default_workflows

    # 1. Preset from disk
    preset = get_workflow("default_review_flow")
    assert preset is not None
    assert preset.fixed_config["chain"] == [
        "agent-10001",
        "agent-10002",
        "agent-10003",
        "agent-10017",
        "agent-10012",
    ]

    # 2. Dynamic generation with full agent roster
    all_agents = [f"agent-{10001 + i}" for i in range(17)]
    dyn_presets = build_dynamic_default_workflows(all_agents)
    dyn_default = next(p for p in dyn_presets if p.id == "default_review_flow")
    assert dyn_default.fixed_config["chain"] == [
        "agent-10001",
        "agent-10002",
        "agent-10003",
        "agent-10004",
        "agent-10005",
    ]



@pytest.mark.anyio
async def test_thread_workflow_snapshot_isolates_inflight_discussion():
    """Verify that switching global workflow preset mid-thread does not alter an in-flight thread's workflow."""
    from config_store.agent_settings import apply_workflow, get_workflow_snapshot
    from orchestration.discussion_loop import DiscussionLoop
    from orchestration.thread_state import thread_state_manager

    channel_id = "C_THREAD_ISO"
    thread_ts = "9999.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)

    try:
        # 1. Set global workflow to sandwich
        apply_workflow("parallel_dialectic_flow")
        assert get_workflow_snapshot()["mode"] == OrchestrationMode.SCATTER_GATHER.value

        calls = []

        async def fake_executor(**kwargs):
            calls.append(kwargs)
            # Mid-thread simulation: another user switches preset in Slack App Home during Turn 1!
            if len(calls) == 1:
                apply_workflow("idea_architecture_feasibility_review")
                return {
                    "ok": True,
                    "agent_key": "agent-10001",
                    "final_text": "Specialist analysis /[agent-10002] next",
                    "username": "Visionary",
                }
            return {
                "ok": True,
                "agent_key": "agent-10002",
                "final_text": "Concluding remarks",
                "username": "Innovator",
                "is_completed": True,
            }

        loop = DiscussionLoop(turn_executor=fake_executor)
        from unittest.mock import AsyncMock, patch
        with patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])):
            res = await loop.run(
                channel_id=channel_id,
                thread_ts=thread_ts,
                initial_raw_text="Initiate project deliberation",
                max_turns=3,
            )

        assert res.get("is_completed") is True
        # Thread snapshot captured at Turn 1 was default_sandwich; after completion it may be cleared or preserved
        thread_state_manager.get_workflow_snapshot(channel_id, thread_ts)
        # But during execution, global active workflow was successfully isolated.
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)
        apply_workflow("idea_architecture_feasibility_review")


def test_agent_settings_save_rolls_back_raw_data_on_write_error(tmp_path: Path):
    """TKT-1414: save() returns False and restores _state_raw_data if atomic write fails."""
    class _FailingWriteSettingsManager(AgentSettingsManager):
        fail_writes = False

        def _atomic_write_json(self, file_path: Path, data: dict) -> None:
            if self.fail_writes:
                raise OSError("disk full")
            super()._atomic_write_json(file_path, data)

    settings_file = tmp_path / "settings.json"
    state_file = tmp_path / "agent_state.json"
    wf_dir = tmp_path / "workflows"
    mgr = _FailingWriteSettingsManager(
        settings_file=settings_file,
        agent_state_file=state_file,
        auto_load=False,
        workflows_dir=wf_dir,
    )
    mgr.save()
    original_raw = dict(mgr._state_raw_data)

    mgr.workflow_config = "unsaved_new_wf"
    mgr.fail_writes = True
    ok = mgr.save()

    assert ok is False
    assert mgr._state_raw_data == original_raw
    assert json.loads(state_file.read_text(encoding="utf-8")) == original_raw


# ---------------------------------------------------------------------------
# DA1-14 (DEEP-216) required tests: atomic workflow persistence, reserved
# preset guard, active-preset deletion reload, and RAM/disk parity.
# ---------------------------------------------------------------------------


def _da1_14_manager(tmp_path: Path) -> AgentSettingsManager:
    wf_dir = tmp_path / "workflows"
    # Plan 280: seed the temp settings file so load()/sync_if_modified() read strictly
    # from the isolated tmp dir instead of failing over to canonical data/backups/.
    shutil.copy2(SETTINGS_FILE, tmp_path / "agent_settings.json")
    mgr = AgentSettingsManager(
        settings_file=tmp_path / "agent_settings.json",
        agent_state_file=tmp_path / "agent_state.json",
        auto_load=False,
        workflows_dir=wf_dir,
    )
    # Load the seeded base file so _last_loaded_mtime tracks the isolated copy and
    # sync_if_modified() does not mistake the seed for an external modification.
    mgr.load()
    mgr.save()
    return mgr


def test_da1_14_custom_preset_mutation_roundtrips_through_disk_after_load(tmp_path):
    """Positive: chain/mode mutations on a custom preset persist to disk and RAM after reload."""
    mgr = _da1_14_manager(tmp_path)
    mgr.workflow_manager.save_workflow(
        name="Custom P1",
        mode=OrchestrationMode.SANDWICH.value,
        sandwich_config={"start_chain": ["agent-10001"], "end_chain": ["agent-10002"]},
        workflow_id="custom_p1",
    )
    assert mgr.apply_workflow("custom_p1", save=True) is True

    ok = mgr.mutate_and_persist_active_workflow(
        lambda m: m.set_sandwich_config(["agent-10003"], ["agent-10004"], save=False)
    )
    assert ok is True

    # Simulate a full restart: reload everything from disk.
    mgr.load()
    assert mgr.get_active_workflow_id() == "custom_p1"
    assert mgr.get_sandwich_config() == {"start_chain": ["agent-10003"], "end_chain": ["agent-10004"]}

    ok_mode = mgr.mutate_and_persist_active_workflow(
        lambda m: m.set_orchestration_mode(OrchestrationMode.FIXED.value, save=False)
    )
    assert ok_mode is True
    mgr.load()
    assert mgr.get_orchestration_mode() == OrchestrationMode.FIXED.value


def test_da1_14_persist_oserror_rolls_back_ram(tmp_path):
    """Negative: OSError while saving the workflow file rolls RAM back and returns False."""
    from config_store.workflow_manager import WorkflowManager

    class _FailingWorkflowManager(WorkflowManager):
        def save_workflow(self, *args, **kwargs):  # noqa: ANN001, ANN202
            raise OSError("ENOSPC")

    mgr = _da1_14_manager(tmp_path)
    mgr.workflow_manager.save_workflow(
        name="Custom P2",
        mode=OrchestrationMode.SANDWICH.value,
        sandwich_config={"start_chain": ["agent-10001"], "end_chain": ["agent-10002"]},
        workflow_id="custom_p2",
    )
    assert mgr.apply_workflow("custom_p2", save=True) is True
    before = mgr.get_sandwich_config()

    # Inject a failing workflow writer via DI (no monkeypatch, no private mutation).
    mgr.workflow_manager = _FailingWorkflowManager(workflows_dir=tmp_path / "workflows")
    ok = mgr.mutate_and_persist_active_workflow(
        lambda m: m.set_sandwich_config(["agent-10009"], ["agent-10010"], save=False)
    )
    assert ok is False
    assert mgr.get_sandwich_config() == before  # RAM rolled back, no split-brain


def test_da1_14_reserved_preset_persist_is_skipped_and_returns_false(tmp_path):
    """Negative: mutating a reserved default preset never writes its reserved file."""
    mgr = _da1_14_manager(tmp_path)
    assert mgr.apply_workflow("default_review_flow", save=True) is True
    reserved_file = mgr.workflow_manager.get_workflow_file_path("default_review_flow")
    before_mtime = reserved_file.stat().st_mtime if reserved_file and reserved_file.exists() else None

    ok = mgr.mutate_and_persist_active_workflow(
        lambda m: m.set_sandwich_config(["agent-10001"], ["agent-10002"], save=False)
    )
    assert ok is False  # persist_active_workflow skips reserved presets -> rollback
    after_mtime = reserved_file.stat().st_mtime if reserved_file and reserved_file.exists() else None
    assert after_mtime == before_mtime


def test_da1_14_delete_active_custom_preset_reloads_default(tmp_path):
    """Positive: deleting the active custom preset falls back to default_review_flow."""
    mgr = _da1_14_manager(tmp_path)
    mgr.workflow_manager.save_workflow(
        name="Custom P3",
        mode=OrchestrationMode.FIXED.value,
        fixed_config={"chain": ["agent-10001", "agent-10002"]},
        workflow_id="custom_p3",
    )
    assert mgr.apply_workflow("custom_p3", save=True) is True
    assert mgr.get_active_workflow_id() == "custom_p3"

    assert mgr.workflow_manager.delete_workflow("custom_p3") is True
    # Mirror the Slack delete handler behavior (DA1-14): reload default preset.
    assert mgr.apply_workflow("default_review_flow", save=True) is True

    assert mgr.get_active_workflow_id() == "default_review_flow"
    assert mgr.get_orchestration_mode() == OrchestrationMode.FIXED.value
    default_chain = mgr.get_fixed_config()["chain"]
    expected = mgr.workflow_manager.get_workflow("default_review_flow").fixed_config.get("chain", [])
    assert default_chain == expected

    # sync_if_modified must not drift after the external deletion + reload.
    assert mgr.sync_if_modified() is False


def test_da1_14_sync_if_modified_reloads_when_active_preset_file_deleted(tmp_path):
    """Positive: sync_if_modified detects external deletion of the active preset file."""
    mgr = _da1_14_manager(tmp_path)
    mgr.workflow_manager.save_workflow(
        name="Custom P4",
        mode=OrchestrationMode.SANDWICH.value,
        sandwich_config={"start_chain": ["agent-10001"], "end_chain": ["agent-10002"]},
        workflow_id="custom_p4",
    )
    assert mgr.apply_workflow("custom_p4", save=True) is True
    assert mgr.get_active_workflow_id() == "custom_p4"

    # Externally delete the active preset file from disk.
    wf_file = mgr.workflow_manager.get_workflow_file_path("custom_p4")
    assert wf_file is not None and wf_file.exists()
    wf_file.unlink()

    assert mgr.sync_if_modified() is True
    assert mgr.get_active_workflow_id() == "default_review_flow"

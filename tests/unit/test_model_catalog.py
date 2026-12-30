"""
Unit tests for core.model_catalog and Slack App Home model selection dropdown.
"""

import json
import shutil
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from core.config import AGENTS_CONFIG
from core.paths import AGENT_BACKUP_FILE
from core.model_catalog import (
    get_active_providers,
    get_available_models,
    load_provider_catalog,
)
from main import app
from config_store.agent_settings import (
    AgentSettingsManager,
    reset_enabled_agents,
    set_agent_model,
)
from services.slack_home import build_app_home_view


def test_get_active_providers_filters_placeholders():
    """Verify dummy placeholder keys are ignored, while valid keys activate providers."""
    mock_env = {
        "GEMINI_API_KEY": "your-gemini-api-key",  # Dummy placeholder
        "SLACK_BOT_TOKEN": "xoxb-your-bot-token",
        "OPENAI_API_KEY": "sk-proj-real-openai-key-value",  # Valid
        "ANTHROPIC_API_KEY": "",  # Empty
        "MISTRAL_API_KEY": "   ",  # Whitespace only
        "GROQ_API_KEY": "gsk_valid_groq_key",  # Valid
    }
    active = get_active_providers(env_dict=mock_env)
    assert "OpenAI" in active
    assert "Groq" in active
    assert "Google Gemini" not in active
    assert "Anthropic" not in active
    assert "Mistral AI" not in active


def test_get_available_models_structure():
    """Verify Block Kit option_groups format and initial_option match."""
    mock_env = {
        "GEMINI_API_KEY": "AIzaSyFakeKeyValidFormat",
        "MISTRAL_API_KEY": "fake_mistral_key",
        "OPENAI_API_KEY": "sk-proj-valid-key",
    }
    option_groups, initial_opt = get_available_models(
        current_model="gemini/gemini-helium",
        env_dict=mock_env,
    )
    assert len(option_groups) == 3
    group_labels = [g["label"]["text"] for g in option_groups]
    assert "Google Gemini" in group_labels
    assert "Mistral AI" in group_labels
    assert "OpenAI" in group_labels

    # Check initial option matches
    assert initial_opt is not None
    assert initial_opt["value"] == "gemini/gemini-helium"
    assert initial_opt["text"]["text"] == "gemini/gemini-helium"

    # Verify initial_opt is physically inside the Google Gemini group options
    gemini_grp = next(g for g in option_groups if g["label"]["text"] == "Google Gemini")
    opt_values = [o["value"] for o in gemini_grp["options"]]
    assert "gemini/gemini-helium" in opt_values

    # Verify OpenAI models include Astra, Sol, Terra, and Luna
    openai_grp = next(g for g in option_groups if g["label"]["text"] == "OpenAI")
    openai_opt_values = [o["value"] for o in openai_grp["options"]]
    assert "openai/gpt-6.3-astra" in openai_opt_values
    assert "openai/gpt-6.2-sol" in openai_opt_values
    assert "openai/gpt-6.1-terra" in openai_opt_values
    assert "openai/gpt-6-luna" in openai_opt_values


def test_get_available_models_fallback_when_key_missing():
    """Verify that an agent's current model is always preserved even if provider key is absent in .env."""
    mock_env = {
        "GEMINI_API_KEY": "AIzaSyFakeKeyValidFormat",
    }
    # Current model is OpenAI Astra, but OPENAI_API_KEY is not in mock_env
    option_groups, initial_opt = get_available_models(
        current_model="openai/gpt-6.3-astra",
        env_dict=mock_env,
    )
    group_labels = [g["label"]["text"] for g in option_groups]
    assert "Google Gemini" in group_labels
    assert "Current Model" in group_labels

    assert initial_opt is not None
    assert initial_opt["value"] == "openai/gpt-6.3-astra"
    fallback_grp = next(g for g in option_groups if g["label"]["text"] == "Current Model")
    assert fallback_grp["options"][0]["value"] == "openai/gpt-6.3-astra"


def test_get_available_models_no_keys_placeholder():
    """Verify fallback when absolutely no API keys are present."""
    option_groups, initial_opt = get_available_models(
        current_model=None,
        env_dict={},
    )
    assert len(option_groups) == 1
    assert option_groups[0]["options"][0]["value"] == "none"
    assert initial_opt["value"] == "none"


def test_agent_settings_set_agent_model(tmp_path):
    """Verify set_agent_model updates memory and persists to active JSON."""
    test_settings_file = tmp_path / "test_settings.json"
    # Plan 280: seed the isolated emergency backup under tmp_path so a custom
    # settings_file without one never fails over to canonical data/backups/.
    shutil.copy2(AGENT_BACKUP_FILE, tmp_path / "agent_settings_backup.json")
    mgr = AgentSettingsManager(settings_file=test_settings_file)

    # Invalid agent key returns False
    assert mgr.set_agent_model("NonExistentAgent", "openai/gpt-6.3-astra") is False

    # Valid agent key updates model
    assert mgr.set_agent_model("agent-10001", "openai/gpt-6-luna") is True
    assert mgr.agents_config["agent-10001"]["model"] == "openai/gpt-6-luna"

    # Reload from isolated agent_settings_custom.json and verify base settings_file & agent_state.json were never touched
    assert not test_settings_file.exists()
    assert not (tmp_path / "agent_state.json").exists()
    custom_file = tmp_path / "agent_settings_custom.json"
    assert custom_file.exists()
    assert json.loads(custom_file.read_text(encoding="utf-8"))["agents"]["agent-10001"]["model"] == "openai/gpt-6-luna"
    mgr2 = AgentSettingsManager(settings_file=test_settings_file)
    mgr2.load()
    assert mgr2.agents_config["agent-10001"]["model"] == "openai/gpt-6-luna"


def test_build_app_home_view_renders_model_dropdowns():
    """Verify build_app_home_view renders select_agent_model dropdown for each agent."""
    reset_enabled_agents()
    view = build_app_home_view()
    blocks = view.get("blocks", [])

    action_ids = []
    for b in blocks:
        if "accessory" in b and isinstance(b["accessory"], dict):
            action_ids.append(b["accessory"].get("action_id", ""))
        elif "elements" in b:
            for el in b["elements"]:
                action_ids.append(el.get("action_id", ""))

    # Verify model select dropdown action IDs exist for agents
    for agent_key in AGENTS_CONFIG:
        assert f"select_agent_model:{agent_key}" in action_ids

    # Check that model section has valid option_groups
    model_sections = [
        b for b in blocks
        if b.get("accessory", {}).get("action_id", "").startswith("select_agent_model:")
    ]
    assert len(model_sections) == len(AGENTS_CONFIG)
    first_sel = model_sections[0]["accessory"]
    assert first_sel["type"] == "static_select"
    assert "option_groups" in first_sel
    assert len(first_sel["option_groups"]) > 0
    assert "initial_option" in first_sel


@pytest.mark.anyio
async def test_slack_interactivity_model_change():
    """Test handling of select_agent_model action via /slack/actions webhook."""
    client = TestClient(app)

    payload = {
        "type": "block_actions",
        "user": {"id": "U123TEST", "name": "testuser"},
        "actions": [
            {
                "action_id": "select_agent_model:agent-10001",
                "block_id": "agent_model_block_agent-10001",
                "type": "static_select",
                "selected_option": {
                    "text": {"type": "plain_text", "text": "openai/gpt-6.3-astra"},
                    "value": "openai/gpt-6.3-astra",
                },
            }
        ],
    }

    orig_model = AGENTS_CONFIG["agent-10001"].get("model")
    try:
        with patch("adapters.slack.interactivity.verify_slack_signature", return_value=True), \
             patch("adapters.slack.interactivity.is_slack_admin", return_value=True), \
             patch("services.slack.views.publish_app_home", new_callable=AsyncMock) as mock_publish:
            resp = client.post("/slack/actions", json=payload)
            assert resp.status_code == 200
            assert mock_publish.called
            assert mock_publish.call_args.kwargs["user_id"] == "U123TEST"
            assert AGENTS_CONFIG["agent-10001"]["model"] == "openai/gpt-6.3-astra"
    finally:
        if orig_model:
            set_agent_model("agent-10001", orig_model)


def test_load_provider_catalog_from_json():
    """Verify load_provider_catalog reads data/pricing/model_provider_catalog.json correctly."""
    from services.pricing_service import load_baseline_pricing

    catalog = load_provider_catalog()
    assert isinstance(catalog, dict)
    assert "Google Gemini" in catalog
    assert "OpenAI" in catalog
    assert "Anthropic" in catalog

    all_models: list[str] = []
    for cfg in catalog.values():
        assert "env_keys" in cfg
        assert isinstance(cfg["env_keys"], list)
        assert "models" in cfg
        assert isinstance(cfg["models"], list)
        assert len(cfg["models"]) > 0
        all_models.extend(cfg["models"])

    # Slack Block Kit static_select rejects payloads exceeding 100 total options
    assert len(all_models) < 100

    # Every catalog model must have a matching baseline price entry (1:1 parity)
    baseline = load_baseline_pricing()
    catalog_lower = {m.strip().lower() for m in all_models}
    assert catalog_lower == set(baseline.keys())

    # Plan 306: same-tier upgraded models are present in both catalog and baseline
    for upgraded in (
        "gemini/gemini-helium",
        "openai/gpt-6.3-astra",
        "anthropic/claude-opus-5-6",
        "anthropic/claude-sonnet-5-6",
        "openrouter/openai/gpt-6.3-astra",
        "openrouter/anthropic/claude-opus-5.6",
        "openrouter/google/gemini-helium",
    ):
        assert upgraded in catalog_lower
        assert upgraded in baseline

    # Plan 306: retired/deprecated models are absent from both catalog and baseline
    for retired in (
        "gemini/gemini-4-hydrogen",
        "gemini/gemini-4-argon",
        "anthropic/claude-opus-5-5",
        "anthropic/claude-sonnet-5-5",
        "openai/gpt-6.2-astra",
        "openrouter/openai/gpt-6.2-astra",
        "openrouter/anthropic/claude-opus-5.5",
        "openrouter/google/gemini-4-hydrogen",
    ):
        assert retired not in catalog_lower
        assert retired not in baseline


def test_load_provider_catalog_missing_file(tmp_path):
    """Verify non-existent catalog file returns empty dict gracefully."""
    missing = tmp_path / "non_existent_catalog.json"
    assert load_provider_catalog(missing) == {}


def test_load_provider_catalog_custom_file(tmp_path):
    """Verify load_provider_catalog accepts a custom Path."""
    import json
    custom_file = tmp_path / "my_catalog.json"
    custom_data = {
        "CustomProvider": {
            "env_keys": ["CUSTOM_KEY"],
            "models": ["custom/model-1"],
        }
    }
    custom_file.write_text(json.dumps(custom_data), encoding="utf-8")
    loaded = load_provider_catalog(custom_file)
    assert loaded == custom_data

    # Test get_available_models with this catalog
    option_groups, _ = get_available_models(
        env_dict={"CUSTOM_KEY": "valid-secret"},
        catalog=loaded,
    )
    assert len(option_groups) == 1
    assert option_groups[0]["label"]["text"] == "CustomProvider"
    assert option_groups[0]["options"][0]["value"] == "custom/model-1"


def test_required_env_keys_and_has_api_key_for_model():
    """Verify catalog, prefix, bare model, and unknown/local provider key mappings."""
    from core.model_catalog import get_required_env_keys_for_model, has_api_key_for_model

    assert get_required_env_keys_for_model("anthropic/claude-opus-5-6") == [
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
    ]
    assert get_required_env_keys_for_model("openai/gpt-6.9-unlisted") == ["OPENAI_API_KEY"]
    assert get_required_env_keys_for_model("claude-sonnet-5-6") == [
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
    ]
    assert get_required_env_keys_for_model("ollama/llama3.3") is None

    env = {"GEMINI_API_KEY": "AIzaSyValidKey123", "OPENAI_API_KEY": "your-openai-api-key"}
    assert has_api_key_for_model("gemini/gemini-helium", env_dict=env) is True
    assert has_api_key_for_model("openai/gpt-6.3-astra", env_dict=env) is False
    assert has_api_key_for_model("ollama/llama3.3", env_dict=env) is True


def test_resolve_model_with_fallback_priority():
    """Verify missing-key fallback prefers default_reasoning_model, then first catalog model, else preserves configured."""
    from core.model_catalog import resolve_model_with_fallback

    # 1. Configured key present -> keeps configured model
    res_ok = resolve_model_with_fallback(
        "anthropic/claude-opus-5-6",
        preferred_fallback_model="mistral/mistral-large-latest",
        env_dict={"ANTHROPIC_API_KEY": "sk-ant-valid", "MISTRAL_API_KEY": "mistral-valid"},
    )
    assert res_ok.model == "anthropic/claude-opus-5-6"
    assert res_ok.fallback_used is False

    # 2. Configured key missing -> prefers default_reasoning_model when its key is present
    res_pref = resolve_model_with_fallback(
        "anthropic/claude-opus-5-6",
        preferred_fallback_model="mistral/mistral-large-latest",
        env_dict={"GEMINI_API_KEY": "AIzaSyValid", "MISTRAL_API_KEY": "mistral-valid"},
    )
    assert res_pref.model == "mistral/mistral-large-latest"
    assert res_pref.configured_model == "anthropic/claude-opus-5-6"
    assert res_pref.fallback_used is True
    assert res_pref.reason == "default_reasoning_model"

    # 3. Configured key AND default_reasoning_model key missing -> picks first available catalog model
    res_cat = resolve_model_with_fallback(
        "anthropic/claude-opus-5-6",
        preferred_fallback_model="mistral/mistral-large-latest",
        env_dict={"OPENAI_API_KEY": "sk-valid-openai", "GROQ_API_KEY": "gsk-valid"},
    )
    assert res_cat.model == "openai/gpt-6.3-astra"
    assert res_cat.configured_model == "anthropic/claude-opus-5-6"
    assert res_cat.fallback_used is True
    assert res_cat.reason == "first_available:OpenAI"

    # 4. No keys anywhere -> preserves configured model so downstream fails fast as api_key_not_found
    res_none = resolve_model_with_fallback(
        "anthropic/claude-opus-5-6",
        preferred_fallback_model="mistral/mistral-large-latest",
        env_dict={},
    )
    assert res_none.model == "anthropic/claude-opus-5-6"
    assert res_none.fallback_used is False
    assert res_none.reason == "no_available_fallback"


def test_load_merged_env_prefers_valid_os_environ_over_dotenv(tmp_path):
    """TKT-1219: os.environ overrides stale .env entries while ignoring placeholder values."""
    from core.model_catalog import _load_merged_env

    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "OPENAI_API_KEY=your-openai-api-key\n"
        "MISTRAL_API_KEY=sk-old-dotenv-mistral\n"
        "ANTHROPIC_API_KEY=sk-valid-dotenv-anthropic\n",
        encoding="utf-8",
    )

    merged = _load_merged_env(
        env_path=dotenv_path,
        environ={
            "OPENAI_API_KEY": "sk-real-container-key",
            "MISTRAL_API_KEY": "sk-new-env-mistral",
            "ANTHROPIC_API_KEY": "your-anthropic-api-key",
        },
    )

    assert merged["OPENAI_API_KEY"] == "sk-real-container-key"
    assert merged["MISTRAL_API_KEY"] == "sk-new-env-mistral"
    assert merged["ANTHROPIC_API_KEY"] == "sk-valid-dotenv-anthropic"



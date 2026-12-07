"""Unit tests for Slack App Home divider-free layout, header styling, and roster capacity."""

from __future__ import annotations

from unittest.mock import patch

from config_store.agent_settings import set_orchestration_mode
from services.slack_home import build_admin_required_modal, build_app_home_view
from services.slack_home.formatting import format_agent_heading, format_section_title


def test_app_home_contains_zero_dividers_across_states():
    admin_view = build_app_home_view()
    assert not any(b.get("type") == "divider" for b in admin_view["blocks"])

    with patch("services.slack_home.is_slack_admin", return_value=False):
        non_admin_view = build_app_home_view(user_id="U_NON_ADMIN")
    assert not any(b.get("type") == "divider" for b in non_admin_view["blocks"])

    set_orchestration_mode("sandwich", save=False)
    with patch("services.slack_home.is_slack_admin", return_value=False), patch(
        "config_store.agent_settings.is_running_from_backup", return_value=True
    ), patch("config_store.agent_settings.get_active_workflow_id", return_value="custom_wf"):
        worst_case_view = build_app_home_view(user_id="U_NON_ADMIN")
    assert not any(b.get("type") == "divider" for b in worst_case_view["blocks"])


def test_admin_required_modal_retains_divider():
    modal = build_admin_required_modal("U123", "toggle_agent_radio")
    assert any(b.get("type") == "divider" for b in modal["blocks"])


def test_section_titles_use_short_inline_dashes_with_leading_blank_line():
    view = build_app_home_view()
    blocks = view["blocks"]

    header_block = blocks[0]
    assert header_block["type"] == "header"
    assert header_block["text"]["text"] == "──── 🤖 Izvor Multi-Agent Panel Control Hub ────"
    assert len(header_block["text"]["text"]) < 150

    expected_titles = [
        "🌐 Workspace Baseline Context:",
        "🛡️ Thread Circuit Breaker (Cost Safety Limit):",
        "💰 Workspace Daily Budget Cap:",
        "📝 Live Discussion Scribe:",
        "⚡ Consensus Convergence Fast-Forward:",
        "🏷️ Weekly Model Pricing Updates:",
        "⏳ Thread Global Skills Expiration Time:",
        "🎯 Pure Skill Task Chain Filter:",
        "📑 Saved Workflow Presets:",
        "🔀 Discussion Orchestration Mode:",
        "👥 Agent Panel Configuration (Enabled/Disabled):",
    ]

    section_texts = [
        b["text"]["text"]
        for b in blocks
        if b.get("type") == "section" and isinstance(b.get("text"), dict)
    ]

    for title in expected_titles:
        expected_heading = format_section_title(title)
        assert expected_heading.startswith("\u200b\n*──── ")
        assert expected_heading.endswith(" ────*")
        matches = [t for t in section_texts if title in t]
        assert len(matches) == 1, f"Expected single section block for title: {title}"
        assert matches[0].startswith(expected_heading)


def test_agent_headings_use_three_dashes_without_leading_blank_line():
    view = build_app_home_view()
    toggle_blocks = [
        b
        for b in view["blocks"]
        if str(b.get("block_id", "")).startswith("agent_toggle_block_")
    ]
    assert len(toggle_blocks) == 17

    for block in toggle_blocks:
        text = block["text"]["text"]
        assert text.startswith("*─── ")
        assert not text.startswith("\n")
        assert not text.startswith("\u200b")
        first_line, second_line = text.split("\n", 1)
        assert first_line.startswith("*─── ") and first_line.endswith(" ───*")
        assert "[agent-" not in first_line
        assert second_line.startswith("`") and second_line.endswith("`")

    assert format_agent_heading("Visionary") == "*─── Visionary ───*"


def _make_synthetic_agents(count: int) -> dict[str, dict[str, object]]:
    return {
        f"agent-{20001 + i}": {
            "username": f"CustomAgent{i + 1}",
            "displayname": f"Custom Agent {i + 1}",
            "model": "gemini/gemini-4-hydrogen",
            "icon_url": "avatars/av1.png",
            "is_short_output": False,
            "skills": [],
        }
        for i in range(count)
    }


def test_app_home_capacity_supports_30_plus_agents_and_truncates_safely():
    agents_32 = _make_synthetic_agents(32)
    with patch("config_store.agent_settings.get_agents_config", return_value=agents_32), patch(
        "config_store.agent_settings.get_enabled_agents", return_value=set(agents_32.keys())
    ):
        view_32 = build_app_home_view()

    blocks_32 = view_32["blocks"]
    toggles_32 = [b for b in blocks_32 if str(b.get("block_id", "")).startswith("agent_toggle_block_")]
    assert len(toggles_32) == 32
    assert len(blocks_32) < 100
    assert not any("Additional agents omitted" in str(b) for b in blocks_32)

    agents_42 = _make_synthetic_agents(42)
    with patch("config_store.agent_settings.get_agents_config", return_value=agents_42), patch(
        "config_store.agent_settings.get_enabled_agents", return_value=set(agents_42.keys())
    ):
        view_42 = build_app_home_view()

    blocks_42 = view_42["blocks"]
    toggles_42 = [b for b in blocks_42 if str(b.get("block_id", "")).startswith("agent_toggle_block_")]
    assert 32 <= len(toggles_42) < 42
    assert len(blocks_42) < 100
    assert any("Additional agents omitted" in str(b) for b in blocks_42)


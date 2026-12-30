"""Tests for Tier 1 core typing protocols (SkillRegistryProtocol) and generic DB write helpers.

Verifies that the concrete SkillRegistry / SkillDefinition structurally satisfy the
Tier 1 protocols defined in engine/core/registry.py (no skills.* import in core), that
the injectable skill-registry provider round-trips through the public API, and that
run_db_write preserves generic typed return values against an isolated SQLite database.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3

import pytest

from core.database import db_manager, run_db_write
from core.registry import (
    SkillDefinitionProtocol,
    SkillRegistryProtocol,
    get_skill_registry,
    get_skill_registry_provider,
    set_skill_registry_provider,
)
from skills.parser import SkillDefinition
from skills.registry import SkillRegistry


@dataclass
class _Widget:
    """Custom dataclass proving run_db_write preserves arbitrary typed return values."""

    name: str
    count: int


_SKILL_REGISTRY_PROTOCOL_METHODS: tuple[str, ...] = (
    "ensure_loaded",
    "reload",
    "get_last_reload_warnings",
    "get",
    "resolve_skill",
    "get_admin_skills",
    "filter_skills_for_caller",
    "list_skills",
    "get_global_skills",
    "get_agent_skills",
    "get_slash_triggers",
    "get_stop_slash_triggers",
    "is_stop_command",
    "get_continue_slash_triggers",
    "is_continue_command",
    "get_file_handler_skill",
    "get_auto_detect_skills",
    "build_extractor_catalog_prompt",
    "get_tools_for_skills",
    "find_skill_for_tool",
    "get_skills_catalog_prompt",
    "get_skill_agent_mapping",
    "format_skills_directory_markdown",
    "recommend_agent_from_keys",
    "recommend_agent_for_skills",
    "get_skill_resolution_hint",
    "get_skills_directory_prompt",
    "execute_tool_async",
)


@contextmanager
def _preserve_skill_registry_provider() -> Iterator[None]:
    """Restores the exact pre-test provider callable via the public API only (no private access)."""
    prior_provider = get_skill_registry_provider()
    try:
        yield
    finally:
        set_skill_registry_provider(prior_provider)


def test_skill_registry_structurally_satisfies_protocol(tmp_path: Path) -> None:
    """Positive: SkillRegistry structurally satisfies SkillRegistryProtocol (mypy-checked assignment)."""
    reg: SkillRegistryProtocol = SkillRegistry(auto_load=False)
    assert reg.get_last_reload_warnings() == []

    for method_name in _SKILL_REGISTRY_PROTOCOL_METHODS:
        assert callable(getattr(reg, method_name, None)), (
            f"SkillRegistry is missing SkillRegistryProtocol member '{method_name}'."
        )

    # Hermetic behavioral pass over the covariant Sequence/Mapping return types.
    hermetic: SkillRegistryProtocol = SkillRegistry(tmp_path, auto_load=False)
    skills = hermetic.list_skills()
    assert isinstance(skills, Sequence)
    assert list(skills) == []
    assert hermetic.get("missing_skill") is None
    assert hermetic.resolve_skill("/missing_skill") is None
    triggers = hermetic.get_slash_triggers()
    assert isinstance(triggers, Mapping)
    assert dict(triggers) == {}
    assert hermetic.get_admin_skills() == []
    assert hermetic.get_agent_skills() == []
    assert hermetic.get_auto_detect_skills() == []


def test_skill_definition_structurally_satisfies_protocol() -> None:
    """Positive: SkillDefinition structurally satisfies SkillDefinitionProtocol."""
    definition: SkillDefinitionProtocol = SkillDefinition(
        name="demo_skill",
        display_name="Demo Skill",
        description="Demonstrates the Tier 1 skill definition protocol.",
    )
    assert definition.name == "demo_skill"
    assert definition.display_name == "Demo Skill"
    assert definition.tools == []
    assert definition.triggers == {}
    assert definition.mcp_tools == []
    assert definition.action_handler is None
    assert definition.is_global is False
    assert definition.requires_admin is False
    assert definition.get_tool_schemas() == []


def test_skill_registry_provider_round_trip() -> None:
    """Positive: set_skill_registry_provider / get_skill_registry_provider / get_skill_registry
    round-trip the injected provider callable, and _preserve_skill_registry_provider restores the
    exact pre-test callable (identity) on exit."""
    original_provider = get_skill_registry_provider()
    with _preserve_skill_registry_provider():
        injected = SkillRegistry(auto_load=False)

        def provider() -> SkillRegistryProtocol:
            return injected

        set_skill_registry_provider(provider)
        assert get_skill_registry_provider() is provider
        assert get_skill_registry() is injected
        # The injected registry is usable through the protocol surface.
        assert get_skill_registry().get_last_reload_warnings() == []
    # Exiting the context restored the exact pre-test provider callable, not an equivalent wrapper.
    assert get_skill_registry_provider() is original_provider


def test_get_skill_registry_raises_when_provider_is_none() -> None:
    """Negative/boundary: with the provider cleared, get_skill_registry_provider() returns None
    and get_skill_registry raises RuntimeError; exiting restores the prior callable."""
    original_provider = get_skill_registry_provider()
    with _preserve_skill_registry_provider():
        set_skill_registry_provider(None)
        assert get_skill_registry_provider() is None
        with pytest.raises(RuntimeError, match="Skill registry provider not configured"):
            get_skill_registry()
    assert get_skill_registry_provider() is original_provider


@pytest.mark.anyio
async def test_run_db_write_preserves_typed_return_values(tmp_path: Path) -> None:
    """Positive: run_db_write returns int, bool | None, and custom dataclass values with types intact."""
    isolated_db = tmp_path / "typed_write.db"
    prev_db_path = db_manager.db_path
    db_manager.configure_paths(db_path=isolated_db)
    try:

        def write_int(conn: sqlite3.Connection) -> int:
            conn.execute("CREATE TABLE IF NOT EXISTS typed_probe (id INTEGER PRIMARY KEY, val TEXT)")
            conn.execute("INSERT INTO typed_probe (val) VALUES ('int')")
            return 42

        int_result: int = await run_db_write(write_int)
        assert int_result == 42
        assert isinstance(int_result, int)

        def read_present(conn: sqlite3.Connection) -> bool | None:
            row = conn.execute("SELECT COUNT(*) FROM typed_probe WHERE val = 'int'").fetchone()
            return bool(row and row[0] >= 1)

        present_result: bool | None = await run_db_write(read_present)
        assert present_result is True

        def read_absent(conn: sqlite3.Connection) -> bool | None:
            row = conn.execute("SELECT COUNT(*) FROM typed_probe WHERE val = 'missing'").fetchone()
            return bool(row and row[0] >= 1)

        absent_result: bool | None = await run_db_write(read_absent)
        assert absent_result is False

        def write_none(conn: sqlite3.Connection) -> bool | None:
            return None

        none_result: bool | None = await run_db_write(write_none)
        assert none_result is None

        def write_widget(conn: sqlite3.Connection) -> _Widget:
            conn.execute("INSERT INTO typed_probe (val) VALUES ('widget')")
            return _Widget(name="widget", count=7)

        widget_result: _Widget = await run_db_write(write_widget)
        assert isinstance(widget_result, _Widget)
        assert widget_result == _Widget(name="widget", count=7)

        # The writes actually committed to the isolated database.
        def count_rows(conn: sqlite3.Connection) -> int:
            row = conn.execute("SELECT COUNT(*) FROM typed_probe").fetchone()
            return int(row[0]) if row else 0

        total: int = await run_db_write(count_rows)
        assert total == 2
    finally:
        db_manager.stop_writer()
        db_manager.configure_paths(db_path=prev_db_path)

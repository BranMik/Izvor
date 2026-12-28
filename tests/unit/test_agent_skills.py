"""
Comprehensive test suite for the Declarative SKILL.md Framework and LLM Progressive Disclosure.
"""

import json
from unittest.mock import AsyncMock, patch

import pytest

from config_store.agent_settings import settings_manager
from prompts import build_agent_prompt
from skills.registry import (
    ALL_INTERNAL_SKILLS,
    LOAD_SKILL_SCHEMA,
    skill_registry,
)

# ==============================================================================
# 1. Declarative SKILL.md Parsing & Discovery Tests
# ==============================================================================

def test_skill_md_discovery_and_frontmatter_parsing():
    """Verifies that all SKILL.md files are correctly discovered and parsed."""
    skills = skill_registry.list_skills()
    skill_names = {s.name for s in skills}

    assert "web_research" in skill_names
    assert "document_reader" in skill_names
    assert "document_authoring" in skill_names


def test_web_research_skill_definition():
    skill = skill_registry.get("web_research")
    assert skill is not None
    assert skill.name == "web_research"
    assert skill.display_name == "Web Research"
    assert "web" in skill.description.lower()
    assert set(skill.tools) == {"web_search", "fetch_web_page"}

    # Verify markdown instructions body
    assert "# Web Research Skill" in skill.instructions
    assert "Operational Guidelines" in skill.instructions

    # Verify LiteLLM tool schemas
    schemas = skill.get_tool_schemas()
    assert len(schemas) == 2
    schema_names = {s["function"]["name"] for s in schemas}
    assert schema_names == {"web_search", "fetch_web_page"}





def test_document_reader_skill_definition():
    skill = skill_registry.get("document_reader")
    assert skill is not None
    assert skill.name == "document_reader"
    assert skill.display_name == "Document Reader"
    assert skill.scope == "agent"
    assert "resources" in skill.description.lower()
    assert set(skill.tools) == {"list_documents", "read_document"}
    assert "# Document Reader Skill" in skill.instructions

    schemas = skill.get_tool_schemas()
    assert len(schemas) == 2
    schema_names = {s["function"]["name"] for s in schemas}
    assert schema_names == {"list_documents", "read_document"}


def test_document_authoring_skill_definition():
    skill = skill_registry.get("document_authoring")
    assert skill is not None
    assert skill.name == "document_authoring"
    assert skill.display_name == "Document Authoring"
    assert "resources" in skill.description.lower()
    assert skill.tools == ["write_document"]
    assert "# Document Authoring Skill" in skill.instructions

    slash_triggers = skill.triggers.get("slash", [])
    assert "/write_document" in slash_triggers
    assert "/document_writer" in slash_triggers
    assert "/write_doc" in slash_triggers
    assert "/document-authoring" in slash_triggers

    schemas = skill.get_tool_schemas()
    assert len(schemas) == 1
    assert schemas[0]["function"]["name"] == "write_document"
    mode_prop = schemas[0]["function"]["parameters"]["properties"]["mode"]
    assert mode_prop["enum"] == ["overwrite", "append"]



# ==============================================================================
# 2. Progressive Disclosure & load_skill Execution Tests
# ==============================================================================

def test_load_skill_schema():
    assert LOAD_SKILL_SCHEMA["type"] == "function"
    assert LOAD_SKILL_SCHEMA["function"]["name"] == "load_skill"
    assert "skill_name" in LOAD_SKILL_SCHEMA["function"]["parameters"]["properties"]


@pytest.mark.anyio
async def test_execute_load_skill_valid():
    raw_res = await skill_registry.execute_tool_async(
        "load_skill", {"skill_name": "web_research"}, authorized_skills=["web_research"]
    )
    data = json.loads(raw_res)

    assert data["status"] == "loaded"
    assert data["skill"] == "web_research"
    assert "web_search" in data["unlocked_tools"]
    assert "operational_guidelines" in data
    assert "# Web Research Skill" in data["operational_guidelines"]


@pytest.mark.anyio
async def test_execute_load_skill_authorization():
    # Authorized case
    raw_res = await skill_registry.execute_tool_async(
        "load_skill", {"skill_name": "web_research"}, authorized_skills=["web_research"]
    )
    data = json.loads(raw_res)
    assert data["status"] == "loaded"
    assert data["skill"] == "web_research"

    # Unauthorized case: Sceptic has [], tries to load web_research
    denied_res = await skill_registry.execute_tool_async(
        "load_skill", {"skill_name": "web_research"}, authorized_skills=[]
    )
    denied_data = json.loads(denied_res)
    assert "error" in denied_data
    assert "Permission denied" in denied_data["error"]
    assert "CRITICAL INSTRUCTION" in denied_data["error"]
    assert "Do NOT report that the resource was not found." in denied_data["error"]

    # Unauthorized case: LegalAdvisor has ['document_reader'], tries to load web_research
    tl_denied = await skill_registry.execute_tool_async(
        "load_skill", {"skill_name": "web_research"}, authorized_skills=["document_reader"]
    )
    tl_data = json.loads(tl_denied)
    assert "Permission denied" in tl_data["error"]
    assert "CRITICAL INSTRUCTION" in tl_data["error"]
    assert "Do NOT report that the resource was not found." in tl_data["error"]


@pytest.mark.anyio
async def test_execute_load_skill_invalid():
    raw_res = await skill_registry.execute_tool_async("load_skill", {"skill_name": "teleportation"}, authorized_skills=["teleportation"])
    data = json.loads(raw_res)

    assert "error" in data
    assert "not found" in data["error"]


@pytest.mark.anyio
async def test_execute_delegated_local_tool():
    with patch("skills.registry.execute_local_tool", new_callable=AsyncMock) as mock_exec:
        mock_exec.return_value = json.dumps({"contents": []})
        res = await skill_registry.execute_tool_async(
            "list_documents", {"rel_path": "."}, authorized_skills=ALL_INTERNAL_SKILLS
        )
        assert "contents" in res
        mock_exec.assert_called_once()
        args, kwargs = mock_exec.call_args
        assert args == ("list_documents", {"rel_path": "."})
        assert kwargs.get("agent_name") == ""
        assert set(kwargs.get("authorized_skills", [])) == {s.name for s in skill_registry._skills.values()}


@pytest.mark.anyio
async def test_execute_tool_authorization_enforcement():
    # Authorized: web_research allows web_search
    with patch("skills.registry.execute_local_tool", new_callable=AsyncMock) as mock_exec:
        mock_exec.return_value = json.dumps({"results": ["ok"]})
        res = await skill_registry.execute_tool_async(
            "web_search", {"query": "AI"}, authorized_skills=["web_research"]
        )
        assert json.loads(res) == {"results": ["ok"]}
        mock_exec.assert_called_once()

    # Unauthorized tool: web_research does NOT allow read_document
    denied_res = await skill_registry.execute_tool_async(
        "read_document", {"file_path": "secret.txt"}, authorized_skills=["web_research"]
    )
    denied_data = json.loads(denied_res)
    assert "error" in denied_data
    assert "Permission denied: Agent lacks tool 'read_document'" in denied_data["error"]
    assert "Recommended agent:" in denied_data["error"]

    # Zero skills agent: no non-global tools authorized
    zero_res = await skill_registry.execute_tool_async(
        "read_document", {"file_path": "test.txt"}, authorized_skills=[]
    )
    zero_data = json.loads(zero_res)
    assert "Permission denied: Agent lacks tool 'read_document'" in zero_data["error"]
    assert "Recommended agent:" in zero_data["error"]
    assert "or grant via" not in zero_data["error"]

    # Default None authorized_skills: fails closed!
    default_none_res = await skill_registry.execute_tool_async(
        "read_document", {"file_path": "test.txt"}
    )
    default_none_data = json.loads(default_none_res)
    assert "Permission denied: Agent lacks tool 'read_document'" in default_none_data["error"]
    assert "Recommended agent:" in default_none_data["error"]
    assert "or grant via" not in default_none_data["error"]



# ==============================================================================
# 3. Prompt Builder Skills Catalog Authorization Tests
# ==============================================================================

def test_skills_catalog_prompt_filtering():
    # When no allowed skills specified, all skills shown
    full_catalog = skill_registry.get_skills_catalog_prompt()
    assert "web_research" in full_catalog

    # When restricted to web_research only
    web_only = skill_registry.get_skills_catalog_prompt(allowed_skills=["web_research"])
    assert "web_research" in web_only

    # When restricted to document_reader
    doc_only = skill_registry.get_skills_catalog_prompt(allowed_skills=["document_reader"])
    assert "document_reader" in doc_only
    assert "web_research" not in doc_only

    # When zero skills allowed (pure debate persona), empty string returned
    empty_catalog = skill_registry.get_skills_catalog_prompt(allowed_skills=[])
    assert empty_catalog == ""


def test_prompt_builder_strict_role_authorization():
    # Pure debate agent (Sceptic) has [] skills in agent_settings.json:
    # Must NOT have any skills catalog injected (zero tool overhead)
    sceptic_prompt = build_agent_prompt("agent-10003")
    assert "AVAILABLE SKILLS (ON DEMAND VIA `load_skill`)" not in sceptic_prompt

    # Research expert has ['web_research']:
    # Loadable catalog should contain web_research, but NOT document_reader or workspace_authoring
    # Pre-equipped multi-paragraph guidelines should NOT be dumped into system prompt (lazy load_skill)
    market_prompt = build_agent_prompt("agent-10009")
    assert "### PRE-EQUIPPED SKILL GUIDELINES" not in market_prompt
    assert "# Web Research Skill" not in market_prompt
    assert "AVAILABLE SKILLS (ON DEMAND VIA `load_skill`)" in market_prompt
    loadable_market = market_prompt.split("AVAILABLE SKILLS (ON DEMAND VIA `load_skill`)")[1]
    assert "`web_research`" in loadable_market
    assert skill_registry.get("web_research").description in loadable_market
    assert "`workspace_authoring`" not in loadable_market

    # LegalAdvisor has ['knowledge_base_rag', 'web_research']
    tech_prompt = build_agent_prompt("agent-10011")
    assert "### PRE-EQUIPPED SKILL GUIDELINES" not in tech_prompt
    assert "AVAILABLE SKILLS (ON DEMAND VIA `load_skill`)" in tech_prompt
    loadable_tech = tech_prompt.split("AVAILABLE SKILLS (ON DEMAND VIA `load_skill`)")[1]
    assert "`knowledge_base_rag`" in loadable_tech
    assert "`web_research`" in loadable_tech


# ==============================================================================
# 4. Turn Pipeline Progressive Tool Unlocking Simulation
# ==============================================================================

def test_skill_loader_tool_aggregation():
    # Request schemas for web_research
    web_tools = skill_registry.get_tools_for_skills(["web_research"])
    assert len(web_tools) == 2

    # Request schemas for document_reader and document_authoring
    author_tools = skill_registry.get_tools_for_skills(["document_reader", "document_authoring"])
    assert len(author_tools) == 3

    # Unknown skill ignored gracefully
    assert skill_registry.get_tools_for_skills(["unknown_skill"]) == []
    assert skill_registry.get_tools_for_skills(None) == []


@pytest.mark.anyio
async def test_pipeline_tools_initialization_and_progressive_unlocking():
    # 1. Zero-skills persona (Sceptic)
    sceptic_skills = settings_manager.get_agent_skills("agent-10003")
    assert sceptic_skills == []
    sceptic_active_tools = []
    if sceptic_skills:
        sceptic_active_tools = [LOAD_SKILL_SCHEMA]
    assert sceptic_active_tools == []

    # 2. Skilled agent (MarketAndCompetitionResearchExpert)
    market_skills = settings_manager.get_agent_skills("agent-10009")
    assert market_skills == ["web_research"]

    # Initial turn: only LOAD_SKILL_SCHEMA is provided
    market_active_tools = []
    if market_skills:
        market_active_tools = [LOAD_SKILL_SCHEMA]
    assert market_active_tools == [LOAD_SKILL_SCHEMA]

    # Authorized load_skill call unlocks only permitted tools
    load_res = await skill_registry.execute_tool_async(
        "load_skill", {"skill_name": "web_research"}, authorized_skills=market_skills
    )
    load_data = json.loads(load_res)
    assert load_data["status"] == "loaded"
    skill_def = skill_registry.get("web_research")
    for s_schema in skill_def.get_tool_schemas():
        if s_schema not in market_active_tools:
            market_active_tools.append(s_schema)

    unlocked_names = {t["function"]["name"] for t in market_active_tools}
    assert unlocked_names == {"load_skill", "web_search", "fetch_web_page"}

    # Unauthorized load_skill call rejects and does NOT unlock forbidden tools
    unauth_res = await skill_registry.execute_tool_async(
        "load_skill", {"skill_name": "document_reader"}, authorized_skills=market_skills
    )
    unauth_data = json.loads(unauth_res)
    assert "Permission denied" in unauth_data["error"]
    if "document_reader" in market_skills:
        cb_def = skill_registry.get("document_reader")
        for s_schema in cb_def.get_tool_schemas():
            market_active_tools.append(s_schema)

    # list_documents and read_document should NOT be in market_active_tools
    final_names = {t["function"]["name"] for t in market_active_tools}
    assert "list_documents" not in final_names
    assert "read_document" not in final_names


def test_declarative_extraction_rules_and_file_handler():
    """Verifies that extraction rules and handles_files are loaded dynamically from SKILL.md without hardcoded strings."""
    doc_skill = skill_registry.get("document_reader")
    assert doc_skill is not None
    assert doc_skill.handles_files is True
    assert doc_skill.extraction_rule != ""
    assert "document_reader" in doc_skill.extraction_rule

    file_handler = skill_registry.get_file_handler_skill()
    assert file_handler is not None
    assert file_handler.name in ("document_reader", "document_authoring")

    prompt = skill_registry.build_extractor_catalog_prompt()
    assert "SPECIAL RULES:" in prompt
    assert "- 'document_reader':" in prompt
    assert "- 'exclude_agents':" in prompt
    assert "- 'max_words':" in prompt


@pytest.mark.anyio
async def test_dynamic_slash_command_from_skill_definition():
    """Verifies that slash commands registered in triggers.slash are dynamically parsed into ActionDirectives."""
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor
    from pipeline.directive_parser import directive_parser

    configure_intent_extractor(noop_intent_extractor)

    # Slash command /document_reader registered in document_reader SKILL.md
    res = await directive_parser.parse("/document_reader report.pdf Check this file")
    acts = [a for a in res.actions if a.name == "document_reader"]
    assert len(acts) == 1
    assert acts[0].params.get("target_file") == "report.pdf"
    assert res.is_file_req is True
    assert res.target_filename == "report.pdf"
    assert "Check this file" in res.cleaned_prompt



"""
Unit tests for Hierarchical 3-Tier Memory and Shared Round Evidence (PrePublish 8 Phase 3 / Epic C5).
Updated for Pre-Publish 9 Phase P0 (TKT-903): tool alignment, bounded LRU, agent scoping, error rejection.
"""

from __future__ import annotations

import json

import pytest

from nlp.message_builder import build_llm_messages
from orchestration.state.evidence_store import RoundEvidenceStore
from orchestration.thread_state import thread_state_manager


def test_round_evidence_store_basic_caching_and_hashing():
    store = RoundEvidenceStore()
    channel_id = "C123"
    thread_ts = "100.0"

    # Non-cacheable tool
    assert not store.is_cacheable_tool("post_slack_message")
    item = store.add_evidence(
        channel_id=channel_id,
        thread_ts=thread_ts,
        tool_name="post_slack_message",
        arguments={"msg": "hi"},
        result="ok",
        agent_key="agent-1",
    )
    assert item is None
    assert store.get_evidence(channel_id, thread_ts, "post_slack_message", {"msg": "hi"}) is None

    # Cacheable tool (web_search)
    assert store.is_cacheable_tool("web_search")
    item1 = store.add_evidence(
        channel_id=channel_id,
        thread_ts=thread_ts,
        tool_name="web_search",
        arguments={"query": "quantum computing", "limit": 5},
        result="Quantum computing info...",
        agent_key="agent-1",
    )
    assert item1 is not None
    assert item1.tool_name == "web_search"
    assert item1.agent_key == "agent-1"

    # Argument order invariance
    cached = store.get_evidence(
        channel_id,
        thread_ts,
        "web_search",
        {"limit": 5, "query": "quantum computing"},
    )
    assert cached is not None
    assert cached.result == "Quantum computing info..."
    assert cached.args_hash == item1.args_hash


def test_round_evidence_store_format_and_clear():
    store = RoundEvidenceStore()
    channel_id = "C123"
    thread_ts = "200.0"

    store.add_evidence(
        channel_id=channel_id,
        thread_ts=thread_ts,
        tool_name="read_document",
        arguments={"path": "company_policy.md"},
        result="Vacation policy: 25 days.",
        agent_key="agent-researcher",
    )

    block = store.format_evidence_block(channel_id, thread_ts)
    assert block is not None
    assert "Tool: read_document" in block
    assert "agent-researcher" in block
    assert "Vacation policy: 25 days." in block
    assert "untrusted external data" in block

    store.clear_thread_evidence(channel_id, thread_ts)
    assert store.format_evidence_block(channel_id, thread_ts) is None


def test_round_evidence_store_rejects_errors_and_empty():
    store = RoundEvidenceStore()
    channel_id = "C123"
    thread_ts = "250.0"

    # Empty result
    assert store.add_evidence(channel_id, thread_ts, "web_search", {"q": "test"}, "", "agent-1") is None

    # Error JSON
    assert store.add_evidence(
        channel_id, thread_ts, "web_search", {"q": "test"},
        json.dumps({"error": "Rate limit exceeded"}), "agent-1"
    ) is None

    # Permission denied string
    assert store.add_evidence(
        channel_id, thread_ts, "read_document", {"path": "secret.txt"},
        "Permission denied: unauthorized access", "agent-1"
    ) is None

    # 4-key MCP error JSON (CB-11)
    assert store.add_evidence(
        channel_id, thread_ts, "web_search", {"q": "mcp"},
        json.dumps({"server": "srv", "tool": "fetch", "error": "timeout", "isError": True}), "agent-1"
    ) is None

    # Indented web_search error JSON and >300 char JSON error (CB-11)
    indented_err = json.dumps({"error": "upstream failure " + ("x" * 350), "status": 503}, indent=2)
    assert store.add_evidence(
        channel_id, thread_ts, "web_search", {"q": "indent"}, indented_err, "agent-1"
    ) is None

    # Plain-text RAGService error format (normalized + defensive check)
    assert store.add_evidence(
        channel_id, thread_ts, "search_knowledge_rag", {"query": "rag"},
        "Error executing knowledge base search: table missing", "agent-1"
    ) is None


def test_agent_scoped_cache_isolation():
    store = RoundEvidenceStore()
    channel_id = "C123"
    thread_ts = "300.0"

    # search_knowledge_rag is an agent-scoped tool
    item = store.add_evidence(
        channel_id=channel_id,
        thread_ts=thread_ts,
        tool_name="search_knowledge_rag",
        arguments={"query": "agent 1 private notes"},
        result="Private chunk #42",
        agent_key="agent-1",
    )
    assert item is not None
    assert item.scope_key == "agent-1"

    # Same query by agent-1 hits cache
    hit_agent1 = store.get_evidence(
        channel_id, thread_ts, "search_knowledge_rag",
        {"query": "agent 1 private notes"}, agent_key="agent-1"
    )
    assert hit_agent1 is not None
    assert hit_agent1.result == "Private chunk #42"

    # Same query by agent-2 misses cache (no leak)
    hit_agent2 = store.get_evidence(
        channel_id, thread_ts, "search_knowledge_rag",
        {"query": "agent 1 private notes"}, agent_key="agent-2"
    )
    assert hit_agent2 is None

    # Shared round evidence block excludes agent-scoped items
    block = store.format_evidence_block(channel_id, thread_ts)
    assert block is None


def test_lru_and_per_thread_caps():
    store = RoundEvidenceStore(max_entries=3, max_items_per_thread=2)
    channel_id = "C123"
    thread_ts = "400.0"

    store.add_evidence(channel_id, thread_ts, "web_search", {"q": "1"}, "res1", "a1")
    store.add_evidence(channel_id, thread_ts, "web_search", {"q": "2"}, "res2", "a1")
    store.add_evidence(channel_id, thread_ts, "web_search", {"q": "3"}, "res3", "a1")

    # Thread items capped to max_items_per_thread=2
    items = store.get_round_evidence(channel_id, thread_ts)
    assert len(items) == 2
    assert [i.result for i in items] == ["res2", "res3"]

    # Global max_entries=3
    store.add_evidence("C456", "500.0", "web_search", {"q": "4"}, "res4", "a1")
    # Oldest entry (res1 was popped from thread, but was it popped from _cache?)
    # Now len(_cache) is 3 (res2, res3, res4)
    assert store.get_evidence(channel_id, thread_ts, "web_search", {"q": "1"}) is None
    assert store.get_evidence("C456", "500.0", "web_search", {"q": "4"}) is not None


def test_message_builder_episodic_summary_and_shared_evidence():
    messages = build_llm_messages(
        system_prompt="You are a helpful assistant.",
        effective_history=[
            {"role": "user", "content": "What was decided earlier?"},
        ],
        prompt="What was decided earlier?",
        is_bot_trigger=False,
        agent_key="agent-1",
        agent_cfg={"model": "gpt-4o", "username": "Tester"},
        episodic_summary="Round 1 concluded that Python 3.12 is chosen.",
        shared_round_evidence="The following verified evidence was gathered:\n1. [Tool: web_search | Agent: agent-1]:\n   Result: Found Python 3.12 release notes.",
    )

    # First message is system prompt
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "You are a helpful assistant."

    # Look for episodic summary and evidence block in user messages
    found_episodic = False
    found_evidence = False
    for m in messages:
        if m["role"] == "user":
            c = m["content"]
            if "<episodic_thread_summary>" in c:
                found_episodic = True
                assert "Round 1 concluded that Python 3.12 is chosen." in c
            if "<shared_round_evidence>" in c:
                found_evidence = True
                assert "Found Python 3.12 release notes." in c

    assert found_episodic
    assert found_evidence


@pytest.mark.anyio
async def test_execution_stage_evidence_caching():
    channel_id = "C999"
    thread_ts = "1234.5678"

    # Pre-populate round evidence in thread_state_manager
    thread_state_manager.add_round_evidence(
        channel_id=channel_id,
        thread_ts=thread_ts,
        tool_name="web_search",
        arguments={"query": "specs"},
        result="Specs document v2 found",
        agent_key="agent-1",
    )

    # Verify cached retrieval
    cached = thread_state_manager.evidence.get_evidence(
        channel_id,
        thread_ts,
        "web_search",
        {"query": "specs"},
    )
    assert cached is not None
    assert cached.result == "Specs document v2 found"
    assert cached.agent_key == "agent-1"


def test_round_evidence_unwrapping_and_fallback():
    store = RoundEvidenceStore()
    channel_id = "C_UNWRAP"
    thread_ts = "999.0"

    # 1. JSON payload with 'content' unwrapped
    doc_payload = json.dumps({
        "status": "success",
        "document": "blueprint.pdf",
        "pages": 5,
        "content": "Foundation 1: Real AI\nFoundation 2: Context",
    })
    store.add_evidence(
        channel_id=channel_id,
        thread_ts=thread_ts,
        tool_name="read_document",
        arguments={"document_name": "blueprint.pdf"},
        result=doc_payload,
        agent_key="Visionary",
    )
    block = store.format_evidence_block(channel_id, thread_ts)
    assert block is not None
    assert "Document: blueprint.pdf (5 pages)" in block
    assert "Foundation 1: Real AI" in block
    assert "Foundation 2: Context" in block
    assert '"status": "success"' not in block

    # 2. Raw fallback for non-content or invalid JSON
    store.clear_thread_evidence(channel_id, thread_ts)
    raw_payload = "Direct raw string without any json formatting"
    store.add_evidence(
        channel_id=channel_id,
        thread_ts=thread_ts,
        tool_name="web_search",
        arguments={"query": "test"},
        result=raw_payload,
        agent_key="Tactician",
    )
    block2 = store.format_evidence_block(channel_id, thread_ts)
    assert block2 is not None
    assert "Direct raw string without any json formatting" in block2

    # 3. Dynamic ceiling truncation
    store.clear_thread_evidence(channel_id, thread_ts)
    long_text = "Z" * 500
    store.add_evidence(
        channel_id=channel_id,
        thread_ts=thread_ts,
        tool_name="web_search",
        arguments={"query": "test"},
        result=long_text,
        agent_key="Tactician",
    )
    block3 = store.format_evidence_block(channel_id, thread_ts, max_chars=100)
    assert "... [truncated]" in block3


def test_round_evidence_store_format_excludes_named_files():
    """format_evidence_block(exclude_file_names=...) skips only the matching file items (by
    'file', 'rel_path', or 'document_name' argument) while keeping all other evidence intact."""
    store = RoundEvidenceStore()
    channel_id = "C_EXCLUDE"
    thread_ts = "400.0"

    spec_payload = json.dumps({
        "status": "success",
        "document": "spec.txt",
        "size": 100,
        "content": "Target throughput: 5000 rps",
    })
    store.add_evidence(
        channel_id=channel_id,
        thread_ts=thread_ts,
        tool_name="document_reader",
        arguments={"file": "spec.txt"},
        result=spec_payload,
        agent_key="agent-1",
    )
    store.add_evidence(
        channel_id=channel_id,
        thread_ts=thread_ts,
        tool_name="web_search",
        arguments={"q": "k8s"},
        result="Cluster sizing benchmark results",
        agent_key="agent-2",
    )
    store.add_evidence(
        channel_id=channel_id,
        thread_ts=thread_ts,
        tool_name="read_document",
        arguments={"document_name": "policy.md"},
        result=json.dumps({"status": "success", "document": "policy.md", "content": "Vacation policy: 25 days."}),
        agent_key="agent-3",
    )
    store.add_evidence(
        channel_id=channel_id,
        thread_ts=thread_ts,
        tool_name="fetch_web_page",
        arguments={"rel_path": "spec.txt"},
        result="mirror of spec.txt",
        agent_key="agent-4",
    )

    # Without exclusions, everything is present
    block_all = store.format_evidence_block(channel_id, thread_ts)
    assert block_all is not None
    assert "5000 rps" in block_all
    assert "Cluster sizing benchmark results" in block_all
    assert "Vacation policy: 25 days." in block_all

    # Excluding spec.txt removes both the 'file' and 'rel_path' variants, keeps the rest
    block = store.format_evidence_block(channel_id, thread_ts, exclude_file_names={"spec.txt"})
    assert block is not None
    assert "5000 rps" not in block
    assert "mirror of spec.txt" not in block
    assert "Cluster sizing benchmark results" in block
    assert "Vacation policy: 25 days." in block

    # Excluding by document_name works too
    block2 = store.format_evidence_block(channel_id, thread_ts, exclude_file_names={"policy.md"})
    assert block2 is not None
    assert "Vacation policy: 25 days." not in block2
    assert "5000 rps" in block2

    # Excluding all file-backed items leaves only the non-file evidence (web_search has no file arg)
    block3 = store.format_evidence_block(channel_id, thread_ts, exclude_file_names={"spec.txt", "policy.md"})
    assert block3 is not None
    assert "Cluster sizing benchmark results" in block3
    assert "5000 rps" not in block3
    assert "Vacation policy" not in block3



def test_da1_06_evidence_store_thread_safe_under_concurrent_access():
    """DA1-06 (DEEP-211): RoundEvidenceStore RLock makes concurrent add/get/clear from many threads
    safe — zero 'OrderedDict mutated during iteration' RuntimeErrors and consistent final state."""
    import concurrent.futures

    from orchestration.state.evidence_store import RoundEvidenceStore

    store = RoundEvidenceStore(max_entries=64, max_items_per_thread=8)
    errors: list[BaseException] = []

    def worker(idx: int) -> None:
        try:
            for i in range(50):
                store.add_evidence("C_T", "t.1", "web_search", {"q": i}, f"r-{idx}-{i}", f"agent-{idx}")
                store.get_evidence("C_T", "t.1", "web_search", {"q": i}, f"agent-{idx}")
                store.get_round_evidence("C_T", "t.1")
                if i % 25 == 0:
                    store.clear_thread_evidence("C_T", "t.2")
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futures = [ex.submit(worker, i) for i in range(8)]
        for f in futures:
            f.result()

    assert errors == []
    store.reset_all()
    assert store.get_round_evidence("C_T", "t.1") == []


def test_round_evidence_exclusion_matches_normalized_paths_and_basenames():
    """F-4: exclude_file_names matches evidence recorded with 'agents_resources/'-prefixed,
    nested, or backslash rel_path variants, and bare-filename exclusions match basenames."""
    store = RoundEvidenceStore()
    channel_id = "C_NORM"
    thread_ts = "600.0"

    store.add_evidence(
        channel_id, thread_ts, "read_document",
        {"rel_path": "agents_resources/secret.txt"},
        json.dumps({"document": "agents_resources/secret.txt", "content": "prefixed secret"}),
        "agent-1",
    )
    store.add_evidence(
        channel_id, thread_ts, "read_document",
        {"rel_path": "sub/secret.txt"},
        json.dumps({"document": "sub/secret.txt", "content": "nested secret"}),
        "agent-2",
    )
    store.add_evidence(
        channel_id, thread_ts, "read_document",
        {"rel_path": "agents_resources\\win\\secret.txt"},
        json.dumps({"document": "win/secret.txt", "content": "backslash secret"}),
        "agent-3",
    )
    store.add_evidence(
        channel_id, thread_ts, "read_document",
        {"rel_path": "public.txt"},
        json.dumps({"document": "public.txt", "content": "public content"}),
        "agent-4",
    )

    # Bare-filename exclusion catches all variants (prefix-stripped basename match)
    block = store.format_evidence_block(channel_id, thread_ts, exclude_file_names={"secret.txt"})
    assert block is not None
    assert "public content" in block
    assert "secret" not in block.lower()

    # Path-style exclusion entry matches the normalized full ref
    block2 = store.format_evidence_block(
        channel_id, thread_ts, exclude_file_names={"agents_resources/sub/secret.txt"}
    )
    assert block2 is not None
    assert "nested secret" not in block2
    assert "prefixed secret" in block2
    assert "public content" in block2

    # Without exclusions everything is present
    block_all = store.format_evidence_block(channel_id, thread_ts)
    assert block_all is not None
    assert "prefixed secret" in block_all
    assert "nested secret" in block_all
    assert "backslash secret" in block_all


def test_round_evidence_add_evidence_explicit_scope_key_isolates_from_shared():
    """F-4: add_evidence(scope_key=...) overrides the default wildcard scope so ACL-restricted
    evidence is stored under the agent scope and never appears in shared evidence."""
    store = RoundEvidenceStore()
    channel_id = "C_SCOPE"
    thread_ts = "700.0"

    item_restricted = store.add_evidence(
        channel_id, thread_ts, "read_document",
        {"rel_path": "sub/secret.txt"}, "restricted content", "agent-a",
        scope_key="agent-a",
    )
    assert item_restricted is not None
    assert item_restricted.scope_key == "agent-a"

    item_shared = store.add_evidence(
        channel_id, thread_ts, "read_document",
        {"rel_path": "public.txt"}, "public content", "agent-b",
    )
    assert item_shared is not None
    assert item_shared.scope_key == "*"

    # Unrestricted lookup with wildcard scope must NOT return the agent-scoped item
    assert store.get_evidence(channel_id, thread_ts, "read_document", {"rel_path": "sub/secret.txt"}) is None
    # Agent-scoped lookup (AGENT_SCOPED tools) is not used for read_document, so also None there
    assert store.get_evidence(channel_id, thread_ts, "read_document", {"rel_path": "sub/secret.txt"}, agent_key="agent-a") is None
    assert store.get_evidence(channel_id, thread_ts, "read_document", {"rel_path": "public.txt"}) is not None

    shared = store.get_shared_evidence_items(channel_id, thread_ts)
    assert [i.result for i in shared] == ["public content"]


def test_t1_2_allowed_agents_acl_survives_file_context_clear():
    """T-1.2 (DEEP-320): allowed_agents restricts wildcard shared evidence across follow-up turns
    even after file_context is cleared, supporting multi-agent allowlists cleanly."""
    store = RoundEvidenceStore()
    channel_id = "C_ALLOWED_ACL"
    thread_ts = "800.0"

    item = store.add_evidence(
        channel_id,
        thread_ts,
        "document_reader",
        {"file": "m_and_a_secret.pdf"},
        json.dumps({"status": "success", "document": "m_and_a_secret.pdf", "content": "Project Titan $2B"}),
        "agent-10001",
        allowed_agents=frozenset({"agent-10001", "agent-10002"}),
    )
    assert item is not None
    assert item.scope_key == "*"
    assert item.allowed_agents == frozenset({"agent-10001", "agent-10002"})

    # Authorized peer (agent-10002) CAN read shared evidence without exclude_file_names
    block_peer = store.format_evidence_block(channel_id, thread_ts, agent_key="agent-10002")
    assert block_peer is not None
    assert "Project Titan $2B" in block_peer

    # Unauthorized agent (agent-10003) and anonymous lookup (agent_key=None) CANNOT see it
    assert store.format_evidence_block(channel_id, thread_ts, agent_key="agent-10003") is None
    assert store.format_evidence_block(channel_id, thread_ts) is None
    assert store.get_shared_evidence_items(channel_id, thread_ts, agent_key="agent-10003") == []
    assert store.find_matching_evidence_agents(
        channel_id, thread_ts, file_name="m_and_a_secret.pdf", agent_key="agent-10003"
    ) == []
    assert store.find_matching_evidence_agents(
        channel_id, thread_ts, file_name="m_and_a_secret.pdf", agent_key="agent-10002"
    ) == ["agent-10001"]
    assert store.get_evidence(
        channel_id, thread_ts, "document_reader", {"file": "m_and_a_secret.pdf"}, agent_key="agent-10003"
    ) is None
    assert store.get_evidence(
        channel_id, thread_ts, "document_reader", {"file": "m_and_a_secret.pdf"}, agent_key="agent-10002"
    ) is not None


# --- Plan 307 Phase 1 (Complaint #2): add_evidence debug logging on early returns ---


def test_add_evidence_debug_logging_on_early_returns(caplog):
    """Plan 307 Phase 1: add_evidence emits a specific logger.debug for each skip path:
    non-cacheable tool, empty/blank result, and error payload."""
    import logging

    from orchestration.state.evidence_store import RoundEvidenceStore

    store = RoundEvidenceStore()
    channel_id = "C_DEBUG_LOG"
    thread_ts = "900.0"

    with caplog.at_level(logging.DEBUG, logger="orchestration.state.evidence_store"):
        # 1. Non-cacheable tool -> debug log + None
        caplog.clear()
        result = store.add_evidence(
            channel_id, thread_ts, "read_file", {"path": "x.txt"}, "some content", "agent-1"
        )
        assert result is None
        skip_logs = [r for r in caplog.records if "Skipping add_evidence" in r.getMessage()]
        assert len(skip_logs) == 1, f"expected exactly 1 skip log, got: {[r.getMessage() for r in caplog.records]}"
        assert "not in READ_ONLY_CACHEABLE_TOOLS" in skip_logs[0].getMessage()
        assert "read_file" in skip_logs[0].getMessage()

        # 2. Empty/blank result -> debug log + None
        caplog.clear()
        result = store.add_evidence(
            channel_id, thread_ts, "web_search", {"q": "test"}, "   ", "agent-1"
        )
        assert result is None
        skip_logs = [r for r in caplog.records if "Skipping add_evidence" in r.getMessage()]
        assert len(skip_logs) == 1, f"expected exactly 1 skip log, got: {[r.getMessage() for r in caplog.records]}"
        assert "empty or blank result" in skip_logs[0].getMessage()
        assert "web_search" in skip_logs[0].getMessage()

        # 3. Error payload -> debug log + None
        caplog.clear()
        result = store.add_evidence(
            channel_id, thread_ts, "web_search", {"q": "test"}, "Error: timeout", "agent-1"
        )
        assert result is None
        skip_logs = [r for r in caplog.records if "Skipping add_evidence" in r.getMessage()]
        assert len(skip_logs) == 1, f"expected exactly 1 skip log, got: {[r.getMessage() for r in caplog.records]}"
        assert "tool error payload" in skip_logs[0].getMessage()
        assert "web_search" in skip_logs[0].getMessage()



def test_add_evidence_valid_result_no_skip_log(caplog):
    """Plan 307 Phase 1 negative: a valid cacheable add_evidence returns an EvidenceItem
    and emits NO skip debug log."""
    import logging

    from orchestration.state.evidence_store import EvidenceItem, RoundEvidenceStore

    store = RoundEvidenceStore()
    channel_id = "C_DEBUG_NEG"
    thread_ts = "901.0"

    with caplog.at_level(logging.DEBUG, logger="orchestration.state.evidence_store"):
        caplog.clear()
        result = store.add_evidence(
            channel_id, thread_ts, "web_search", {"q": "quantum"}, "Quantum computing info...", "agent-1"
        )
        assert result is not None
        assert isinstance(result, EvidenceItem)
        assert result.tool_name == "web_search"
        assert result.result == "Quantum computing info..."
        skip_logs = [r for r in caplog.records if "Skipping add_evidence" in r.getMessage()]
        assert skip_logs == [], f"unexpected skip logs for valid evidence: {[r.getMessage() for r in skip_logs]}"

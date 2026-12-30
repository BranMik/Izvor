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


# --- Plan 316 Phase 3: invalidate stale document evidence on write_document ---


def _p316_seed_pre_write_snapshot(store: RoundEvidenceStore, channel_id: str, thread_ts: str) -> None:
    """Seeds the stale pre-write evidence snapshot from the live incident: read_document of
    the target file across path-normalization variants, a matching document_reader entry,
    a list_documents listing, plus unrelated entries that must survive invalidation."""
    # Stale: read_document of the written file across normalization variants.
    for variant in (
        "Agents_Testing_review.md",
        "./Agents_Testing_review.md",
        "agents_resources/Agents_Testing_review.md",
        "AGENTS_TESTING_REVIEW.MD",
        "agents_resources\\Agents_Testing_review.md",
    ):
        item = store.add_evidence(
            channel_id, thread_ts, "read_document",
            {"rel_path": variant}, f"snapshot of {variant}", "agent-10003",
        )
        assert item is not None
    # Stale: matching document_reader entry.
    assert store.add_evidence(
        channel_id, thread_ts, "document_reader",
        {"file": "Agents_Testing_review.md"}, "reader snapshot", "agent-10003",
    ) is not None
    # Stale: directory listing (file creation/size change invalidates listings).
    assert store.add_evidence(
        channel_id, thread_ts, "list_documents", {}, "listing without zone 7", "agent-10003"
    ) is not None
    # Kept: unrelated document evidence.
    assert store.add_evidence(
        channel_id, thread_ts, "read_document",
        {"rel_path": "01_AI_Maturity_Assessment.pdf"}, "pdf content", "agent-10003",
    ) is not None
    assert store.add_evidence(
        channel_id, thread_ts, "document_reader",
        {"file": "01_AI_Maturity_Assessment.pdf"}, "pdf reader content", "agent-10003",
    ) is not None
    # Kept: non-document tools.
    assert store.add_evidence(
        channel_id, thread_ts, "web_search", {"query": "roi benchmarks"}, "web results", "agent-10003"
    ) is not None
    assert store.add_evidence(
        channel_id, thread_ts, "search_knowledge_rag", {"query": "maturity model"}, "rag results", "agent-10003"
    ) is not None


def test_plan316_invalidate_document_evidence_evicts_matching_entries():
    """Plan 316 Phase 3 positive: invalidate_document_evidence evicts every cached
    read_document entry for the written file across path-normalization variants
    ('./x', 'agents_resources/x', case and backslash variants), the matching
    document_reader entry, and the list_documents listing — from both the args-hash
    cache (get_evidence) and the per-thread item list (get_round_evidence)."""
    store = RoundEvidenceStore()
    channel_id = "C_P316_INV"
    thread_ts = "616.1"
    _p316_seed_pre_write_snapshot(store, channel_id, thread_ts)

    removed = store.invalidate_document_evidence(channel_id, thread_ts, rel_path="Agents_Testing_review.md")

    # 5 read_document variants + 1 document_reader + 1 list_documents = 7 distinct entries.
    assert removed == 7

    # Args-hash cache no longer serves any stale entry.
    for variant in (
        "Agents_Testing_review.md",
        "./Agents_Testing_review.md",
        "agents_resources/Agents_Testing_review.md",
        "AGENTS_TESTING_REVIEW.MD",
        "agents_resources\\Agents_Testing_review.md",
    ):
        assert store.get_evidence(channel_id, thread_ts, "read_document", {"rel_path": variant}) is None
    assert store.get_evidence(
        channel_id, thread_ts, "document_reader", {"file": "Agents_Testing_review.md"}
    ) is None
    assert store.get_evidence(channel_id, thread_ts, "list_documents", {}) is None

    # Per-thread item list no longer contains any stale entry either.
    remaining = store.get_round_evidence(channel_id, thread_ts)
    remaining_keys = {(i.tool_name, json.dumps(i.arguments, sort_keys=True)) for i in remaining}
    assert len(remaining) == 4
    for variant in (
        "Agents_Testing_review.md",
        "./Agents_Testing_review.md",
        "agents_resources/Agents_Testing_review.md",
        "AGENTS_TESTING_REVIEW.MD",
        "agents_resources\\Agents_Testing_review.md",
    ):
        assert ("read_document", json.dumps({"rel_path": variant}, sort_keys=True)) not in remaining_keys
    assert ("document_reader", json.dumps({"file": "Agents_Testing_review.md"}, sort_keys=True)) not in remaining_keys
    assert ("list_documents", "{}") not in remaining_keys

    # Invalidating again is a no-op (idempotent, returns 0).
    assert store.invalidate_document_evidence(channel_id, thread_ts, rel_path="Agents_Testing_review.md") == 0


def test_plan316_invalidate_document_evidence_preserves_unrelated_entries():
    """Plan 316 Phase 3 negative: invalidation leaves unrelated documents
    (01_AI_Maturity_Assessment.pdf), non-document tools (web_search,
    search_knowledge_rag), and other threads' cached entries fully intact."""
    store = RoundEvidenceStore()
    channel_id = "C_P316_INV_NEG"
    thread_ts = "616.2"
    other_thread_ts = "616.3"
    _p316_seed_pre_write_snapshot(store, channel_id, thread_ts)
    # Another thread caching the SAME file must not be affected.
    assert store.add_evidence(
        channel_id, other_thread_ts, "read_document",
        {"rel_path": "Agents_Testing_review.md"}, "other thread snapshot", "agent-10003",
    ) is not None
    assert store.add_evidence(
        channel_id, other_thread_ts, "list_documents", {}, "other thread listing", "agent-10003"
    ) is not None

    removed = store.invalidate_document_evidence(channel_id, thread_ts, rel_path="Agents_Testing_review.md")
    assert removed == 7

    # Unrelated document evidence in the target thread survives in both cache and item list.
    pdf_read = store.get_evidence(
        channel_id, thread_ts, "read_document", {"rel_path": "01_AI_Maturity_Assessment.pdf"}
    )
    assert pdf_read is not None and pdf_read.result == "pdf content"
    pdf_reader = store.get_evidence(
        channel_id, thread_ts, "document_reader", {"file": "01_AI_Maturity_Assessment.pdf"}
    )
    assert pdf_reader is not None and pdf_reader.result == "pdf reader content"
    # Non-document tools survive (search_knowledge_rag is agent-scoped).
    web = store.get_evidence(channel_id, thread_ts, "web_search", {"query": "roi benchmarks"})
    assert web is not None and web.result == "web results"
    rag = store.get_evidence(
        channel_id, thread_ts, "search_knowledge_rag", {"query": "maturity model"}, agent_key="agent-10003"
    )
    assert rag is not None and rag.result == "rag results"
    remaining_tools = sorted(i.tool_name for i in store.get_round_evidence(channel_id, thread_ts))
    assert remaining_tools == ["document_reader", "read_document", "search_knowledge_rag", "web_search"]

    # The other thread's entries for the same file are untouched.
    other_read = store.get_evidence(
        channel_id, other_thread_ts, "read_document", {"rel_path": "Agents_Testing_review.md"}
    )
    assert other_read is not None and other_read.result == "other thread snapshot"
    other_listing = store.get_evidence(channel_id, other_thread_ts, "list_documents", {})
    assert other_listing is not None and other_listing.result == "other thread listing"
    assert len(store.get_round_evidence(channel_id, other_thread_ts)) == 2


def test_plan316_thread_state_invalidate_clears_matching_file_context_only():
    """Plan 316 Phase 3 positive + negative: the ThreadStateManager facade clears the
    active thread file_context only when it references the written file (matched across
    normalization variants), and leaves a non-matching file_context untouched."""
    channel_id = "C_P316_FCTX"
    thread_ts = "616.4"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    try:
        # Matching file_context is cleared alongside the stale evidence.
        thread_state_manager.set_file_context(channel_id, thread_ts, {
            "file_name": "Agents_Testing_review.md",
            "rel_path": "Agents_Testing_review.md",
            "content": "stale pre-write snapshot",
        })
        thread_state_manager.add_round_evidence(
            channel_id, thread_ts, "read_document",
            {"rel_path": "Agents_Testing_review.md"}, "6 zones snapshot", "agent-10003",
        )
        thread_state_manager.add_round_evidence(
            channel_id, thread_ts, "list_documents", {}, "listing without zone 7", "agent-10003"
        )

        removed = thread_state_manager.invalidate_document_evidence(
            channel_id, thread_ts, rel_path="agents_resources/Agents_Testing_review.md"
        )
        assert removed == 2
        assert thread_state_manager.get_file_context(channel_id, thread_ts) is None
        assert thread_state_manager.evidence.get_evidence(
            channel_id, thread_ts, "read_document", {"rel_path": "Agents_Testing_review.md"}
        ) is None
        assert thread_state_manager.evidence.get_evidence(channel_id, thread_ts, "list_documents", {}) is None

        # Non-matching file_context (a different file) is left untouched.
        thread_state_manager.set_file_context(channel_id, thread_ts, {
            "file_name": "01_AI_Maturity_Assessment.pdf",
            "rel_path": "01_AI_Maturity_Assessment.pdf",
            "content": "pdf snapshot",
        })
        thread_state_manager.add_round_evidence(
            channel_id, thread_ts, "read_document",
            {"rel_path": "Agents_Testing_review.md"}, "7 zones post-write", "agent-10003",
        )

        removed_again = thread_state_manager.invalidate_document_evidence(
            channel_id, thread_ts, rel_path="Agents_Testing_review.md"
        )
        assert removed_again == 1
        file_ctx = thread_state_manager.get_file_context(channel_id, thread_ts)
        assert file_ctx is not None
        assert file_ctx.get("file_name") == "01_AI_Maturity_Assessment.pdf"
        assert file_ctx.get("content") == "pdf snapshot"
        assert thread_state_manager.evidence.get_evidence(
            channel_id, thread_ts, "read_document", {"rel_path": "Agents_Testing_review.md"}
        ) is None
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


def _p316_write_document_runner(execute_result: str, thread_ts: str):
    """Builds a ToolLoopRunner whose single turn is one direct (non-HITL) write_document
    tool call followed by one follow-up LLM call returning final text. The mock skill
    registry authorizes write_document via the document_authoring skill with
    requires_human_ITL=False so execution takes the direct path."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from orchestration.protocols import PipelineDeps
    from orchestration.stages.tool_loop_runner import ToolLoopRunner
    from orchestration.turn_pipeline import TurnContext

    async def mock_exec(func, kwargs, **rest):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Done.", tool_calls=None))],
            usage=None,
        )

    skill_def = SimpleNamespace(
        name="document_authoring",
        tools=["write_document"],
        custom_tool_schemas=[],
        is_global=False,
        requires_admin=False,
        mcp_server="",
        requires_human_ITL=False,
    )
    mock_reg = SimpleNamespace(
        find_skill_for_tool=lambda fn: "document_authoring",
        get=lambda name: skill_def if name == "document_authoring" else None,
        list_skills=lambda: [],
        execute_tool_async=AsyncMock(return_value=execute_result),
    )

    write_schema = {
        "type": "function",
        "function": {"name": "write_document", "parameters": {"type": "object", "properties": {}}},
    }
    write_tc = SimpleNamespace(
        id="call_w1",
        function=SimpleNamespace(
            name="write_document",
            arguments=json.dumps({"rel_path": "Agents_Testing_review.md", "content": "Zone 7 content"}),
        ),
    )
    initial_msg = SimpleNamespace(
        content=None,
        tool_calls=[write_tc],
        model_dump=lambda: {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_w1",
                    "type": "function",
                    "function": {
                        "name": "write_document",
                        "arguments": json.dumps({"rel_path": "Agents_Testing_review.md", "content": "Zone 7 content"}),
                    },
                }
            ],
        },
    )

    ctx = TurnContext(channel_id="C_P316_WD", thread_ts=thread_ts, raw_text="Append zone 7")
    ctx.agent_key = "agent-10006"
    ctx.agent_cfg = {"model": "anthropic/claude-sonnet-4", "skills": ["document_authoring"]}
    ctx.messages = [{"role": "user", "content": "Append zone 7"}]
    ctx.turn_token_mapping = {}

    runner = ToolLoopRunner(
        PipelineDeps(llm_executor=mock_exec, skill_registry=mock_reg, max_tool_iterations=5)
    )
    return runner, ctx, initial_msg, [write_schema], mock_reg


def _p316_seed_thread_evidence(channel_id: str, thread_ts: str) -> None:
    """Seeds the global thread_state_manager evidence store with the pre-write snapshot."""
    thread_state_manager.add_round_evidence(
        channel_id, thread_ts, "read_document",
        {"rel_path": "Agents_Testing_review.md"}, "6 zones snapshot", "agent-10006",
    )
    thread_state_manager.add_round_evidence(
        channel_id, thread_ts, "list_documents", {}, "listing without zone 7", "agent-10006"
    )
    thread_state_manager.add_round_evidence(
        channel_id, thread_ts, "read_document",
        {"rel_path": "01_AI_Maturity_Assessment.pdf"}, "pdf content", "agent-10006",
    )


@pytest.mark.anyio
async def test_plan316_tool_loop_write_document_invalidates_stale_evidence():
    """Plan 316 Phase 3 positive: a successful direct (non-HITL) write_document executed
    by ToolLoopRunner invalidates the matching cached read_document and list_documents
    entries for the thread while preserving unrelated document evidence."""
    channel_id = "C_P316_WD"
    thread_ts = "616.5"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    _p316_seed_thread_evidence(channel_id, thread_ts)
    runner, ctx, initial_msg, active_tools, mock_reg = _p316_write_document_runner(
        json.dumps({"success": True, "document": "Agents_Testing_review.md", "mode": "overwrite", "bytes_written": 15}),
        thread_ts,
    )
    try:
        await runner.run(
            ctx,
            active_tools=active_tools,
            agent_skills=["document_authoring"],
            expired_thread_skills=[],
            thread_ttl_hours=1.0,
            initial_response_message=initial_msg,
        )

        # The write executed directly (no HITL pause) and produced a tool result message.
        assert getattr(ctx.output, "waiting_hitl", False) is False
        mock_reg.execute_tool_async.assert_awaited_once()
        tool_msgs = [m for m in ctx.messages if m.get("role") == "tool" and m.get("name") == "write_document"]
        assert len(tool_msgs) == 1
        assert '"success": true' in tool_msgs[0]["content"]

        # Stale evidence for the written file and the directory listing is invalidated.
        assert thread_state_manager.evidence.get_evidence(
            channel_id, thread_ts, "read_document", {"rel_path": "Agents_Testing_review.md"}
        ) is None
        assert thread_state_manager.evidence.get_evidence(channel_id, thread_ts, "list_documents", {}) is None
        # Unrelated document evidence survives.
        pdf = thread_state_manager.evidence.get_evidence(
            channel_id, thread_ts, "read_document", {"rel_path": "01_AI_Maturity_Assessment.pdf"}
        )
        assert pdf is not None and pdf.result == "pdf content"
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_plan316_tool_loop_write_document_error_preserves_evidence():
    """Plan 316 Phase 3 negative: an errored direct write_document
    ({"error": "Permission denied"}) does NOT invalidate the cached document evidence."""
    channel_id = "C_P316_WD"
    thread_ts = "616.6"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    _p316_seed_thread_evidence(channel_id, thread_ts)
    runner, ctx, initial_msg, active_tools, mock_reg = _p316_write_document_runner(
        json.dumps({"error": "Permission denied: read-only filesystem"}),
        thread_ts,
    )
    try:
        await runner.run(
            ctx,
            active_tools=active_tools,
            agent_skills=["document_authoring"],
            expired_thread_skills=[],
            thread_ttl_hours=1.0,
            initial_response_message=initial_msg,
        )

        # The failed write still produced a tool result message carrying the error.
        tool_msgs = [m for m in ctx.messages if m.get("role") == "tool" and m.get("name") == "write_document"]
        assert len(tool_msgs) == 1
        assert "Permission denied" in tool_msgs[0]["content"]

        # All pre-write evidence remains cached and servable.
        read_back = thread_state_manager.evidence.get_evidence(
            channel_id, thread_ts, "read_document", {"rel_path": "Agents_Testing_review.md"}
        )
        assert read_back is not None and read_back.result == "6 zones snapshot"
        listing = thread_state_manager.evidence.get_evidence(channel_id, thread_ts, "list_documents", {})
        assert listing is not None and listing.result == "listing without zone 7"
        pdf = thread_state_manager.evidence.get_evidence(
            channel_id, thread_ts, "read_document", {"rel_path": "01_AI_Maturity_Assessment.pdf"}
        )
        assert pdf is not None and pdf.result == "pdf content"
        assert len(thread_state_manager.evidence.get_round_evidence(channel_id, thread_ts)) == 3
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)

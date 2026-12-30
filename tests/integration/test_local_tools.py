import json
import pytest

from core.domain import SYSTEM_PRINCIPAL
from services.local_tools import list_documents, read_document, write_document


def test_local_tools_write_and_read(tmp_path):
    from services.local_tools import configure_paths, reset_paths

    rel_path = "tests/scratch_test.txt"
    content = "Hello from Native Local Tools Test!"

    configure_paths(agents_resources_dir=tmp_path)
    try:
        write_res = write_document(rel_path, content, principal=SYSTEM_PRINCIPAL)
        assert "success" in write_res

        read_res = read_document(rel_path, principal=SYSTEM_PRINCIPAL)
        res_json = json.loads(read_res)
        assert res_json.get("content") == content
    finally:
        reset_paths()

def test_local_tools_list_directory():
    list_res = list_documents(".", principal=SYSTEM_PRINCIPAL)
    res_json = json.loads(list_res)
    assert "contents" in res_json
    assert isinstance(res_json["contents"], list)

def test_local_tools_directory_traversal_prevention():
    read_res = read_document("../../windows/system32/cmd.exe", principal=SYSTEM_PRINCIPAL)
    res_json = json.loads(read_res)
    assert "error" in res_json
    assert "Access denied" in res_json["error"] or "does not exist" in res_json["error"]


def test_local_tools_document_write_and_read():
    from services.local_tools import read_document, write_document

    rel_path = "scratch_doc.txt"
    content = "Hello from Sandboxed Resource Document!"

    write_res = write_document(rel_path, content, principal=SYSTEM_PRINCIPAL)
    write_json = json.loads(write_res)
    assert write_json.get("success") is True
    assert write_json.get("document") == rel_path

    read_res = read_document(rel_path, principal=SYSTEM_PRINCIPAL)
    res_json = json.loads(read_res)
    assert res_json.get("content") == content
    assert res_json.get("document") == rel_path


def test_local_tools_list_documents():
    from services.local_tools import list_documents

    # DA1-24: conftest isolates agents_resources per test, so seed fixture files here
    # instead of relying on repo .gitkeep/scratch_doc.txt.
    from services.local_tools import get_agents_resources_dir

    seeded = get_agents_resources_dir() / "scratch_doc.txt"
    seeded.write_text("seeded fixture", encoding="utf-8")

    list_res = list_documents(".", principal=SYSTEM_PRINCIPAL)
    res_json = json.loads(list_res)
    assert "contents" in res_json
    assert isinstance(res_json["contents"], list)
    names = [item["name"] for item in res_json["contents"]]
    assert "scratch_doc.txt" in names


def test_local_tools_document_traversal_prevention():
    from services.local_tools import read_document, write_document

    # Attempt to read outside agents_resources/
    read_res = read_document("../main.py", principal=SYSTEM_PRINCIPAL)
    res_json = json.loads(read_res)
    assert "error" in res_json
    assert "Access denied" in res_json["error"]

    # Attempt to write outside agents_resources/
    write_res = write_document("../leak.txt", "danger", principal=SYSTEM_PRINCIPAL)
    write_json = json.loads(write_res)
    assert "error" in write_json
    assert "Access denied" in write_json["error"]


@pytest.mark.anyio
async def test_local_tools_execute_tool_document_dispatch():
    from services.local_tools import execute_local_tool

    # Write document via execute_local_tool
    write_res = await execute_local_tool(
        "write_document",
        {"rel_path": "dispatch_test.txt", "content": "Dispatched document content"},
        agent_name=SYSTEM_PRINCIPAL,
    )
    assert "success" in json.loads(write_res)

    # Read document via execute_local_tool
    read_res = await execute_local_tool("read_document", {"rel_path": "dispatch_test.txt"}, agent_name=SYSTEM_PRINCIPAL)
    assert json.loads(read_res).get("content") == "Dispatched document content"

    # List documents via execute_local_tool
    list_res = await execute_local_tool("list_documents", {"rel_path": "."}, agent_name=SYSTEM_PRINCIPAL)
    assert "contents" in json.loads(list_res)

    # Clean up test artifacts
    from services.local_tools import get_agents_resources_dir
    iso_res = get_agents_resources_dir()
    for fname in ("scratch_doc.txt", "dispatch_test.txt"):
        fpath = iso_res / fname
        if fpath.exists():
            fpath.unlink()


def test_local_tools_read_pdf_document():
    from unittest.mock import MagicMock, patch

    import pypdf

    from services.local_tools import get_agents_resources_dir, read_document

    pdf_filename = "test_sample.pdf"
    pdf_path = get_agents_resources_dir() / pdf_filename

    # Create a real 2-page PDF
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_blank_page(width=200, height=200)
    with open(pdf_path, "wb") as f:
        writer.write(f)

    try:
        # Test real PDF reading with blank pages
        res = read_document(pdf_filename, principal=SYSTEM_PRINCIPAL)
        data = json.loads(res)
        assert data.get("document") == pdf_filename
        assert data.get("pages") == 2
        assert "--- Page 1 ---" in data.get("content", "")
        assert "--- Page 2 ---" in data.get("content", "")

        # Test with mocked extracted text
        mock_page1 = MagicMock()
        mock_page1.extract_text.return_value = "Quarterly Financial Analysis"
        mock_page2 = MagicMock()
        mock_page2.extract_text.return_value = "Summary and Recommendations"
        mock_reader = MagicMock()
        mock_reader.pages = [mock_page1, mock_page2]

        with patch("pypdf.PdfReader", return_value=mock_reader):
            res_mocked = read_document(pdf_filename, principal=SYSTEM_PRINCIPAL)
            data_mocked = json.loads(res_mocked)
            assert data_mocked.get("pages") == 2
            assert "Quarterly Financial Analysis" in data_mocked["content"]
            assert "Summary and Recommendations" in data_mocked["content"]
    finally:
        if pdf_path.exists():
            pdf_path.unlink()


def test_local_tools_read_pdf_corrupted():
    from services.local_tools import get_agents_resources_dir, read_document

    bad_pdf = get_agents_resources_dir() / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a valid pdf data stream")

    try:
        res = read_document("corrupt.pdf", principal=SYSTEM_PRINCIPAL)
        data = json.loads(res)
        assert "error" in data
        assert "Failed to parse PDF" in data["error"]
    finally:
        if bad_pdf.exists():
            bad_pdf.unlink()


def test_local_tools_resource_path_normalization_and_prefix_stripping():
    from services.local_tools import _resolve_resource_path, get_agents_resources_dir

    AGENTS_RESOURCES_DIR = get_agents_resources_dir()

    # Naked filename
    p1 = _resolve_resource_path("doc.txt")
    assert p1 == (AGENTS_RESOURCES_DIR / "doc.txt").resolve()

    # With agents_resources/ prefix
    p2 = _resolve_resource_path("agents_resources/doc.txt")
    assert p2 == (AGENTS_RESOURCES_DIR / "doc.txt").resolve()

    # With agents_resources\ prefix
    p3 = _resolve_resource_path("agents_resources\\doc.txt")
    assert p3 == (AGENTS_RESOURCES_DIR / "doc.txt").resolve()

    # Bare "agents_resources"
    p4 = _resolve_resource_path("agents_resources")
    assert p4 == AGENTS_RESOURCES_DIR.resolve()


def test_local_tools_read_document_exact_path_and_no_fuzzy_subdirectory_fallback():
    from services.local_tools import get_agents_resources_dir, read_document

    AGENTS_RESOURCES_DIR = get_agents_resources_dir()
    sub_dir = AGENTS_RESOURCES_DIR / "subfolder"
    sub_dir.mkdir(parents=True, exist_ok=True)
    nested_file = sub_dir / "Nested_Report.txt"
    nested_file.write_text("Found nested document content", encoding="utf-8")

    try:
        # 1. Search without folder path must fail (fuzzy fallback removed for TKT-913)
        res1 = json.loads(read_document("Nested_Report.txt", principal=SYSTEM_PRINCIPAL))
        assert "error" in res1
        assert "does not exist in agents_resources" in res1["error"]

        # 2. Exact relative path with subfolder must succeed
        res2 = json.loads(read_document("subfolder/Nested_Report.txt", principal=SYSTEM_PRINCIPAL))
        assert "Found nested document content" in res2.get("content", "")

        # 3. Read with 'agents_resources/' prefix and subfolder must succeed
        res3 = json.loads(read_document("agents_resources/subfolder/Nested_Report.txt", principal=SYSTEM_PRINCIPAL))
        assert "Found nested document content" in res3.get("content", "")
    finally:
        if nested_file.exists():
            nested_file.unlink()
        if sub_dir.exists():
            sub_dir.rmdir()


def test_local_tools_read_file_fallback_to_resources():
    from services.local_tools import get_agents_resources_dir, read_document

    res_only_file = get_agents_resources_dir() / "resource_only.txt"
    res_only_file.write_text("Hello from resources folder fallback", encoding="utf-8")

    try:
        # read_document should find resource_only.txt via fallback
        res = json.loads(read_document("resource_only.txt", principal=SYSTEM_PRINCIPAL))
        assert "content" in res
        assert "Hello from resources folder fallback" in res["content"]
    finally:
        if res_only_file.exists():
            res_only_file.unlink()


def test_local_tools_write_document_normalizes_resources_prefix():
    from services.local_tools import get_agents_resources_dir, write_document

    test_file = get_agents_resources_dir() / "normalized_write.txt"
    try:
        # Write specifying "agents_resources/normalized_write.txt"
        res = json.loads(write_document("agents_resources/normalized_write.txt", "Content via resources prefix", principal=SYSTEM_PRINCIPAL))
        assert res.get("success") is True
        assert test_file.exists()
        assert test_file.read_text(encoding="utf-8") == "Content via resources prefix"
    finally:
        if test_file.exists():
            test_file.unlink()


def test_local_tools_write_file_blocks_protected_default_files():
    from services.local_tools import write_document

    targets = [
        ".env",
        ".env.local",
        ".git/hooks/pre-commit",
        "system_resources",
        "system_resources/agy/plan.md",
        "config/settings/agent_settings.json",
        "config/settings/system_settings.json",
        "engine/settings/system_agent_settings.json",
        "data/state/app_settings.json",
    ]
    for target in targets:
        res = json.loads(write_document(target, "malicious_overwrite_attempt", principal=SYSTEM_PRINCIPAL))
        assert "error" in res, f"Expected error when writing to {target}"
        assert "Permission denied: Writing to protected path" in res["error"]


def test_local_tools_write_file_blocks_custom_blacklist(tmp_path):
    from config_store.system_settings import system_settings_manager
    from services.local_tools import write_document

    orig_blacklist = system_settings_manager.get_workspace_write_blacklist_additional()
    system_settings_manager.set_workspace_write_blacklist_additional(
        ["custom_blocked_dir/*", "blacklisted.txt"],
        save=False,
    )

    try:
        # 1. Blocked custom paths
        res1 = json.loads(write_document("custom_blocked_dir/sample.txt", "content", principal=SYSTEM_PRINCIPAL))
        assert "error" in res1
        assert "Permission denied: Writing to protected path" in res1["error"]

        res2 = json.loads(write_document("blacklisted.txt", "content", principal=SYSTEM_PRINCIPAL))
        assert "error" in res2
        assert "Permission denied: Writing to protected path" in res2["error"]

        # 2. Allowed normal path
        allowed_file = "tests/test_write_allowed.tmp"
        res3 = json.loads(write_document(allowed_file, "valid content", principal=SYSTEM_PRINCIPAL))
        assert res3.get("success") is True
        from services.local_tools import WORKSPACE_DIR
        p = WORKSPACE_DIR / allowed_file
        if p.exists():
            p.unlink()
    finally:
        system_settings_manager.set_workspace_write_blacklist_additional(orig_blacklist, save=False)


def test_local_tools_write_document_blocks_blacklisted_path():
    from config_store.system_settings import system_settings_manager
    from services.local_tools import write_document

    orig_blacklist = system_settings_manager.get_workspace_write_blacklist_additional()
    system_settings_manager.set_workspace_write_blacklist_additional(
        ["agents_resources/secret_doc.txt"],
        save=False,
    )

    try:
        res = json.loads(write_document("secret_doc.txt", "confidential", principal=SYSTEM_PRINCIPAL))
        assert "error" in res
        assert "Permission denied: Writing to protected path" in res["error"]
    finally:
        system_settings_manager.set_workspace_write_blacklist_additional(orig_blacklist, save=False)


def test_local_tools_tool_dispatcher_registry():
    from services.local_tools import TOOL_DISPATCHER

    expected_tools = {
        "read_document",
        "write_document",
        "list_documents",
        "read_document",
        "write_document",
        "list_documents",
        "web_search",
        "fetch_web_page",
    }
    assert expected_tools.issubset(set(TOOL_DISPATCHER.keys()))
    for name, func in TOOL_DISPATCHER.items():
        assert callable(func), f"Dispatcher entry '{name}' must be callable"


@pytest.mark.anyio
async def test_local_tools_execute_tool_unknown_and_invalid_args():
    from services.local_tools import TOOL_DISPATCHER, execute_local_tool

    # Unknown tool
    unknown_res = await execute_local_tool("non_existent_tool_xyz", {"foo": "bar"}, agent_name=SYSTEM_PRINCIPAL)
    unknown_json = json.loads(unknown_res)
    assert "error" in unknown_json
    assert "Unknown tool: non_existent_tool_xyz" in unknown_json["error"]

    # Tool execution error when handler raises an exception
    def _failing_handler(args):
        raise RuntimeError("Boom")

    TOOL_DISPATCHER["faulty_tool"] = _failing_handler
    try:
        error_res = await execute_local_tool("faulty_tool", {}, agent_name=SYSTEM_PRINCIPAL)
        error_json = json.loads(error_res)
        assert "error" in error_json
        assert "Tool execution error: Boom" in error_json["error"]
    finally:
        TOOL_DISPATCHER.pop("faulty_tool", None)


@pytest.mark.anyio
async def test_local_tools_execute_tool_agent_authorization():
    from services.local_tools import execute_local_tool

    # Sceptic has no skills configured -> write_document must be denied
    denied_res = await execute_local_tool(
        "write_document",
        {"rel_path": "agents_resources/unauthorized_test.txt", "content": "test"},
        agent_name="agent-10003",
    )
    denied_json = json.loads(denied_res)
    assert "error" in denied_json
    assert "Permission denied" in denied_json["error"]
    assert "agent-10003" in denied_json["error"]

    # SYSTEM_PRINCIPAL must be allowed
    sys_res = await execute_local_tool(
        "list_documents",
        {"rel_path": "."},
        agent_name=SYSTEM_PRINCIPAL,
    )
    sys_json = json.loads(sys_res)
    assert "contents" in sys_json

    # String "system" must NOT bypass authorization (fail closed)
    str_sys_res = await execute_local_tool(
        "list_documents",
        {"rel_path": "."},
        agent_name="system",
    )
    str_sys_json = json.loads(str_sys_res)
    assert "error" in str_sys_json
    assert "Permission denied" in str_sys_json["error"]

    # SecurityArchitect has document_reader skill -> list_documents must be allowed
    tech_res = await execute_local_tool(
        "list_documents",
        {"rel_path": "."},
        agent_name="agent-10008",
    )
    tech_json = json.loads(tech_res)
    assert "contents" in tech_json

    # Dynamic skill grant: Sceptic (agent-10003, static skills: []) with authorized_skills must be allowed
    dyn_list_res = await execute_local_tool(
        "list_documents",
        {"rel_path": "."},
        agent_name="agent-10003",
        authorized_skills=["document_reader"],
    )
    dyn_list_json = json.loads(dyn_list_res)
    assert "contents" in dyn_list_json

    dyn_read_res = await execute_local_tool(
        "read_document",
        {"rel_path": "sys_spec.txt"},
        agent_name="agent-10003",
        authorized_skills=["document_reader"],
    )
    dyn_read_json = json.loads(dyn_read_res)
    assert "Permission denied" not in dyn_read_json.get("error", "")

    # Sceptic without authorized_skills must fail closed on read_document
    unauth_read_res = await execute_local_tool(
        "read_document",
        {"rel_path": "sys_spec.txt"},
        agent_name="agent-10003",
    )
    unauth_read_json = json.loads(unauth_read_res)
    assert "Permission denied" in unauth_read_json.get("error", "")
    assert "agent-10003" in unauth_read_json.get("error", "")

    # Dynamic write_document with document_authoring
    from services.local_tools import get_agents_resources_dir
    dyn_file = get_agents_resources_dir() / "dynamic_auth_test.txt"
    try:
        dyn_write_res = await execute_local_tool(
            "write_document",
            {"rel_path": "dynamic_auth_test.txt", "content": "dynamic skill write"},
            agent_name="agent-10003",
            authorized_skills=["document_authoring"],
        )
        dyn_write_json = json.loads(dyn_write_res)
        assert "error" not in dyn_write_json
    finally:
        if dyn_file.exists():
            dyn_file.unlink(missing_ok=True)


def test_local_tools_system_resources_boundary_enforcement():
    from services.local_tools import read_document, write_document

    # Attempt to read inside system_resources via relative path traversal
    res_read = json.loads(read_document("../system_resources/agy/README.md", principal=SYSTEM_PRINCIPAL))
    assert "error" in res_read
    assert "Access denied" in res_read["error"]

    # Attempt to write inside system_resources via relative path traversal
    res_write = json.loads(write_document("../system_resources/tamper.txt", "evil", principal=SYSTEM_PRINCIPAL))
    assert "error" in res_write
    assert "Permission denied" in res_write["error"] or "Access denied" in res_write["error"]


def test_local_tools_write_document_append_mode_and_validation():
    """Plan 227: write_document supports mode='append', preserves existing content, enforces max_write_bytes, and validates mode."""
    from config_store.system_settings import system_settings_manager
    from services.local_tools import get_agents_resources_dir, write_document

    rel = "test_append_mode_doc.md"
    target = get_agents_resources_dir() / rel
    target.unlink(missing_ok=True)
    orig_max_write = system_settings_manager.get_max_write_bytes()

    try:
        # 1. Invalid mode rejected
        bad_mode = json.loads(write_document(rel, "x", mode="prepend", principal=SYSTEM_PRINCIPAL))
        assert "Invalid write mode" in bad_mode.get("error", "")

        # 2. Append creates file when missing
        r1 = json.loads(write_document(rel, "## Section 1\nFirst.", mode="append", principal=SYSTEM_PRINCIPAL))
        assert r1["success"] is True and r1["mode"] == "append"
        assert target.read_text(encoding="utf-8") == "## Section 1\nFirst."

        # 3. Second append preserves Section 1 and separates cleanly
        r2 = json.loads(write_document(rel, "## Section 2\nSecond.", mode="append", principal=SYSTEM_PRINCIPAL))
        assert r2["success"] is True and r2["mode"] == "append"
        assert target.read_text(encoding="utf-8") == "## Section 1\nFirst.\n\n## Section 2\nSecond."

        # 4. Combined size exceeding max_write_bytes is blocked
        system_settings_manager.set_max_write_bytes(45, save=False)
        r3 = json.loads(write_document(rel, "Extra payload pushing over limit", mode="append", principal=SYSTEM_PRINCIPAL))
        assert "exceeds maximum permitted write limit" in r3.get("error", "")
        assert target.read_text(encoding="utf-8") == "## Section 1\nFirst.\n\n## Section 2\nSecond."
    finally:
        system_settings_manager.set_max_write_bytes(orig_max_write, save=False)
        target.unlink(missing_ok=True)


def test_is_same_resource_document_matching(tmp_path):
    """F-4: is_same_resource_document matches resolved paths, agents_resources/ prefixes,
    legacy file_name-only contexts, and fails closed on traversal/empty inputs."""
    from services.local_tools import configure_paths, is_same_resource_document, reset_paths

    configure_paths(agents_resources_dir=tmp_path)
    try:
        (tmp_path / "sub").mkdir(exist_ok=True)
        (tmp_path / "sub" / "secret.txt").write_text("secret", encoding="utf-8")

        ctx = {"rel_path": "sub/secret.txt", "file_name": "secret.txt"}
        assert is_same_resource_document("sub/secret.txt", ctx) is True
        assert is_same_resource_document("agents_resources/sub/secret.txt", ctx) is True
        assert is_same_resource_document("agents_resources\\sub\\secret.txt", ctx) is True

        # Different file does not match
        assert is_same_resource_document("public.txt", ctx) is False
        assert is_same_resource_document("sub/other.txt", ctx) is False
        # Traversal and empty inputs fail closed
        assert is_same_resource_document("../main.py", ctx) is False
        assert is_same_resource_document("", ctx) is False
        assert is_same_resource_document("sub/secret.txt", None) is False
        assert is_same_resource_document("sub/secret.txt", "not-a-dict") is False
        # Unresolvable context rel_path fails closed
        assert is_same_resource_document("sub/secret.txt", {"rel_path": "../main.py"}) is False

        # Legacy file_name-only fallback compares basenames
        legacy = {"file_name": "secret.txt"}
        assert is_same_resource_document("secret.txt", legacy) is True
        assert is_same_resource_document("sub/secret.txt", legacy) is True
        assert is_same_resource_document("public.txt", legacy) is False
    finally:
        reset_paths()


@pytest.mark.anyio
async def test_local_tools_read_document_authorized_agents_dispatch(tmp_path):
    """F-4: execute_local_tool and SkillRegistry.execute_tool_async enforce the per-file
    authorized_agents ACL on read_document; system principal and None ACL pass through."""
    from core.domain import SYSTEM_PRINCIPAL, ToolPrincipal
    from services.local_tools import configure_paths, execute_local_tool, reset_paths

    configure_paths(agents_resources_dir=tmp_path)
    try:
        (tmp_path / "sub").mkdir(exist_ok=True)
        (tmp_path / "sub" / "secret.txt").write_text("TOP SECRET", encoding="utf-8")

        caller = ToolPrincipal(kind="agent", id="agent-10003")
        skills = ["document_reader"]

        # Agent not in authorized_agents -> permission denied
        denied = await execute_local_tool(
            "read_document", {"rel_path": "sub/secret.txt"},
            agent_name=caller, authorized_skills=skills, authorized_agents={"agent-a"},
        )
        denied_json = json.loads(denied)
        assert "Permission denied" in denied_json["error"]
        assert "agent-10003" in denied_json["error"]

        # Listed agent -> content returned
        allowed = await execute_local_tool(
            "read_document", {"rel_path": "sub/secret.txt"},
            agent_name=caller, authorized_skills=skills, authorized_agents={"agent-10003"},
        )
        assert json.loads(allowed).get("content") == "TOP SECRET"

        # System principal bypasses the per-file ACL
        sys_res = await execute_local_tool(
            "read_document", {"rel_path": "sub/secret.txt"},
            agent_name=SYSTEM_PRINCIPAL, authorized_agents={"agent-a"},
        )
        assert json.loads(sys_res).get("content") == "TOP SECRET"

        # authorized_agents=None -> unrestricted read as before
        none_res = await execute_local_tool(
            "read_document", {"rel_path": "sub/secret.txt"},
            agent_name=caller, authorized_skills=skills, authorized_agents=None,
        )
        assert json.loads(none_res).get("content") == "TOP SECRET"

        # Same enforcement through SkillRegistry.execute_tool_async
        from core.registry import get_skill_registry

        registry = get_skill_registry()
        denied2 = await registry.execute_tool_async(
            "read_document", {"rel_path": "sub/secret.txt"},
            authorized_skills=skills, agent_name=caller, authorized_agents={"agent-a"},
        )
        assert "Permission denied" in json.loads(denied2)["error"]

        allowed2 = await registry.execute_tool_async(
            "read_document", {"rel_path": "sub/secret.txt"},
            authorized_skills=skills, agent_name=caller, authorized_agents={"agent-10003"},
        )
        assert json.loads(allowed2).get("content") == "TOP SECRET"

        none2 = await registry.execute_tool_async(
            "read_document", {"rel_path": "sub/secret.txt"},
            authorized_skills=skills, agent_name=caller, authorized_agents=None,
        )
        assert json.loads(none2).get("content") == "TOP SECRET"
    finally:
        reset_paths()


@pytest.mark.anyio
async def test_tool_loop_runner_read_document_acl_and_cache_isolation(tmp_path):
    """F-4 end-to-end: ToolLoopRunner forwards the thread file ACL to read_document, bypasses
    the shared wildcard evidence cache for ACL-restricted reads, stores their evidence under
    the agent scope, and never leaks restricted content into shared round evidence."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from orchestration.protocols import PipelineDeps
    from orchestration.stages.tool_loop_runner import ToolLoopRunner
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext
    from services.local_tools import configure_paths, execute_local_tool, reset_paths

    configure_paths(agents_resources_dir=tmp_path)
    channel_id, thread_ts = "C_ACL", "500.1"
    captured_calls: list[dict] = []

    async def fake_execute_tool_async(tool_name, arguments, authorized_skills=None, expired_skills=None,
                                      ttl_hours=None, agent_name=None, token_mapping=None, authorized_agents=None):
        captured_calls.append({
            "tool": tool_name,
            "agent": getattr(agent_name, "id", str(agent_name)),
            "authorized_agents": authorized_agents,
        })
        return await execute_local_tool(
            tool_name, arguments, agent_name=agent_name,
            authorized_skills=authorized_skills, authorized_agents=authorized_agents,
        )

    mock_reg = SimpleNamespace(
        find_skill_for_tool=lambda fn: "document_reader" if fn in ("read_document", "list_documents") else fn,
        get=lambda name: None,
        execute_tool_async=fake_execute_tool_async,
    )

    async def mock_exec(func, kwargs, **rest):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))],
            usage=None,
        )

    runner = ToolLoopRunner(PipelineDeps(llm_executor=mock_exec, skill_registry=mock_reg, max_tool_iterations=1))

    def make_ctx(agent_key: str, tool_calls: list) -> TurnContext:
        ctx = TurnContext(channel_id=channel_id, thread_ts=thread_ts, raw_text="read the file")
        ctx.agent_key = agent_key
        ctx.agent_cfg = {"model": "mistral/mistral-large-latest", "skills": ["document_reader"]}
        ctx.messages = [{"role": "user", "content": "read the file"}]
        ctx.turn_token_mapping = {}
        initial_msg = SimpleNamespace(
            content="reading",
            tool_calls=tool_calls,
            model_dump=lambda: {"role": "assistant", "content": "reading"},
        )
        return ctx, initial_msg

    def make_tc(call_id: str, rel_path: str):
        return SimpleNamespace(
            id=call_id,
            function=SimpleNamespace(name="read_document", arguments=json.dumps({"rel_path": rel_path})),
        )

    try:
        (tmp_path / "sub").mkdir(exist_ok=True)
        (tmp_path / "sub" / "secret.txt").write_text("TOP SECRET CONTENT", encoding="utf-8")
        (tmp_path / "public.txt").write_text("public info", encoding="utf-8")

        thread_state_manager.set_file_context(channel_id, thread_ts, {
            "file_name": "secret.txt",
            "rel_path": "sub/secret.txt",
            "content": "TOP SECRET CONTENT",
            "size": 18,
            "truncated": False,
            "authorized_agents": {"agent-a"},
            "required_skill": "document_reader",
        })

        with patch("services.local_tools.is_agent_authorized_for_tool", return_value=True):
            # 1. agent-a (authorized) reads the restricted doc -> succeeds, evidence scoped to agent-a
            ctx_a, init_a = make_ctx("agent-a", [make_tc("call_a1", "sub/secret.txt")])
            await runner.run(ctx_a, active_tools=[], agent_skills=["document_reader"],
                             expired_thread_skills=[], thread_ttl_hours=1.0, initial_response_message=init_a)
            secret_tool_msgs = [m for m in ctx_a.messages if m.get("role") == "tool"]
            assert len(secret_tool_msgs) == 1
            assert "TOP SECRET CONTENT" in secret_tool_msgs[0]["content"]
            assert captured_calls[-1]["authorized_agents"] == {"agent-a"}

            items = thread_state_manager.evidence.get_round_evidence(channel_id, thread_ts)
            assert any(i.scope_key == "agent-a" and "TOP SECRET CONTENT" in i.result for i in items)
            shared_block = thread_state_manager.format_round_evidence(channel_id, thread_ts)
            assert shared_block is None or "TOP SECRET CONTENT" not in shared_block

            # 2. agent-b (unauthorized) tries both path forms -> permission denied, NOT cached content
            ctx_b, init_b = make_ctx("agent-b", [
                make_tc("call_b1", "sub/secret.txt"),
                make_tc("call_b2", "agents_resources/sub/secret.txt"),
            ])
            await runner.run(ctx_b, active_tools=[], agent_skills=["document_reader"],
                             expired_thread_skills=[], thread_ttl_hours=1.0, initial_response_message=init_b)
            b_tool_msgs = [m for m in ctx_b.messages if m.get("role") == "tool"]
            assert len(b_tool_msgs) == 2
            for m in b_tool_msgs:
                assert "Permission denied" in m["content"]
                assert "TOP SECRET CONTENT" not in m["content"]
            assert all(c["authorized_agents"] == {"agent-a"} for c in captured_calls[-2:])

            # Shared round evidence still contains no secret content
            shared_block = thread_state_manager.format_round_evidence(channel_id, thread_ts)
            assert shared_block is None or "TOP SECRET CONTENT" not in shared_block

            # 3. agent-b reads an unrelated public file in the same thread -> succeeds, shared cache
            ctx_c, init_c = make_ctx("agent-b", [make_tc("call_c1", "public.txt")])
            await runner.run(ctx_c, active_tools=[], agent_skills=["document_reader"],
                             expired_thread_skills=[], thread_ttl_hours=1.0, initial_response_message=init_c)
            c_tool_msgs = [m for m in ctx_c.messages if m.get("role") == "tool"]
            assert len(c_tool_msgs) == 1
            assert "public info" in c_tool_msgs[0]["content"]
            assert captured_calls[-1]["authorized_agents"] is None

            items = thread_state_manager.evidence.get_round_evidence(channel_id, thread_ts)
            assert any(i.scope_key == "*" and "public info" in i.result for i in items)
            shared_block = thread_state_manager.format_round_evidence(channel_id, thread_ts)
            assert shared_block is not None and "public info" in shared_block
            assert "TOP SECRET CONTENT" not in shared_block
    finally:
        thread_state_manager.evidence.clear_thread_evidence(channel_id, thread_ts)
        thread_state_manager.clear_file_context(channel_id, thread_ts)
        reset_paths()


@pytest.mark.anyio
async def test_t1_2_hitl_read_document_acl_enforced_before_card_and_on_resume():
    """T-1.2 (DEEP-320): Unauthorized agent invoking a HITL-gated read_document on a restricted file
    is denied BEFORE register_hitl_request creates a HITL row; direct HITL execution passes
    authorized_agents to skill_registry.execute_tool_async and denies access."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock, patch
    from core.llm_utils import configure_llm_completion_fn, reset_llm_completion_fn
    from orchestration.protocols import PipelineDeps
    from orchestration.stages.tool_loop_runner import ToolLoopRunner
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext
    from services.hitl import has_pending_request_for_thread, register_hitl_request
    from services.local_tools import configure_paths, reset_paths
    from skills.registry import SkillDefinition, skill_registry
    from adapters.slack.actions.hitl_actions import _execute_and_resume_hitl_approval_in_scope
    import tempfile
    from pathlib import Path

    channel_id = "C_T1_2_HITL_ACL"
    thread_ts = "1700001200.0001"
    test_skill = "t1_2_hitl_doc_reader"

    with tempfile.TemporaryDirectory() as tmpdir:
        res_dir = Path(tmpdir) / "agents_resources"
        res_dir.mkdir()
        (res_dir / "restricted_ma.txt").write_text("CONFIDENTIAL ACQUISITION TERMS", encoding="utf-8")
        configure_paths(workspace_dir=Path(tmpdir), agents_resources_dir=res_dir)

        skill_registry.register_skill_definition_for_tests(
            SkillDefinition(
                name=test_skill,
                display_name="HITL Doc Reader",
                description="test",
                tools=["read_document"],
                requires_human_ITL=True,
            )
        )
        thread_state_manager.cleanup_thread(channel_id, thread_ts)
        thread_state_manager.set_file_context(
            channel_id,
            thread_ts,
            {
                "file_name": "restricted_ma.txt",
                "rel_path": "restricted_ma.txt",
                "content": "CONFIDENTIAL ACQUISITION TERMS",
                "size": 30,
                "authorized_agents": {"agent-10001"},
                "required_skill": test_skill,
            },
        )
        try:
            # 1. ToolLoopRunner denies unauthorized agent-10003 BEFORE creating a HITL request
            async def _fake_llm(*args, **kwargs):
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="Denied.", tool_calls=None))],
                    usage=None,
                )

            configure_llm_completion_fn(_fake_llm)
            runner = ToolLoopRunner(
                PipelineDeps(llm_executor=_fake_llm, skill_registry=skill_registry, max_tool_iterations=1),
                control_plane_handler=MagicMock(),
            )
            ctx = TurnContext(channel_id=channel_id, thread_ts=thread_ts, raw_text="read it", user_id="U_TEST")
            ctx.agent_key = "agent-10003"
            ctx.agent_cfg = {"username": "Sceptic", "skills": [test_skill], "model": "gpt-4o"}
            ctx.messages = [{"role": "user", "content": "read it"}]
            init_msg = SimpleNamespace(
                content="",
                tool_calls=[
                    SimpleNamespace(
                        id="call_hitl_acl_1",
                        function=SimpleNamespace(
                            name="read_document",
                            arguments=json.dumps({"rel_path": "restricted_ma.txt"}),
                        ),
                    )
                ],
            )
            with patch("services.audit_logger.log_audit_event_async", new_callable=AsyncMock) as mock_audit_async:
                await runner.run(
                    ctx,
                    active_tools=[],
                    agent_skills=[test_skill],
                    expired_thread_skills=[],
                    thread_ttl_hours=1.0,
                    initial_response_message=init_msg,
                )

            assert ctx.output.waiting_hitl is False
            assert has_pending_request_for_thread(channel_id, thread_ts) is False
            tool_msgs = [m for m in ctx.messages if m.get("role") == "tool"]
            assert len(tool_msgs) == 1
            assert "CONFIDENTIAL ACQUISITION TERMS" not in tool_msgs[0]["content"]
            assert "Permission denied" in tool_msgs[0]["content"]

            # Plan 299 (T-1.3): the ToolLoopRunner ACL denial emits exactly one
            # SECURITY_POLICY_VIOLATION audit event (read_document is never invoked on this
            # path, so there is no double-emit) and zero HITL rows are created.
            violations = [
                c.kwargs
                for c in mock_audit_async.call_args_list
                if c.kwargs.get("event_type") == "SECURITY_POLICY_VIOLATION"
            ]
            assert len(violations) == 1
            assert violations[0]["action"] == "read_document"
            assert "restricted_ma.txt" in violations[0]["target"]
            assert violations[0]["severity"] == "CRITICAL"
            assert violations[0]["status"] == "BLOCKED"

            # 2. Direct HITL execution path also enforces authorized_agents on read_document.
            # Grant the test skill to agent-10003 for this thread so the registry-level tool
            # authorization passes and the per-file ACL inside read_document is what denies.
            from services.thread_skills_store import thread_skills_manager

            thread_skills_manager.grant_agent_skills(
                channel_id, thread_ts, test_skill, ["agent-10003"], actor_user_id="U_TEST"
            )
            req = register_hitl_request(
                channel_id=channel_id,
                thread_ts=thread_ts,
                fn_name="read_document",
                fn_args={"rel_path": "restricted_ma.txt"},
                agent_name="agent-10003",
                skill_name=test_skill,
                initiator_user_id="U_TEST",
            )
            from services.hitl import approve_hitl_request
            approved = approve_hitl_request(req.request_id)
            assert approved is not None

            captured_posted: list[str] = []

            async def _capture_post(**kwargs):
                captured_posted.append(str(kwargs.get("text", "")))

            with (
                patch("adapters.slack.actions.hitl_actions.post_message_to_slack", side_effect=_capture_post),
                patch("services.audit_logger.log_audit_event_async", new_callable=AsyncMock),
                patch("services.audit_logger.log_audit_event") as mock_audit_sync,
            ):
                await _execute_and_resume_hitl_approval_in_scope(approved, "U_ADMIN")
                active_task = thread_state_manager.get_active_task(channel_id, thread_ts)
                if active_task is not None:
                    await active_task

            combined = "\n".join(captured_posted)
            assert "CONFIDENTIAL ACQUISITION TERMS" not in combined
            assert "Permission denied" in combined

            # Plan 299 (T-1.3): the direct HITL-resumed read_document denial emits exactly one
            # SECURITY_POLICY_VIOLATION via read_document's synchronous audit logger.
            sync_violations = [
                c.kwargs
                for c in mock_audit_sync.call_args_list
                if c.kwargs.get("event_type") == "SECURITY_POLICY_VIOLATION"
            ]
            assert len(sync_violations) == 1
            assert sync_violations[0]["action"] == "read_document"
            assert "restricted_ma.txt" in sync_violations[0]["target"]
            assert sync_violations[0]["severity"] == "CRITICAL"
            assert sync_violations[0]["status"] == "BLOCKED"
        finally:
            reset_llm_completion_fn()
            skill_registry.remove_skill_definition_for_tests(test_skill)
            from services.thread_skills_store import thread_skills_manager

            thread_skills_manager.clear_thread(channel_id, thread_ts)
            thread_state_manager.cleanup_thread(channel_id, thread_ts)
            reset_paths()


# ---------- DEEP-323 (T-3.4): non-object JSON tool arguments fail closed ----------


@pytest.mark.anyio
async def test_da323_execute_local_tool_null_args_coerced_to_empty_dict_and_executes():
    """arguments=None coerces to {} so a 0-arg tool (list_documents) executes successfully."""
    from services.local_tools import execute_local_tool

    res = await execute_local_tool("list_documents", None, agent_name=SYSTEM_PRINCIPAL)
    parsed = json.loads(res)
    # Succeeded: no arguments-error, and a real listing payload is present.
    assert parsed.get("error") is None or "arguments must be a JSON object" not in str(parsed.get("error"))
    assert "contents" in parsed


@pytest.mark.anyio
@pytest.mark.parametrize("bad", [[], ["x"], "report.pdf", 42, 3.14, True])
async def test_da323_execute_local_tool_non_object_args_rejected_inline(bad):
    """Non-object JSON arguments ([], "str", 42, ...) return the inline error, no AttributeError."""
    from services.local_tools import execute_local_tool

    res = await execute_local_tool("list_documents", bad, agent_name=SYSTEM_PRINCIPAL)
    assert res == "TOOL EXECUTION ERROR: Tool arguments must be a JSON object."


def test_da323_read_document_bad_max_chars_returns_error_instead_of_raising():
    """read_document with a non-int max_chars returns a clean error string, not ValueError."""
    res = read_document("doc.txt", principal=SYSTEM_PRINCIPAL, max_chars="not_an_int")
    parsed = json.loads(res)
    assert "error" in parsed
    assert "invalid max_chars" in parsed["error"]


@pytest.mark.parametrize("bad_max_chars", [True, False, None, float("inf"), float("-inf")])
def test_r3_3_read_document_bool_none_inf_max_chars_return_error(tmp_path, bad_max_chars):
    """R3-3 / DEEP-323 boundary: bool (True/False subclass int), None, and float('inf'/'-inf')
    max_chars all return a clean JSON error payload — never crash, never silently clamp True to 500."""
    from services.local_tools import configure_paths, reset_paths, write_document

    configure_paths(agents_resources_dir=tmp_path)
    try:
        write_document("doc.txt", "x" * 100, principal=SYSTEM_PRINCIPAL)
        res = read_document("doc.txt", principal=SYSTEM_PRINCIPAL, max_chars=bad_max_chars)
        parsed = json.loads(res)
        assert "error" in parsed
        assert "invalid max_chars" in parsed["error"]
        # The file content must NOT be returned (no silent clamp of True to 500).
        assert "content" not in parsed
    finally:
        reset_paths()


def test_r3_3_read_document_valid_max_chars_still_works(tmp_path):
    """Positive control: a valid int max_chars still returns/truncates content normally."""
    from services.local_tools import configure_paths, reset_paths, write_document

    configure_paths(agents_resources_dir=tmp_path)
    try:
        write_document("doc.txt", "y" * 1000, principal=SYSTEM_PRINCIPAL)
        res = read_document("doc.txt", principal=SYSTEM_PRINCIPAL, max_chars=600)
        parsed = json.loads(res)
        assert "error" not in parsed
        assert "content" in parsed  # valid max_chars -> content returned (truncated to 600)
    finally:
        reset_paths()


@pytest.mark.anyio
async def test_t1_3_direct_read_document_denial_emits_security_policy_violation(tmp_path):
    """Plan 299 (T-1.3) negative: a direct skill_registry.execute_tool_async read_document call
    denied by the per-file ACL returns permission denied AND emits exactly one
    SECURITY_POLICY_VIOLATION audit event (CRITICAL / BLOCKED, target contains the document
    path). An authorized call returns content and emits no violation (positive control)."""
    from unittest.mock import patch

    from core.domain import ToolPrincipal
    from core.registry import get_skill_registry
    from services.local_tools import configure_paths, reset_paths

    configure_paths(agents_resources_dir=tmp_path)
    try:
        (tmp_path / "direct_secret.txt").write_text("DIRECT SECRET", encoding="utf-8")
        registry = get_skill_registry()
        skills = ["document_reader"]

        with patch("services.audit_logger.log_audit_event") as mock_audit:
            denied = await registry.execute_tool_async(
                "read_document",
                {"rel_path": "direct_secret.txt"},
                authorized_skills=skills,
                agent_name=ToolPrincipal(kind="agent", id="agent-10003"),
                authorized_agents={"agent-10001"},
            )
            assert "Permission denied" in json.loads(denied)["error"]
            assert "DIRECT SECRET" not in denied

            violations = [
                c.kwargs
                for c in mock_audit.call_args_list
                if c.kwargs.get("event_type") == "SECURITY_POLICY_VIOLATION"
            ]
            assert len(violations) == 1
            v = violations[0]
            assert v["action"] == "read_document"
            assert "direct_secret.txt" in v["target"]
            assert v["severity"] == "CRITICAL"
            assert v["status"] == "BLOCKED"
            assert v["details"]["reason"] == "per_file_acl_denied"

            # Positive control: the authorized agent reads the document, zero violations.
            mock_audit.reset_mock()
            allowed = await registry.execute_tool_async(
                "read_document",
                {"rel_path": "direct_secret.txt"},
                authorized_skills=skills,
                agent_name=ToolPrincipal(kind="agent", id="agent-10001"),
                authorized_agents={"agent-10001"},
            )
            assert json.loads(allowed).get("content") == "DIRECT SECRET"
            violations_after = [
                c.kwargs
                for c in mock_audit.call_args_list
                if c.kwargs.get("event_type") == "SECURITY_POLICY_VIOLATION"
            ]
            assert violations_after == []
    finally:
        reset_paths()


def test_t1_3_display_name_alias_canonicalized_in_file_context(tmp_path):
    """Plan 299 (T-1.3) boundary: authorized_agents stored with a display-name alias
    ("Visionary") canonicalizes to the internal key ("agent-10001") at set_file_context time,
    so read_document and build_llm_messages agree on the same ACL regardless of whether the
    caller presents the alias or the internal key."""
    from unittest.mock import patch

    from core.domain import ToolPrincipal
    from nlp.message_builder import build_llm_messages
    from orchestration.thread_state import thread_state_manager
    from services.local_tools import configure_paths, reset_paths

    channel_id = "C_T1_3_ALIAS"
    thread_ts = "1700002500.0001"
    configure_paths(agents_resources_dir=tmp_path)
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    try:
        (tmp_path / "alias_doc.txt").write_text("ALIAS DOC CONTENT", encoding="utf-8")

        # Storage-time canonicalization: display-name alias -> internal key.
        thread_state_manager.set_file_context(
            channel_id,
            thread_ts,
            {
                "file_name": "alias_doc.txt",
                "rel_path": "alias_doc.txt",
                "content": "ALIAS DOC CONTENT",
                "size": 17,
                "authorized_agents": {"Visionary"},
                "required_skill": "document_reader",
            },
        )
        stored = thread_state_manager.get_file_context(channel_id, thread_ts)
        assert stored is not None
        assert stored["authorized_agents"] == {"agent-10001"}

        # read_document agrees on the stored (canonical) ACL: insider allowed, outsider denied+audited.
        with patch("services.audit_logger.log_audit_event") as mock_audit:
            allowed = read_document(
                "alias_doc.txt",
                principal=ToolPrincipal(kind="agent", id="agent-10001"),
                authorized_skills=["document_reader"],
                authorized_agents=set(stored["authorized_agents"]),
            )
            assert json.loads(allowed).get("content") == "ALIAS DOC CONTENT"

            denied = read_document(
                "alias_doc.txt",
                principal=ToolPrincipal(kind="agent", id="agent-10003"),
                authorized_skills=["document_reader"],
                authorized_agents=set(stored["authorized_agents"]),
            )
            assert "Permission denied" in json.loads(denied)["error"]
            violations = [
                c.kwargs
                for c in mock_audit.call_args_list
                if c.kwargs.get("event_type") == "SECURITY_POLICY_VIOLATION"
            ]
            assert len(violations) == 1

        # read_document also canonicalizes both sides itself: a raw alias set passed directly
        # (bypassing storage) still matches the canonical principal id.
        direct_alias = read_document(
            "alias_doc.txt",
            principal=ToolPrincipal(kind="agent", id="agent-10001"),
            authorized_skills=["document_reader"],
            authorized_agents={"Visionary"},
        )
        assert json.loads(direct_alias).get("content") == "ALIAS DOC CONTENT"

        # build_llm_messages agrees: an alias agent_key matches the canonical stored ACL and
        # the file content is injected (no access-denied notice).
        messages = build_llm_messages(
            system_prompt="sys",
            effective_history=[{"role": "user", "content": "hi"}],
            prompt="summarize the doc",
            is_bot_trigger=True,
            agent_key="Visionary",
            agent_cfg={"username": "Visionary", "skills": ["document_reader"]},
            file_context=stored,
            channel_id=channel_id,
            thread_ts=thread_ts,
        )
        joined = "\n".join(str(m.get("content", "")) for m in messages)
        assert "ALIAS DOC CONTENT" in joined
        assert "not authorized" not in joined.lower()
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)
        reset_paths()


# ---------- Plan 299 (T-3.2): direct-call tool parameter guards ----------


def test_t32_write_document_rejects_non_string_content_cleanly():
    """Plan 299 (T-3.2) boundary: write_document with non-str content (None) returns a clean
    JSON error instead of crashing downstream on .encode()/.write()."""
    res = json.loads(write_document("a.txt", content=None, principal=SYSTEM_PRINCIPAL))
    assert "error" in res
    assert "content" in res["error"]


@pytest.mark.anyio
async def test_t32_web_search_inner_rejects_non_string_query_cleanly():
    """Plan 299 (T-3.2) boundary: _web_search_inner(123) returns a clean JSON error instead
    of raising AttributeError on .strip()."""
    from services.web_tools import _web_search_inner

    res = json.loads(await _web_search_inner(123))
    assert "error" in res
    assert "query" in res["error"].lower()


@pytest.mark.anyio
async def test_t32_fetch_web_page_inner_rejects_bool_max_chars_without_consuming_budget():
    """Plan 299 (T-3.2) boundary: _fetch_web_page_inner with max_chars=True (bool) returns a
    clean JSON error BEFORE check_and_increment_web_budget() — the web budget is not consumed
    (pre-fix int(True) silently passed and the budget was incremented)."""
    from services.web_tools import (
        _fetch_web_page_inner,
        get_turn_web_fetch_count,
        reset_turn_web_budget,
    )

    reset_turn_web_budget()
    try:
        res = json.loads(await _fetch_web_page_inner("https://example.com", max_chars=True))
        assert "error" in res
        assert "max_chars" in res["error"]
        # The invalid call never reached the budget check.
        assert get_turn_web_fetch_count() == 0
    finally:
        reset_turn_web_budget()

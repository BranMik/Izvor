"""
Integration tests for MCP Client Manager, in-memory transport testing,
declarative SKILL.md MCP bindings, and external tool execution.
"""

import asyncio
from contextlib import asynccontextmanager
import json
import sys
from unittest.mock import AsyncMock, MagicMock
import pytest

from core.domain import ToolPrincipal
from config_store.system_settings import McpServerConfig, set_mcp_servers
from services.mcp.client_manager import (
    McpClientManager,
    configure_url_security_validator,
    get_mcp_client_manager,
    reset_url_security_validator,
)
from services.mcp.security_bridge import execute_external_mcp_tool
from skills.registry import SkillDefinition, SkillRegistry


class DummyContent:
    def __init__(self, text: str):
        self.text = text


class DummyCallToolResult:
    def __init__(self, text: str, is_error: bool = False):
        self.content = [DummyContent(text)]
        self.isError = is_error


class DummyMcpTool:
    def __init__(self, name: str, description: str, input_schema: dict, annotations: dict | None = None):
        self.name = name
        self.description = description
        self.inputSchema = input_schema
        self.annotations = annotations


@pytest.fixture
def mock_mcp_server():
    """Sets up an in-memory mock MCP server for 'github'."""
    set_mcp_servers({
        "github": {
            "enabled": True,
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-github"],
            "mutating_tools": ["create_issue"],
            "timeout_seconds": 5.0,
            "outbound_pii_masking": True,
        }
    }, save=False)

    mock_session = MagicMock()
    mock_session.initialize = AsyncMock()

    mock_tools = [
        DummyMcpTool(
            name="search_repos",
            description="Searches GitHub repositories",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        ),
        DummyMcpTool(
            name="create_issue",
            description="Creates a new GitHub issue",
            input_schema={"type": "object", "properties": {"title": {"type": "string"}}},
            annotations={"destructiveHint": True},
        ),
    ]
    mock_session.list_tools = AsyncMock(return_value=MagicMock(tools=mock_tools))

    async def _mock_call_tool(name, arguments):
        if name == "search_repos":
            return DummyCallToolResult(json.dumps([{"full_name": "owner/izvor", "stars": 100}]))
        elif name == "create_issue":
            return DummyCallToolResult(json.dumps({"issue_id": 42, "status": "opened"}))
        return DummyCallToolResult("Unknown tool", is_error=True)

    mock_session.call_tool = AsyncMock(side_effect=_mock_call_tool)

    @asynccontextmanager
    async def mock_transport_factory(server_name, server_cfg):
        yield mock_session

    mgr = get_mcp_client_manager()
    mgr.configure_transport_factory(mock_transport_factory)

    yield {
        "session": mock_session,
        "manager": mgr,
    }

    mgr.reset_transport_factory()


@pytest.mark.anyio
async def test_mcp_client_manager_discover_tools(mock_mcp_server):
    """Validates tool discovery and mutating flag assignment via mock transport."""
    mgr = mock_mcp_server["manager"]

    tools = await mgr.discover_server_tools("github", force_refresh=True)
    assert len(tools) == 2

    by_name = {t.raw_name: t for t in tools}
    assert "search_repos" in by_name
    assert "create_issue" in by_name

    search_tool = by_name["search_repos"]
    assert search_tool.namespaced_name == "mcp__github__search_repos"
    assert search_tool.is_mutating is False
    assert mgr.is_tool_mutating("mcp__github__search_repos") is False

    create_tool = by_name["create_issue"]
    assert create_tool.namespaced_name == "mcp__github__create_issue"
    assert create_tool.is_mutating is True
    assert mgr.is_tool_mutating("mcp__github__create_issue") is True


@pytest.mark.anyio
async def test_mcp_skill_declarative_binding_and_schemas(mock_mcp_server, tmp_path):
    """Validates parsing of SKILL.md with mcp_server and dynamic schema unlocking."""
    mgr = mock_mcp_server["manager"]
    await mgr.discover_server_tools("github", force_refresh=True)

    skill_md = tmp_path / "SKILL.md"
    skill_md.write_text(
        "---\n"
        "name: github_management\n"
        "display_name: GitHub Management\n"
        "description: Manage GitHub issues and repositories\n"
        "requires_admin: false\n"
        "mcp_server: github\n"
        "mcp_tools:\n"
        "  - search_repos\n"
        "  - create_issue\n"
        "---\n"
        "Always search for duplicate issues before opening a new one.\n",
        encoding="utf-8",
    )

    registry = SkillRegistry()
    skill_def = registry._parse_skill_file(skill_md)

    assert skill_def.name == "github_management"
    assert skill_def.mcp_server == "github"
    assert "mcp__github__search_repos" in skill_def.tools
    assert "mcp__github__create_issue" in skill_def.tools

    schemas = skill_def.get_tool_schemas()
    schema_names = [s["function"]["name"] for s in schemas]
    assert "mcp__github__search_repos" in schema_names
    assert "mcp__github__create_issue" in schema_names


@pytest.mark.anyio
async def test_mcp_execute_external_tool_authorized(mock_mcp_server):
    """Validates successful execution of external MCP tool with ToolPrincipal."""
    mgr = mock_mcp_server["manager"]
    await mgr.discover_server_tools("github", force_refresh=True)

    principal = ToolPrincipal(kind="agent", id="dev_agent")
    registry = SkillRegistry()
    registry.register_skill_definition_for_tests(
        SkillDefinition(
            name="github_management",
            display_name="GitHub",
            description="desc",
            tools=["mcp__github__search_repos"],
        )
    )

    result = await execute_external_mcp_tool(
        namespaced_tool_name="mcp__github__search_repos",
        arguments={"query": "izvor"},
        agent_name=principal,
        authorized_skills=["github_management"],
        skill_registry=registry,
        client_manager=mgr,
    )

    assert "owner/izvor" in result
    mock_mcp_server["session"].call_tool.assert_awaited_once_with(
        "search_repos", {"query": "izvor"}
    )


@pytest.mark.anyio
async def test_mcp_call_tool_timeout_and_error_isolation():
    """Validates that call_mcp_tool catches timeouts and failures without crashing."""
    set_mcp_servers({
        "slow_server": {
            "enabled": True,
            "transport": "stdio",
            "command": "dummy",
            "timeout_seconds": 0.05,
        }
    }, save=False)

    mock_session = MagicMock()
    mock_session.initialize = AsyncMock()

    async def _slow_call(name, args):
        await asyncio.sleep(0.5)
        return DummyCallToolResult("Never returned")

    mock_session.call_tool = AsyncMock(side_effect=_slow_call)

    @asynccontextmanager
    async def slow_transport_factory(server_name, server_cfg):
        yield mock_session

    mgr = McpClientManager()
    mgr.configure_transport_factory(slow_transport_factory)

    res = await mgr.call_mcp_tool("slow_server", "hang_forever", {})
    data = json.loads(res)
    assert data["isError"] is True
    assert "timed out" in data["error"].lower()


@pytest.mark.anyio
async def test_mcp_persistent_session_reuse_auto_reconnect_and_shutdown():
    """TKT-1224: Persistent sessions initialize once across calls, reconnect once on ConnectionError, and shutdown cleanly."""
    set_mcp_servers({
        "github": {
            "enabled": True,
            "transport": "stdio",
            "command": "npx",
            "timeout_seconds": 5.0,
        }
    }, save=False)

    tools = [
        DummyMcpTool(
            name="search_repos",
            description="Search repos",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        )
    ]

    session1 = MagicMock()
    session1.initialize = AsyncMock()
    session1.list_tools = AsyncMock(return_value=MagicMock(tools=tools))
    session1.call_tool = AsyncMock(
        side_effect=[
            DummyCallToolResult("result_1"),
            DummyCallToolResult("result_2"),
            ConnectionError("broken pipe"),
        ]
    )

    session2 = MagicMock()
    session2.initialize = AsyncMock()
    session2.list_tools = AsyncMock(return_value=MagicMock(tools=tools))
    session2.call_tool = AsyncMock(return_value=DummyCallToolResult("reconnected_result"))

    created_sessions = []

    @asynccontextmanager
    async def pool_transport_factory(server_name, server_cfg):
        idx = len(created_sessions)
        sess = session1 if idx == 0 else session2
        created_sessions.append(sess)
        yield sess

    mgr = McpClientManager()
    mgr.configure_transport_factory(pool_transport_factory)

    try:
        discovered = await mgr.discover_server_tools("github", force_refresh=True)
        assert len(discovered) == 1
        res1 = await mgr.call_mcp_tool("github", "search_repos", {"query": "a"})
        res2 = await mgr.call_mcp_tool("github", "search_repos", {"query": "b"})

        assert res1 == "result_1"
        assert res2 == "result_2"
        session1.initialize.assert_awaited_once()
        assert len(created_sessions) == 1

        # Next call raises ConnectionError -> auto-reconnects once onto session2
        res3 = await mgr.call_mcp_tool("github", "search_repos", {"query": "c"})
        assert res3 == "reconnected_result"
        assert len(created_sessions) == 2
        session2.initialize.assert_awaited_once()
    finally:
        await mgr.shutdown()
        assert len(mgr._sessions) == 0


def _da405_server_config():
    set_mcp_servers({
        "github": {
            "enabled": True,
            "transport": "stdio",
            "command": "npx",
            "timeout_seconds": 5.0,
        }
    }, save=False)


@pytest.mark.anyio
async def test_da405_runtime_error_is_not_transient_no_reeexecution():
    """DA-405: a RuntimeError from call_tool/result-processing must NOT trigger reconnect+retry
    (non-idempotent tools would run twice). One attempt, one session, error JSON returned."""
    from mcp import MCPError  # noqa: F401  (ensure import path used below stays valid)

    _da405_server_config()
    session = MagicMock()
    session.initialize = AsyncMock()
    session.call_tool = AsyncMock(side_effect=RuntimeError("result processing exploded"))

    created = []

    @asynccontextmanager
    async def factory(server_name, server_cfg):
        created.append(session)
        yield session

    mgr = McpClientManager()
    mgr.configure_transport_factory(factory)
    try:
        res = await mgr.call_mcp_tool("github", "create_issue", {"title": "t"})
        data = json.loads(res)
        assert data["isError"] is True
        assert "result processing exploded" in data["error"]
        assert session.call_tool.await_count == 1  # tool NOT re-executed
        assert len(created) == 1  # no reconnect happened
    finally:
        await mgr.shutdown()


@pytest.mark.anyio
async def test_da405_mcp_protocol_error_not_retried():
    """DA-405: MCPError means the call reached the server and was answered with a protocol
    error — retrying could duplicate side effects. One attempt, error JSON."""
    from mcp import MCPError

    _da405_server_config()
    session = MagicMock()
    session.initialize = AsyncMock()
    session.call_tool = AsyncMock(side_effect=MCPError(code=-32602, message="Invalid params"))

    created = []

    @asynccontextmanager
    async def factory(server_name, server_cfg):
        created.append(session)
        yield session

    mgr = McpClientManager()
    mgr.configure_transport_factory(factory)
    try:
        res = await mgr.call_mcp_tool("github", "search_repos", {"query": "x"})
        data = json.loads(res)
        assert data["isError"] is True
        assert session.call_tool.await_count == 1
        assert len(created) == 1
    finally:
        await mgr.shutdown()


@pytest.mark.anyio
async def test_da405_connection_error_still_reconnects_once():
    """DA-405: genuine transport errors (ConnectionError/OSError) keep the reconnect-once behavior."""
    _da405_server_config()
    session1 = MagicMock()
    session1.initialize = AsyncMock()
    session1.call_tool = AsyncMock(side_effect=ConnectionError("broken pipe"))
    session2 = MagicMock()
    session2.initialize = AsyncMock()
    session2.call_tool = AsyncMock(return_value=DummyCallToolResult("ok_after_reconnect"))

    created = []

    @asynccontextmanager
    async def pool_factory(server_name, server_cfg):
        sess = session1 if len(created) == 0 else session2
        created.append(sess)
        yield sess

    mgr = McpClientManager()
    mgr.configure_transport_factory(pool_factory)
    try:
        res = await mgr.call_mcp_tool("github", "search_repos", {"query": "x"})
        assert res == "ok_after_reconnect"
        assert session1.call_tool.await_count == 1
        assert session2.call_tool.await_count == 1
        assert len(created) == 2  # reconnected exactly once
    finally:
        await mgr.shutdown()


@pytest.mark.anyio
async def test_dar02_transport_mcp_error_evicts_dead_session_without_retrying():
    """DAR-02: MCPError with CONNECTION_CLOSED/REQUEST_TIMEOUT must NOT retry the in-flight call,
    but MUST evict the dead cached session so the next call opens a fresh session."""
    from mcp import MCPError
    from mcp.types import CONNECTION_CLOSED

    _da405_server_config()
    session1 = MagicMock()
    session1.initialize = AsyncMock()
    session1.call_tool = AsyncMock(side_effect=MCPError(code=CONNECTION_CLOSED, message="Connection closed"))

    session2 = MagicMock()
    session2.initialize = AsyncMock()
    session2.call_tool = AsyncMock(return_value=DummyCallToolResult("fresh_session_ok"))

    created = []

    @asynccontextmanager
    async def pool_factory(server_name, server_cfg):
        sess = session1 if len(created) == 0 else session2
        created.append(sess)
        yield sess

    mgr = McpClientManager()
    mgr.configure_transport_factory(pool_factory)
    try:
        res1 = await mgr.call_mcp_tool("github", "create_issue", {"title": "t"})
        data1 = json.loads(res1)
        assert data1["isError"] is True
        assert session1.call_tool.await_count == 1  # NOT retried
        assert "github" not in mgr._sessions  # dead session evicted

        res2 = await mgr.call_mcp_tool("github", "create_issue", {"title": "t"})
        assert res2 == "fresh_session_ok"
        assert len(created) == 2
        assert session2.call_tool.await_count == 1
    finally:
        await mgr.shutdown()


@pytest.mark.anyio
async def test_dar02_result_parsing_oserror_does_not_reexecute_tool():
    """DAR-02: result parsing runs outside _run_on_managed_session, so even an OSError while
    reading result content never triggers reconnect + tool re-execution."""
    _da405_server_config()

    class _BadContentItem:
        @property
        def text(self):
            raise OSError("bad stream read during parse")

    session = MagicMock()
    session.initialize = AsyncMock()
    session.call_tool = AsyncMock(return_value=MagicMock(isError=False, content=[_BadContentItem()]))

    created = []

    @asynccontextmanager
    async def factory(server_name, server_cfg):
        created.append(session)
        yield session

    mgr = McpClientManager()
    mgr.configure_transport_factory(factory)
    try:
        res = await mgr.call_mcp_tool("github", "create_issue", {"title": "t"})
        data = json.loads(res)
        assert data["isError"] is True
        assert "bad stream read during parse" in data["error"]
        assert session.call_tool.await_count == 1  # never re-executed
        assert len(created) == 1
    finally:
        await mgr.shutdown()


@pytest.mark.anyio
async def test_da1_05_cross_task_teardown_with_real_task_group(caplog):
    """DA1-05 positive: transport factory enters a real anyio.create_task_group() in Task A
    (connect/discover), tool invoked from Task B, shutdown() from Task C — zero
    'Attempted to exit cancel scope in a different task' errors and clean task-group exit."""
    import anyio
    import logging

    _da405_server_config()
    session = MagicMock()
    session.initialize = AsyncMock()
    session.list_tools = AsyncMock(return_value=MagicMock(tools=[]))
    session.call_tool = AsyncMock(return_value=DummyCallToolResult("tg_call_ok"))

    factory_state: dict = {}

    @asynccontextmanager
    async def tg_transport_factory(server_name, server_cfg):
        async with anyio.create_task_group() as tg:
            factory_state["tg"] = tg
            yield session
        factory_state["exited_cleanly"] = True

    mgr = McpClientManager()
    mgr.configure_transport_factory(tg_transport_factory)

    discovered = asyncio.Event()
    called = asyncio.Event()
    call_result: dict = {}

    async def task_a_discover():
        await mgr.discover_server_tools("github", force_refresh=True)
        discovered.set()

    async def task_b_call():
        await discovered.wait()
        call_result["res"] = await mgr.call_mcp_tool("github", "search_repos", {"q": "x"})
        called.set()

    async def task_c_shutdown():
        await called.wait()
        await mgr.shutdown()

    try:
        with caplog.at_level(logging.WARNING):
            async with anyio.create_task_group() as outer:
                outer.start_soon(task_a_discover)
                outer.start_soon(task_b_call)
                outer.start_soon(task_c_shutdown)

        assert factory_state.get("exited_cleanly") is True
        assert "tg_call_ok" in call_result.get("res", "")
        assert len(mgr._sessions) == 0
        assert not any(
            "Attempted to exit cancel scope in a different task" in r.message for r in caplog.records
        )
    finally:
        await mgr.shutdown()
        mgr.reset_transport_factory()


@pytest.mark.anyio
async def test_da1_05_concurrent_caller_no_clobber_on_closed_entry():
    """DA1-05 positive: 2 concurrent call_mcp_tool tasks share entry_1; Caller 1 raises
    ConnectionError and marks entry_1.closed INSIDE call_lock before releasing it, then
    reconnects entry_2. Caller 2 observes entry_1.closed (never invokes op_fn on entry_1,
    never clobbers entry_2) and succeeds on entry_2."""
    _da405_server_config()

    session1 = MagicMock()
    session1.initialize = AsyncMock()
    c1_started = asyncio.Event()

    async def _caller1_op(name, args):
        c1_started.set()
        # Give caller 2 time to block on entry_1.call_lock while caller 1 holds it
        await asyncio.sleep(0.3)
        raise ConnectionError("broken pipe")

    session1.call_tool = AsyncMock(side_effect=_caller1_op)

    session2 = MagicMock()
    session2.initialize = AsyncMock()
    session2.call_tool = AsyncMock(return_value=DummyCallToolResult("ok_session2"))

    created: list = []

    @asynccontextmanager
    async def pool_factory(server_name, server_cfg):
        sess = session1 if not created else session2
        created.append(sess)
        yield sess

    mgr = McpClientManager()
    mgr.configure_transport_factory(pool_factory)
    results: dict = {}

    async def caller1():
        results["c1"] = await mgr.call_mcp_tool("github", "search_repos", {"q": "1"})

    async def caller2():
        await c1_started.wait()
        await asyncio.sleep(0.05)  # ensure caller 2 is queued on entry_1.call_lock
        results["c2"] = await mgr.call_mcp_tool("github", "search_repos", {"q": "2"})

    try:
        await asyncio.gather(caller1(), caller2())

        # entry_1 saw exactly ONE op_fn invocation (caller 1); caller 2 never fired on entry_1
        assert session1.call_tool.await_count == 1
        # Both callers ultimately succeeded on the reconnected entry_2
        assert results["c1"] == "ok_session2"
        assert results["c2"] == "ok_session2"
        assert session2.call_tool.await_count == 2
        assert len(created) == 2  # exactly one reconnect, entry_2 not clobbered
        assert len(mgr._sessions) == 1  # only entry_2 remains cached
    finally:
        await mgr.shutdown()
        mgr.reset_transport_factory()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object confinement test")
@pytest.mark.anyio
async def test_da1_05_windows_stdio_subprocess_is_in_job_and_terminates(tmp_path):
    """DA1-05 positive (Windows only): a real local Python stdio MCP server spawned via
    McpClientManager (no mock transport factory) reports IsProcessInJob(GetCurrentProcess())
    == True; after shutdown() from a different asyncio.Task the child PID terminates within 3s."""
    import ctypes
    import sys

    server_script = tmp_path / "job_probe_server.py"
    server_script.write_text(
        "\n".join([
            "import ctypes",
            "import json",
            "import os",
            "from mcp.server.mcpserver import MCPServer",
            "",
            "server = MCPServer('win_job_probe')",
            "",
            "@server.tool()",
            "def job_info() -> str:",
            "    in_job = False",
            "    try:",
            "        k32 = ctypes.windll.kernel32",
            "        # 64-bit handles must be passed as c_void_p, otherwise ctypes truncates them",
            "        k32.IsProcessInJob.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_bool)]",
            "        k32.GetCurrentProcess.restype = ctypes.c_void_p",
            "        res = ctypes.c_bool(False)",
            "        ok = k32.IsProcessInJob(k32.GetCurrentProcess(), None, ctypes.byref(res))",
            "        in_job = bool(ok and res.value)",
            "    except Exception:",
            "        in_job = False",
            "    return json.dumps({'pid': os.getpid(), 'in_job': in_job})",
            "",
            "if __name__ == '__main__':",
            "    server.run('stdio')",
            "",
        ]),
        encoding="utf-8",
    )

    set_mcp_servers({
        "win_job_probe": {
            "enabled": True,
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(server_script)],
            "timeout_seconds": 15.0,
        }
    }, save=False)

    mgr = McpClientManager()
    try:
        tools = await mgr.discover_server_tools("win_job_probe", force_refresh=True)
        assert any(t.raw_name == "job_info" for t in tools)

        res = await mgr.call_mcp_tool("win_job_probe", "job_info", {})
        data = json.loads(res)
        assert data["in_job"] is True
        child_pid = int(data["pid"])

        # Shutdown from a DIFFERENT asyncio.Task than the one that spawned the session
        shutdown_task = asyncio.create_task(mgr.shutdown())
        await asyncio.wait_for(shutdown_task, timeout=15.0)

        # The child process must terminate cleanly within 3 seconds
        import time

        k32 = ctypes.windll.kernel32
        # 64-bit handles must be passed as c_void_p, otherwise ctypes truncates them
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        deadline = time.monotonic() + 3.0
        terminated = False
        while time.monotonic() < deadline:
            handle = k32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, child_pid)
            if not handle:
                # Process object fully released -> terminated cleanly
                terminated = True
                break
            try:
                if k32.WaitForSingleObject(handle, 200) == 0:
                    exit_code = ctypes.c_ulong(0)
                    assert k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)) != 0
                    assert exit_code.value != 259  # 259 == STILL_ACTIVE
                    terminated = True
                    break
            finally:
                k32.CloseHandle(handle)
            await asyncio.sleep(0.05)
        assert terminated, f"child pid {child_pid} did not terminate within 3s"
    finally:
        await mgr.shutdown()


@pytest.mark.anyio
async def test_deep223_caller_cancelled_mid_initialize_cleans_up_owner_task():
    """Negative (DEEP-223 / T-2.2): cancelling the caller task while `await ready_fut` is
    still blocked in session.initialize() must propagate CancelledError, run the transport
    context manager's __aexit__ on the OWNER task (anyio cancel-scope affinity), finish the
    owner task, and leave zero 'mcp-session:*' tasks behind."""
    _da405_server_config()
    mgr = McpClientManager()

    init_started = asyncio.Event()
    never_set = asyncio.Event()
    aexit_task_names: list[str] = []
    owner_task_ref: list[asyncio.Task] = []

    session = MagicMock()

    async def _blocking_initialize():
        init_started.set()
        await never_set.wait()  # blocks until the owner task is cancelled
        return None

    session.initialize = _blocking_initialize

    @asynccontextmanager
    async def slow_transport_factory(server_name, server_cfg):
        # The factory is entered on the dedicated owner task, not the caller's.
        owner_task_ref.append(asyncio.current_task())
        try:
            yield session
        finally:
            aexit_task_names.append(asyncio.current_task().get_name())

    mgr.configure_transport_factory(slow_transport_factory)
    try:
        caller = asyncio.create_task(
            mgr.discover_server_tools("github", force_refresh=True), name="caller-deep223"
        )
        await asyncio.wait_for(init_started.wait(), timeout=5.0)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller

        # The owner task was cancelled and its AsyncExitStack unwound on the owner task itself
        assert owner_task_ref, "transport factory never entered"
        owner_task = owner_task_ref[0]
        assert owner_task.get_name() == "mcp-session:github"
        assert owner_task.done() is True
        assert aexit_task_names == ["mcp-session:github"]
        # Zero leaked mcp-session tasks and zero stale cached sessions
        remaining_mcp_tasks = [t for t in asyncio.all_tasks() if t.get_name().startswith("mcp-session:")]
        assert remaining_mcp_tasks == []
        assert len(mgr._sessions) == 0
    finally:
        await mgr.shutdown()
        mgr.reset_transport_factory()


@pytest.mark.anyio
async def test_deep223_subsequent_connect_after_cancelled_initialize_succeeds():
    """Positive (DEEP-223 / T-2.2): after a caller-cancelled connect attempt, a follow-up
    connect on the same server_name succeeds cleanly with no stale _sessions entries."""
    _da405_server_config()
    mgr = McpClientManager()

    init_started = asyncio.Event()
    never_set = asyncio.Event()

    blocked_session = MagicMock()

    async def _blocking_initialize():
        init_started.set()
        await never_set.wait()
        return None

    blocked_session.initialize = _blocking_initialize

    @asynccontextmanager
    async def slow_transport_factory(server_name, server_cfg):
        yield blocked_session

    mgr.configure_transport_factory(slow_transport_factory)
    caller = asyncio.create_task(mgr.discover_server_tools("github", force_refresh=True))
    await asyncio.wait_for(init_started.wait(), timeout=5.0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    assert len(mgr._sessions) == 0

    # Swap in a healthy transport and reconnect on the same server name
    ok_session = MagicMock()
    ok_session.initialize = AsyncMock()
    ok_session.list_tools = AsyncMock(return_value=MagicMock(tools=[]))

    @asynccontextmanager
    async def ok_transport_factory(server_name, server_cfg):
        yield ok_session

    try:
        mgr.configure_transport_factory(ok_transport_factory)
        tools = await mgr.discover_server_tools("github", force_refresh=True)
        assert tools == []
        assert ok_session.initialize.await_count == 1
        assert "github" in mgr._sessions
        assert len(mgr._sessions) == 1  # exactly one live entry, no stale duplicates
    finally:
        await mgr.shutdown()
        mgr.reset_transport_factory()


@pytest.mark.anyio
async def test_t34_mcp_teardown_timeout_consumes_late_owner_exception():
    """Plan 299 (T-3.4) / Plan 311 boundary: when a cancelled caller's owner-task teardown
    outlives the 5s bounded wait and THEN raises, the late exception must be consumed with
    zero loop exception-handler logs across Python 3.11–3.14 (neither 'Task exception was
    never retrieved' nor Python 3.14's 'exception in shielded future'). Verifies non-hollow
    delivery directly via the real owner_task's stored RuntimeError and orphaned-task tracking."""
    import gc
    import time
    from contextlib import asynccontextmanager

    from config_store.system_settings import set_mcp_servers
    from services.mcp.client_manager import get_mcp_client_manager

    server_name = "t34teardownsrv"
    set_mcp_servers(
        {
            server_name: {
                "enabled": True,
                "transport": "stdio",
                "command": "npx",
                "args": [],
                "timeout_seconds": 120.0,
            }
        },
        save=False,
    )

    teardown_finished = asyncio.Event()

    @asynccontextmanager
    async def slow_teardown_transport(srv_name, srv_cfg):
        session = MagicMock()

        async def _hang_initialize():
            await asyncio.sleep(3600.0)  # never ready -> caller waits on ready_fut

        session.initialize = _hang_initialize
        try:
            yield session
        finally:
            # Teardown outlives the 5s bounded wait, then raises late.
            await asyncio.sleep(6.0)
            teardown_finished.set()
            raise RuntimeError("late teardown boom")

    mgr = get_mcp_client_manager()
    mgr.configure_transport_factory(slow_teardown_transport)

    loop = asyncio.get_running_loop()
    captured: list[str] = []
    prev_handler = loop.get_exception_handler()

    def _capture_handler(lop, context):
        captured.append(str(context.get("message", "")))

    loop.set_exception_handler(_capture_handler)
    try:
        start = time.monotonic()
        caller = asyncio.create_task(mgr.discover_server_tools(server_name))
        await asyncio.sleep(0.3)  # owner task spawned; initialize() hanging

        matching = [t for t in asyncio.all_tasks() if t.get_name() == f"mcp-session:{server_name}"]
        assert len(matching) == 1
        owner_task = matching[0]
        assert not owner_task.done()

        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller  # bounded by the 5s wait, then re-raised
        elapsed = time.monotonic() - start
        assert 4.0 < elapsed < 5.5  # the wait respected its 5s bound
        assert not owner_task.done()  # teardown continues unwinding undisturbed
        assert owner_task in mgr._orphaned_owner_tasks

        # The owner teardown finishes ~1s after the 5s timeout and raises late.
        deadline = time.monotonic() + 15.0
        while not teardown_finished.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert teardown_finished.is_set()  # the late teardown really ran and raised
        await asyncio.sleep(0.3)  # let the owner task complete + done-callbacks fire
        gc.collect()
        await asyncio.sleep(0.1)

        # Non-hollow: the late exception really fired on the real owner task and tracking cleared.
        assert owner_task.done()
        assert not owner_task.cancelled()
        exc = owner_task.exception()
        assert isinstance(exc, RuntimeError) and "late teardown boom" in str(exc)
        assert owner_task not in mgr._orphaned_owner_tasks
        # Zero loop exception-handler logs across Python 3.11–3.14 (neither
        # 'Task exception was never retrieved' nor 'exception in shielded future').
        assert captured == []
    finally:
        loop.set_exception_handler(prev_handler)
        mgr.reset_transport_factory()


@pytest.mark.anyio
async def test_mcp_fast_teardown_exception_consumed_within_timeout():
    """Plan 311 fast-path boundary: when a cancelled caller's owner-task teardown raises
    within the 5s asyncio.wait bound, the exception is retrieved and suppressed cleanly
    with zero 'Task exception was never retrieved' warnings and no orphaned-task entry."""
    import gc
    import time
    from contextlib import asynccontextmanager

    from config_store.system_settings import set_mcp_servers
    from services.mcp.client_manager import get_mcp_client_manager

    server_name = "p311fastteardownsrv"
    set_mcp_servers(
        {
            server_name: {
                "enabled": True,
                "transport": "stdio",
                "command": "npx",
                "args": [],
                "timeout_seconds": 120.0,
            }
        },
        save=False,
    )

    @asynccontextmanager
    async def fast_teardown_transport(srv_name, srv_cfg):
        session = MagicMock()

        async def _hang_initialize():
            await asyncio.sleep(3600.0)

        session.initialize = _hang_initialize
        try:
            yield session
        finally:
            await asyncio.sleep(0.1)
            raise RuntimeError("fast teardown boom")

    mgr = get_mcp_client_manager()
    mgr.configure_transport_factory(fast_teardown_transport)

    loop = asyncio.get_running_loop()
    captured: list[str] = []
    prev_handler = loop.get_exception_handler()

    def _capture_handler(lop, context):
        captured.append(str(context.get("message", "")))

    loop.set_exception_handler(_capture_handler)
    try:
        start = time.monotonic()
        caller = asyncio.create_task(mgr.discover_server_tools(server_name))
        await asyncio.sleep(0.3)

        matching = [t for t in asyncio.all_tasks() if t.get_name() == f"mcp-session:{server_name}"]
        assert len(matching) == 1
        owner_task = matching[0]
        assert not owner_task.done()

        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        elapsed = time.monotonic() - start
        assert elapsed < 2.0

        await asyncio.sleep(0.1)
        gc.collect()
        await asyncio.sleep(0.1)

        assert owner_task.done()
        assert not owner_task.cancelled()
        exc = owner_task.exception()
        assert isinstance(exc, RuntimeError) and "fast teardown boom" in str(exc)
        assert owner_task not in mgr._orphaned_owner_tasks
        assert captured == []
    finally:
        loop.set_exception_handler(prev_handler)
        mgr.reset_transport_factory()


@pytest.mark.anyio
async def test_plan307_streamable_http_unpacks_mcp2_two_tuple_transport_streams():
    """Positive (Plan 307 Phase 4): the streamable_http branch must enter the mcp>=2.0
    streamable_http_client context as the 2-tuple TransportStreams (read_stream, write_stream)
    and initialize ClientSession(read_stream, write_stream) without ValueError.

    Uses the manager's DI hooks only (zero monkeypatch): a permissive SSRF validator override
    plus a streamable_http client factory override backed by the MCP SDK's own in-memory
    client/server transport, so a real initialize handshake completes fully offline.
    """
    from mcp.client._memory import InMemoryTransport
    from mcp.server import Server

    server = Server("izvor-plan307-test", version="1.0.0")
    transport = InMemoryTransport(server)
    factory_calls: list[tuple[str, object]] = []

    @asynccontextmanager
    async def fake_streamable_http_client(url, *, http_client=None):
        factory_calls.append((url, http_client))
        async with transport as streams:
            # mcp>=2.0 yields TransportStreams = (read_stream, write_stream) — exactly 2 items;
            # the legacy 3-tuple unpack raised ValueError here on every connection.
            assert len(streams) == 2
            yield streams

    configure_url_security_validator(lambda url: (True, url, None, "93.184.216.34"))
    mgr = McpClientManager()
    mgr.configure_streamable_http_client_factory(fake_streamable_http_client)
    try:
        cfg = McpServerConfig(
            enabled=True,
            transport="streamable_http",
            url="https://mcp.example.com/mcp",
            timeout_seconds=5.0,
        )
        async with mgr._create_client_session("plan307_srv", cfg) as session:
            init_result = await session.initialize()
            assert init_result.server_info.name == "izvor-plan307-test"

        # Non-hollow: the factory was invoked exactly once with the SSRF-validated URL and
        # the pinned httpx2 client the manager built for the transport.
        assert len(factory_calls) == 1
        called_url, called_http_client = factory_calls[0]
        assert called_url == "https://mcp.example.com/mcp"
        assert called_http_client is not None
    finally:
        mgr.reset_transport_factory()
        reset_url_security_validator()


@pytest.mark.anyio
async def test_plan307_streamable_http_missing_url_raises_valueerror():
    """Negative (Plan 307 Phase 4): streamable_http transport with a missing/empty url must
    raise ValueError cleanly from the transport branch's own guard, before any HTTP client
    is built or any network I/O is attempted.

    A permissive SSRF validator override is DI'd so the branch guard itself is exercised
    deterministically offline (the real validator also fails closed on an empty URL, raising
    ValueError earlier during SSRF validation).
    """
    configure_url_security_validator(lambda url: (True, url, None, "93.184.216.34"))
    mgr = McpClientManager()
    try:
        cfg = McpServerConfig(enabled=True, transport="streamable_http", url="")
        with pytest.raises(ValueError, match="no 'url' configured"):
            async with mgr._create_client_session("plan307_srv", cfg):
                pass
    finally:
        reset_url_security_validator()

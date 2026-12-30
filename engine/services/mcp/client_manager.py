"""
Model Context Protocol (MCP) Client Manager.

Manages external MCP server connections (stdio, SSE), tool discovery caches,
and tool execution with timeout bounds and failure isolation.

Sessions are hosted in dedicated owner tasks so that anyio cancel-scope teardown
(AsyncExitStack.__aexit__) runs on the exact same asyncio.Task that entered it,
eliminating "Attempted to exit cancel scope in a different task" errors and
allowing the MCP SDK (mcp>=2.0.0) to cleanly terminate Windows Job Object /
POSIX process-group children.
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import ipaddress
import json
import logging
from typing import Any, AsyncGenerator, Callable

import anyio
from httpcore2._backends.auto import AutoBackend as _Httpx2AutoBackend
import httpx2
from mcp import ClientSession, MCPError, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.sse import sse_client
from mcp.types import CONNECTION_CLOSED, REQUEST_TIMEOUT

from config_store.system_settings import McpServerConfig, get_mcp_server_config, get_mcp_servers
from services.mcp.schema_translator import (
    clear_mcp_tool_name_registry,
    is_mcp_tool_destructive,
    parse_mcp_tool_name,
    translate_mcp_tool_to_litellm_schema,
)
from services.mcp.windows_process import build_safe_stdio_env

logger = logging.getLogger(__name__)

# DA-405: only genuine transport failures are transient. RuntimeError is deliberately
# excluded — it is the usual shape of tool-result-processing errors, and retrying those
# would re-execute non-idempotent tools (double issue creation, double posting, ...).
_TRANSIENT_MCP_ERRORS = (
    OSError,
    ConnectionError,
    anyio.BrokenResourceError,
    anyio.ClosedResourceError,
)

# DI hook (DEEP-326 / T-3.7): tests may override the SSRF URL validator to observe off-loop
# execution without monkeypatching the real services.web_tools.validate_url_security.
_url_security_validator: Callable[[str], tuple[bool, str, str | None, str | None]] | None = None


def configure_url_security_validator(
    fn: Callable[[str], tuple[bool, str, str | None, str | None]] | None,
) -> None:
    """Overrides the SSRF URL validator used by _create_client_session (tests only)."""
    global _url_security_validator
    _url_security_validator = fn


def reset_url_security_validator() -> None:
    """Resets the SSRF URL validator override back to the real implementation."""
    global _url_security_validator
    _url_security_validator = None


class _PinnedIPBackendHttpx2(_Httpx2AutoBackend):
    """Routes httpcore2 TCP connections directly to a pre-validated IP (anti-DNS-rebinding)."""

    def __init__(self, pinned_ip: str):
        super().__init__()
        # DEEP-326 (T-3.7): fail closed — the pinned IP must be a parseable, non-blocked address
        # (mirrors services.web_tools.PinnedIPBackend), never an empty/garbage string.
        from services.web_tools import is_ip_blocked

        if not isinstance(pinned_ip, str) or not pinned_ip.strip():
            raise ValueError("_PinnedIPBackendHttpx2 requires a non-empty pinned IP address string.")
        try:
            ip_obj = ipaddress.ip_address(pinned_ip.strip())
        except ValueError:
            raise ValueError(f"_PinnedIPBackendHttpx2 received invalid IP address: '{pinned_ip}'.") from None
        if is_ip_blocked(ip_obj):
            raise ValueError(f"_PinnedIPBackendHttpx2 refuses blocked/non-global IP address: '{ip_obj}'.")
        self._pinned_ip = str(ip_obj)

    async def connect_tcp(self, host: str, port: int, *args: Any, **kwargs: Any) -> Any:
        return await super().connect_tcp(self._pinned_ip, port, *args, **kwargs)


class _PinnedIPTransportHttpx2(httpx2.AsyncHTTPTransport):
    """httpx2 AsyncHTTPTransport bound to _PinnedIPBackendHttpx2 (matches mcp SDK's httpx2 contract)."""

    def __init__(self, pinned_ip: str, **kwargs: Any):
        super().__init__(**kwargs)
        if not (hasattr(self, "_pool") and hasattr(self._pool, "_network_backend")):
            raise RuntimeError(
                "_PinnedIPTransportHttpx2 cannot bind _PinnedIPBackendHttpx2: httpx2 AsyncHTTPTransport "
                "internal _pool._network_backend attribute is missing. Refusing to proceed without IP pinning."
            )
        self._pool._network_backend = _PinnedIPBackendHttpx2(pinned_ip)


def _build_pinned_mcp_http_client(
    pinned_ip: str | None,
    *,
    headers: dict[str, Any] | None = None,
    timeout: Any = None,
    auth: Any = None,
) -> httpx2.AsyncClient:
    """Builds an httpx2.AsyncClient pinned to the validated IP (for mcp sse / streamable_http)."""
    # DEEP-326 (T-3.7): fail closed — a pinned IP is mandatory; never fall back to an unpinned client.
    if not pinned_ip or not str(pinned_ip).strip():
        raise ValueError("pinned_ip is required for MCP HTTP client")
    transport = _PinnedIPTransportHttpx2(str(pinned_ip).strip())
    kwargs: dict[str, Any] = {"follow_redirects": False, "transport": transport}
    if headers is not None:
        kwargs["headers"] = headers
    if timeout is not None:
        kwargs["timeout"] = timeout
    if auth is not None:
        kwargs["auth"] = auth
    return httpx2.AsyncClient(**kwargs)


@dataclass
class _ManagedServerSession:
    """Tracks an active persistent MCP ClientSession hosted in a dedicated owner task."""

    server_name: str
    config_signature: tuple[Any, ...]
    session: Any
    call_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    owner_task: asyncio.Task[None] | None = None
    loop: asyncio.AbstractEventLoop | None = None
    closed: bool = False


@dataclass
class McpDiscoveredTool:
    """Represents an external MCP tool discovered from a server."""

    server_name: str
    raw_name: str
    namespaced_name: str
    description: str
    input_schema: dict[str, Any]
    litellm_schema: dict[str, Any]
    is_mutating: bool = False


async def _close_entry(entry: _ManagedServerSession) -> None:
    """Signals the owner task to stop and awaits it with a bounded timeout."""
    entry.closed = True
    entry.stop_event.set()
    if entry.owner_task is not None:
        try:
            await asyncio.wait_for(entry.owner_task, timeout=5.0)
        except asyncio.TimeoutError:
            entry.owner_task.cancel()
            try:
                await entry.owner_task
            except asyncio.CancelledError:
                pass
            except Exception as cancel_exc:  # noqa: BLE001
                logger.debug(f"[MCP_CLIENT] Owner task cancel error for '{entry.server_name}': {cancel_exc}")
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[MCP_CLIENT] Ignoring owner task error for '{entry.server_name}': {exc}")


class McpClientManager:
    """
    Central client manager for connecting to external MCP servers,
    discovering their tools, caching tool metadata, and executing tool calls.
    """

    def __init__(self) -> None:
        self._discovered_tools: dict[str, list[McpDiscoveredTool]] = {}
        self._mutating_tools: set[str] = set()
        self._custom_transport_factory: Callable[[str, McpServerConfig], Any] | None = None
        self._streamable_http_client_factory: Callable[..., Any] | None = None
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._sessions: dict[str, _ManagedServerSession] = {}
        self._server_connect_locks: dict[str, tuple[asyncio.AbstractEventLoop | None, asyncio.Lock]] = {}
        self._orphaned_owner_tasks: set[asyncio.Task[Any]] = set()

    @property
    def _async_lock(self) -> asyncio.Lock:
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if self._lock is None or (running_loop is not None and self._lock_loop is not running_loop):
            self._lock = asyncio.Lock()
            self._lock_loop = running_loop
            self._server_connect_locks.clear()
        return self._lock

    def _get_server_connect_lock(self, server_name: str) -> asyncio.Lock:
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        lock_entry = self._server_connect_locks.get(server_name)
        if lock_entry is None or (running_loop is not None and lock_entry[0] is not running_loop):
            new_lock = asyncio.Lock()
            self._server_connect_locks[server_name] = (running_loop, new_lock)
            return new_lock
        return lock_entry[1]

    def configure_transport_factory(
        self,
        factory_fn: Callable[[str, McpServerConfig], Any] | None,
    ) -> None:
        """Dependency injection hook for testing without real subprocesses or network."""
        self._custom_transport_factory = factory_fn

    def configure_streamable_http_client_factory(
        self,
        factory_fn: Callable[..., Any] | None,
    ) -> None:
        """DI hook (Plan 307 Phase 4): tests may override the mcp>=2.0 streamable_http
        transport client factory to verify the 2-tuple TransportStreams unpacking
        contract without network access. Pass None to restore the real SDK client."""
        self._streamable_http_client_factory = factory_fn

    def reset_transport_factory(self) -> None:
        """Resets the custom transport factory and clears sessions and discovery caches."""
        self._custom_transport_factory = None
        self._streamable_http_client_factory = None
        # Best-effort cleanup of owner tasks so tests never leak pending MCP session owners.
        for entry in list(self._sessions.values()):
            entry.closed = True
            entry.stop_event.set()
            if entry.owner_task is not None and not entry.owner_task.done():
                entry.owner_task.cancel()
        for orphan in list(self._orphaned_owner_tasks):
            if not orphan.done():
                orphan.cancel()
        self._orphaned_owner_tasks.clear()
        self._sessions.clear()
        self._server_connect_locks.clear()
        self._discovered_tools.clear()
        self._mutating_tools.clear()
        clear_mcp_tool_name_registry()
        self._lock = None
        self._lock_loop = None

    @staticmethod
    def _compute_config_signature(server_cfg: McpServerConfig) -> tuple[Any, ...]:
        payload = server_cfg.model_dump() if hasattr(server_cfg, "model_dump") else str(server_cfg)
        return tuple(sorted(payload.items())) if isinstance(payload, dict) else (str(payload),)

    @asynccontextmanager
    async def _create_client_session(
        self,
        server_name: str,
        server_cfg: McpServerConfig,
    ) -> AsyncGenerator[ClientSession, None]:
        """Creates an initialized ClientSession connected via stdio, sse, streamable_http, or mock factory."""
        if self._custom_transport_factory is not None:
            async with self._custom_transport_factory(server_name, server_cfg) as session_or_streams:
                if isinstance(session_or_streams, (tuple, list)):
                    read_stream, write_stream = session_or_streams[0], session_or_streams[1]
                    async with ClientSession(read_stream, write_stream) as session:
                        yield session
                else:
                    yield session_or_streams
            return

        transport_type = (server_cfg.transport or "stdio").lower()

        # DA-306: MCP server URLs are untrusted config — SSRF-validate them and pin the
        # resolved IP for the HTTP transports so DNS rebinding cannot redirect the
        # connection to a private address after validation.
        target_url = server_cfg.url
        pinned_ip: str | None = None
        if transport_type in ("sse", "streamable_http"):
            from services.web_tools import validate_url_security

            validator = _url_security_validator or validate_url_security
            # DEEP-326 (T-3.7): offload the blocking DNS/socket validation off the event loop.
            is_safe, cleaned_url, reason, resolved_ip = await asyncio.to_thread(
                validator, server_cfg.url or ""
            )
            # Fail closed when validation passed but no IP could be pinned.
            if not is_safe or not resolved_ip:
                logger.error(f"[MCP_CLIENT] Rejecting MCP server '{server_name}' URL: {reason or 'no resolved IP'}")
                raise ValueError(
                    f"MCP server '{server_name}' URL failed SSRF validation: {reason or 'no resolved IP'}"
                )
            target_url = cleaned_url
            pinned_ip = resolved_ip

        def _pinned_httpx_client(
            headers: dict[str, Any] | None = None,
            timeout: Any = None,
            auth: Any = None,
        ) -> Any:
            """Builds an httpx2 client pinned to the validated IP (no redirect following)."""
            return _build_pinned_mcp_http_client(
                pinned_ip,
                headers=headers,
                timeout=timeout,
                auth=auth,
            )

        if transport_type == "stdio":
            safe_env = build_safe_stdio_env(server_cfg.env)
            server_params = StdioServerParameters(
                command=server_cfg.command,
                args=list(server_cfg.args),
                env=safe_env,
                cwd=server_cfg.cwd,
            )
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    yield session

        elif transport_type == "sse":
            if not server_cfg.url:
                raise ValueError(f"MCP server '{server_name}' has transport 'sse' but no 'url' configured")
            async with sse_client(
                url=target_url,
                headers=dict(server_cfg.headers) if server_cfg.headers else None,
                timeout=server_cfg.timeout_seconds,
                httpx_client_factory=_pinned_httpx_client,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    yield session

        elif transport_type == "streamable_http":
            if not server_cfg.url:
                raise ValueError(
                    f"MCP server '{server_name}' has transport 'streamable_http' but no 'url' configured"
                )
            from mcp.client.streamable_http import streamable_http_client

            # mcp>=2.0.0's streamable_http_client yields the 2-tuple TransportStreams
            # (read_stream, write_stream) — NOT the legacy 3-tuple with a session-id
            # getter; unpacking 3 values here raised ValueError on every connection.
            streamable_http_factory: Callable[..., Any] = (
                self._streamable_http_client_factory or streamable_http_client
            )
            http_headers = dict(server_cfg.headers) if server_cfg.headers else None
            http_timeout = httpx2.Timeout(server_cfg.timeout_seconds or 30.0, read=300.0)
            async with _pinned_httpx_client(headers=http_headers, timeout=http_timeout) as http_client:
                async with streamable_http_factory(target_url, http_client=http_client) as (
                    read_stream,
                    write_stream,
                ):
                    async with ClientSession(read_stream, write_stream) as session:
                        yield session

        else:
            raise ValueError(f"Unsupported MCP transport '{transport_type}' for server '{server_name}'")

    async def _spawn_session_owner(
        self,
        server_name: str,
        server_cfg: McpServerConfig,
        sig: tuple[Any, ...],
    ) -> _ManagedServerSession:
        """
        Spawns a dedicated owner task that enters the AsyncExitStack and ClientSession,
        publishes the session via a ready future, then waits on stop_event.
        This guarantees anyio cancel-scope teardown runs on the same Task that entered it.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        ready_fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        stop_event = asyncio.Event()

        async def _session_owner_loop() -> None:
            from contextlib import AsyncExitStack

            async with AsyncExitStack() as stack:
                try:
                    session = await stack.enter_async_context(
                        self._create_client_session(server_name, server_cfg)
                    )
                    timeout_sec = server_cfg.timeout_seconds or 30.0
                    await asyncio.wait_for(session.initialize(), timeout=timeout_sec)
                    if not ready_fut.done():
                        ready_fut.set_result(session)
                except BaseException as exc:
                    if not ready_fut.done():
                        ready_fut.set_exception(exc)
                    raise
                await stop_event.wait()

        owner_task = asyncio.get_running_loop().create_task(
            _session_owner_loop(), name=f"mcp-session:{server_name}"
        )
        try:
            session = await ready_fut
        except BaseException:
            # DEEP-223 (T-2.2): the caller was cancelled (or failed) while the owner task was
            # still initializing. Signal the stop event and cancel the owner task so the
            # AsyncExitStack unwinds on the owner task's own context (preserving anyio
            # cancel-scope affinity), tearing down the child MCP subprocess / socket instead
            # of leaking a task blocked forever on stop_event.wait().
            stop_event.set()
            if not owner_task.done():
                owner_task.cancel()
            if ready_fut.done() and not ready_fut.cancelled():
                # Mark a concurrently-set exception as retrieved to avoid
                # "Future exception was never retrieved" warnings on the orphaned future.
                ready_fut.exception()
            def _consume_orphaned_owner(task: asyncio.Task[Any]) -> None:
                self._orphaned_owner_tasks.discard(task)
                if not task.cancelled():
                    task.exception()

            try:
                # Bounded wait without shield(): asyncio.wait() never cancels owner_task on
                # timeout or caller re-cancellation, and avoids Python 3.14's spurious
                # "exception in shielded future" loop-handler log on abandoned shields.
                done, _pending = await asyncio.wait({owner_task}, timeout=5.0)
                if owner_task in done and not owner_task.cancelled():
                    exc = owner_task.exception()
                    if exc is not None:
                        logger.debug(
                            f"[MCP_CLIENT] Owner task teardown after caller cancellation for '{server_name}' "
                            f"completed with a suppressed error: {exc}"
                        )
            except asyncio.CancelledError:
                logger.debug(
                    f"[MCP_CLIENT] Owner task teardown wait after caller cancellation for '{server_name}' "
                    "was interrupted by another cancellation."
                )
            if not owner_task.done():
                # Plan 299 (T-3.4) / Plan 311: teardown outlived the 5s wait — retain a strong
                # reference until completion and consume any late exception so asyncio never
                # logs "Task exception was never retrieved" across Python 3.11–3.14.
                self._orphaned_owner_tasks.add(owner_task)
                owner_task.add_done_callback(_consume_orphaned_owner)
            elif not owner_task.cancelled():
                owner_task.exception()
            raise
        return _ManagedServerSession(
            server_name=server_name,
            config_signature=sig,
            session=session,
            stop_event=stop_event,
            owner_task=owner_task,
            loop=loop,
        )

    async def _close_server_session(
        self,
        server_name: str,
        *,
        expected_entry: _ManagedServerSession | None = None,
    ) -> None:
        """Closes and removes the cached session for server_name, identity-safe against newer sessions."""
        connect_lock = self._get_server_connect_lock(server_name)
        async with connect_lock:
            current = self._sessions.get(server_name)
            if current is None or (expected_entry is not None and current is not expected_entry):
                return
            self._sessions.pop(server_name, None)
            current.closed = True
        await _close_entry(current)

    async def _get_or_connect_session(
        self,
        server_name: str,
        server_cfg: McpServerConfig,
    ) -> _ManagedServerSession:
        """Returns a live cached initialized session for server_name, or opens & initializes one."""
        sig = self._compute_config_signature(server_cfg)
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        connect_lock = self._get_server_connect_lock(server_name)
        async with connect_lock:
            existing = self._sessions.get(server_name)
            if existing is not None and existing.config_signature == sig and existing.loop is running_loop and not existing.closed:
                return existing

            if existing is not None:
                self._sessions.pop(server_name, None)
                existing.closed = True
                await _close_entry(existing)

            entry = await self._spawn_session_owner(server_name, server_cfg, sig)
            self._sessions[server_name] = entry
            return entry

    async def _run_on_managed_session(
        self,
        server_name: str,
        server_cfg: McpServerConfig,
        op_fn: Callable[[Any], Any],
        timeout_sec: float,
    ) -> Any:
        """Executes op_fn on a managed session, reconnecting once on transient transport errors."""
        transient_failures = 0
        while True:
            entry = await self._get_or_connect_session(server_name, server_cfg)
            should_close = False
            try:
                async with entry.call_lock:
                    if entry.closed:
                        # A concurrent caller already marked this session dead while we were
                        # waiting on the lock: loop around to acquire the freshly reconnected
                        # session WITHOUT burning a transient-failure retry attempt.
                        continue
                    try:
                        # DA-405: op_fn both performs the RPC and processes the result. Only
                        # transport-layer errors (_TRANSIENT_MCP_ERRORS) may trigger a reconnect
                        # + re-execution; anything else raised here (protocol MCPError, or
                        # result-processing RuntimeError/ValueError/...) propagates immediately
                        # so call_mcp_tool can return it as error JSON — the tool is never
                        # re-executed.
                        return await asyncio.wait_for(op_fn(entry.session), timeout=timeout_sec)
                    except asyncio.TimeoutError:
                        # Mark closed INSIDE the lock so a concurrent caller waking up on
                        # call_lock observes entry.closed before the lock is released.
                        entry.closed = True
                        should_close = True
                        raise
                    except MCPError as exc:
                        # DA-405 / DAR-02: never retry an MCPError (call may have reached the server),
                        # but evict the cached persistent session if the SDK signaled a dead transport
                        # (CONNECTION_CLOSED / REQUEST_TIMEOUT) so subsequent calls are not poisoned.
                        err_code = getattr(exc, "code", None)
                        if err_code is None:
                            err_code = getattr(getattr(exc, "error", None), "code", None)
                        if err_code in (CONNECTION_CLOSED, REQUEST_TIMEOUT):
                            logger.warning(
                                f"[MCP_CLIENT] Transport-level MCPError (code={err_code}) on '{server_name}'; "
                                "evicting dead session (no retry)."
                            )
                            entry.closed = True
                            should_close = True
                        else:
                            logger.warning(
                                f"[MCP_CLIENT] MCP protocol error on '{server_name}' (no retry, tool not re-executed): {exc}"
                            )
                        raise
                    except _TRANSIENT_MCP_ERRORS as exc:
                        logger.warning(
                            f"[MCP_CLIENT] Transient connection error on '{server_name}' "
                            f"(failure {transient_failures + 1}): {exc}"
                        )
                        entry.closed = True
                        should_close = True
                        transient_failures += 1
                        if transient_failures >= 2:
                            raise
            finally:
                if should_close:
                    # Close OUTSIDE entry.call_lock so teardown never blocks lock holders.
                    await self._close_server_session(server_name, expected_entry=entry)

    async def discover_server_tools(
        self,
        server_name: str,
        force_refresh: bool = False,
    ) -> list[McpDiscoveredTool]:
        """
        Connects to server_name (or reuses its persistent session), runs session.list_tools(),
        translates schemas, and caches the discovered McpDiscoveredTool entries.
        """
        async with self._async_lock:
            if not force_refresh and server_name in self._discovered_tools:
                return list(self._discovered_tools[server_name])

            server_cfg = get_mcp_server_config(server_name)
            if not server_cfg:
                logger.warning(f"[MCP_CLIENT] Cannot discover tools: server '{server_name}' is not configured")
                return []
            if not server_cfg.enabled:
                logger.info(f"[MCP_CLIENT] Server '{server_name}' is disabled; skipping discovery")
                return []

            timeout_sec = server_cfg.timeout_seconds or 30.0
            try:
                async def _do_discovery(session: Any) -> list[McpDiscoveredTool]:
                    list_result = await session.list_tools()
                    raw_tools = getattr(list_result, "tools", []) or []

                    discovered: list[McpDiscoveredTool] = []
                    for tool in raw_tools:
                        raw_name_value = getattr(tool, "name", None) or (tool.get("name") if isinstance(tool, dict) else "unknown")
                        raw_name = raw_name_value if isinstance(raw_name_value, str) else "unknown"
                        description = getattr(tool, "description", None) or (tool.get("description") if isinstance(tool, dict) else "")
                        input_schema = getattr(tool, "inputSchema", None) or (tool.get("inputSchema") if isinstance(tool, dict) else {})
                        annotations = getattr(tool, "annotations", None) or (tool.get("annotations") if isinstance(tool, dict) else None)

                        litellm_schema = translate_mcp_tool_to_litellm_schema(server_name, tool)
                        namespaced_name = litellm_schema["function"]["name"]
                        is_mutating = is_mcp_tool_destructive(server_cfg, raw_name, annotations)

                        model_dump_fn = getattr(input_schema, "model_dump", None)
                        if callable(model_dump_fn):
                            schema_dict: dict[str, Any] = model_dump_fn()
                        elif isinstance(input_schema, dict):
                            schema_dict = dict(input_schema)
                        else:
                            schema_dict = {}

                        discovered.append(
                            McpDiscoveredTool(
                                server_name=server_name,
                                raw_name=raw_name,
                                namespaced_name=namespaced_name,
                                description=description or "",
                                input_schema=schema_dict,
                                litellm_schema=litellm_schema,
                                is_mutating=is_mutating,
                            )
                        )
                    return discovered

                tools = await self._run_on_managed_session(server_name, server_cfg, _do_discovery, timeout_sec)
                for tool in tools:
                    if tool.is_mutating:
                        self._mutating_tools.add(tool.namespaced_name)
                self._discovered_tools[server_name] = tools
                logger.info(f"[MCP_CLIENT] Discovered {len(tools)} tools from server '{server_name}'")
                return list(tools)

            except Exception as e:  # noqa: BLE001
                logger.error(f"[MCP_CLIENT] Tool discovery failed for server '{server_name}': {e}")
                return []

    async def discover_all_enabled_servers(self) -> dict[str, list[McpDiscoveredTool]]:
        """
        Discovers tools across all enabled MCP servers defined in system_settings.json.
        Isolates errors per server.
        """
        all_servers = get_mcp_servers()
        results: dict[str, list[McpDiscoveredTool]] = {}
        for server_name, server_cfg in all_servers.items():
            if not server_cfg.enabled:
                continue
            try:
                tools = await self.discover_server_tools(server_name)
                results[server_name] = tools
            except Exception as e:  # noqa: BLE001
                logger.error(f"[MCP_CLIENT] Error during batch discovery for '{server_name}': {e}")
                results[server_name] = []
        return results

    def get_cached_tools_for_server(
        self,
        server_name: str,
        allowed_raw_names: list[str] | None = None,
    ) -> list[McpDiscoveredTool]:
        """
        Returns cached McpDiscoveredTool entries for server_name.
        If allowed_raw_names is specified (and not empty / contains '*'),
        filters tools to only those whose raw_name is in allowed_raw_names.
        """
        cached = self._discovered_tools.get(server_name, [])
        if not allowed_raw_names or "*" in allowed_raw_names:
            return list(cached)

        allowed_set = set(allowed_raw_names)
        return [t for t in cached if t.raw_name in allowed_set]

    def is_tool_mutating(self, namespaced_tool_name: str) -> bool:
        """
        Checks if a namespaced MCP tool is mutating/destructive, requiring HITL approval.
        """
        if namespaced_tool_name in self._mutating_tools:
            return True

        for tools in self._discovered_tools.values():
            for tool in tools:
                if tool.namespaced_name == namespaced_tool_name:
                    return bool(tool.is_mutating)

        parsed = parse_mcp_tool_name(namespaced_tool_name)
        if not parsed:
            return False

        server_name, raw_name = parsed
        server_cfg = get_mcp_server_config(server_name)
        if server_cfg and (raw_name in server_cfg.mutating_tools or "*" in server_cfg.mutating_tools):
            return True

        return False

    async def call_mcp_tool(
        self,
        server_name: str,
        raw_tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> str:
        """
        Invokes raw_tool_name on server_name using a persistent initialized session with
        automatic single reconnect on transient transport failures.
        """
        server_cfg = get_mcp_server_config(server_name)
        if not server_cfg:
            return json.dumps({
                "server": server_name,
                "tool": raw_tool_name,
                "isError": True,
                "error": f"MCP server '{server_name}' is not configured",
            })
        if not server_cfg.enabled:
            return json.dumps({
                "server": server_name,
                "tool": raw_tool_name,
                "isError": True,
                "error": f"MCP server '{server_name}' is disabled",
            })

        timeout_sec = server_cfg.timeout_seconds or 30.0

        async def _invoke(session: Any) -> Any:
            return await session.call_tool(raw_tool_name, arguments or {})

        try:
            call_res = await self._run_on_managed_session(server_name, server_cfg, _invoke, timeout_sec)

            is_error = getattr(call_res, "isError", False)
            content_items = getattr(call_res, "content", []) or []

            text_blocks: list[str] = []
            for item in content_items:
                if hasattr(item, "text"):
                    text_blocks.append(str(item.text))
                elif isinstance(item, dict) and "text" in item:
                    text_blocks.append(str(item["text"]))
                else:
                    text_blocks.append(str(item))

            output_text = "\n".join(text_blocks).strip()
            if is_error:
                return json.dumps({
                    "server": server_name,
                    "tool": raw_tool_name,
                    "isError": True,
                    "error": output_text or "MCP Tool reported failure",
                })

            return output_text if output_text else json.dumps({
                "server": server_name,
                "tool": raw_tool_name,
                "status": "success",
            })
        except asyncio.TimeoutError:
            logger.error(f"[MCP_CLIENT] Call to {server_name}.{raw_tool_name} timed out after {timeout_sec}s")
            return json.dumps({
                "server": server_name,
                "tool": raw_tool_name,
                "isError": True,
                "error": f"Tool execution timed out after {timeout_sec}s",
            })
        except Exception as e:  # noqa: BLE001
            logger.error(f"[MCP_CLIENT] Error invoking {server_name}.{raw_tool_name}: {e}")
            return json.dumps({
                "server": server_name,
                "tool": raw_tool_name,
                "isError": True,
                "error": f"Tool execution failed: {e}",
            })

    async def shutdown(self) -> None:
        """Cleanly closes all managed sessions and cached state."""
        for server_name in list(self._sessions.keys()):
            await self._close_server_session(server_name)
        for orphan in list(self._orphaned_owner_tasks):
            if not orphan.done():
                orphan.cancel()
        self._orphaned_owner_tasks.clear()
        self._server_connect_locks.clear()
        self._discovered_tools.clear()
        self._mutating_tools.clear()
        clear_mcp_tool_name_registry()
        self._lock = None
        self._lock_loop = None
        logger.info("[MCP_CLIENT] MCP client manager shut down cleanly.")


# Global singleton instance
mcp_client_manager: McpClientManager = McpClientManager()


def get_mcp_client_manager() -> McpClientManager:
    """Returns the singleton McpClientManager instance."""
    return mcp_client_manager

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
import logging
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class SkillDefinitionProtocol(Protocol):
    """Structural view of a declarative SkillDefinition (Tier 1 — no skills.* import)."""

    name: str
    display_name: str
    description: str
    tools: list[str]
    instructions: str
    scope: str
    triggers: dict[str, Any]
    action_handler: Callable[..., Any] | None
    is_global: bool
    requires_human_ITL: bool
    requires_admin: bool
    extraction_rule: str
    handles_files: bool
    mcp_server: str
    mcp_tools: list[str]
    content_hash: str

    def get_tool_schemas(self) -> list[dict[str, Any]]: ...


class SkillRegistryProtocol(Protocol):
    """
    Structural view of the SkillRegistry public API (Tier 1 — no skills.* import).

    Return types use covariant Sequence/Mapping so the concrete SkillRegistry
    (returning list[SkillDefinition] / dict[...]) structurally satisfies this protocol.
    """

    def ensure_loaded(self) -> None: ...

    def reload(self) -> None: ...

    def get_last_reload_warnings(self) -> list[str]: ...

    def get(self, name: str) -> SkillDefinitionProtocol | None: ...

    def resolve_skill(self, name_or_alias: str) -> SkillDefinitionProtocol | None: ...

    def get_admin_skills(self) -> Sequence[SkillDefinitionProtocol]: ...

    def filter_skills_for_caller(
        self,
        skill_names: list[str] | set[str] | None,
        is_admin: bool,
        thread_granted_skills: set[str] | list[str] | None = None,
    ) -> list[str]: ...

    def list_skills(self) -> Sequence[SkillDefinitionProtocol]: ...

    def get_global_skills(self) -> list[str]: ...

    def get_agent_skills(self, allowed_skills: list[str] | None = None) -> Sequence[SkillDefinitionProtocol]: ...

    def get_slash_triggers(self) -> Mapping[str, tuple[SkillDefinitionProtocol, dict[str, Any]]]: ...

    def get_stop_slash_triggers(self) -> list[str]: ...

    def is_stop_command(self, raw_text: str) -> bool: ...

    def get_continue_slash_triggers(self) -> list[str]: ...

    def is_continue_command(self, raw_text: str) -> bool: ...

    def get_file_handler_skill(self) -> SkillDefinitionProtocol | None: ...

    def get_auto_detect_skills(self) -> Sequence[SkillDefinitionProtocol]: ...

    def build_extractor_catalog_prompt(self) -> str: ...

    def get_tools_for_skills(self, skill_names: list[str] | None) -> list[dict[str, Any]]: ...

    def find_skill_for_tool(self, tool_name: str) -> str | None: ...

    def get_skills_catalog_prompt(self, allowed_skills: list[str] | None = None) -> str: ...

    def get_skill_agent_mapping(
        self,
        channel_id: str | None = None,
        thread_ts: str | None = None,
        *,
        agents_cfg: dict[str, Any] | None = None,
    ) -> dict[str, dict[str, Any]]: ...

    def format_skills_directory_markdown(self, channel_id: str | None = None, thread_ts: str | None = None) -> str: ...

    def recommend_agent_from_keys(
        self,
        candidate_keys: list[str] | set[str] | tuple[str, ...],
        *,
        channel_id: str | None = None,
        thread_ts: str | None = None,
        exclude_agent_key: str | None = None,
    ) -> str | None: ...

    def recommend_agent_for_skills(
        self,
        skill_names: list[str] | str,
        *,
        channel_id: str | None = None,
        thread_ts: str | None = None,
        exclude_agent_key: str | None = None,
    ) -> str | None: ...

    def get_skill_resolution_hint(
        self,
        skill_names: list[str] | str,
        channel_id: str | None = None,
        thread_ts: str | None = None,
        exclude_agent_key: str | None = None,
    ) -> str: ...

    def get_skills_directory_prompt(
        self,
        channel_id: str | None = None,
        thread_ts: str | None = None,
        *,
        agents_cfg: dict[str, Any] | None = None,
    ) -> str: ...

    async def execute_tool_async(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        authorized_skills: list[str] | str | None = None,
        expired_skills: list[str] | None = None,
        ttl_hours: float | None = None,
        agent_name: Any = "",
        token_mapping: dict[str, str] | None = None,
        authorized_agents: set[str] | list[str] | None = None,
    ) -> str: ...


_skill_registry_provider: Callable[[], SkillRegistryProtocol] | None = None
_workspace_adapter_factory: Callable[..., Any] | None = None
_token_recorder_hook: Callable[..., dict[str, Any]] | None = None
_initial_agents_provider: Callable[[str | None, str | None], list[str]] | None = None
_thread_state_provider: Callable[[], Any] | None = None
_llm_attempted_call_recorder: Callable[[str, str], Any] | None = None
_active_thread_key: ContextVar[tuple[str, str] | None] = ContextVar("izvor_active_thread_key", default=None)


def get_active_thread_key() -> tuple[str, str] | None:
    """Returns the coroutine-local active `(channel_id, thread_ts)` tuple if inside a thread scope."""
    return _active_thread_key.get()


@contextmanager
def active_thread_scope(channel_id: str | None, thread_ts: str | None) -> Iterator[None]:
    """Binds `(channel_id, thread_ts)` into coroutine-local context for downstream spend/logging attribution."""
    if isinstance(channel_id, str) and channel_id.strip() and isinstance(thread_ts, str) and thread_ts.strip():
        token: Token[tuple[str, str] | None] = _active_thread_key.set((channel_id, thread_ts))
        try:
            yield
        finally:
            _active_thread_key.reset(token)
    else:
        yield


def is_token_recorder_registered() -> bool:
    """Returns True when a token recorder hook is currently wired via register_token_recorder."""
    return _token_recorder_hook is not None


def set_skill_registry_provider(provider: Callable[[], SkillRegistryProtocol] | None) -> None:
    """Injectable provider for SkillRegistry to decouple core from skills layer."""
    global _skill_registry_provider
    _skill_registry_provider = provider


def get_skill_registry_provider() -> Callable[[], SkillRegistryProtocol] | None:
    """Returns the registered SkillRegistry provider callable if configured."""
    return _skill_registry_provider


def get_skill_registry() -> SkillRegistryProtocol:
    """
    Returns the global SkillRegistry instance.
    Uses registered provider if set, or raises RuntimeError if not configured.
    """
    if _skill_registry_provider is not None:
        return _skill_registry_provider()
    raise RuntimeError("Skill registry provider not configured. Call set_skill_registry_provider().")


def set_default_workspace_adapter_factory(factory: Callable[..., Any] | None) -> None:
    """Injectable factory for default WorkspaceAdapter (decouples L3 orchestration from L4 adapters)."""
    global _workspace_adapter_factory
    _workspace_adapter_factory = factory


def get_default_workspace_adapter_factory() -> Callable[..., Any] | None:
    """Returns the registered WorkspaceAdapter factory if configured."""
    return _workspace_adapter_factory


def register_token_recorder(recorder: Callable[..., dict[str, Any]] | None) -> None:
    """Registers token usage recorder callback (decouples L2 nlp/skills from L3 agents)."""
    global _token_recorder_hook
    _token_recorder_hook = recorder


def register_llm_attempted_call_recorder(recorder: Callable[[str, str], Any] | None) -> None:
    """Registers the attempted-LLM-call recorder (decouples core.llm_utils from pipeline.spend_governance)."""
    global _llm_attempted_call_recorder
    _llm_attempted_call_recorder = recorder


def record_llm_attempted_call(session_id: str, model_name: str) -> None:
    """Records a zero-usage attempted LLM call via the registered recorder.

    No-op when unregistered; never raises (accounting must not break the error path
    it is attached to)."""
    if _llm_attempted_call_recorder is None:
        return
    try:
        _llm_attempted_call_recorder(session_id, model_name)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[REGISTRY] LLM attempted-call recorder failed for {session_id}: {e}")


def record_token_usage(
    *,
    channel_id: str,
    thread_ts: str,
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    channel_name: str | None = None,
) -> dict[str, Any]:
    """Records token usage via registered recorder hook, or returns empty dict if unregistered."""
    if _token_recorder_hook is None:
        return {}
    return _token_recorder_hook(
        channel_id=channel_id,
        thread_ts=thread_ts,
        model_name=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        channel_name=channel_name,
    )


def set_initial_agents_provider(
    provider: Callable[[str | None, str | None], list[str]] | None,
) -> None:
    """Registers initial agents provider (decouples L2 skills from L3 orchestration.nomination)."""
    global _initial_agents_provider
    _initial_agents_provider = provider


def get_initial_agents_from_provider(
    channel_id: str | None = None,
    thread_ts: str | None = None,
) -> list[str]:
    """Queries registered initial agents provider, returning [] if unregistered."""
    if _initial_agents_provider is None:
        return []
    return list(_initial_agents_provider(channel_id, thread_ts) or [])


def set_thread_state_provider(provider: Callable[[], Any] | None) -> None:
    """Registers thread state manager provider (decouples L2 builtin skills from L3 thread_state)."""
    global _thread_state_provider
    _thread_state_provider = provider


def get_thread_state_manager() -> Any:
    """Returns registered thread_state_manager instance or raises RuntimeError."""
    if _thread_state_provider is None:
        raise RuntimeError("Thread state provider not configured. Call set_thread_state_provider().")
    return _thread_state_provider()

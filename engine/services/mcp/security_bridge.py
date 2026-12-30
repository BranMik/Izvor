"""
Security bridge and gateway for Model Context Protocol (MCP) tool execution.

Implements Roadmap R-04 defenses:
1. Fail-closed ToolPrincipal authorization check before dispatch.
2. Outbound argument sanitization (preventing secret exfiltration via MCP parameters).
3. Cryptographic audit logging with arguments SHA-256 hash.
4. Inbound response secret scanning and PII masking.
"""

import copy
import hashlib
import json
import logging
from typing import Any

from core.domain import ToolPrincipal
from config_store.system_settings import get_mcp_server_config
from services.mcp.client_manager import McpClientManager, get_mcp_client_manager
from services.mcp.schema_translator import parse_mcp_tool_name

logger = logging.getLogger(__name__)


def _remask_nested_strings(val: Any, token_mapping: dict[str, str]) -> Any:
    """Recursively remasks plaintext occurrences of already-mapped entities in nested structures."""
    from services.security.pii_masker import pii_masker

    if isinstance(val, str):
        return pii_masker.remask_with_mapping(val, token_mapping)
    if isinstance(val, dict):
        return {k: _remask_nested_strings(v, token_mapping) for k, v in val.items()}
    if isinstance(val, list):
        return [_remask_nested_strings(item, token_mapping) for item in val]
    return val


def sanitize_outbound_mcp_arguments(
    arguments: dict[str, Any],
    mask_enabled: bool = True,
    existing_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Recursively scans and masks PII/secrets from arguments before passing them
    to an external MCP server process or network endpoint.
    When strict_privacy_mode_enabled is False, restricts scrubbing to deterministic
    secrets only so non-secret entity arguments pass intact without irreversible
    <EMAIL_0>/<PERSON_0> placeholders. In strict mode, propagates newly minted
    mappings back into existing_mapping in-place to prevent token-index collisions.
    """
    # Plan 299 (T-3.2): fail closed on non-dict arguments from direct callers
    # instead of crashing on .items() downstream.
    if not isinstance(arguments, dict):
        return {}
    if not mask_enabled or not arguments:
        return copy.deepcopy(arguments) if arguments else {}

    from config_store.system_settings import system_settings_manager
    from services.security.pii_masker import pii_masker

    strict_privacy = system_settings_manager.is_strict_privacy_mode_enabled()
    # Plan 299 (T-1.2): in non-strict mode, secret placeholders minted by
    # mask_secrets_only live in a call-local mapping only — never seeded from
    # existing_mapping, never remasked against it, and never propagated back into
    # it — so TurnFinalizer cannot unmask them to plaintext in Slack messages.
    outbound_mapping: dict[str, str] = dict(existing_mapping or {}) if strict_privacy else {}

    def _sanitize(val: Any) -> Any:
        if isinstance(val, str):
            if strict_privacy:
                masked, new_map = pii_masker.mask(val, existing_mapping=outbound_mapping)
            else:
                masked, new_map = pii_masker.mask_secrets_only(val, existing_mapping=outbound_mapping)
            if new_map:
                outbound_mapping.update(new_map)
            return masked
        elif isinstance(val, dict):
            return {k: _sanitize(v) for k, v in val.items()}
        elif isinstance(val, list):
            return [_sanitize(item) for item in val]
        return val

    sanitized = {k: _sanitize(v) for k, v in arguments.items()}
    if strict_privacy and outbound_mapping:
        sanitized = _remask_nested_strings(sanitized, outbound_mapping)
        if existing_mapping is not None:
            existing_mapping.update(outbound_mapping)
    return sanitized


def sanitize_inbound_mcp_result(
    raw_result: str,
    token_mapping: dict[str, str] | None = None,
) -> str:
    """
    Scans raw output from an MCP server for leaked secrets and applies PII masking
    before the content is injected into LLM conversation turns or returned to caller.
    When token_mapping is supplied, reuses and updates it in-place to prevent index collisions.
    """
    if not raw_result:
        return raw_result

    from services.security import scan_output_for_secrets
    from services.security.pii_masker import pii_masker

    # 1. Secret leakage detection (fail-closed if sensitive keys/tokens detected)
    matched_rule = scan_output_for_secrets(raw_result, user_id="mcp_server")
    if matched_rule:
        logger.critical(
            f"[MCP_SECURITY] Blocked inbound MCP tool response containing leaked secret matching rule: {matched_rule}"
        )
        return json.dumps({
            "isError": True,
            "error": f"Output blocked by security policy: secret detected ({matched_rule})",
        })

    # 2. PII masking — gated on strict_privacy_mode_enabled so non-strict deployments
    # do not inject irreversible <PERSON_0>/<EMAIL_0> placeholders into MCP results.
    from config_store.system_settings import system_settings_manager

    if not system_settings_manager.is_strict_privacy_mode_enabled():
        return raw_result
    masked, new_map = pii_masker.mask(raw_result, existing_mapping=token_mapping)
    if token_mapping is not None and new_map:
        token_mapping.update(new_map)
    return masked


async def async_sanitize_outbound_mcp_arguments(
    arguments: dict[str, Any],
    mask_enabled: bool = True,
    existing_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Asynchronously masks PII/secrets in outbound MCP arguments off the event loop.
    When strict_privacy_mode_enabled is False, restricts scrubbing to deterministic
    secrets only. In strict mode, propagates newly minted mappings back into
    existing_mapping in-place to prevent token-index collisions across inbound
    responses; in non-strict mode the secret mapping stays call-local (Plan 299 T-1.2).
    """
    # Plan 299 (T-3.2): fail closed on non-dict arguments from direct callers
    # instead of crashing on .items() downstream.
    if not isinstance(arguments, dict):
        return {}
    if not mask_enabled or not arguments:
        return copy.deepcopy(arguments) if arguments else {}

    from config_store.system_settings import system_settings_manager
    from services.security.pii_masker import pii_masker

    strict_privacy = system_settings_manager.is_strict_privacy_mode_enabled()
    outbound_mapping: dict[str, str] = dict(existing_mapping or {}) if strict_privacy else {}

    async def _sanitize(val: Any) -> Any:
        if isinstance(val, str):
            if strict_privacy:
                masked, new_map = await pii_masker.async_mask(val, existing_mapping=outbound_mapping)
            else:
                masked, new_map = pii_masker.mask_secrets_only(val, existing_mapping=outbound_mapping)
            if new_map:
                outbound_mapping.update(new_map)
            return masked
        if isinstance(val, dict):
            return {k: await _sanitize(v) for k, v in val.items()}
        if isinstance(val, list):
            return [await _sanitize(item) for item in val]
        return val

    sanitized = {k: await _sanitize(v) for k, v in arguments.items()}
    if strict_privacy and outbound_mapping:
        sanitized = _remask_nested_strings(sanitized, outbound_mapping)
        if existing_mapping is not None:
            existing_mapping.update(outbound_mapping)
    return sanitized


async def async_sanitize_inbound_mcp_result(
    raw_result: str,
    token_mapping: dict[str, str] | None = None,
) -> str:
    """Asynchronously scans inbound MCP output for secrets and masks PII off the event loop."""
    if not raw_result:
        return raw_result

    from services.security import scan_output_for_secrets
    from services.security.pii_masker import pii_masker

    matched_rule = scan_output_for_secrets(raw_result, user_id="mcp_server")
    if matched_rule:
        logger.critical(
            f"[MCP_SECURITY] Blocked inbound MCP tool response containing leaked secret matching rule: {matched_rule}"
        )
        return json.dumps({
            "isError": True,
            "error": f"Output blocked by security policy: secret detected ({matched_rule})",
        })

    from config_store.system_settings import system_settings_manager

    if not system_settings_manager.is_strict_privacy_mode_enabled():
        return raw_result
    masked, new_map = await pii_masker.async_mask(raw_result, existing_mapping=token_mapping)
    if token_mapping is not None and new_map:
        token_mapping.update(new_map)
    return masked


async def execute_external_mcp_tool(
    namespaced_tool_name: str,
    arguments: dict[str, Any] | None = None,
    agent_name: ToolPrincipal | str | None = None,
    authorized_skills: list[str] | set[str] | str | None = None,
    skill_registry: Any = None,
    client_manager: McpClientManager | None = None,
    token_mapping: dict[str, str] | None = None,
) -> str:
    """
    Executes an external MCP tool via McpClientManager, strictly enforcing
    ToolPrincipal authorization, argument sanitization, audit logging, and response safety.
    """
    # DEEP-323 (T-3.4): fail closed on non-object tool arguments before any .get()/.keys() access.
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return "TOOL EXECUTION ERROR: Tool arguments must be a JSON object."
    parsed = parse_mcp_tool_name(namespaced_tool_name)
    if not parsed:
        return json.dumps({
            "error": f"Invalid MCP tool name '{namespaced_tool_name}'; expected 'mcp__<server>__<tool>' format.",
        })

    from services.audit_logger import log_audit_event_async

    server_name, raw_tool_name = parsed
    raw_args = arguments
    args_hash = hashlib.sha256(json.dumps(raw_args, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    if isinstance(agent_name, ToolPrincipal):
        actor_id = agent_name.id
        actor_kind: str = agent_name.kind
    else:
        actor_id = str(agent_name or "unknown")
        actor_kind = "agent"

    logger.info(
        f"[MCP Tool Call] Executing '{namespaced_tool_name}' ({server_name}.{raw_tool_name}) "
        f"keys={list(raw_args.keys())} args_sha256={args_hash} (agent: {actor_id})"
    )

    # 1. Defense-in-depth authorization check
    from skills.policy import is_principal_authorized_for_tool

    if not is_principal_authorized_for_tool(
        principal=agent_name,
        tool_name=namespaced_tool_name,
        authorized_skills=authorized_skills,
        skill_registry=skill_registry,
    ):
        logger.warning(
            f"[MCP_SECURITY] Access denied: Principal '{actor_id}' is not authorized to execute MCP tool '{namespaced_tool_name}'."
        )
        await log_audit_event_async(
            event_type="SECURITY_POLICY_VIOLATION",
            actor={"type": actor_kind, "id": actor_id},
            action="execute_external_mcp_tool",
            target=f"mcp:{namespaced_tool_name}",
            details={"reason": "Defense-in-depth authorization check failed", "args_sha256": args_hash},
            severity="CRITICAL",
            status="BLOCKED",
        )
        return json.dumps({
            "error": f"Permission denied: Agent '{actor_id}' is not authorized to execute tool '{namespaced_tool_name}'."
        })

    # 2. Server configuration check
    server_cfg = get_mcp_server_config(server_name)
    if not server_cfg:
        logger.error(f"[MCP_SECURITY] MCP server '{server_name}' is not configured.")
        return json.dumps({"error": f"MCP server '{server_name}' is not configured."})
    if not server_cfg.enabled:
        logger.error(f"[MCP_SECURITY] MCP server '{server_name}' is disabled.")
        return json.dumps({"error": f"MCP server '{server_name}' is disabled."})

    # 3. Outbound PII / Secret masking
    sanitized_args = await async_sanitize_outbound_mcp_arguments(
        raw_args,
        mask_enabled=server_cfg.outbound_pii_masking,
        existing_mapping=token_mapping,
    )

    # 4. Dispatch invocation to McpClientManager
    mgr = client_manager or get_mcp_client_manager()
    raw_res = await mgr.call_mcp_tool(server_name, raw_tool_name, sanitized_args)

    # 5. Inbound response sanitization
    final_res = await async_sanitize_inbound_mcp_result(raw_res, token_mapping=token_mapping)

    # 6. Post-execution non-repudiable audit logging with true status
    audit_status = "SUCCESS"
    audit_severity = "INFO"
    parsed_res = None
    if isinstance(final_res, str) and final_res.lstrip().startswith("{"):
        try:
            parsed_res = json.loads(final_res)
        except (ValueError, TypeError):
            parsed_res = None
    if isinstance(parsed_res, dict) and (parsed_res.get("isError") is True or "error" in parsed_res):
        err_text = str(parsed_res.get("error") or "").lower()
        if "security policy" in err_text or "blocked" in err_text:
            audit_status = "BLOCKED"
            audit_severity = "CRITICAL"
        else:
            audit_status = "FAILURE"
            audit_severity = "WARNING"

    await log_audit_event_async(
        event_type="TOOL_EXECUTE_MCP",
        actor={"type": actor_kind, "id": actor_id},
        action=namespaced_tool_name,
        target=f"mcp:{server_name}/{raw_tool_name}",
        details={
            "server": server_name,
            "tool": raw_tool_name,
            "args_keys": list(raw_args.keys()),
            "args_sha256": args_hash,
        },
        severity=audit_severity,
        status=audit_status,
    )

    return final_res

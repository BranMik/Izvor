"""
Centralized configuration integrity checks module (L1.5).

Provides ConfigIntegrityValidator for startup-time validation of agent, system,
and workflow settings payloads without depending on orchestration or services.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
import re
from typing import Any

from config_store.startup_diagnostics import startup_diagnostics
from core.models import OrchestrationMode, REQUIRED_DEFAULT_WORKFLOW_IDS
from core.paths import (
    AVATARS_DIR,
    ENGINE_AVATARS_DIR,
    ENGINE_WORKFLOWS_DIR,
    PERSONAS_DIR,
    RAG_KNOWLEDGE_DIR,
    SYSTEM_AGENTS_DIR,
    WORKFLOWS_BACKUP_DIR,
    WORKFLOWS_DIR,
)

logger = logging.getLogger(__name__)

_DEFAULT_PERSONAS_DIR = PERSONAS_DIR
_DEFAULT_WORKFLOWS_DIR = WORKFLOWS_DIR
_DEFAULT_WORKFLOWS_BACKUP_DIR = WORKFLOWS_BACKUP_DIR

_VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_VALID_GUARDRAIL_MODES = frozenset({"open", "closed"})
_REQUIRED_SYSTEM_AGENTS: tuple[str, ...] = (
    "Challenger",
    "Arbitrator",
    "InternalRevisor",
    "DiscussionScribe",
    "PricingAgent",
)
_SYSTEM_AGENT_PROMPT_FILES: dict[str, tuple[str, ...]] = {
    "DiscussionScribe": ("Discussion_Scribe_Live.md", "Discussion_Scribe_Conclusion.md"),
    "PricingAgent": ("Pricing_Agent.md",),
}


def _resolve_local_avatar_relpath(icon_url: str) -> str | None:
    """Normalizes a local icon_url into a relative filename, or returns None for external URLs."""
    clean = str(icon_url or "").strip().replace("\\", "/")
    if not clean:
        return ""
    if clean.startswith(("http://", "https://")):
        return None
    clean = clean.lstrip("/")
    for prefix in ("avatars/", "static/"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
            break
    return clean


def _local_avatar_exists(icon_url: str, avatars_dir: Path, engine_avatars_dir: Path) -> bool:
    rel = _resolve_local_avatar_relpath(icon_url)
    if rel is None:
        return True
    if not rel:
        return False
    return (avatars_dir / rel).is_file() or (engine_avatars_dir / rel).is_file()


def _source_file_for_agent(agent_key: str, agent_sources: dict[str, str] | None) -> str:
    if agent_sources and agent_sources.get(agent_key) in ("custom", "custom_override"):
        return "agent_settings_custom.json"
    return "agent_settings.json"


class ConfigIntegrityValidator:
    """Suite of integrity checks for settings, personas, avatars, RAG folders, and workflow presets."""

    @classmethod
    def _warn(
        cls,
        category: str,
        message: str,
        *,
        source: str = "",
        archived_copy: str = "",
    ) -> None:
        logger.warning("[INTEGRITY] %s", message)
        startup_diagnostics.record_warning(
            category,
            message,
            source=source,
            archived_copy=archived_copy,
        )

    @classmethod
    def run_all_checks(
        cls,
        payload: dict,
        *,
        personas_dir: Path | None = None,
        workflows_dir: Path | None = None,
        backups_dir: Path | None = None,
        engine_workflows_dir: Path | None = None,
        avatars_dir: Path | None = None,
        engine_avatars_dir: Path | None = None,
        rag_knowledge_dir: Path | None = None,
        system_agents_config: dict[str, Any] | None = None,
        removed_default_agents: set[str] | None = None,
        agent_sources: dict[str, str] | None = None,
        active_workflow_id: str | None = None,
    ) -> dict:
        p_dir = personas_dir or _DEFAULT_PERSONAS_DIR
        w_dir = workflows_dir or _DEFAULT_WORKFLOWS_DIR
        b_dir = backups_dir or _DEFAULT_WORKFLOWS_BACKUP_DIR
        ew_dir = engine_workflows_dir or ENGINE_WORKFLOWS_DIR
        av_dir = avatars_dir or AVATARS_DIR
        eav_dir = engine_avatars_dir or ENGINE_AVATARS_DIR
        rag_dir = rag_knowledge_dir or RAG_KNOWLEDGE_DIR

        payload = copy.deepcopy(payload)

        payload = cls.check_required_settings_keys(payload, agent_sources=agent_sources)
        payload = cls.check_agent_id_format(payload, agent_sources=agent_sources)
        payload = cls.check_duplicate_agent_names(
            payload, system_agents_config=system_agents_config, agent_sources=agent_sources
        )
        payload = cls.check_missing_prompt_files(payload, p_dir, agent_sources=agent_sources)
        payload = cls.check_avatar_files(
            payload, avatars_dir=av_dir, engine_avatars_dir=eav_dir, agent_sources=agent_sources
        )
        payload = cls.check_workflow_references(
            payload,
            w_dir,
            engine_workflows_dir=ew_dir,
            removed_default_agents=removed_default_agents,
            active_workflow_id=active_workflow_id,
        )
        payload = cls.check_default_workflows_integrity(payload, w_dir, backups_dir=b_dir, engine_workflows_dir=ew_dir)
        payload = cls.check_active_workflow_exists(
            payload, w_dir, engine_workflows_dir=ew_dir, active_workflow_id=active_workflow_id
        )
        payload = cls.check_orphaned_persona_files(payload, p_dir, removed_default_agents=removed_default_agents)
        payload = cls.check_rag_knowledge_folders(
            payload, rag_knowledge_dir=rag_dir, removed_default_agents=removed_default_agents
        )
        payload = cls.check_model_strings(payload, agent_sources=agent_sources)
        return payload

    @classmethod
    def check_legacy_base_keys(cls, payload: dict) -> None:
        if not isinstance(payload, dict):
            return
        for legacy_key in ("workflow_config", "enabled_agents"):
            if legacy_key in payload:
                cls._warn(
                    "agent_settings",
                    f"Deprecated top-level key '{legacy_key}' in agent_settings.json is ignored in v0.11.0+; "
                    "runtime state is managed in data/state/agent_state.json.",
                    source="agent_settings.json",
                )

    @classmethod
    def check_required_settings_keys(
        cls,
        payload: dict,
        *,
        agent_sources: dict[str, str] | None = None,
    ) -> dict:
        if not isinstance(payload, dict):
            cls._warn("agent_settings", "Agent settings payload is not a dictionary.", source="agent_settings.json")
            return payload

        for key in ("agents",):
            if key not in payload:
                cls._warn(
                    "agent_settings",
                    f"Required top-level setting '{key}' is missing from agent_settings.",
                    source="agent_settings.json",
                )

        cls.check_legacy_base_keys(payload)

        agents = payload.get("agents")
        if isinstance(agents, dict):
            required_agent_fields = ("username", "displayname", "model", "icon_url")
            for aid, acfg in agents.items():
                if isinstance(acfg, dict):
                    src = _source_file_for_agent(aid, agent_sources)
                    for field in required_agent_fields:
                        if not acfg.get(field):
                            cls._warn(
                                "agent_settings",
                                f"Agent '{aid}' is missing required field '{field}'.",
                                source=src,
                            )
        return payload

    @classmethod
    def check_custom_agent_settings_integrity(
        cls,
        custom_data: Any,
        base_agent_ids: set[str],
    ) -> dict:
        if not isinstance(custom_data, dict):
            cls._warn(
                "agent_settings_custom",
                "Custom agent settings payload is not a dictionary.",
                source="agent_settings_custom.json",
            )
            return {}

        for forbidden_key in ("system_agents", "orchestrator", "workflow_config", "enabled_agents"):
            if forbidden_key in custom_data:
                cls._warn(
                    "agent_settings_custom",
                    f"Forbidden key '{forbidden_key}' in agent_settings_custom.json will be ignored.",
                    source="agent_settings_custom.json",
                )

        removed_ids: set[str] = set()
        raw_removed = custom_data.get("removed_default_agents")
        if raw_removed is not None:
            if not isinstance(raw_removed, list):
                cls._warn(
                    "agent_settings_custom",
                    "'removed_default_agents' must be a list of agent IDs.",
                    source="agent_settings_custom.json",
                )
            else:
                for entry in raw_removed:
                    if not isinstance(entry, str) or not entry.strip():
                        cls._warn(
                            "agent_settings_custom",
                            f"Invalid non-string or empty entry {entry!r} in 'removed_default_agents'.",
                            source="agent_settings_custom.json",
                        )
                        continue
                    aid = entry.strip()
                    if aid in removed_ids:
                        cls._warn(
                            "agent_settings_custom",
                            f"Duplicate agent ID '{aid}' in 'removed_default_agents'.",
                            source="agent_settings_custom.json",
                        )
                    else:
                        removed_ids.add(aid)
                    if aid not in base_agent_ids:
                        cls._warn(
                            "agent_settings_custom",
                            f"removed_default_agents references unknown default agent '{aid}' not present in agent_settings.json.",
                            source="agent_settings_custom.json",
                        )

        raw_agents = custom_data.get("agents")
        if raw_agents is not None:
            if not isinstance(raw_agents, dict):
                cls._warn(
                    "agent_settings_custom",
                    "'agents' in agent_settings_custom.json must be a JSON object.",
                    source="agent_settings_custom.json",
                )
            else:
                for aid, acfg in raw_agents.items():
                    if not re.match(r"^agent-\d+$", str(aid)):
                        cls._warn(
                            "agent_settings_custom",
                            f"Custom agent ID '{aid}' is malformed (must match ^agent-\\d+$).",
                            source="agent_settings_custom.json",
                        )
                    if not isinstance(acfg, dict):
                        cls._warn(
                            "agent_settings_custom",
                            f"Custom agent '{aid}' configuration is not a dictionary.",
                            source="agent_settings_custom.json",
                        )
                    if aid in removed_ids:
                        cls._warn(
                            "agent_settings_custom",
                            f"Agent '{aid}' appears in both 'removed_default_agents' and 'agents' in agent_settings_custom.json; removal takes precedence.",
                            source="agent_settings_custom.json",
                        )

        return custom_data

    @classmethod
    def check_agent_state_integrity(
        cls,
        state_data: Any,
        known_agent_ids: set[str],
        *,
        removed_default_agents: set[str] | None = None,
        workflows_dir: Path | None = None,
        engine_workflows_dir: Path | None = None,
    ) -> dict:
        if not isinstance(state_data, dict):
            cls._warn(
                "agent_state",
                "Agent state payload is not a dictionary.",
                source="agent_state.json",
            )
            return {}

        result = copy.deepcopy(state_data)
        removed = removed_default_agents or set()

        if "workflow_config" in result and result["workflow_config"] is not None:
            wf_val = result["workflow_config"]
            if not isinstance(wf_val, str) or not wf_val.strip():
                cls._warn(
                    "workflows",
                    f"Invalid workflow_config {wf_val!r} in agent_state.json. Falling back to 'default_review_flow'.",
                    source="agent_state.json",
                )
                result["workflow_config"] = "default_review_flow"
            else:
                from config_store.workflow_manager import WorkflowManager

                clean_wf = wf_val.strip().removesuffix(".json")
                wm = WorkflowManager(
                    workflows_dir=workflows_dir or _DEFAULT_WORKFLOWS_DIR,
                    engine_workflows_dir=engine_workflows_dir or ENGINE_WORKFLOWS_DIR,
                )
                if not wm.get_workflow_file_path(clean_wf):
                    cls._warn(
                        "workflows",
                        f"Active workflow '{clean_wf}' in agent_state.json does not exist in workflows directory. Falling back to 'default_review_flow'.",
                        source="agent_state.json",
                    )
                    result["workflow_config"] = "default_review_flow"

        enabled_ov = result.get("agent_enabled_overrides")
        if enabled_ov is not None:
            if not isinstance(enabled_ov, dict):
                cls._warn(
                    "agent_state",
                    "'agent_enabled_overrides' in agent_state.json must be a JSON object.",
                    source="agent_state.json",
                )
            else:
                for aid, val in enabled_ov.items():
                    if not isinstance(val, bool):
                        cls._warn(
                            "agent_state",
                            f"agent_enabled_overrides['{aid}'] must be a boolean (got {type(val).__name__}).",
                            source="agent_state.json",
                        )
                    if aid not in known_agent_ids and aid not in removed:
                        cls._warn(
                            "agent_state",
                            f"agent_enabled_overrides references unknown agent '{aid}'.",
                            source="agent_state.json",
                        )

        model_ov = result.get("model_overrides")
        if model_ov is not None:
            if not isinstance(model_ov, dict):
                cls._warn(
                    "agent_state",
                    "'model_overrides' in agent_state.json must be a JSON object.",
                    source="agent_state.json",
                )
            else:
                for aid, val in model_ov.items():
                    if not isinstance(val, str) or not val.strip():
                        cls._warn(
                            "agent_state",
                            f"model_overrides['{aid}'] has an empty or invalid model field.",
                            source="agent_state.json",
                        )
                    elif "/" not in val:
                        cls._warn(
                            "agent_state",
                            f"model_overrides['{aid}'] model '{val}' does not follow 'provider/model' format.",
                            source="agent_state.json",
                        )
                    if aid not in known_agent_ids and aid not in removed:
                        cls._warn(
                            "agent_state",
                            f"model_overrides references unknown agent '{aid}'.",
                            source="agent_state.json",
                        )

        skill_ov = result.get("skill_overrides")
        if skill_ov is not None:
            if not isinstance(skill_ov, dict):
                cls._warn(
                    "agent_state",
                    "'skill_overrides' in agent_state.json must be a JSON object.",
                    source="agent_state.json",
                )
            else:
                for aid, val in skill_ov.items():
                    if not isinstance(val, list) or any(not isinstance(s, str) or not s.strip() for s in val):
                        cls._warn(
                            "agent_state",
                            f"skill_overrides['{aid}'] must be a list of non-empty skill names.",
                            source="agent_state.json",
                        )
                    if aid not in known_agent_ids and aid not in removed:
                        cls._warn(
                            "agent_state",
                            f"skill_overrides references unknown agent '{aid}'.",
                            source="agent_state.json",
                        )

        return result

    @classmethod
    def check_system_agent_settings_integrity(
        cls,
        payload: dict,
        *,
        system_agents_dir: Path | None = None,
        avatars_dir: Path | None = None,
        engine_avatars_dir: Path | None = None,
    ) -> dict:
        if not isinstance(payload, dict):
            cls._warn(
                "system_agent_settings",
                "System agent settings payload is not a dictionary.",
                source="system_agent_settings.json",
            )
            return payload

        s_dir = system_agents_dir if system_agents_dir is not None else SYSTEM_AGENTS_DIR
        av_dir = avatars_dir if avatars_dir is not None else AVATARS_DIR
        eav_dir = engine_avatars_dir if engine_avatars_dir is not None else ENGINE_AVATARS_DIR
        check_avatars = av_dir.is_dir() or eav_dir.is_dir()

        if "orchestrator" not in payload or not isinstance(payload.get("orchestrator"), dict):
            cls._warn(
                "system_agent_settings",
                "Required setting 'orchestrator' is missing from system_agent_settings.",
                source="system_agent_settings.json",
            )
        else:
            orch = payload["orchestrator"]
            for model_key in ("fast_model", "reasoning_model"):
                model_val = orch.get(model_key, "")
                if not isinstance(model_val, str) or not model_val.strip():
                    cls._warn(
                        "system_agent_settings",
                        f"Orchestrator is missing required '{model_key}' in system_agent_settings.",
                        source="system_agent_settings.json",
                    )
                elif "/" not in model_val:
                    cls._warn(
                        "system_agent_settings",
                        f"Orchestrator '{model_key}' ('{model_val}') does not follow 'provider/model' format.",
                        source="system_agent_settings.json",
                    )
            orch_icon = orch.get("icon_url", "")
            if check_avatars and isinstance(orch_icon, str) and orch_icon.strip():
                if not _local_avatar_exists(orch_icon, av_dir, eav_dir):
                    cls._warn(
                        "avatars",
                        f"Orchestrator avatar file '{orch_icon}' not found in avatars directories.",
                        source="system_agent_settings.json",
                    )

        if "system_agents" not in payload or not isinstance(payload.get("system_agents"), dict):
            cls._warn(
                "system_agent_settings",
                "Required setting 'system_agents' is missing from system_agent_settings.",
                source="system_agent_settings.json",
            )
            return payload

        sys_agents = payload["system_agents"]
        for req in _REQUIRED_SYSTEM_AGENTS:
            if req not in sys_agents:
                cls._warn(
                    "system_agent_settings",
                    f"Required system agent '{req}' is missing from system_agent_settings.",
                    source="system_agent_settings.json",
                )

        for sys_key, sys_cfg in sys_agents.items():
            if not isinstance(sys_cfg, dict):
                cls._warn(
                    "system_agent_settings",
                    f"System agent '{sys_key}' configuration is not a dictionary.",
                    source="system_agent_settings.json",
                )
                continue

            model = sys_cfg.get("model", "")
            if not isinstance(model, str) or not model.strip():
                cls._warn(
                    "system_agent_settings",
                    f"System agent '{sys_key}' has an empty or missing 'model' field.",
                    source="system_agent_settings.json",
                )
            elif "/" not in model:
                cls._warn(
                    "system_agent_settings",
                    f"System agent '{sys_key}' model '{model}' does not follow 'provider/model' format.",
                    source="system_agent_settings.json",
                )

            icon_url = sys_cfg.get("icon_url", "")
            if check_avatars and isinstance(icon_url, str) and icon_url.strip():
                if not _local_avatar_exists(icon_url, av_dir, eav_dir):
                    cls._warn(
                        "avatars",
                        f"System agent '{sys_key}' avatar file '{icon_url}' not found in avatars directories.",
                        source="system_agent_settings.json",
                    )

            if s_dir.is_dir():
                expected_prompts = _SYSTEM_AGENT_PROMPT_FILES.get(sys_key, (f"{sys_key}.md",))
                for prompt_name in expected_prompts:
                    if not (s_dir / prompt_name).is_file():
                        cls._warn(
                            "system_agent_settings",
                            f"Missing system prompt file '{prompt_name}' for system agent '{sys_key}'.",
                            source="system_agent_settings.json",
                        )

        return payload

    @classmethod
    def check_agent_id_format(
        cls,
        payload: dict,
        *,
        agent_sources: dict[str, str] | None = None,
    ) -> dict:
        if "agents" not in payload or not isinstance(payload.get("agents"), dict):
            return payload

        valid_agents: dict[str, Any] = {}
        for agent_key, agent_data in payload["agents"].items():
            if not re.match(r"^agent-\d+$", agent_key):
                cls._warn(
                    "agent_settings",
                    f"Agent ID '{agent_key}' is malformed (must match ^agent-\\d+$). This agent will be ignored.",
                    source=_source_file_for_agent(agent_key, agent_sources),
                )
                continue
            valid_agents[agent_key] = agent_data

        payload["agents"] = valid_agents
        return payload

    @classmethod
    def check_duplicate_agent_names(
        cls,
        payload: dict,
        *,
        system_agents_config: dict[str, Any] | None = None,
        agent_sources: dict[str, str] | None = None,
    ) -> dict:
        if "agents" not in payload or not isinstance(payload.get("agents"), dict):
            return payload

        seen_usernames: dict[str, str] = {}
        seen_displaynames: dict[str, str] = {}

        reserved_system_names: dict[str, str] = {"orchestrator": "Orchestrator"}
        if isinstance(system_agents_config, dict):
            for sys_key, sys_cfg in system_agents_config.items():
                reserved_system_names[str(sys_key).strip().lower()] = f"system agent '{sys_key}'"
                if isinstance(sys_cfg, dict):
                    for field in ("username", "displayname"):
                        val = sys_cfg.get(field)
                        if isinstance(val, str) and val.strip():
                            reserved_system_names[val.strip().lower()] = f"system agent '{sys_key}' ({field})"

        for agent_key, agent_data in payload["agents"].items():
            if not isinstance(agent_data, dict):
                continue

            src = _source_file_for_agent(agent_key, agent_sources)
            username = agent_data.get("username")
            if isinstance(username, str) and username.strip():
                norm_u = username.strip().lower()
                if norm_u in seen_usernames:
                    cls._warn(
                        "duplicate_agent_name",
                        f"Duplicate agent username '{username}' (case-insensitive) found on IDs "
                        f"'{seen_usernames[norm_u]}' and '{agent_key}'. Consider renaming one of them.",
                        source=src,
                    )
                else:
                    seen_usernames[norm_u] = agent_key

                if norm_u in reserved_system_names:
                    cls._warn(
                        "duplicate_agent_name",
                        f"Agent '{agent_key}' username '{username}' collides (case-insensitive) with "
                        f"{reserved_system_names[norm_u]}.",
                        source=src,
                    )

            displayname = agent_data.get("displayname")
            if isinstance(displayname, str) and displayname.strip():
                norm_d = displayname.strip().lower()
                if norm_d in seen_displaynames:
                    cls._warn(
                        "duplicate_agent_name",
                        f"Duplicate agent displayname '{displayname}' (case-insensitive) found on IDs "
                        f"'{seen_displaynames[norm_d]}' and '{agent_key}'. Consider renaming one of them.",
                        source=src,
                    )
                else:
                    seen_displaynames[norm_d] = agent_key

                if norm_d in reserved_system_names:
                    cls._warn(
                        "duplicate_agent_name",
                        f"Agent '{agent_key}' displayname '{displayname}' collides (case-insensitive) with "
                        f"{reserved_system_names[norm_d]}.",
                        source=src,
                    )

        return payload

    @classmethod
    def check_missing_prompt_files(
        cls,
        payload: dict,
        personas_dir: Path,
        *,
        agent_sources: dict[str, str] | None = None,
    ) -> dict:
        if "agents" not in payload or not isinstance(payload.get("agents"), dict):
            return payload

        to_remove: list[str] = []
        for agent_key in payload["agents"]:
            prompt_path = personas_dir / f"{agent_key}.md"
            if not prompt_path.exists():
                cls._warn(
                    "personas",
                    f"Missing persona prompt file '{prompt_path.name}' for agent '{agent_key}'. Agent will be removed.",
                    source=_source_file_for_agent(agent_key, agent_sources),
                )
                to_remove.append(agent_key)

        for key in to_remove:
            del payload["agents"][key]

        return payload

    @classmethod
    def check_avatar_files(
        cls,
        payload: dict,
        *,
        avatars_dir: Path | None = None,
        engine_avatars_dir: Path | None = None,
        agent_sources: dict[str, str] | None = None,
    ) -> dict:
        if "agents" not in payload or not isinstance(payload.get("agents"), dict):
            return payload

        av_dir = avatars_dir if avatars_dir is not None else AVATARS_DIR
        eav_dir = engine_avatars_dir if engine_avatars_dir is not None else ENGINE_AVATARS_DIR
        if not av_dir.is_dir() and not eav_dir.is_dir():
            return payload

        for agent_key, agent_data in payload["agents"].items():
            if not isinstance(agent_data, dict):
                continue
            icon_url = agent_data.get("icon_url")
            if not isinstance(icon_url, str) or not icon_url.strip():
                continue
            if not _local_avatar_exists(icon_url, av_dir, eav_dir):
                cls._warn(
                    "avatars",
                    f"Agent '{agent_key}' avatar file '{icon_url}' not found in '{av_dir.name}/' or '{eav_dir.name}/'.",
                    source=_source_file_for_agent(agent_key, agent_sources),
                )

        return payload

    @classmethod
    def check_workflow_references(
        cls,
        payload: dict,
        workflows_dir: Path,
        engine_workflows_dir: Path | None = None,
        *,
        removed_default_agents: set[str] | None = None,
        active_workflow_id: str | None = None,
    ) -> dict:
        if "agents" not in payload or not isinstance(payload.get("agents"), dict):
            return payload

        known_ids = set(payload["agents"].keys())
        valid_modes = {m.value for m in OrchestrationMode}

        candidate_dirs: list[tuple[Path, bool]] = []
        seen_dirs: set[Path] = set()
        if engine_workflows_dir is not None and engine_workflows_dir.is_dir():
            resolved_eng = engine_workflows_dir.resolve()
            seen_dirs.add(resolved_eng)
            candidate_dirs.append((engine_workflows_dir, True))
        if workflows_dir is not None and workflows_dir.is_dir():
            resolved_user = workflows_dir.resolve()
            if resolved_user not in seen_dirs:
                seen_dirs.add(resolved_user)
                candidate_dirs.append((workflows_dir, False))

        if not candidate_dirs:
            return payload

        seen_ids: dict[str, Path] = {}
        seen_names: dict[str, Path] = {}

        for wf_dir, is_engine_dir in candidate_dirs:
            for wf_file in sorted(wf_dir.glob("*.json")):
                archived_path: Path | None = None
                try:
                    raw_text = wf_file.read_text(encoding="utf-8")
                except OSError as read_err:
                    cls._warn(
                        "workflows",
                        f"Could not read workflow file '{wf_file.name}': {read_err}. Skipping.",
                        source=wf_file.name,
                    )
                    continue

                dupes = cls.check_duplicate_ids_in_raw_json(raw_text, source_name=wf_file.name)
                if dupes:
                    archived_path = startup_diagnostics.archive_file(wf_file, reason="duplicate_workflow_json_keys")

                try:
                    wf_data = json.loads(raw_text)
                except (json.JSONDecodeError, ValueError) as parse_err:
                    archived_path = startup_diagnostics.archive_file(wf_file, reason="invalid_workflow_json")
                    cls._warn(
                        "workflows",
                        f"Could not parse workflow file '{wf_file.name}': {parse_err}. Skipping.",
                        source=wf_file.name,
                        archived_copy=str(archived_path) if archived_path else "",
                    )
                    continue

                if not isinstance(wf_data, dict):
                    archived_path = startup_diagnostics.archive_file(wf_file, reason="invalid_workflow_object")
                    cls._warn(
                        "workflows",
                        f"Workflow file '{wf_file.name}' does not contain a JSON object.",
                        source=wf_file.name,
                        archived_copy=str(archived_path) if archived_path else "",
                    )
                    continue

                raw_id = wf_data.get("id")
                wf_id = str(raw_id).strip() if isinstance(raw_id, str) and raw_id.strip() else wf_file.stem
                if isinstance(raw_id, str) and raw_id.strip() and raw_id.strip() != wf_file.stem:
                    cls._warn(
                        "workflows",
                        f"Workflow file '{wf_file.name}' declares id '{wf_id}' which differs from filename stem '{wf_file.stem}'.",
                        source=wf_file.name,
                    )

                if not is_engine_dir and wf_id in REQUIRED_DEFAULT_WORKFLOW_IDS:
                    archived_path = startup_diagnostics.archive_file(wf_file, reason="shadowed_default_workflow")
                    cls._warn(
                        "workflows",
                        f"Custom workflow '{wf_file.name}' attempts to shadow reserved system default '{wf_id}'.",
                        source=wf_file.name,
                        archived_copy=str(archived_path) if archived_path else "",
                    )
                elif wf_id in seen_ids:
                    if not is_engine_dir:
                        archived_path = startup_diagnostics.archive_file(wf_file, reason="duplicate_workflow_id")
                    cls._warn(
                        "workflows",
                        f"Duplicate workflow id '{wf_id}' in '{wf_file.name}' (already defined in '{seen_ids[wf_id].name}').",
                        source=wf_file.name,
                        archived_copy=str(archived_path) if archived_path else "",
                    )
                else:
                    seen_ids[wf_id] = wf_file

                raw_name = wf_data.get("name")
                if isinstance(raw_name, str) and raw_name.strip():
                    norm_name = raw_name.strip().lower()
                    if norm_name in seen_names:
                        cls._warn(
                            "workflows",
                            f"Duplicate workflow name '{raw_name.strip()}' in '{wf_file.name}' "
                            f"(already used in '{seen_names[norm_name].name}').",
                            source=wf_file.name,
                        )
                    else:
                        seen_names[norm_name] = wf_file

                raw_mode = wf_data.get("mode", OrchestrationMode.SANDWICH.value)
                mode_norm = str(raw_mode or "").strip().lower()
                if mode_norm not in valid_modes:
                    cls._warn(
                        "workflows",
                        f"Workflow '{wf_file.name}' has invalid mode '{raw_mode}' (expected one of {sorted(valid_modes)}).",
                        source=wf_file.name,
                    )
                elif mode_norm == OrchestrationMode.FIXED.value:
                    fixed_cfg = wf_data.get("fixed_config")
                    chain = fixed_cfg.get("chain") if isinstance(fixed_cfg, dict) else None
                    if not isinstance(chain, list) or not [c for c in chain if isinstance(c, str) and c.strip()]:
                        cls._warn(
                            "workflows",
                            f"Fixed-mode workflow '{wf_file.name}' has an empty or missing 'fixed_config.chain'.",
                            source=wf_file.name,
                        )

                refs: list[str] = []
                sandwich_cfg = wf_data.get("sandwich_config", {})
                if isinstance(sandwich_cfg, dict):
                    refs.extend(sandwich_cfg.get("start_chain", []))
                    refs.extend(sandwich_cfg.get("end_chain", []))
                fixed_cfg = wf_data.get("fixed_config", {})
                if isinstance(fixed_cfg, dict):
                    refs.extend(fixed_cfg.get("chain", []))

                removed_set = removed_default_agents or set()
                raw_active = active_workflow_id if active_workflow_id is not None else payload.get("workflow_config")
                active_wf_clean = str(raw_active).strip().removesuffix(".json") if isinstance(raw_active, str) and raw_active.strip() else None
                is_active_wf = active_wf_clean is not None and wf_id == active_wf_clean

                for ref in refs:
                    if isinstance(ref, str) and ref not in known_ids:
                        if is_engine_dir and not is_active_wf and ref in removed_set:
                            continue
                        cls._warn(
                            "workflows",
                            f"Workflow '{wf_file.stem}' references agent '{ref}' which is not present in agent_settings.",
                            source=wf_file.name,
                        )

                if is_active_wf and mode_norm == OrchestrationMode.FIXED.value:
                    fixed_cfg_obj = wf_data.get("fixed_config")
                    fixed_chain_raw = fixed_cfg_obj.get("chain") if isinstance(fixed_cfg_obj, dict) else None
                    if isinstance(fixed_chain_raw, list) and fixed_chain_raw:
                        remaining_chain = [c for c in fixed_chain_raw if isinstance(c, str) and c in known_ids]
                        if not remaining_chain:
                            cls._warn(
                                "workflows",
                                f"Active fixed workflow '{wf_id}' has no remaining agents after applying removed_default_agents.",
                                source=wf_file.name,
                            )

        return payload

    @classmethod
    def check_default_workflows_integrity(
        cls,
        payload: dict,
        workflows_dir: Path,
        backups_dir: Path | None = None,
        engine_workflows_dir: Path | None = None,
    ) -> dict:
        from config_store.workflow_manager import WorkflowManager

        if not workflows_dir.exists():
            workflows_dir.mkdir(parents=True, exist_ok=True)

        e_dir = engine_workflows_dir or ENGINE_WORKFLOWS_DIR
        wm = WorkflowManager(workflows_dir=workflows_dir, engine_workflows_dir=e_dir)

        for wf_id in REQUIRED_DEFAULT_WORKFLOW_IDS:
            existing_path = wm.get_workflow_file_path(wf_id)
            if existing_path is not None:
                continue

            preset = wm.get_workflow(wf_id)
            if preset is not None:
                logger.info(
                    "[INTEGRITY] Default workflow '%s' not found on disk in %s; using dynamic in-memory preset.",
                    wf_id,
                    e_dir,
                )
            else:
                msg = f"Default workflow '{wf_id}' could not be resolved on disk or dynamically."
                logger.error("[INTEGRITY] %s", msg)
                startup_diagnostics.record_warning("workflows", msg, source=wf_id)

        return payload

    @classmethod
    def check_system_settings_integrity(cls, data: dict) -> dict:
        if not isinstance(data, dict):
            cls._warn(
                "system_settings",
                "System settings payload is not a dictionary.",
                source="system_settings.json",
            )
            return data

        required_keys = (
            "default_fast_model",
            "default_reasoning_model",
            "max_discussion_turns",
            "max_tool_iterations",
            "strict_privacy_mode_enabled",
            "dialectical_stress_test",
            "debate_turn_pacing_seconds",
        )
        for k in required_keys:
            if k not in data:
                cls._warn(
                    "system_settings",
                    f"Required system setting '{k}' is missing from system_settings.json.",
                    source="system_settings.json",
                )

        for model_key in ("default_fast_model", "default_reasoning_model"):
            m_val = data.get(model_key)
            if isinstance(m_val, str) and m_val.strip() and "/" not in m_val:
                cls._warn(
                    "system_settings",
                    f"System setting '{model_key}' value '{m_val}' does not follow 'provider/model' format.",
                    source="system_settings.json",
                )

        rag = data.get("rag")
        if isinstance(rag, dict):
            max_c = rag.get("max_chunk_chars")
            overlap_c = rag.get("chunk_overlap_chars")
            min_c = rag.get("min_chunk_chars")
            if isinstance(max_c, (int, float)) and not isinstance(max_c, bool):
                if isinstance(overlap_c, (int, float)) and not isinstance(overlap_c, bool) and overlap_c >= max_c:
                    cls._warn(
                        "system_settings",
                        f"rag.chunk_overlap_chars ({overlap_c}) must be smaller than rag.max_chunk_chars ({max_c}).",
                        source="system_settings.json",
                    )
                if isinstance(min_c, (int, float)) and not isinstance(min_c, bool) and min_c >= max_c:
                    cls._warn(
                        "system_settings",
                        f"rag.min_chunk_chars ({min_c}) must be smaller than rag.max_chunk_chars ({max_c}).",
                        source="system_settings.json",
                    )

        oc = data.get("output_constraints")
        if isinstance(oc, dict):
            default_w = oc.get("default_max_words")
            short_w = oc.get("short_max_words")
            if (
                isinstance(default_w, (int, float))
                and not isinstance(default_w, bool)
                and isinstance(short_w, (int, float))
                and not isinstance(short_w, bool)
                and short_w > default_w
            ):
                cls._warn(
                    "system_settings",
                    f"output_constraints.short_max_words ({short_w}) exceeds default_max_words ({default_w}).",
                    source="system_settings.json",
                )

        if "log_level" in data:
            lvl = str(data.get("log_level", "")).strip().upper()
            if lvl not in _VALID_LOG_LEVELS:
                cls._warn(
                    "system_settings",
                    f"Unrecognized log_level '{data.get('log_level')}' in system_settings.json (expected one of {sorted(_VALID_LOG_LEVELS)}).",
                    source="system_settings.json",
                )

        if "guardrail_fail_mode" in data:
            gfm = str(data.get("guardrail_fail_mode", "")).strip().lower()
            if gfm not in _VALID_GUARDRAIL_MODES:
                cls._warn(
                    "system_settings",
                    f"Unrecognized guardrail_fail_mode '{data.get('guardrail_fail_mode')}' in system_settings.json (expected 'open' or 'closed').",
                    source="system_settings.json",
                )

        return data

    @classmethod
    def check_active_workflow_exists(
        cls,
        payload: dict,
        workflows_dir: Path,
        engine_workflows_dir: Path | None = None,
        *,
        active_workflow_id: str | None = None,
    ) -> dict:
        active_wf_id = active_workflow_id if active_workflow_id is not None else payload.get("workflow_config")
        if not active_wf_id:
            return payload

        from config_store.workflow_manager import WorkflowManager

        wm = WorkflowManager(workflows_dir=workflows_dir, engine_workflows_dir=engine_workflows_dir or ENGINE_WORKFLOWS_DIR)
        if not wm.get_workflow_file_path(active_wf_id):
            cls._warn(
                "workflows",
                f"Active workflow '{active_wf_id}' does not exist in workflows directory. Falling back to 'default_review_flow'.",
                source="agent_state.json",
            )
            if "workflow_config" in payload:
                payload["workflow_config"] = "default_review_flow"

        return payload

    @classmethod
    def check_orphaned_persona_files(
        cls,
        payload: dict,
        personas_dir: Path,
        *,
        removed_default_agents: set[str] | None = None,
    ) -> dict:
        if "agents" not in payload or not isinstance(payload.get("agents"), dict):
            return payload

        known_ids = set(payload["agents"].keys())
        removed = removed_default_agents or set()

        if not personas_dir.is_dir():
            return payload

        for md_file in sorted(personas_dir.glob("*.md")):
            agent_id = md_file.stem
            if not re.match(r"^agent-\d+$", agent_id):
                cls._warn(
                    "personas",
                    f"Stray or misnamed persona file '{md_file.name}' in personas directory does not match expected 'agent-<digits>.md' naming.",
                    source=md_file.name,
                )
            elif agent_id not in known_ids and agent_id not in removed:
                cls._warn(
                    "personas",
                    f"Orphaned persona file '{md_file.name}' has no corresponding entry in agent_settings.",
                    source=md_file.name,
                )

        return payload

    @classmethod
    def check_rag_knowledge_folders(
        cls,
        payload: dict,
        rag_knowledge_dir: Path | None = None,
        *,
        removed_default_agents: set[str] | None = None,
    ) -> dict:
        if "agents" not in payload or not isinstance(payload.get("agents"), dict):
            return payload

        rag_dir = rag_knowledge_dir if rag_knowledge_dir is not None else RAG_KNOWLEDGE_DIR
        if not rag_dir.is_dir():
            return payload

        known_ids = set(payload["agents"].keys())
        removed = removed_default_agents or set()
        for subdir in sorted(rag_dir.iterdir()):
            if not subdir.is_dir():
                continue
            if subdir.name == "shared" or subdir.name.startswith("."):
                continue
            if subdir.name not in known_ids and subdir.name not in removed:
                cls._warn(
                    "rag_knowledge",
                    f"RAG knowledge folder '{subdir.name}/' has no matching agent entry in agent_settings.",
                    source=subdir.name,
                )

        return payload

    @classmethod
    def check_model_strings(
        cls,
        payload: dict,
        *,
        agent_sources: dict[str, str] | None = None,
    ) -> dict:
        if "agents" not in payload or not isinstance(payload.get("agents"), dict):
            return payload

        for agent_key, agent_data in payload["agents"].items():
            if not isinstance(agent_data, dict):
                continue
            src = _source_file_for_agent(agent_key, agent_sources)
            model = agent_data.get("model", "")
            if not isinstance(model, str) or not model.strip():
                cls._warn(
                    "agent_settings",
                    f"Agent '{agent_key}' has an empty or missing 'model' field.",
                    source=src,
                )
            elif "/" not in model:
                cls._warn(
                    "agent_settings",
                    f"Agent '{agent_key}' model '{model}' does not follow 'provider/model' format.",
                    source=src,
                )

        return payload

    @classmethod
    def check_duplicate_ids_in_raw_json(
        cls,
        raw_json_text: str,
        source_name: str = "agent_settings.json",
    ) -> list[str]:
        duplicates: list[str] = []

        def _detect_dupes(pairs: list[tuple[str, Any]]) -> dict:
            seen: set[str] = set()
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in seen:
                    duplicates.append(key)
                    cls._warn(
                        "duplicate_json_key",
                        f"Duplicate JSON key '{key}' detected in {source_name}. "
                        "The later value silently overwrites the earlier one.",
                        source=source_name,
                    )
                seen.add(key)
                result[key] = value
            return result

        try:
            json.loads(raw_json_text, object_pairs_hook=_detect_dupes)
        except (json.JSONDecodeError, ValueError):
            pass

        return duplicates

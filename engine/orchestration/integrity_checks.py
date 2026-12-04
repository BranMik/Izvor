"""
Centralized application integrity checks module (L3).

Inherits settings/workflow integrity validation from ConfigIntegrityValidator (L1.5)
and adds runtime audit log chain verification (L2).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from config_store.integrity import ConfigIntegrityValidator
from config_store.startup_diagnostics import startup_diagnostics

logger = logging.getLogger(__name__)


class AppIntegrityValidator(ConfigIntegrityValidator):
    """Application startup and runtime integrity checks including audit log and skill cross-reference verification."""

    @classmethod
    def validate_skills_and_cross_references(
        cls,
        agents_config: dict[str, Any],
        system_agents_config: dict[str, Any],
        skill_registry: Any,
        mcp_servers: dict[str, Any] | None = None,
        agent_sources: dict[str, str] | None = None,
    ) -> list[str]:
        """
        Cross-checks loaded skills against agent assignments and configured MCP servers,
        and records any skill-reload warnings into startup_diagnostics.
        """
        warnings: list[str] = []

        def _emit(category: str, msg: str, *, source: str = "") -> None:
            warnings.append(msg)
            logger.warning("[INTEGRITY] %s", msg)
            startup_diagnostics.record_warning(category, msg, source=source)

        def _agent_source_file(agent_key: str) -> str:
            if agent_sources:
                src = agent_sources.get(agent_key)
                if src == "state_override":
                    return "agent_state.json"
                if src in ("custom", "custom_override"):
                    return "agent_settings_custom.json"
            return "agent_settings.json"

        for reload_msg in getattr(skill_registry, "get_last_reload_warnings", lambda: [])():
            warnings.append(reload_msg)
            startup_diagnostics.record_warning("skills", reload_msg, source="skill_registry")

        listed_skills = skill_registry.list_skills() if skill_registry is not None else []
        registered_skills = {s.name: s for s in listed_skills}

        if isinstance(agents_config, dict):
            for agent_key, cfg in agents_config.items():
                if not isinstance(cfg, dict):
                    continue
                raw_skills = cfg.get("skills", [])
                if not isinstance(raw_skills, list):
                    continue
                agent_src = _agent_source_file(agent_key)
                seen_agent_skills: set[str] = set()
                for sk_name in raw_skills:
                    if not isinstance(sk_name, str) or not sk_name.strip():
                        continue
                    clean_sk = sk_name.strip()
                    if clean_sk in seen_agent_skills:
                        _emit(
                            "skills",
                            f"Agent '{agent_key}' lists duplicate skill '{clean_sk}'.",
                            source=agent_src,
                        )
                    else:
                        seen_agent_skills.add(clean_sk)

                    sk_def = registered_skills.get(clean_sk)
                    if sk_def is None:
                        _emit(
                            "skills",
                            f"Agent '{agent_key}' references unknown skill '{clean_sk}'.",
                            source=agent_src,
                        )
                    elif sk_def.scope != "agent":
                        _emit(
                            "skills",
                            f"Agent '{agent_key}' assigns non-agent skill '{clean_sk}' (scope='{sk_def.scope}').",
                            source=agent_src,
                        )

        if isinstance(system_agents_config, dict):
            for sys_key, cfg in system_agents_config.items():
                if not isinstance(cfg, dict):
                    continue
                raw_skills = cfg.get("skills", [])
                if not isinstance(raw_skills, list):
                    continue
                seen_sys_skills: set[str] = set()
                for sk_name in raw_skills:
                    if not isinstance(sk_name, str) or not sk_name.strip():
                        continue
                    clean_sk = sk_name.strip()
                    if clean_sk in seen_sys_skills:
                        _emit(
                            "skills",
                            f"System agent '{sys_key}' lists duplicate skill '{clean_sk}'.",
                            source="system_agent_settings.json",
                        )
                    else:
                        seen_sys_skills.add(clean_sk)

                    sk_def = registered_skills.get(clean_sk)
                    if sk_def is None:
                        _emit(
                            "skills",
                            f"System agent '{sys_key}' references unknown skill '{clean_sk}'.",
                            source="system_agent_settings.json",
                        )
                    elif sk_def.scope == "prompt_modifier":
                        _emit(
                            "skills",
                            f"System agent '{sys_key}' assigns prompt_modifier skill '{clean_sk}' as a tool skill.",
                            source="system_agent_settings.json",
                        )

        mcp_map = mcp_servers if isinstance(mcp_servers, dict) else {}
        for sk_def in listed_skills:
            server_name = str(getattr(sk_def, "mcp_server", "") or "").strip()
            if not server_name:
                continue
            if server_name not in mcp_map:
                _emit(
                    "mcp",
                    f"Skill '{sk_def.name}' references unconfigured MCP server '{server_name}'.",
                    source=f"skills/{sk_def.name}",
                )
            else:
                srv_cfg = mcp_map[server_name]
                is_enabled = (
                    srv_cfg.get("enabled", True)
                    if isinstance(srv_cfg, dict)
                    else getattr(srv_cfg, "enabled", True)
                )
                if is_enabled is False:
                    _emit(
                        "mcp",
                        f"Skill '{sk_def.name}' references disabled MCP server '{server_name}'.",
                        source=f"skills/{sk_def.name}",
                    )

        return warnings

    @classmethod
    def check_audit_log_integrity(
        cls,
        audit_dir: Path | None = None,
        month: str | None = None,
    ) -> dict[str, Any]:
        """
        Validates the non-repudiable audit log cryptographic hash chain and HMAC key continuity.
        Returns a dictionary with status, errors, hmac_continuity, and verification details.
        """
        from services.audit_logger import (
            check_hmac_secret_continuity,
            verify_audit_log_integrity,
        )

        hmac_continuity = check_hmac_secret_continuity(audit_dir=audit_dir)
        if not hmac_continuity["matches"]:
            logger.warning(f"[INTEGRITY] AUDIT_HMAC_SECRET continuity check warning: {hmac_continuity['message']}")

        result = verify_audit_log_integrity(audit_dir=audit_dir, month=month)
        if not result.valid:
            for err in result.errors:
                logger.critical(f"[INTEGRITY] Audit log verification failed: {err}")
        else:
            logger.info(
                f"[INTEGRITY] Audit log chain verified successfully ({result.total_records} records in {len(result.scanned_files)} files)."
            )
        return {
            "valid": result.valid,
            "total_records": result.total_records,
            "scanned_files": result.scanned_files,
            "errors": result.errors,
            "last_verified_seq": result.last_verified_seq,
            "last_verified_hash": result.last_verified_hash,
            "hmac_continuity": hmac_continuity,
        }

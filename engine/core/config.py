"""
Core Configuration Module for Izvor.

Provides centralized environment resolution, workspace paths, default LLM model
specifications (from data/system_settings.json SSOT), and dynamic model getter
functions that read from agent_settings.json SSOT without circular dependencies.
"""

from collections.abc import Callable, Mapping
import copy
from datetime import timedelta, timezone, tzinfo
import logging
import os
from pathlib import Path
import tomllib
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

from .paths import (
    AGENT_SETTINGS_CUSTOM_FILE,
    AGENT_SETTINGS_FILE,
    AGENT_STATE_FILE,
    PROJECT_ROOT,
    PROMPTS_DIR,
    PYPROJECT_FILE,
    SYSTEM_AGENT_SETTINGS_FILE,
    SYSTEM_BACKUP_FILE,
    SYSTEM_SETTINGS_FILE,
)

_env_path = PROJECT_ROOT / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path)
else:
    load_dotenv()


logger = logging.getLogger(__name__)

SLACK_BOT_TOKEN = os.getenv("SLACK_BOT_TOKEN", "")
SLACK_SIGNING_SECRET = os.getenv("SLACK_SIGNING_SECRET", "")
SLACK_TEST_CHANNEL_ID = os.getenv("SLACK_TEST_CHANNEL_ID", "").strip()

_slack_bot_token_override: str | None = None


def configure_token(token: str | None) -> None:
    """Configures or clears an in-memory Slack bot token override for test isolation."""
    global _slack_bot_token_override
    _slack_bot_token_override = token


def reset_token() -> None:
    """Resets the in-memory Slack bot token override."""
    configure_token(None)


def get_slack_bot_token() -> str:
    """Returns the configured Slack bot token, checking in-memory override first."""
    if _slack_bot_token_override is not None:
        return _slack_bot_token_override
    return SLACK_BOT_TOKEN


_admin_slack_user_ids_override: set[str] | None = None
_production_override: bool | None = None
_admin_username_override: str | None = None
_admin_password_override: str | None = None


def set_admin_slack_user_ids_override(admin_ids: set[str] | list[str] | str | None) -> None:
    """Sets or clears an in-memory override for Slack admin user IDs (used for test isolation)."""
    global _admin_slack_user_ids_override
    if admin_ids is None:
        _admin_slack_user_ids_override = None
    elif isinstance(admin_ids, str):
        _admin_slack_user_ids_override = {x.strip() for x in admin_ids.split(",") if x.strip()}
    else:
        _admin_slack_user_ids_override = {str(x).strip() for x in admin_ids if str(x).strip()}


def get_admin_slack_user_ids() -> set[str]:
    """Returns the set of authorized Slack Admin User IDs from override or environment configuration."""
    if _admin_slack_user_ids_override is not None:
        return _admin_slack_user_ids_override
    raw = os.getenv("SLACK_ADMIN_USER_IDS", "").strip()
    if not raw:
        return set()
    return {x.strip() for x in raw.split(",") if x.strip()}


def is_slack_admin(user_id: str | None) -> bool:
    """
    Checks if a Slack user has administrative privileges.
    FAILS CLOSED: Returns False if user_id is empty or if no admin IDs are configured.
    """
    if not user_id:
        return False
    u = str(user_id).strip()
    return bool(u and u in get_admin_slack_user_ids())


def set_production_override(is_prod: bool | None) -> None:
    """Sets or clears an in-memory override for production environment detection."""
    global _production_override
    _production_override = is_prod


def is_production() -> bool:
    """
    Determines if the application is currently running in a production environment.
    Checks in-memory override first, then ENVIRONMENT, IZVOR_ENV, and APP_ENV.
    """
    if _production_override is not None:
        return _production_override
    env = os.getenv("ENVIRONMENT", os.getenv("IZVOR_ENV", os.getenv("APP_ENV", "development"))).strip().lower()
    return env in ("production", "prod")


# Tools workspace directory: defaults to project root (one directory above 'core' and 'services')
_raw_workspace = os.getenv("IZVOR_WORKSPACE_DIR", os.getenv("TOOLS_WORKSPACE_DIR", "")).strip()
if _raw_workspace and _raw_workspace != ".":
    _workspace_path = Path(_raw_workspace)
    TOOLS_WORKSPACE_DIR = (
        _workspace_path.resolve()
        if _workspace_path.is_absolute()
        else (PROJECT_ROOT / _workspace_path).resolve()
    )
else:
    TOOLS_WORKSPACE_DIR = PROJECT_ROOT


# Admin HTTP Basic Authentication credentials
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")


def set_admin_credentials_override(username: str | None = None, password: str | None = None) -> None:
    """Configures in-memory admin credentials override for test isolation."""
    global _admin_username_override, _admin_password_override
    _admin_username_override = username
    _admin_password_override = password


def get_admin_username() -> str:
    """Returns active admin username, checking in-memory override first."""
    if _admin_username_override is not None:
        return _admin_username_override
    return os.getenv("ADMIN_USERNAME", "admin")


def get_admin_password() -> str:
    """Returns active admin password, checking in-memory override first."""
    if _admin_password_override is not None:
        return _admin_password_override
    return os.getenv("ADMIN_PASSWORD", "")

# Placeholder default for the public base URL used to resolve relative avatar icon paths.
# Slack fetches icon_url server-side, so this MUST be a publicly reachable URL (e.g. the
# Cloudflare tunnel hostname); the placeholder never resolves from Slack's servers.
DEFAULT_BASE_AVATAR_URL = "https://izvor.local/"

_base_avatar_url_placeholder_warned = False


def get_base_avatar_url(env: Mapping[str, str] | None = None) -> str:
    """
    Returns the public base URL (with trailing slash) for resolving relative avatar icon URLs.
    Reads the BASE_AVATAR_URL env var at call time (or from injected env) so tests/deployments
    can override it via env.
    Warns once if the placeholder default is still in use, since Slack cannot fetch from it.
    """
    global _base_avatar_url_placeholder_warned
    active_env = env if env is not None else os.environ
    raw = active_env.get("BASE_AVATAR_URL", "")
    if not raw or raw.rstrip("/") + "/" == DEFAULT_BASE_AVATAR_URL:
        if not _base_avatar_url_placeholder_warned:
            _base_avatar_url_placeholder_warned = True
            logger.warning(
                "[CONFIG] BASE_AVATAR_URL is not set (or still the placeholder '%s'). "
                "Slack will NOT be able to load agent avatar icons. Set it to the public URL of this app "
                "(e.g. the Cloudflare tunnel hostname).",
                DEFAULT_BASE_AVATAR_URL,
            )
    return (raw or DEFAULT_BASE_AVATAR_URL).rstrip("/") + "/"


def resolve_avatar_url(icon_url: str | None, env: Mapping[str, str] | None = None) -> str | None:
    """
    Resolves an agent's avatar icon URL.
    If icon_url is a relative path (e.g. 'avatars/image_43.png'), prepends the public
    BASE_AVATAR_URL (see get_base_avatar_url).
    If icon_url is already an absolute HTTP/HTTPS URL, returns it as is.
    """
    if not icon_url:
        return None
    icon_str = str(icon_url).strip()
    if icon_str.startswith(("http://", "https://")):
        return icon_str
    return f"{get_base_avatar_url(env=env)}{icon_str.lstrip('/')}"


# Usage channel configuration
USAGE_CHANNEL_NAME = os.getenv("USAGE_CHANNEL_NAME", "izvor-usage")
USAGE_CHANNEL_ID = os.getenv("USAGE_CHANNEL_ID", "")

# Report timezone configuration (defaults to Central European Time: Europe/Zagreb)
REPORT_TIMEZONE = os.getenv("IZVOR_TIMEZONE", "Europe/Zagreb")
_report_timezone_override: tzinfo | None = None
_CET_FALLBACK = timezone(timedelta(hours=1), "CET")


def configure_report_timezone(tz: str | tzinfo | None) -> None:
    """Configures or clears an in-memory report timezone override for tests and DI."""
    global _report_timezone_override
    if tz is None:
        _report_timezone_override = None
    elif isinstance(tz, tzinfo):
        _report_timezone_override = tz
    else:
        _report_timezone_override = ZoneInfo(str(tz).strip())


def reset_report_timezone() -> None:
    """Resets the in-memory report timezone override."""
    global _report_timezone_override
    _report_timezone_override = None


def get_report_timezone() -> tzinfo:
    """Returns the configured report tzinfo (defaulting to Europe/Zagreb CET/CEST)."""
    if _report_timezone_override is not None:
        return _report_timezone_override
    tz_name = os.getenv("IZVOR_TIMEZONE", REPORT_TIMEZONE).strip() or "Europe/Zagreb"
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        logger.warning(
            "[CONFIG] Invalid or unavailable IZVOR_TIMEZONE '%s'; falling back to fixed CET (UTC+1).",
            tz_name,
        )
        return _CET_FALLBACK


def _load_system_agents_from_ssot() -> dict[str, dict[str, Any]]:
    """Loads system_agents mapping directly from engine/settings/system_agent_settings.json SSOT."""
    settings_file = SYSTEM_AGENT_SETTINGS_FILE
    if not settings_file.exists():
        return {}
    try:
        import json

        with open(settings_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw = data.get("system_agents", {})
        if isinstance(raw, dict):
            return {k: v for k, v in raw.items() if isinstance(v, dict)}
    except (OSError, json.JSONDecodeError, UnicodeError, AttributeError, ValueError) as e:
        logger.debug(f"[CONFIG] System agent settings load error: {e}")
    return {}


def merge_agent_catalog(
    base_agents: Mapping[str, Any],
    custom_data: Mapping[str, Any] | None = None,
    state_data: Mapping[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], set[str], dict[str, str]]:
    """
    Merges base OOB agents, optional custom overlay (removed_default_agents + agent overrides/additions),
    and optional runtime state overrides (model_overrides, skill_overrides).
    Returns (merged_agents, removed_default_ids, agent_sources).
    """
    removed_default_ids: set[str] = set()
    if isinstance(custom_data, Mapping):
        raw_removed = custom_data.get("removed_default_agents")
        if isinstance(raw_removed, list):
            for entry in raw_removed:
                if isinstance(entry, str) and entry.strip():
                    removed_default_ids.add(entry.strip())

    merged: dict[str, dict[str, Any]] = {}
    agent_sources: dict[str, str] = {}

    for raw_id, raw_cfg in base_agents.items():
        if not isinstance(raw_id, str) or not isinstance(raw_cfg, Mapping):
            continue
        aid = raw_id.strip()
        if not aid or aid in removed_default_ids:
            continue
        merged[aid] = copy.deepcopy(dict(raw_cfg))
        agent_sources[aid] = "base"

    if isinstance(custom_data, Mapping):
        raw_custom_agents = custom_data.get("agents")
        if isinstance(raw_custom_agents, Mapping):
            for raw_id, raw_cfg in raw_custom_agents.items():
                if not isinstance(raw_id, str) or not isinstance(raw_cfg, Mapping):
                    continue
                aid = raw_id.strip()
                if not aid or aid in removed_default_ids:
                    continue
                if aid in merged:
                    for field_k, field_v in raw_cfg.items():
                        merged[aid][str(field_k)] = copy.deepcopy(field_v)
                    agent_sources[aid] = "custom_override"
                else:
                    merged[aid] = copy.deepcopy(dict(raw_cfg))
                    agent_sources[aid] = "custom"

    if isinstance(state_data, Mapping):
        raw_model_overrides = state_data.get("model_overrides")
        if isinstance(raw_model_overrides, Mapping):
            for raw_id, model_val in raw_model_overrides.items():
                if isinstance(raw_id, str) and isinstance(model_val, str) and model_val.strip():
                    aid = raw_id.strip()
                    if aid in merged:
                        merged[aid]["model"] = model_val.strip()

        raw_skill_overrides = state_data.get("skill_overrides")
        if isinstance(raw_skill_overrides, Mapping):
            for raw_id, skills_val in raw_skill_overrides.items():
                if isinstance(raw_id, str) and isinstance(skills_val, list):
                    aid = raw_id.strip()
                    if aid in merged:
                        merged[aid]["skills"] = [
                            s.strip() for s in skills_val if isinstance(s, str) and s.strip()
                        ]

    return merged, removed_default_ids, agent_sources


def _read_optional_json_dict(file_path: Path) -> dict[str, Any] | None:
    if not file_path.exists():
        return None
    try:
        import json

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except (OSError, ValueError, UnicodeError) as e:
        logger.debug(f"[CONFIG] Optional settings load error ({file_path.name}): {e}")
    return None


def _load_agents_from_ssot() -> dict[str, dict[str, Any]]:
    """Loads agents mapping from base agent_settings.json merged with optional custom overlay and state overrides."""
    base_data = _read_optional_json_dict(AGENT_SETTINGS_FILE)
    if not base_data:
        return {}
    raw_agents = base_data.get("agents")
    if not isinstance(raw_agents, Mapping):
        return {}
    custom_data = _read_optional_json_dict(AGENT_SETTINGS_CUSTOM_FILE)
    state_data = _read_optional_json_dict(AGENT_STATE_FILE)
    merged, _, _ = merge_agent_catalog(raw_agents, custom_data=custom_data, state_data=state_data)
    return merged


def _load_orchestrator_from_ssot() -> dict[str, Any]:
    """Loads orchestrator mapping directly from engine/settings/system_agent_settings.json SSOT."""
    settings_file = SYSTEM_AGENT_SETTINGS_FILE
    if not settings_file.exists():
        return {}
    try:
        import json

        with open(settings_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw = data.get("orchestrator", {})
        if isinstance(raw, dict):
            return dict(raw)
    except (OSError, json.JSONDecodeError, UnicodeError, AttributeError, ValueError) as e:
        logger.debug(f"[CONFIG] Orchestrator settings load error: {e}")
    return {}


# Shared in-memory configuration maps (populated from config/settings/agent_settings.json SSOT)
AGENTS_CONFIG: dict[str, dict[str, Any]] = _load_agents_from_ssot()
SYSTEM_AGENTS_CONFIG: dict[str, dict[str, Any]] = _load_system_agents_from_ssot()
ORCHESTRATOR_CONFIG: dict[str, Any] = _load_orchestrator_from_ssot()


def _load_default_models_from_ssot(
    settings_file: Path | None = None,
    backup_file: Path | None = None,
) -> tuple[str, str]:
    """Loads default_fast_model and default_reasoning_model from config/settings/system_settings.json (or backup) SSOT."""
    import json

    primary = settings_file if settings_file is not None else SYSTEM_SETTINGS_FILE
    backup = backup_file if backup_file is not None else SYSTEM_BACKUP_FILE

    candidates = [p for p in (primary, backup) if p is not None]
    if not any(p.exists() for p in candidates):
        raise FileNotFoundError(
            f"Required system settings file not found: {primary} (backup: {backup})."
        )

    last_err: str | None = None
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                last_err = f"Expected JSON object in {candidate}, got {type(data).__name__}"
                continue
            fast = str(data.get("default_fast_model", "") or "").strip()
            reasoning = str(data.get("default_reasoning_model", "") or "").strip()
            return fast, reasoning
        except (OSError, json.JSONDecodeError, ValueError) as e:
            last_err = f"{candidate}: {e}"
            logger.debug(f"[CONFIG] System settings default models load error ({candidate}): {e}")

    raise RuntimeError(
        f"Failed to load default models from {primary} (backup: {backup}): {last_err}"
    )


_fast_model_provider: Callable[[], str] | None = None
_reasoning_model_provider: Callable[[], str] | None = None


def set_default_model_providers(
    fast_provider: Callable[[], str] | None = None,
    reasoning_provider: Callable[[], str] | None = None,
) -> None:
    """Injectable providers for default models, decoupling core/config from orchestration."""
    global _fast_model_provider, _reasoning_model_provider
    if fast_provider is not None:
        _fast_model_provider = fast_provider
    if reasoning_provider is not None:
        _reasoning_model_provider = reasoning_provider


def reset_default_model_providers() -> None:
    """Clears injectable default model providers (used for isolated unit tests)."""
    global _fast_model_provider, _reasoning_model_provider
    _fast_model_provider = None
    _reasoning_model_provider = None


def get_default_fast_model() -> str:
    """Returns the system-level default fast LLM model dynamically from SSOT."""
    if _fast_model_provider is not None:
        val = str(_fast_model_provider() or "").strip()
        if not val:
            raise RuntimeError(
                f"Configured fast model provider returned empty 'default_fast_model' (expected in {SYSTEM_SETTINGS_FILE})."
            )
        return val
    fast, _ = _load_default_models_from_ssot()
    if not fast:
        raise RuntimeError(
            f"Missing or empty required setting 'default_fast_model' in {SYSTEM_SETTINGS_FILE}."
        )
    return fast


def get_default_reasoning_model() -> str:
    """Returns the system-level default reasoning LLM model dynamically from SSOT."""
    if _reasoning_model_provider is not None:
        val = str(_reasoning_model_provider() or "").strip()
        if not val:
            raise RuntimeError(
                f"Configured reasoning model provider returned empty 'default_reasoning_model' (expected in {SYSTEM_SETTINGS_FILE})."
            )
        return val
    _, reasoning = _load_default_models_from_ssot()
    if not reasoning:
        raise RuntimeError(
            f"Missing or empty required setting 'default_reasoning_model' in {SYSTEM_SETTINGS_FILE}."
        )
    return reasoning


def get_system_agent_model(name: str, fallback: str = "") -> str:
    """
    Retrieves the configured LLM model for a system agent from SSOT (data/agent_settings.json).
    Allows environment variable override (e.g. THREAD_NOTES_MODEL, INTENT_EXTRACTOR_MODEL,
    LANGUAGE_DETECTOR_MODEL) only if explicitly defined in the environment.
    """
    env_var_key = f"{name.upper()}_MODEL"
    env_val = os.getenv(env_var_key)
    if env_val and env_val.strip():
        return env_val.strip()

    # 1. Check in-memory shared SYSTEM_AGENTS_CONFIG
    sys_cfg = SYSTEM_AGENTS_CONFIG.get(name, {})
    if isinstance(sys_cfg, dict) and sys_cfg.get("model"):
        return str(sys_cfg["model"]).strip()

    # 2. Direct load from SSOT file (data/agent_settings.json)
    ssot_agents = _load_system_agents_from_ssot()
    if name in ssot_agents:
        entry = ssot_agents[name]
        if isinstance(entry, dict) and entry.get("model"):
            SYSTEM_AGENTS_CONFIG[name] = entry
            return str(entry["model"]).strip()

    return fallback or get_orchestrator_fast_model()


def get_orchestrator_fast_model(fallback: str | None = None) -> str:
    """Retrieves the fast_model configured for the Orchestrator from env, in-memory ORCHESTRATOR_CONFIG, or SSOT."""
    effective_fallback = fallback or get_default_fast_model()
    env_val = os.getenv("ORCHESTRATOR_FAST_MODEL")
    if env_val and env_val.strip():
        return env_val.strip()

    # 1. Check in-memory shared ORCHESTRATOR_CONFIG
    if isinstance(ORCHESTRATOR_CONFIG, dict) and ORCHESTRATOR_CONFIG.get("fast_model"):
        return str(ORCHESTRATOR_CONFIG["fast_model"]).strip()

    # 2. Check direct SSOT file
    ssot_orch = _load_orchestrator_from_ssot()
    if isinstance(ssot_orch, dict) and ssot_orch.get("fast_model"):
        ORCHESTRATOR_CONFIG.update(ssot_orch)
        return str(ssot_orch["fast_model"]).strip()

    return effective_fallback


def get_orchestrator_reasoning_model(fallback: str | None = None) -> str:
    """Retrieves the reasoning_model configured for the Orchestrator from env, in-memory ORCHESTRATOR_CONFIG, or SSOT."""
    effective_fallback = fallback or get_default_reasoning_model()
    env_val = os.getenv("ORCHESTRATOR_REASONING_MODEL")
    if env_val and env_val.strip():
        return env_val.strip()

    # 1. Check in-memory shared ORCHESTRATOR_CONFIG
    if isinstance(ORCHESTRATOR_CONFIG, dict) and ORCHESTRATOR_CONFIG.get("reasoning_model"):
        return str(ORCHESTRATOR_CONFIG["reasoning_model"]).strip()

    # 2. Check direct SSOT file
    ssot_orch = _load_orchestrator_from_ssot()
    if isinstance(ssot_orch, dict) and ssot_orch.get("reasoning_model"):
        ORCHESTRATOR_CONFIG.update(ssot_orch)
        return str(ssot_orch["reasoning_model"]).strip()

    return effective_fallback


# System / Utility Agent prompts (lazily built to prevent circular imports with prompts)
_CACHED_PROMPTS: dict[str, str] = {}


def get_pricing_agent_prompt() -> str:
    if "pricing_agent" not in _CACHED_PROMPTS:
        prompt_file = PROMPTS_DIR / "system_agents" / "Pricing_Agent.md"
        if not prompt_file.exists():
            raise FileNotFoundError(f"Missing required system prompt file: {prompt_file}")
        _CACHED_PROMPTS["pricing_agent"] = prompt_file.read_text(encoding="utf-8")
    return _CACHED_PROMPTS["pricing_agent"]


_max_discussion_turns_provider: Callable[[], int] | None = None


def set_max_discussion_turns_provider(provider: Callable[[], int] | None) -> None:
    """Injectable provider for max discussion turns, decoupling core/config from orchestration."""
    global _max_discussion_turns_provider
    _max_discussion_turns_provider = provider


def get_max_discussion_turns() -> int:
    """Returns max discussion turns from system_settings.json (SSOT)."""
    if _max_discussion_turns_provider is not None:
        try:
            return _max_discussion_turns_provider()
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(f"[CONFIG] Max discussion turns provider fallback: {exc}")
    try:
        import json

        settings_file = SYSTEM_SETTINGS_FILE
        if settings_file.exists():
            with open(settings_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return int(data.get("max_discussion_turns", 20))
    except (OSError, ValueError, TypeError) as exc:
        logger.debug(f"[CONFIG] Failed reading max_discussion_turns from SSOT: {exc}")
    return 20


TOOL_INTERMEDIATE_UPDATE_DELAY_SECONDS = float(
    os.getenv("TOOL_INTERMEDIATE_UPDATE_DELAY_SECONDS", "5.0")
)

_internal_revisor_enabled_override: bool | None = None
_internal_revisor_enabled_provider: Callable[[], bool] | None = None


def set_internal_revisor_enabled_override(enabled: bool | None) -> None:
    """Sets or clears an in-memory override for is_internal_revisor_enabled."""
    global _internal_revisor_enabled_override
    _internal_revisor_enabled_override = enabled


def set_internal_revisor_enabled_provider(provider: Callable[[], bool] | None) -> None:
    """Wires an in-memory provider for is_internal_revisor_enabled from SystemSettingsManager."""
    global _internal_revisor_enabled_provider
    _internal_revisor_enabled_provider = provider


def is_internal_revisor_enabled() -> bool:
    """Checks if InternalRevisor is enabled via override, wired settings provider, or SSOT file."""
    if _internal_revisor_enabled_override is not None:
        return _internal_revisor_enabled_override
    if _internal_revisor_enabled_provider is not None:
        try:
            return bool(_internal_revisor_enabled_provider())
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(f"[CONFIG] InternalRevisor provider fallback: {exc}")
    settings_file = SYSTEM_SETTINGS_FILE
    if not settings_file.exists():
        return True
    try:
        import json
        with open(settings_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return bool(data.get("internal_revisor_enabled", True))
    except (OSError, json.JSONDecodeError, ValueError) as e:
        logger.debug(f"[CONFIG] System settings load error: {e}")
        return True

def get_app_version(pyproject_path: Path | None = None) -> str:
    """Reads and returns the stripped [project].version string from pyproject.toml (SSOT)."""
    target = pyproject_path if pyproject_path is not None else PYPROJECT_FILE
    if not target.is_file():
        raise FileNotFoundError(f"Missing pyproject.toml at {target}")
    with open(target, "rb") as f:
        data = tomllib.load(f)
    project = data.get("project")
    if not isinstance(project, dict):
        raise ValueError(f"Missing [project] table in {target}")
    version = project.get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f"Missing or invalid [project].version in {target}")
    return version.strip()


__all__ = [
    "PROJECT_ROOT",
    "get_app_version",
    "logger",
    "SLACK_BOT_TOKEN",
    "configure_token",
    "reset_token",
    "get_slack_bot_token",
    "SLACK_SIGNING_SECRET",
    "SLACK_TEST_CHANNEL_ID",
    "TOOLS_WORKSPACE_DIR",
    "ADMIN_USERNAME",
    "ADMIN_PASSWORD",
    "get_admin_username",
    "get_admin_password",
    "set_admin_credentials_override",
    "set_admin_slack_user_ids_override",
    "set_production_override",
    "DEFAULT_BASE_AVATAR_URL",
    "get_base_avatar_url",
    "USAGE_CHANNEL_NAME",
    "USAGE_CHANNEL_ID",
    "REPORT_TIMEZONE",
    "get_report_timezone",
    "configure_report_timezone",
    "reset_report_timezone",
    "AGENTS_CONFIG",
    "SYSTEM_AGENTS_CONFIG",
    "ORCHESTRATOR_CONFIG",
    "merge_agent_catalog",
    "TOOL_INTERMEDIATE_UPDATE_DELAY_SECONDS",
    "resolve_avatar_url",
    "get_default_fast_model",
    "get_default_reasoning_model",
    "get_system_agent_model",
    "get_orchestrator_fast_model",
    "get_orchestrator_reasoning_model",
    "get_pricing_agent_prompt",
    "is_internal_revisor_enabled",
    "set_internal_revisor_enabled_override",
    "set_internal_revisor_enabled_provider",
]



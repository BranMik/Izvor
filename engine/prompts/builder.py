import json
import logging
import re
from functools import cache
from pathlib import Path
from typing import Any

from config_store.agent_settings import (
    get_agents_config,
    set_prompt_builder_hook,
    settings_manager,
)
from config_store.app_settings import get_workspace_context
from config_store.system_settings import get_output_max_words
from core.models import is_dialectical_system_agent
from core.paths import (
    PERSONAS_DIR,
    PROMPT_TEMPLATES_DIR,
    PROMPTS_DIR,
    SYSTEM_AGENTS_DIR,
)

logger = logging.getLogger(__name__)

SHARED_DIR = PROMPTS_DIR / "shared"


@cache
def _read_prompt_file_cached(path_str: str, mtime_ns: int) -> str:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def _read_prompt_file(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    mtime_ns = path.stat().st_mtime_ns
    return _read_prompt_file_cached(str(path.resolve()), mtime_ns)


@cache
def _load_system_prompt_cached(path_str: str, mtime_ns: int) -> str:
    return Path(path_str).read_text(encoding="utf-8").strip()


def load_system_prompt(name: str) -> str:
    """Loads a system agent prompt markdown file from SYSTEM_AGENTS_DIR with caching; fails fast if missing."""
    file_path = SYSTEM_AGENTS_DIR / f"{name}.md"
    if not file_path.exists():
        raise FileNotFoundError(f"System prompt file not found: {file_path}")
    mtime_ns = file_path.stat().st_mtime_ns
    return _load_system_prompt_cached(str(file_path.resolve()), mtime_ns)


@cache
def _load_prompt_templates_cached(path_str: str, mtime_ns: int) -> tuple[tuple[str, str], ...]:
    raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in raw.items()
    ):
        raise ValueError(
            f"Prompt template file must be a flat JSON object of string values: {path_str}"
        )
    return tuple(raw.items())


def load_prompt_templates(name: str) -> dict[str, str]:
    """Loads a keyed JSON prompt template map from PROMPT_TEMPLATES_DIR with mtime caching."""
    file_path = PROMPT_TEMPLATES_DIR / f"{name}.json"
    if not file_path.exists():
        raise FileNotFoundError(f"Prompt template file not found: {file_path}")
    mtime_ns = file_path.stat().st_mtime_ns
    return dict(_load_prompt_templates_cached(str(file_path.resolve()), mtime_ns))


def render_prompt_template(name: str, key: str, **kwargs: Any) -> str:
    """Loads key from PROMPT_TEMPLATES_DIR/<name>.json and formats with kwargs when provided."""
    templates = load_prompt_templates(name)
    if key not in templates:
        raise KeyError(f"Prompt template key '{key}' not found in '{name}.json'")
    template = templates[key]
    return template.format(**kwargs) if kwargs else template


def get_short_output_agents() -> set[str]:
    """Dynamically returns agent keys configured with is_short_output: true from settings_manager."""
    try:
        cfg = settings_manager.get_agents_config()
        if cfg:
            return {k for k, v in cfg.items() if isinstance(v, dict) and v.get("is_short_output") is True}
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[PROMPT BUILDER] Error retrieving short output agents: {e}")
    return set()


def is_short_output_agent(agent_key: str) -> bool:
    """Checks whether an agent is configured with is_short_output: true dynamically from SSOT."""
    try:
        agent_cfg = settings_manager.get_agent(agent_key)
        if agent_cfg and agent_cfg.get("is_short_output") is True:
            return True
        cfg = settings_manager.get_agents_config().get(agent_key)
        if cfg and cfg.get("is_short_output") is True:
            return True
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[PROMPT BUILDER] Dynamic short output check fallback: {e}")
    return agent_key in get_short_output_agents()


def get_system_agents() -> set[str]:
    """Dynamically queries system agents from settings_manager / core.config."""
    system_keys: set[str] = {"orchestrator", "Orchestrator"}
    try:
        for k, v in settings_manager.system_agents_config.items():
            system_keys.add(k)
            if isinstance(v, dict) and v.get("agent_key"):
                system_keys.add(str(v["agent_key"]))
        for k, v in settings_manager.get_agents_config().items():
            if isinstance(v, dict) and v.get("is_system_agent") is True:
                system_keys.add(k)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[PROMPT BUILDER] Error loading system agents: {e}")
    return system_keys


def is_system_agent(agent_key: str) -> bool:
    """Checks whether an agent is configured as a system agent via metadata or settings."""
    if agent_key in ("orchestrator", "Orchestrator"):
        return True
    try:
        if settings_manager.is_system_agent(agent_key):
            return True
        agent_cfg = settings_manager.get_agent(agent_key)
        if agent_cfg and agent_cfg.get("is_system_agent") is True:
            return True
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[PROMPT BUILDER] Dynamic system agent check fallback: {e}")

    if agent_key in get_system_agents():
        return True

    # Runtime fallback lookup against core.config.SYSTEM_AGENTS_CONFIG
    try:
        from core.config import SYSTEM_AGENTS_CONFIG

        if agent_key in SYSTEM_AGENTS_CONFIG:
            return True
        for k, entry in SYSTEM_AGENTS_CONFIG.items():
            if isinstance(entry, dict):
                if entry.get("agent_key") == agent_key:
                    return True
                if k == agent_key and entry.get("is_system_agent") is True:
                    return True
    except (ImportError, AttributeError, KeyError, TypeError) as e:
        logger.debug(f"[PROMPT BUILDER] Runtime system agent lookup skipped: {e}")

    return False


COMPACT_WORD_THRESHOLD = 60
_OUTPUT_CONTRACT_RE = re.compile(r"\s*<output_contract>[\s\S]*?</output_contract>\s*", re.IGNORECASE)


def _strip_output_contract(persona_content: str) -> str:
    """Removes the <output_contract> section when a tight word limit overrides multi-section formatting."""
    return _OUTPUT_CONTRACT_RE.sub("\n", persona_content).strip()


def _format_word_constraints(max_words: int | None = None, min_words: int | None = None) -> str:
    constraints = []
    if min_words is not None:
        constraints.append(render_prompt_template("output_constraints", "min_words_rule", min_words=min_words))
    if max_words is not None:
        constraints.append(render_prompt_template("output_constraints", "max_words_rule", max_words=max_words))
    return "\n".join(constraints)


def _resolve_configured_max_words(
    use_short: bool,
    default_max_words: int | None = None,
    short_max_words: int | None = None,
) -> int:
    """Resolves the configured default or short output word limit clamped to INT_MODIFIER_BOUNDS['max_words']."""
    from core.models import INT_MODIFIER_BOUNDS

    min_b, max_b = INT_MODIFIER_BOUNDS["max_words"]
    override = short_max_words if use_short else default_max_words
    if override is not None:
        return max(min_b, min(max_b, int(override)))
    try:
        return max(min_b, min(max_b, int(get_output_max_words(is_short=use_short))))
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[PROMPT BUILDER] Falling back to default output_constraints limit: {e}")
        return 100 if use_short else 200


def _build_output_constraints(
    agent_key: str,
    max_words: int | None = None,
    min_words: int | None = None,
    is_short_output: bool | None = None,
    default_max_words: int | None = None,
    short_max_words: int | None = None,
) -> tuple[str, bool]:
    """
    Constructs the <output_and_length_constraints> block and returns (block, is_compact_mode).
    Uses system_settings output_constraints limits when max_words/min_words are not explicitly set.
    When the active max_words (explicit or configured) < COMPACT_WORD_THRESHOLD, switches to compact
    mode (omits 3-part bullets and signals that persona <output_contract> formatting is overridden).
    When max_words >= COMPACT_WORD_THRESHOLD or only min_words is set, preserves shared structural
    rules (Rules 2-4) while replacing Rule 1 with the active bounds.
    """
    use_short = is_short_output if is_short_output is not None else is_short_output_agent(agent_key)
    base_constraints = _read_prompt_file(SHARED_DIR / "output_constraints.md")

    if max_words is not None:
        effective_max: int | None = max_words
    elif min_words is not None:
        effective_max = None
    else:
        effective_max = _resolve_configured_max_words(
            use_short=use_short,
            default_max_words=default_max_words,
            short_max_words=short_max_words,
        )

    word_constraints = _format_word_constraints(max_words=effective_max, min_words=min_words)
    if not word_constraints:
        return base_constraints, False

    if effective_max is not None and effective_max < COMPACT_WORD_THRESHOLD:
        compact_block = render_prompt_template(
            "output_constraints",
            "compact_override_block",
            word_constraints=word_constraints,
        )
        return compact_block, True

    updated_constraints = re.sub(
        r"^1\.\s*Hard Limit:.*$",
        f"1. {word_constraints}",
        base_constraints,
        count=1,
        flags=re.MULTILINE,
    )
    return updated_constraints, False


def build_agent_prompt(
    agent_key: str,
    max_words: int | None = None,
    min_words: int | None = None,
    skills: list[str] | None = None,
    modifiers: dict[str, Any] | None = None,
    is_short_output: bool | None = None,
    channel_id: str | None = None,
    thread_ts: str | None = None,
    default_max_words: int | None = None,
    short_max_words: int | None = None,
    personas_dir: Path | None = None,
) -> str:
    """
    Builds the complete system prompt for a given agent by combining
    its persona definition with shared constraints, nomination rules,
    and equipped skills guidelines where appropriate.

    If max_words or min_words is specified:
    - Uses output_constraints.md Rules 2-4 with updated Rule 1 bounds
      (or switches to compact mode and strips persona <output_contract> when max_words < COMPACT_WORD_THRESHOLD).
    """
    persona_file_sys = SYSTEM_AGENTS_DIR / f"{agent_key}.md"
    if persona_file_sys.exists():
        persona_content = _read_prompt_file(persona_file_sys)
        if not is_dialectical_system_agent(agent_key):
            return f"\n{persona_content}\n\n"
    else:
        persona_file = (personas_dir or PERSONAS_DIR) / f"{agent_key}.md"
        persona_content = _read_prompt_file(persona_file)

        # Support agents with self-contained prompts driven by metadata
        if is_system_agent(agent_key) and not is_dialectical_system_agent(agent_key):
            return f"\n{persona_content}\n\n"

    effective_max = max_words
    effective_min = min_words
    if modifiers:
        mod_max = modifiers.get("max_words")
        if effective_max is None and isinstance(mod_max, int) and not isinstance(mod_max, bool):
            effective_max = mod_max
        mod_min = modifiers.get("min_words")
        if effective_min is None and isinstance(mod_min, int) and not isinstance(mod_min, bool):
            effective_min = mod_min

    output_constraints, is_compact_mode = _build_output_constraints(
        agent_key,
        max_words=effective_max,
        min_words=effective_min,
        is_short_output=is_short_output,
        default_max_words=default_max_words,
        short_max_words=short_max_words,
    )
    if is_compact_mode:
        persona_content = _strip_output_contract(persona_content)

    nomination_rules = _read_prompt_file(SHARED_DIR / "nomination_rules.md")
    fixed_constraints = _read_prompt_file(SHARED_DIR / "fixed_constraints.md")

    # Render any custom prompt modifiers from skills
    custom_directives = []
    if modifiers:
        try:
            from core.registry import get_skill_registry

            skill_registry = get_skill_registry()

            from pipeline.directive_parser.parser import sanitize_modifier_value

            for mod_k, mod_v in modifiers.items():
                if mod_k in (
                    "max_words",
                    "min_words",
                    "scribe_max_words",
                    "scribe_min_words",
                    "history",
                    "file_use",
                    "target_file",
                    "excluded_agents",
                    "included_agents",
                ):
                    continue
                sk = skill_registry.get(mod_k)
                if sk and getattr(sk, "scope", "") == "prompt_modifier" and sk.instructions:
                    sanitized = sanitize_modifier_value(mod_v)
                    if sanitized is None:
                        logger.warning(
                            f"[PROMPT BUILDER] Ignoring non-primitive modifier value for key '{mod_k}'"
                        )
                        continue
                    safe_mod_v = str(sanitized)
                    formatted_inst = sk.instructions.replace("{value}", safe_mod_v)
                    custom_directives.append(formatted_inst)
                elif mod_v:
                    logger.warning(
                        f"[PROMPT BUILDER] Ignoring unverified prompt modifier key '{mod_k}' (not a registered prompt_modifier skill with instructions)"
                    )
        except (ImportError, AttributeError, KeyError, TypeError, ValueError, RuntimeError) as e:
            logger.debug(f"[PROMPT BUILDER] Error formatting custom modifiers: {e}")

    directives_block = f"\n\n{chr(10).join(custom_directives)}\n" if custom_directives else ""

    prompt = (
        f"\n{persona_content}\n\n"
        f"{fixed_constraints}\n\n"
        f"{output_constraints}\n\n"
        f"{nomination_rules}\n"
        f"{directives_block}\n"
    )

    # Append workspace baseline context if configured
    try:
        ws_ctx = get_workspace_context()
        if ws_ctx:
            prompt += f"\n### WORKSPACE BASELINE CONTEXT\n{ws_ctx}\n\n"
    except (ImportError, AttributeError) as e:
        logger.debug(f"[PROMPT BUILDER] Could not load workspace context: {e}")

    # Append Skills Directory and on-demand progressive disclosure (strictly filtered to authorized skills)
    try:
        from core.registry import get_skill_registry

        try:
            skill_registry = get_skill_registry()
        except RuntimeError:
            import importlib

            importlib.import_module("skills.registry")
            skill_registry = get_skill_registry()

        # Inject comprehensive skills directory so any agent asked can accurately list all skills and authorized agents
        skills_dir_prompt = skill_registry.get_skills_directory_prompt(channel_id=channel_id, thread_ts=thread_ts)
        if skills_dir_prompt:
            prompt += f"\n{skills_dir_prompt}\n"

        effective_skills = skills
        if effective_skills is None:
            try:
                effective_skills = get_agents_config().get(agent_key, {}).get("skills", [])
            except (ImportError, AttributeError, KeyError, TypeError):
                from core.config import AGENTS_CONFIG

                effective_skills = AGENTS_CONFIG.get(agent_key, {}).get("skills", [])

        # Only inject catalog for skills this agent is authorized to load
        catalog_prompt = skill_registry.get_skills_catalog_prompt(allowed_skills=effective_skills)
        if catalog_prompt:
            prompt += f"\n{catalog_prompt}\n"
    except (ImportError, AttributeError, KeyError, TypeError, ValueError, RuntimeError) as e:
        logger.warning(f"[PROMPT BUILDER] Failed to load skills catalog/guidelines for {agent_key}: {e}")

    return prompt


set_prompt_builder_hook(build_agent_prompt)

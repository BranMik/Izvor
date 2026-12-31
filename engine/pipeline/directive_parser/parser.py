import logging
import re
from dataclasses import dataclass, field
from typing import Any

from core.models import INT_MODIFIER_BOUNDS, ActionDirective, ExtractedIntent, MediaAttachment, coerce_int_modifier
from core.slash_boundary import (
    SLASH_CMD_LEFT_BOUNDARY,
    slash_cmd_start,
    strip_strict_mentions_for_control_check,
)

from .slash_parser import (
    has_substantive_prompt,
    parse_agent_list,
    parse_bare_flag,
    parse_create_workflow_fixed,
    parse_file_target,
    parse_grant_skill,
    parse_int_or_off,
    parse_list,
    parse_single_agent_directive,
    parse_token,
    parse_token_list,
    parse_workflow_target,
    remove_command_span,
)

_STANDALONE_EXCLUSIVE_ACTIONS = frozenset({
    "list_skills",
    "list_agents",
    "list_workflows",
    "revoke_constraint",
    "forget_thread",
    "usage_summary",
    "create_workflow_fixed",
})

# Strictly deterministic built-in control commands whose handlers take bounded,
# structured parameters (never free-form LLM prose) and halt without invoking any
# debate/scribe LLM when no substantive prompt text remains.
# Intentionally excludes `create_workflow_fixed` (persists arbitrary user-authored
# definitions) and all prompt-modifier / debate directives (`/max_words`, `/rounds`,
# `/exclude`, `/include`, `/first`, `/history`, `/open_debate`, `/file`).
_GUARDRAIL_SAFE_CONTROL_ACTIONS: frozenset[str] = frozenset({
    "list_skills",
    "list_agents",
    "list_workflows",
    "revoke_constraint",
    "forget_thread",
    "usage_summary",
    "continue_discussion",
    "grant_skill",
    "grant_skill_for_all",
    "revoke_skill_for_all",
    "select_workflow",
})


def is_standalone_control_command(raw_text: str) -> bool:
    """
    Returns True when raw_text consists strictly of one or more allowlisted deterministic
    built-in control commands (and optional strict Slack/app mentions) with zero residual
    free-form prose. Synchronous, zero-LLM, zero-side-effect.
    """
    if not raw_text or not raw_text.strip():
        return False

    try:
        from core.registry import get_skill_registry

        skill_registry = get_skill_registry()
        slash_triggers = skill_registry.get_slash_triggers()
        sorted_triggers = sorted(slash_triggers.items(), key=lambda x: len(x[0]), reverse=True)
        known_skill_names: set[str] | None = None
        known_wfs: Any = None
        wf_loaded = False

        text_cleaned = raw_text
        matched_skills: set[str] = set()

        for slash_cmd, (skill_def, trg_cfg) in sorted_triggers:
            if skill_def.name not in _GUARDRAIL_SAFE_CONTROL_ACTIONS or skill_def.name in matched_skills:
                continue

            arg_type = trg_cfg.get("arg_type")
            matched = False

            if arg_type in ("token", "str", "string"):
                matched, _target, text_cleaned = parse_token(slash_cmd, text_cleaned)
            elif arg_type == "grant_skill" or skill_def.name == "grant_skill":
                matched, _sk_name, _ag_list, text_cleaned = parse_grant_skill(slash_cmd, text_cleaned)
            elif arg_type == "list":
                if known_skill_names is None:
                    known_skill_names = {s.name.lower() for s in skill_registry.list_skills()}
                matched, _items_list, text_cleaned = parse_list(
                    slash_cmd, text_cleaned, known_items=known_skill_names
                )
            elif arg_type == "token_list":
                raw_allowed = trg_cfg.get("allowed_tokens")
                allowed_set = (
                    {str(t).strip().lower() for t in raw_allowed}
                    if isinstance(raw_allowed, list)
                    else None
                )
                max_toks = int(trg_cfg.get("max_tokens", 2))
                matched, _tokens_list, text_cleaned = parse_token_list(
                    slash_cmd,
                    text_cleaned,
                    allowed_tokens=allowed_set,
                    max_tokens=max_toks,
                )
            elif arg_type == "workflow_target":
                if not wf_loaded:
                    wf_loaded = True
                    try:
                        from config_store.agent_settings import settings_manager

                        known_wfs = settings_manager.workflow_manager.list_workflows()
                    except Exception:  # noqa: BLE001
                        known_wfs = None
                matched, _target, text_cleaned = parse_workflow_target(
                    slash_cmd, text_cleaned, known_workflows=known_wfs
                )
            elif arg_type in ("none", "flag"):
                matched, text_cleaned = parse_bare_flag(slash_cmd, text_cleaned)

            if matched:
                matched_skills.add(skill_def.name)

        if not matched_skills:
            return False
        return not bool(strip_strict_mentions_for_control_check(text_cleaned))
    except (AttributeError, KeyError, re.error, TypeError, ValueError, IndexError):
        return False

_FILE_READ_ACTION_NAMES: frozenset[str] = frozenset({"document_reader", "read_file", "file"})


def _is_file_read_action(action: ActionDirective, skill_registry: Any | None = None) -> bool:
    """Returns True only for actions that read attached/local files (excludes document_authoring)."""
    if action.name in _FILE_READ_ACTION_NAMES:
        return True
    if action.name in ("document_authoring", "knowledge_base_rag"):
        return False
    if skill_registry is None:
        from core.registry import get_skill_registry

        skill_registry = get_skill_registry()
    skill_def = skill_registry.get(action.name) if skill_registry is not None else None
    return bool(skill_def and getattr(skill_def, "handles_files", False))


logger = logging.getLogger(__name__)


def is_stop_command(raw_text: str) -> bool:
    """
    Detects if raw_text contains an explicit stop slash command configured on the `stop_discussion` skill.
    """
    if not raw_text:
        return False
    from core.registry import get_skill_registry

    skill_registry = get_skill_registry()

    is_stop: bool = skill_registry.is_stop_command(raw_text)
    return is_stop


def is_continue_command(raw_text: str) -> bool:
    """
    Detects if raw_text contains an explicit continue/resume slash command configured on the `continue_discussion` skill.
    """
    if not raw_text:
        return False
    from core.registry import get_skill_registry

    skill_registry = get_skill_registry()

    is_continue: bool = skill_registry.is_continue_command(raw_text)
    return is_continue


_CONTROL_AND_ANGLE_RE = re.compile(r"[\r\n\x00-\x1f\x7f<>]")
MAX_MODIFIER_VALUE_LEN = 128


def sanitize_modifier_value(value: Any) -> str | int | float | bool | None:
    """
    Canonical sanitizer for prompt-modifier values.
    Only primitive scalars (str/int/float/bool) are permitted; dict/list/None are rejected.
    Strings are stripped of ASCII control chars AND angle brackets (prompt-injection tag
    breakout), trimmed, capped at 128 chars, and rejected if empty after sanitization.
    Returns None when the value is not allowed.
    """
    if isinstance(value, bool) or isinstance(value, int) or isinstance(value, float):
        return value
    if not isinstance(value, str):
        return None
    cleaned = _CONTROL_AND_ANGLE_RE.sub("", value).strip()[:MAX_MODIFIER_VALUE_LEN]
    if not cleaned:
        return None
    return cleaned


def is_primitive_modifier_value(value: Any) -> bool:
    """True only for primitive scalar values (str/int/float/bool); dict/list/None are rejected."""
    return isinstance(value, (str, int, float, bool))


@dataclass
class ParsedDirectives:
    """Consolidated container for all parsed directives and skills from a user prompt."""

    cleaned_prompt: str
    actions: list[ActionDirective] = field(default_factory=list)
    modifiers: dict[str, Any] = field(default_factory=dict)
    attachments: list[MediaAttachment] = field(default_factory=list)
    explicit_slash_modifiers: set[str] = field(default_factory=set)

    detected_language: str | None = None
    is_pure_skill_task: bool = False

    @property
    def max_words(self) -> int | None:
        val = self.modifiers.get("max_words")
        if val is None or val == "off":
            return None
        min_b, max_b = INT_MODIFIER_BOUNDS["max_words"]
        return coerce_int_modifier(val, min_b, max_b)

    @property
    def min_words(self) -> int | None:
        val = self.modifiers.get("min_words")
        if val is None or val == "off":
            return None
        min_b, max_b = INT_MODIFIER_BOUNDS["min_words"]
        return coerce_int_modifier(val, min_b, max_b)

    @property
    def scribe_max_words(self) -> int | None:
        val = self.modifiers.get("scribe_max_words")
        if val is None:
            for a in self.actions:
                if a.name == "scribe_max_words":
                    val = a.params.get("words") or a.params.get("value")
                    break
        if val is None or val == "off":
            return None
        min_b, max_b = INT_MODIFIER_BOUNDS["scribe_max_words"]
        return coerce_int_modifier(val, min_b, max_b)

    @property
    def scribe_min_words(self) -> int | None:
        val = self.modifiers.get("scribe_min_words")
        if val is None:
            for a in self.actions:
                if a.name == "scribe_min_words":
                    val = a.params.get("words") or a.params.get("value")
                    break
        if val is None or val == "off":
            return None
        min_b, max_b = INT_MODIFIER_BOUNDS["scribe_min_words"]
        return coerce_int_modifier(val, min_b, max_b)

    @property
    def history_limit(self) -> int | None:
        val = self.modifiers.get("history")
        if val is None:
            return None
        min_b, max_b = INT_MODIFIER_BOUNDS["history"]
        return coerce_int_modifier(val, min_b, max_b)

    @property
    def excluded_agents(self) -> list[str]:
        for a in self.actions:
            if a.name == "exclude_agents":
                return list(a.params.get("agents", []))
        return list(self.modifiers.get("excluded_agents", []))

    @property
    def included_agents(self) -> list[str]:
        for a in self.actions:
            if a.name == "include_agents":
                return list(a.params.get("agents", []))
        return list(self.modifiers.get("included_agents", []))

    @property
    def exclude_off(self) -> bool:
        return any(a.name == "exclude_agents" and a.params.get("off") is True for a in self.actions)

    @property
    def include_off(self) -> bool:
        return any(a.name == "include_agents" and a.params.get("off") is True for a in self.actions)

    @property
    def revoke_target(self) -> str | None:
        for a in self.actions:
            if a.name == "revoke_constraint":
                return a.params.get("target")
        return None

    @property
    def first_agent(self) -> str | None:
        for a in self.actions:
            if a.name == "first" and not a.params.get("unresolved"):
                return a.params.get("first_agent")
        return None

    @property
    def open_debate_agent(self) -> str | None:
        for a in self.actions:
            if a.name == "open_debate" and not a.params.get("unresolved"):
                return a.params.get("first_agent")
        return None

    @property
    def is_file_req(self) -> bool:
        return any(_is_file_read_action(a) for a in self.actions) or bool(self.modifiers.get("file_use"))

    @property
    def target_filename(self) -> str | None:
        # File-reading actions always take priority over non-reading actions
        # (prevents document_authoring(out.md) from shadowing document_reader(spec.pdf)).
        for a in self.actions:
            if _is_file_read_action(a):
                tf = a.params.get("target_file")
                if tf is not None and str(tf).strip().lower() not in ("", "none", "null"):
                    return str(tf).strip()
        tf = self.modifiers.get("target_file")
        if tf is not None and str(tf).strip().lower() not in ("", "none", "null"):
            return str(tf).strip()
        # Final fallback: any remaining action with a valid target_file.
        for a in self.actions:
            tf = a.params.get("target_file")
            if tf is not None and str(tf).strip().lower() not in ("", "none", "null"):
                return str(tf).strip()
        return None

    @property
    def is_stop(self) -> bool:
        return any(a.name == "stop_discussion" for a in self.actions)

    @property
    def is_continue(self) -> bool:
        return any(
            a.name == "continue_discussion" and getattr(a, "origin", "slash") == "slash" for a in self.actions
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cleaned_prompt": self.cleaned_prompt,
            "actions": [a.to_dict() for a in self.actions],
            "modifiers": dict(self.modifiers),
            "detected_language": self.detected_language,
            "attachments": [att.to_dict() for att in self.attachments],
            "max_words": self.max_words,
            "min_words": self.min_words,
            "scribe_max_words": self.scribe_max_words,
            "scribe_min_words": self.scribe_min_words,
            "history_limit": self.history_limit,
            "excluded_agents": self.excluded_agents,
            "included_agents": self.included_agents,
            "exclude_off": self.exclude_off,
            "include_off": self.include_off,
            "revoke_target": self.revoke_target,
            "first_agent": self.first_agent,
            "open_debate_agent": self.open_debate_agent,
            "is_file_req": self.is_file_req,
            "target_filename": self.target_filename,
            "is_stop": self.is_stop,
            "is_continue": self.is_continue,
        }


class DirectiveParser:
    """
    Unified two-tier parser: deterministic dynamic slash matching + micro-LLM smart merge.
    All slash commands and parameters are sourced entirely from the skills registry.
    """

    def __init__(self, extractor_client: Any = None):
        pass

    async def parse(
        self,
        raw_text: str,
        available_files: list[dict[str, Any]] | None = None,
        thread_key: tuple[str, str] | None = None,
    ) -> ParsedDirectives:
        """
        Parses raw text and returns a clean prompt and extracted unified directives.
        """
        # 1. Stop command check (immediate short-circuit)
        if is_stop_command(raw_text):
            return ParsedDirectives(
                cleaned_prompt=raw_text,
                actions=[ActionDirective(name="stop_discussion")],
            )

        actions: list[ActionDirective] = []
        modifiers: dict[str, Any] = {}
        explicit_slash_modifiers: set[str] = set()
        text_cleaned = raw_text

        excluded: list[str] = []
        is_file_req: bool = False
        target_filename: str | None = None

        # 2. Dynamic deterministic slash command extraction driven by SkillRegistry
        try:
            from core.registry import get_skill_registry

            skill_registry = get_skill_registry()

            slash_triggers = skill_registry.get_slash_triggers()
            sorted_triggers = sorted(slash_triggers.items(), key=lambda x: len(x[0]), reverse=True)

            for slash_cmd, (skill_def, trg_cfg) in sorted_triggers:
                if skill_def.name in modifiers or any(a.name == skill_def.name for a in actions):
                    continue

                arg_type = trg_cfg.get("arg_type")
                param_name = trg_cfg.get("param_name")

                if arg_type in ("int", "integer", "int_or_off"):
                    min_val: int | None = None
                    max_val: int | None = None
                    s_name = skill_def.name.lower()
                    if "round" in s_name:
                        min_val, max_val = 1, 5
                    elif "max_words" in s_name:
                        min_val, max_val = 1, 2000
                    elif "min_words" in s_name:
                        min_val, max_val = 1, 1000
                    elif "history" in s_name:
                        min_val, max_val = 0, 50
                    elif "words" in s_name:
                        min_val = 1

                    matched, val, text_cleaned = parse_int_or_off(
                        slash_cmd, text_cleaned, min_val=min_val, max_val=max_val
                    )
                    if matched:
                        if skill_def.scope == "prompt_modifier":
                            modifiers[skill_def.name] = val
                        elif skill_def.name == "thread_history":
                            modifiers["history"] = int(val) if isinstance(val, int) else None
                        else:
                            p_name = param_name or ("words" if "words" in skill_def.name else "value")
                            params_dict: dict[str, Any] = {
                                p_name: val,
                                "slash_cmd": slash_cmd,
                            }
                            if "next" in slash_cmd.lower():
                                params_dict["is_next_round"] = True
                                if val is None:
                                    params_dict[p_name] = 1
                            actions.append(ActionDirective(name=skill_def.name, params=params_dict))

                elif arg_type == "agent_list":
                    matched, agents_list, is_off, text_cleaned = parse_agent_list(slash_cmd, text_cleaned)
                    if matched:
                        actions.append(
                            ActionDirective(
                                name=skill_def.name,
                                params={
                                    param_name or "agents": list(agents_list),
                                    "off": is_off,
                                },
                            )
                        )
                        if skill_def.name == "exclude_agents":
                            excluded = list(agents_list)

                elif arg_type == "agent_token":
                    matched, agent_target, is_resolved, text_cleaned = parse_single_agent_directive(
                        slash_cmd, text_cleaned
                    )
                    if matched:
                        p_name = param_name or "first_agent"
                        token_params: dict[str, Any] = {}
                        if agent_target:
                            token_params[p_name] = agent_target
                            if not is_resolved:
                                token_params["unresolved"] = True
                        actions.append(
                            ActionDirective(
                                name=skill_def.name,
                                params=token_params,
                            )
                        )

                elif arg_type in ("file_target", "file") or trg_cfg.get("handles_files") or skill_def.handles_files:
                    matched, target_fn, text_cleaned = parse_file_target(
                        slash_cmd, text_cleaned, available_files=available_files
                    )
                    if matched:
                        is_file_req = True
                        if target_fn:
                            target_filename = target_fn
                        actions.append(
                            ActionDirective(
                                name=skill_def.name,
                                params=({param_name or "target_file": target_filename} if target_filename else {}),
                            )
                        )

                elif arg_type in ("token", "str", "string"):
                    matched, target, text_cleaned = parse_token(slash_cmd, text_cleaned)
                    if matched:
                        actions.append(
                            ActionDirective(
                                name=skill_def.name,
                                params={param_name or "target": target},
                            )
                        )

                elif arg_type == "grant_skill" or skill_def.name == "grant_skill":
                    matched, sk_name, ag_list, text_cleaned = parse_grant_skill(slash_cmd, text_cleaned)
                    if matched:
                        actions.append(
                            ActionDirective(
                                name="grant_skill",
                                params={
                                    "skill": sk_name,
                                    "agents": ag_list,
                                    "skills": [sk_name] if sk_name else [],
                                },
                            )
                        )

                elif arg_type == "list":
                    known_skill_names = {s.name.lower() for s in skill_registry.list_skills()}
                    matched, items_list, text_cleaned = parse_list(
                        slash_cmd, text_cleaned, known_items=known_skill_names
                    )
                    if matched:
                        p_name = param_name or ("skills" if "skill" in skill_def.name else "items")
                        actions.append(ActionDirective(name=skill_def.name, params={p_name: items_list}))

                elif arg_type == "token_list":
                    raw_allowed = trg_cfg.get("allowed_tokens")
                    allowed_set = (
                        {str(t).strip().lower() for t in raw_allowed}
                        if isinstance(raw_allowed, list)
                        else None
                    )
                    max_toks = int(trg_cfg.get("max_tokens", 2))
                    matched, tokens_list, text_cleaned = parse_token_list(
                        slash_cmd,
                        text_cleaned,
                        allowed_tokens=allowed_set,
                        max_tokens=max_toks,
                    )
                    if matched:
                        p_name = param_name or "args"
                        actions.append(ActionDirective(name=skill_def.name, params={p_name: tokens_list}))

                elif arg_type == "workflow_target":
                    known_wfs = None
                    try:
                        from config_store.agent_settings import settings_manager

                        known_wfs = settings_manager.workflow_manager.list_workflows()
                    except Exception:  # noqa: BLE001
                        known_wfs = None
                    matched, target, text_cleaned = parse_workflow_target(
                        slash_cmd, text_cleaned, known_workflows=known_wfs
                    )
                    if matched:
                        p_name = param_name or "workflow"
                        actions.append(
                            ActionDirective(
                                name=skill_def.name,
                                params={p_name: target} if target else {},
                            )
                        )

                elif arg_type == "workflow_fixed_def":
                    matched, wf_def, text_cleaned = parse_create_workflow_fixed(slash_cmd, text_cleaned)
                    if matched:
                        p_name = param_name or "workflow_def"
                        actions.append(
                            ActionDirective(
                                name=skill_def.name,
                                params={p_name: wf_def} if wf_def else {},
                            )
                        )

                elif arg_type in ("none", "flag"):
                    matched, text_cleaned = parse_bare_flag(slash_cmd, text_cleaned)
                    if matched:
                        actions.append(ActionDirective(name=skill_def.name, params={}))

                else:
                    # Fallback generic token parser
                    pattern = re.compile(
                        rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}(?=[\s:=]|$)(?:\s*[:=]?\s*([^\s/]+))?",
                        re.IGNORECASE,
                    )
                    match = pattern.search(text_cleaned)
                    if match:
                        arg_val = match.group(1)
                        if skill_def.scope == "prompt_modifier":
                            modifiers[skill_def.name] = arg_val or True
                        else:
                            p_name = param_name or "arg"
                            actions.append(
                                ActionDirective(
                                    name=skill_def.name,
                                    params={p_name: arg_val} if arg_val else {},
                                )
                            )
                        text_cleaned = remove_command_span(text_cleaned, slash_cmd_start(match), match.end())

            # If no slash command matched file_target, check if available_files filename mentioned in prompt
            if not is_file_req and available_files:
                file_skill = skill_registry.get_file_handler_skill()
                if file_skill:
                    for f in available_files:
                        fname = f.get("name")
                        if fname and re.search(
                            r"\b" + re.escape(fname) + r"\b",
                            text_cleaned,
                            re.IGNORECASE,
                        ):
                            is_file_req = True
                            target_filename = fname
                            actions.append(
                                ActionDirective(
                                    name=file_skill.name,
                                    params={"target_file": target_filename},
                                )
                            )
                            break
        except (AttributeError, KeyError, re.error, TypeError, ValueError, IndexError) as e:
            logger.debug(f"[DIRECTIVE PARSER] Skill registry slash check error: {e}")

        # Snapshot the modifiers that came from explicit slash commands BEFORE any
        # LLM-inferred modifiers are merged in (admin-gated modifiers must require this origin).
        explicit_slash_modifiers = set(modifiers.keys())

        # Skip micro-LLM intent extraction for strictly standalone commands (e.g. list_skills, revoke_constraint)
        # or admin commands when no substantive prompt text remains to evaluate.
        def _is_exclusive_action(a_name: str) -> bool:
            if a_name in _STANDALONE_EXCLUSIVE_ACTIONS:
                return True
            if a_name == "continue_discussion":
                # Bare /continue or /resume (no substantive prompt left) skips micro-LLM extraction
                return not has_substantive_prompt(text_cleaned)
            try:
                sk = (
                    skill_registry.resolve_skill(a_name)
                    if hasattr(skill_registry, "resolve_skill")
                    else skill_registry.get(a_name)
                )
                if sk and getattr(sk, "requires_admin", False):
                    return not has_substantive_prompt(text_cleaned)
            except (AttributeError, KeyError, TypeError, ValueError):
                return False
            return False

        has_exclusive_cmd = any(_is_exclusive_action(a.name) for a in actions)

        # 3. Check if micro-LLM intent extraction should run
        from nlp.intent_extractor import intent_extractor

        detected_language = None
        intent: ExtractedIntent | None = None
        if not has_exclusive_cmd and not intent_extractor.should_skip(raw_text=raw_text) and text_cleaned.strip():
            intent = await intent_extractor.extract_intent(
                text_cleaned, available_files=available_files, thread_key=thread_key
            )
            detected_language = getattr(intent, "detected_language", None)

            # Smart merge: slash commands take absolute priority over LLM inferences
            intent_max_words = intent.modifiers.get("max_words")
            if "max_words" not in modifiers and intent_max_words is not None:
                modifiers["max_words"] = intent_max_words

            intent_min_words = intent.modifiers.get("min_words")
            if "min_words" not in modifiers and intent_min_words is not None:
                modifiers["min_words"] = intent_min_words

            intent_history = intent.modifiers.get("history")
            if "history" not in modifiers and intent_history is not None:
                modifiers["history"] = intent_history

            intent_file_target = intent.modifiers.get("target_file")
            from core.registry import get_skill_registry

            skill_registry = get_skill_registry()

            _all_action_names: set[str] = {a.name for a in actions}
            for _ia in intent.actions or []:
                _ia_name = (
                    _ia.get("name") if isinstance(_ia, dict) else getattr(_ia, "name", None)
                )
                if _ia_name:
                    _all_action_names.add(str(_ia_name))
            has_file_read_action = any(_is_file_read_action(a, skill_registry) for a in actions)
            has_target_file_param = any("target_file" in a.params for a in actions)
            has_non_read_file_owner = any(
                name in ("document_authoring", "knowledge_base_rag") for name in _all_action_names
            )
            should_synthesize_file_skill = (
                bool(intent.modifiers.get("file_use")) and not has_file_read_action
            ) or (
                bool(intent_file_target)
                and not has_target_file_param
                and not has_file_read_action
                and not has_non_read_file_owner
            )
            if should_synthesize_file_skill:
                file_skill = skill_registry.get_file_handler_skill()
                if (
                    file_skill
                    and getattr(file_skill, "triggers", {}).get("auto_detect", True)
                    and not any(a.name == file_skill.name for a in actions)
                ):
                    actions.append(
                        ActionDirective(
                            name=file_skill.name,
                            params={"target_file": intent_file_target} if intent_file_target else {},
                            origin="inferred",
                        )
                    )

            from pipeline.entity_resolver import entity_resolver

            tagged_in_prompt = set(entity_resolver.extract_tagged_agents(raw_text))

            def _resolve_non_tagged_agents(raw_agents: Any) -> list[str]:
                resolved: list[str] = []
                for ag in raw_agents or []:
                    canon = entity_resolver.resolve_internal_key(str(ag))
                    if canon and canon not in tagged_in_prompt and canon not in resolved:
                        resolved.append(canon)
                return resolved

            for action_name, modifier_key, slash_list in (
                ("exclude_agents", "excluded_agents", excluded),
                ("include_agents", "included_agents", None),
            ):
                inferred_acts = [a for a in intent.actions if a.name == action_name]
                raw_inferred = (
                    inferred_acts[0].params.get("agents", [])
                    if inferred_acts
                    else intent.modifiers.get(modifier_key, [])
                )
                merged_agents = list(slash_list) if slash_list is not None else []
                for canon_ag in _resolve_non_tagged_agents(raw_inferred):
                    if canon_ag not in merged_agents:
                        merged_agents.append(canon_ag)

                existing_act = next((a for a in actions if a.name == action_name), None)
                if existing_act is not None:
                    if not existing_act.params.get("off") and merged_agents:
                        existing_agents = list(existing_act.params.get("agents") or [])
                        for canon_ag in merged_agents:
                            if canon_ag not in existing_agents:
                                existing_agents.append(canon_ag)
                        existing_act.params["agents"] = existing_agents
                elif merged_agents:
                    actions.append(
                        ActionDirective(name=action_name, params={"agents": merged_agents}, origin="inferred")
                    )

            # Merge any other modifiers or actions from intent
            from core.registry import get_skill_registry as _get_skill_registry

            _skill_registry = _get_skill_registry()
            _allowed_llm_mod_keys = {
                s.name
                for s in _skill_registry.list_skills()
                if getattr(s, "scope", "") == "prompt_modifier"
                and getattr(s, "instructions", "")
                and not getattr(s, "requires_admin", False)
            } | set(INT_MODIFIER_BOUNDS.keys()) | {
                "excluded_agents", "included_agents", "file_use", "target_file", "language"
            }
            llm_modifiers = intent.modifiers or {}
            for mk, mv in llm_modifiers.items():
                if mk not in modifiers and mk not in ("excluded_agents", "included_agents"):
                    if mk not in _allowed_llm_mod_keys:
                        continue
                    sanitized = sanitize_modifier_value(mv)
                    if sanitized is None:
                        continue
                    modifiers[mk] = sanitized

            llm_actions = intent.actions or []
            for act in llm_actions:
                act_name = act.get("name") if isinstance(act, dict) else getattr(act, "name", None)
                act_params = act.get("params", {}) if isinstance(act, dict) else getattr(act, "params", {})
                act_origin = (
                    act.get("origin", "inferred") if isinstance(act, dict) else getattr(act, "origin", "inferred")
                )
                if (
                    act_name
                    and act_name not in ("stop_discussion", "continue_discussion", "exclude_agents", "include_agents")
                    and not any(a.name == act_name for a in actions)
                ):
                    actions.append(ActionDirective(name=act_name, params=act_params, origin=act_origin))

        is_pure_skill = False
        if intent:
            is_pure_skill = bool(getattr(intent, "is_pure_skill_task", False))
        if not is_pure_skill and actions:
            skill_actions = [
                a for a in actions
                if a.name in ("document_reader", "read_file", "file", "document_authoring", "web_research", "knowledge_base_rag")
            ]
            if skill_actions and len(text_cleaned.strip().split()) <= 4:
                is_pure_skill = True

        return ParsedDirectives(
            cleaned_prompt=text_cleaned.strip(),
            actions=actions,
            modifiers=modifiers,
            detected_language=detected_language,
            is_pure_skill_task=is_pure_skill,
            explicit_slash_modifiers=explicit_slash_modifiers,
        )


# Global default instance
directive_parser = DirectiveParser()

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# Canonical unicode-safe tag regex: matches /[TagName] with unicode support
NOMINATION_TAG_REGEX = re.compile(r"/\[\s*([^\]\r\n]+?)\s*\]", re.UNICODE)

MIN_WORD_PREFIX_LENGTH = 4
MIN_ACRONYM_LENGTH = 3


def split_identifier_words(value: str) -> list[str]:
    """Splits CamelCase/PascalCase identifiers while keeping uppercase acronyms intact (e.g. 'ROIStrategist' -> ['ROI', 'Strategist'])."""
    if not value:
        return []
    return re.findall(r"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z0-9]+", value)


def format_nomination(agent_key: str) -> str:
    """Formats an agent key into canonical user-facing nomination tag format: /[Username]."""
    clean = agent_key.strip().strip("/[]")
    username = entity_resolver.get_username(clean)
    return f"/[{username}]"


class EntityResolver:
    """
    Service for resolving, matching, and validating agent identities and tags
    across multi-agent conversations.
    """

    def __init__(self, agents_config: dict[str, dict[str, Any]] | None = None):
        self._agents_config = agents_config

    def _get_agents_map(self) -> dict[str, dict[str, Any]]:
        if self._agents_config is not None:
            return self._agents_config
        try:
            from config_store.agent_settings import settings_manager
            agents = dict(settings_manager.agents_config or {})
            for k in ("Challenger", "Arbitrator"):
                if k in settings_manager.system_agents_config:
                    agents[k] = settings_manager.system_agents_config[k]
            if agents:
                return agents
        except (ImportError, AttributeError, TypeError) as e:
            logger.debug(f"[RESOLVER] settings_manager lookup skipped: {e}")
        try:
            from core.config import AGENTS_CONFIG, SYSTEM_AGENTS_CONFIG
            agents = dict(AGENTS_CONFIG or {})
            for k in ("Challenger", "Arbitrator"):
                if k in SYSTEM_AGENTS_CONFIG:
                    agents[k] = SYSTEM_AGENTS_CONFIG[k]
            if agents:
                return agents
        except (ImportError, AttributeError, TypeError) as e:
            logger.debug(f"[RESOLVER] AGENTS_CONFIG lookup skipped: {e}")
        return {}

    def normalize(self, s: str) -> str:
        """Removes whitespace, underscores, and hyphens and lowercases string."""
        return re.sub(r"[\s_\-]+", "", s).lower()

    def get_username(self, agent_key: str) -> str:
        """Returns the configured username for an internal agent_key, falling back to agent_key."""
        if not agent_key:
            return agent_key
        agents = self._get_agents_map()
        cfg = agents.get(agent_key)
        if not isinstance(cfg, dict):
            key_lower = agent_key.lower()
            for k, candidate_cfg in agents.items():
                if k.lower() == key_lower and isinstance(candidate_cfg, dict):
                    cfg = candidate_cfg
                    break
        if isinstance(cfg, dict):
            username = cfg.get("username")
            if isinstance(username, str) and username.strip():
                return username.strip()
        return agent_key

    def resolve_internal_key(self, ref: str | None) -> str | None:
        """
        Resolves an internal agent key OR external username/displayname reference to its canonical key.
        Intended strictly for internal orchestration state/queue canonicalization, never external tag parsing.
        """
        if not ref:
            return None
        cleaned = str(ref).strip().strip("/[](){}:,; \t*~_").strip()
        if not cleaned:
            return None
        agents = self._get_agents_map()
        cleaned_lower = cleaned.lower()
        for key in agents:
            if key.lower() == cleaned_lower:
                return key
        return self.resolve_agent_name(ref, strict=False)

    def resolve_candidates(self, name_str: str, *, strict: bool = False) -> list[str]:
        """
        Resolves an external name, tag, or username to all matching registered internal agent keys.
        Raw internal agent keys (e.g. 'agent-10001') are never matched externally.
        When strict=True (unbracketed slash args), only exact case-insensitive username matches are accepted.
        Returns:
          - [canonical_key] if exactly 1 match is found.
          - [candidate1, candidate2, ...] if ambiguous.
          - [] if no matching agents exist.
        """
        if not name_str:
            return []

        agents = self._get_agents_map()
        cleaned = name_str.strip().strip("/[](){}:,; \t*~_").strip()
        if not cleaned:
            return []

        if strict:
            cleaned_lower = cleaned.lower()
            for key, cfg in agents.items():
                if not isinstance(cfg, dict):
                    continue
                username = cfg.get("username", "")
                if isinstance(username, str) and username.strip() and cleaned_lower == username.strip().lower():
                    return [key]
            return []

        # 1. Strip leading "the " only when followed by whitespace (never from "there"/"their"/"they")
        stripped_the = re.sub(r"^the\s+", "", cleaned, flags=re.IGNORECASE).strip()
        if not stripped_the or stripped_the.lower() == cleaned.lower():
            stripped_the = ""

        norm_cleaned = self.normalize(cleaned)
        if not norm_cleaned:
            return []
        norm_stripped = self.normalize(stripped_the) if stripped_the else ""

        # 2. Exact normalized match against username or displayname
        for key, cfg in agents.items():
            if not isinstance(cfg, dict):
                continue
            username = cfg.get("username", "")
            if isinstance(username, str) and username:
                norm_u = self.normalize(username)
                if norm_cleaned == norm_u or (norm_stripped and norm_stripped == norm_u):
                    return [key]
            displayname = cfg.get("displayname", "")
            if isinstance(displayname, str) and displayname:
                norm_d = self.normalize(displayname)
                if norm_cleaned == norm_d or (norm_stripped and norm_stripped == norm_d):
                    return [key]

        # 3. Exact case-insensitive whole-word match against CamelCase/PascalCase words of username
        whole_word_matches: list[str] = []
        cand_forms = [c for c in (norm_cleaned, norm_stripped) if c]
        for key, cfg in agents.items():
            if not isinstance(cfg, dict):
                continue
            username = cfg.get("username")
            if not isinstance(username, str) or not username:
                continue
            words = [
                w
                for w in split_identifier_words(username)
                if len(w) >= MIN_WORD_PREFIX_LENGTH or (w.isupper() and len(w) >= MIN_ACRONYM_LENGTH)
            ]
            if any(cand == w.lower() for w in words for cand in cand_forms):
                whole_word_matches.append(key)
        if whole_word_matches:
            return list(dict.fromkeys(whole_word_matches))

        # 4. Word-level prefix match (>= MIN_WORD_PREFIX_LENGTH computed after "the " stripping)
        prefix_candidates = [c for c in (norm_cleaned, norm_stripped) if len(c) >= MIN_WORD_PREFIX_LENGTH]
        if not prefix_candidates:
            return []

        word_matches: list[str] = []
        for key, cfg in agents.items():
            if not isinstance(cfg, dict):
                continue
            username = cfg.get("username")
            if not isinstance(username, str) or not username:
                continue
            words = split_identifier_words(username)
            if any(w.lower().startswith(cand) for w in words if w for cand in prefix_candidates):
                word_matches.append(key)
        return list(dict.fromkeys(word_matches))

    def resolve_agent_name(self, name_str: str, *, strict: bool = False) -> str | None:
        """
        Resolves an agent name or tag to its canonical key if unambiguous.
        Returns None if unresolved or ambiguous.
        """
        candidates = self.resolve_candidates(name_str, strict=strict)
        if len(candidates) == 1:
            return candidates[0]
        return None

    def extract_tagged_agents(self, text: str) -> list[str]:
        """
        Extracts all valid, unambiguous agent keys tagged in [Agent_Tag] format,
        in the order of appearance.
        """
        matches: list[tuple[int, str]] = []
        cleaned = re.sub(r"<@[A-Z0-9]+>", "", text)
        cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", "", cleaned)

        for match in NOMINATION_TAG_REGEX.finditer(cleaned):
            resolved_key = self.resolve_agent_name(match.group(1))
            if resolved_key:
                matches.append((match.start(), resolved_key))

        matches.sort(key=lambda x: x[0])

        unique_keys = []
        for _, key in matches:
            if key not in unique_keys:
                unique_keys.append(key)

        return unique_keys

    def detect_ambiguous_tags(self, text: str) -> list[tuple[str, list[str]]]:
        """
        Detects any [bracketed] tags in text that match more than one registered agent.
        Returns list of tuples: `[(raw_tag_str, [candidate_key_1, candidate_key_2, ...])]`.
        """
        ambiguous: list[tuple[str, list[str]]] = []
        cleaned = re.sub(r"<@[A-Z0-9]+>", "", text)
        cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", "", cleaned)

        for match in NOMINATION_TAG_REGEX.finditer(cleaned):
            tag_content = match.group(1).strip()
            # Skip token counters like [150/50]
            if re.match(r"^\d+\s*/\s*\d+$", tag_content):
                continue
            candidates = self.resolve_candidates(tag_content)
            if len(candidates) > 1:
                ambiguous.append((tag_content, candidates))

        return ambiguous

    def detect_unrecognized_tags(self, text: str) -> list[str]:
        """
        Detects any [bracketed] tags in user input that do NOT match any known agent,
        excluding system indicators, token counts, or command parameters.
        """
        unrecognized: list[str] = []
        cleaned = re.sub(r"<@[A-Z0-9]+>", "", text)
        cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", "", cleaned)

        ignored_tags = {
            "app_mention",
            "live discussion notes",
            "final discussion notes",
            "strategic synthesis",
            "completed",
            "updating live",
        }

        for match in NOMINATION_TAG_REGEX.finditer(cleaned):
            tag_content = match.group(1).strip()
            # Skip token usage [150/50]
            if re.match(r"^\d+\s*/\s*\d+$", tag_content):
                continue
            if tag_content.lower() in ignored_tags:
                continue
            candidates = self.resolve_candidates(tag_content)
            if not candidates:
                unrecognized.append(tag_content)

        return unrecognized

    def sanitize_agent_tags(self, text: str, agent_keys: list[str] | set[str]) -> str:
        """
        Removes slash and square brackets from agent tags to prevent re-triggering nominations.
        E.g., `/[AgentName]` -> `AgentName`.
        """
        sanitized = text
        for key in agent_keys:
            sanitized = re.sub(
                r"/?\[\s*" + re.escape(key) + r"\s*\]", key, sanitized, flags=re.IGNORECASE
            )
        return sanitized

    def strip_agent_nominations(self, text: str) -> str:
        """
        Completely removes nominations (lead-in phrases and agent names) when an agent
        is blocked from nominating.
        """
        from pipeline.entity_resolver.nomination_cleaner import strip_all_nominations

        return strip_all_nominations(text)


# Global default instance
entity_resolver = EntityResolver()

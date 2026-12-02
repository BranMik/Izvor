import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# Canonical unicode-safe tag regex: matches /[TagName] with unicode support
NOMINATION_TAG_REGEX = re.compile(r"/\[\s*([^\]\r\n]+?)\s*\]", re.UNICODE)


def format_nomination(agent_key: str) -> str:
    """Formats an agent key into canonical nomination tag format: /[AGENT_KEY]."""
    clean = agent_key.strip().strip("/[]")
    return f"/[{clean}]"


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

    def resolve_candidates(self, name_str: str) -> list[str]:
        """
        Resolves a name, tag, or username to all matching registered agent keys.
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

        # 1. Exact key match (case-insensitive)
        for key in agents:
            if cleaned.lower() == key.lower():
                return [key]

        # 2. Normalized key / username match
        norm_cleaned = self.normalize(cleaned)
        if not norm_cleaned:
            return []

        norm_stripped = (
            norm_cleaned[3:]
            if norm_cleaned.startswith("the") and len(norm_cleaned) > 3
            else None
        )

        for key, cfg in agents.items():
            norm_k = self.normalize(key)
            if norm_cleaned == norm_k or (norm_stripped and norm_stripped == norm_k):
                return [key]
            username = cfg.get("username", "")
            if username:
                norm_u = self.normalize(username)
                if norm_cleaned == norm_u or (norm_stripped and norm_stripped == norm_u):
                    return [key]
            displayname = cfg.get("displayname", "")
            if displayname:
                norm_d = self.normalize(displayname)
                if norm_cleaned == norm_d or (norm_stripped and norm_stripped == norm_d):
                    return [key]

        # 3. Word-level prefix match (e.g. "Vis" -> "agent-10001", "Arch" -> "Security Architect" & "Security Architect")
        word_matches = []
        for key, cfg in agents.items():
            words = re.findall(r"[A-Z]?[a-z0-9]+", key)
            username = cfg.get("username")
            if username:
                words.extend(re.findall(r"[A-Z]?[a-z0-9]+", username))
            displayname = cfg.get("displayname")
            if displayname:
                words.extend(re.findall(r"[A-Z]?[a-z0-9]+", displayname))
            if any(w.lower().startswith(norm_cleaned) or (norm_stripped and w.lower().startswith(norm_stripped)) for w in words if w):
                word_matches.append(key)
        if word_matches:
            return list(dict.fromkeys(word_matches))

        # 4. Substring/role match against key or username
        cleaned_tokens = set(re.findall(r"[a-z0-9]+", cleaned.lower()))
        stripped_cleaned = (
            cleaned[3:].strip() if cleaned.lower().startswith("the") and len(cleaned) > 3 else None
        )
        stripped_tokens = set(re.findall(r"[a-z0-9]+", stripped_cleaned.lower())) if stripped_cleaned else set()
        matches = []
        for key, cfg in agents.items():
            target_strs = [self.normalize(key)]
            if cfg.get("displayname"):
                target_strs.append(self.normalize(cfg["displayname"]))
            if cfg.get("username"):
                target_strs.append(self.normalize(cfg["username"]))
            for ts in target_strs:
                reverse_match = len(ts) >= 4 and (
                    ts in cleaned_tokens or ts in stripped_tokens
                )
                if (
                    norm_cleaned in ts
                    or reverse_match
                    or (norm_stripped and norm_stripped in ts)
                ):
                    matches.append(key)
                    break

        return list(dict.fromkeys(matches))

    def resolve_agent_name(self, name_str: str) -> str | None:
        """
        Resolves an agent name or tag to its canonical key if unambiguous.
        Returns None if unresolved or ambiguous.
        """
        candidates = self.resolve_candidates(name_str)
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
        E.g., `/[Security Architect]` -> `Security Architect`.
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

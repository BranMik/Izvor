import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import re
import threading
from datetime import datetime, timezone
from typing import Any

from config_store.agent_settings import register_on_agents_changed
from config_store.settings_store import atomic_write_json
from core.paths import PRESIDIO_SKILL_EXCLUSIONS_FILE
from services.rag.config import get_pii_masking_mode

logger = logging.getLogger(__name__)

# Precompiled regex patterns for deterministic secret and PII detection
_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Private Key blocks
    (
        re.compile(
            r"-----BEGIN [A-Z ]+PRIVATE KEY-----[\s\S]*?-----END [A-Z ]+PRIVATE KEY-----",
            re.MULTILINE,
        ),
        "<PRIVATE_KEY>",
    ),
    # Slack Webhooks
    (
        re.compile(r"https://hooks\.slack\.com/services/T[a-zA-Z0-9_]+/B[a-zA-Z0-9_]+/[a-zA-Z0-9_]+"),
        "<SLACK_WEBHOOK>",
    ),
    # Slack Bot / User / App tokens
    (
        re.compile(r"\bxox[baprs]-[0-9]{10,13}-[0-9]{10,13}-[a-zA-Z0-9]{24,34}\b"),
        "<SLACK_TOKEN>",
    ),
    # Stripe Live / Test / Restricted Keys
    (
        re.compile(r"\b[sr]k_(?:live|test)_[a-zA-Z0-9]{16,}\b"),
        "<API_KEY>",
    ),
    # GitHub Personal Access / Fine-grained / OAuth Tokens
    (
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
        "<API_KEY>",
    ),
    # OpenAI & generic sk- tokens
    (
        re.compile(r"\bsk-(?:proj-|live-)?[a-zA-Z0-9_-]{20,}\b"),
        "<API_KEY>",
    ),
    # Anthropic API Keys
    (
        re.compile(r"\bsk-ant-[a-zA-Z0-9_-]{20,}\b"),
        "<API_KEY>",
    ),
    # Groq API Keys
    (
        re.compile(r"\bgsk_[a-zA-Z0-9_-]{20,}\b"),
        "<API_KEY>",
    ),
    # Google API Keys
    (
        re.compile(r"\bAIza[0-9A-Za-z-_]{35}\b"),
        "<API_KEY>",
    ),
    # AWS Access Key ID
    (
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "<AWS_ACCESS_KEY>",
    ),
    # JWT tokens
    (
        re.compile(r"\beyJ[a-zA-Z0-9_-]{10,}\.eyJ[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9_-]{10,}\b"),
        "<JWT_TOKEN>",
    ),
    # Key-value secret configs including quoted JSON keys/values (e.g. {"api_key": "xyz"} or MISTRAL_API_KEY=xyz)
    (
        re.compile(
            r'(?i)(["\']?\b[A-Za-z0-9_]*(?:password|passwd|secret|api_key|access_token|client_secret|auth_token)\b["\']?)(\s*[:=]\s*["\']?)([^\s\'",}]{4,})'
        ),
        r"\1\2 <REDACTED_SECRET>",
    ),
    # Hex hashes/tokens preceded by secret/token/hash context (avoiding bare commit SHAs or digests)
    (
        re.compile(
            r'(?i)(["\']?\b[A-Za-z0-9_]*(?:token|secret|hash|salt|seed)\b["\']?)(\s*[:=]\s*["\']?)([a-f0-9]{32,64})'
        ),
        r"\1\2 <TOKEN_HASH>",
    ),
    (
        re.compile(r"(?i)\b(?:sk[_-]|key[_-]|token[_-]|secret[_-])[a-f0-9]{24,64}\b"),
        "<TOKEN_HASH>",
    ),
]

# Single-wrap whitespace separator: horizontal whitespace, or ONE \n / \r / \r\n wrap
# with optional surrounding spaces/tabs. Never crosses blank paragraph breaks (\n\n /
# \r\n\r\n) because it matches at most a single line break, leaving a second break to
# block the following token.
_WS_SEP: str = r"(?:[ \t]*(?:\r\n|\r|\n)[ \t]*|[ \t]+)"

_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Email addresses
    (
        re.compile(r"\b[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+\b"),
        "<EMAIL>",
    ),
    # US Social Security Numbers (hyphen-wrapped, optionally across a single whitespace wrap)
    (
        re.compile(rf"\b\d{{3}}-(?:{_WS_SEP})?\d{{2}}-(?:{_WS_SEP})?\d{{4}}\b"),
        "<SSN>",
    ),
    # American Express (15 digits: 4-6-5, optionally hyphen- or whitespace-wrapped)
    (
        re.compile(rf"\b3[47]\d{{2}}(?:-|{_WS_SEP})?\d{{6}}(?:-|{_WS_SEP})?\d{{5}}\b"),
        "<CREDIT_CARD>",
    ),
    # Credit Card Numbers (16 digits, optionally hyphen- or whitespace-wrapped)
    (
        re.compile(rf"\b(?:\d{{4}}(?:-|{_WS_SEP})?){{3}}\d{{4}}\b"),
        "<CREDIT_CARD>",
    ),
    # Phone numbers with strict word/symbol leading boundaries to avoid Slack timestamps & numeric IDs
    (
        re.compile(
            rf"(?:(?<!\w)\+\d{{1,3}}(?:[-.]|{_WS_SEP})(?:\(\d{{3}}\)(?:[-.]|{_WS_SEP})?|\b\d{{3}}(?:[-.]|{_WS_SEP}))"
            rf"|\(\d{{3}}\)(?:[-.]|{_WS_SEP})?|\b\d{{3}}(?:[-.]|{_WS_SEP}))\d{{3}}(?:[-.]|{_WS_SEP})?\d{{4}}\b"
        ),
        "<PHONE>",
    ),
    # IPv4 addresses
    (
        re.compile(r"\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b"),
        "<IP_ADDRESS>",
    ),
]

_STATIC_GLOBAL_ALLOWLIST_LOWER: frozenset[str] = frozenset({
    # Platform, provider & technical vocabulary
    "izvor",
    "slack",
    "ai",
    "llm",
    "llms",
    "json",
    "yaml",
    "markdown",
    "pdf",
    "api",
    "apis",
    "sql",
    "sqlite",
    "html",
    "css",
    "http",
    "https",
    "url",
    "uri",
    "cli",
    "ui",
    "ux",
    "sdk",
    "rag",
    "mcp",
    "pii",
    "rbac",
    "hitl",
    "jwt",
    "oauth",
    "sso",
    "tls",
    "ssl",
    "dns",
    "tcp",
    "udp",
    "quic",
    "ip",
    "ipv4",
    "ipv6",
    "cpu",
    "gpu",
    "ram",
    "windows",
    "linux",
    "docker",
    "git",
    "github",
    "python",
    "fastapi",
    "pydantic",
    "litellm",
    "presidio",
    "lancedb",
    "gemini",
    "claude",
    "anthropic",
    "openai",
    "mistral",
    "groq",
    "meta",
    "int",
    "int_or_off",
    "target_file",
    "file_use",
    # Unambiguous infrastructure / database / cloud product names (never bare "aurora",
    # which is also a real person name and city)
    "postgresql",
    "postgres",
    "aurora postgresql",
    "mysql",
    "redis",
    "mongodb",
    "elasticsearch",
    "kubernetes",
    "eks",
    "aws",
    "gcp",
    "azure",
    "kafka",
    "nginx",
    "terraform",
    "graphql",
    "grpc",
})

# Characters trimmed inward from PERSON/LOCATION span edges so markdown delimiters
# (including markdown list dashes) and punctuation stay intact and duplicate occurrences
# deduplicate to one token. Internal hyphens (e.g. Mary-Jane) are unaffected.
_SPAN_EDGE_TRIM_CHARS: str = " \t\n\r`'\".,;:!?()[]{}<>/*_-"

# Token prefixes whose raw values must never be consistency-remasked onto bare
# occurrences (e.g. bare Git commit SHAs or generic words after password:/token:).
_CONTEXTUAL_SECRET_TOKEN_PREFIXES: tuple[str, ...] = ("<REDACTED_SECRET_", "<TOKEN_HASH_")

# Matches any run of whitespace (horizontal + line breaks) for the NER shadow view.
_WS_RUN_RE = re.compile(r"[ \t\r\n]+")
# Matches a single line break of any flavor (CRLF, CR, LF).
_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")
# Matches a structural line start: a markdown bullet/heading/ordered-list marker, or a
# short field label ending in ':' or '=' (e.g. "Notes:", "api_key=").
_STRUCTURAL_LINE_START_RE = re.compile(r"^(?:(?:[-*•>+]|#+\s|\d+[.)]\s)|[A-Za-z][A-Za-z0-9 _/-]{0,30}[ \t]*[:=])")


def _build_ner_shadow(text: str) -> tuple[str, list[tuple[int, int]]]:
    """
    Builds a structural-boundary-preserving "shadow" view of `text` for NER analysis.

    Returns (shadow_text, shadow_map) where shadow_map[i] = (orig_start, orig_end) maps
    shadow char i back to the original-text slice it came from. Horizontal whitespace and
    soft single line wraps collapse to a single space so wrapped entities
    (Alice\\r\\nSmith, Contact\\tElena\\tVance) are recognized as one entity; structural
    line breaks (field labels, bullets) keep a newline so label bleed is still detectable;
    blank paragraph breaks (>=2 line breaks) emit "\\n\\n" so NER never spans across them.
    """
    shadow_parts: list[str] = []
    shadow_map: list[tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        m = _WS_RUN_RE.match(text, i)
        if m:
            s, e = m.start(), m.end()
            lb_count = len(_LINE_BREAK_RE.findall(text[s:e]))
            if lb_count >= 2:
                shadow_parts.append("\n\n")
                shadow_map.append((s, e))
                shadow_map.append((s, e))
            elif lb_count == 1:
                if _STRUCTURAL_LINE_START_RE.match(text[e:]) or (s > 0 and text[s - 1] in (":", "=", ";")):
                    shadow_parts.append("\n")
                else:
                    shadow_parts.append(" ")
                shadow_map.append((s, e))
            else:
                shadow_parts.append(" ")
                shadow_map.append((s, e))
            i = e
        else:
            shadow_parts.append(text[i])
            shadow_map.append((i, i + 1))
            i += 1
    return "".join(shadow_parts), shadow_map


def _trim_structured_label_lines(text: str, start: int, end: int) -> tuple[int, int]:
    """
    Trims PERSON/LOCATION spans that bled into adjacent structured label/bullet lines.

    Drops trailing line slices that are themselves a structural label or are followed in
    the original text by `[ \t]*[:=]` (blocks 'Elena Vance\\nNotes:' and 'Elena Vance\\r\\n-'
    bleed), and drops leading line slices ending with ':' or '=' (blocks 'Notes:\\nElena Vance').
    Genuine soft-wrapped entities (Alice\\r\\nSmith, San\\r\\n\\tFrancisco) are preserved intact.
    """
    slices = [(m.start() + start, m.end() + start) for m in re.finditer(r"[^\r\n]+", text[start:end])]
    if not slices:
        return start, end
    while len(slices) > 1:
        s, e = slices[-1]
        if _STRUCTURAL_LINE_START_RE.match(text[s:e]) or re.match(r"[ \t]*[:=]", text[e:]):
            slices.pop()
        else:
            break
    while len(slices) > 1:
        s, e = slices[0]
        if text[s:e].rstrip().endswith((":", "=")):
            slices.pop(0)
        else:
            break
    if not slices:
        return start, end
    return slices[0][0], slices[-1][1]


def _canonical_dedup_key(entity_type: str, value: str) -> str:
    """
    Canonical cross-whitespace / cross-format dedup key for an entity value.

    PERSON/LOCATION collapse on whitespace so 'Sarah\\r\\n\\tConnor' and 'Sarah Connor'
    share one token; PHONE/CREDIT_CARD/SSN collapse on digits so '+1\\r\\n555\\r\\n\\t234\\t5678'
    and '+1-555-234-5678' share one token; all other entity types use the exact value.
    """
    et = (entity_type or "").upper()
    if et in ("PERSON", "LOCATION"):
        return re.sub(r"\s+", " ", value.strip())
    if et in ("PHONE", "PHONE_NUMBER", "CREDIT_CARD", "SSN", "US_SSN"):
        return re.sub(r"\D+", "", value)
    return value


def _has_control_ws(value: str) -> bool:
    """True if the value contains a line-break or tab control whitespace character."""
    return any(c in value for c in "\n\r\t")


def _lookup_or_create_token(
    base: str,
    entity_type: str,
    value: str,
    token_mapping: dict[str, str],
    counts: dict[str, int],
) -> str:
    """
    Returns the existing token whose canonical key matches `value`, or creates a new
    `<base_idx>` token. When a cleaner (control-char-free) duplicate arrives for a token
    whose stored value contains \\n/\\r/\\t, the stored value upgrades to the clean value so
    unmask() emits human-readable text while every occurrence still maps to one token.
    """
    canon = _canonical_dedup_key(entity_type, value)
    prefix = f"<{base}_"
    for t, v in token_mapping.items():
        if t.startswith(prefix) and isinstance(v, str) and _canonical_dedup_key(entity_type, v) == canon:
            if not _has_control_ws(value) and _has_control_ws(v):
                token_mapping[t] = value
            return t
    idx = counts.get(base, 0)
    counts[base] = idx + 1
    token = f"<{base}_{idx}>"
    token_mapping[token] = value
    return token


@dataclass(frozen=True)
class _EntitySpan:
    start: int
    end: int
    entity_type: str
    score: float

_STATIC_SENTENCE_START_ALLOWLIST_LOWER: frozenset[str] = frozenset({
    # Non-skill generic syntax and directive vocabulary
    "off",
    "all",
    "require",
    "operations",
})

_SKILL_STOPWORDS: frozenset[str] = frozenset({
    "the",
    "a",
    "an",
    "and",
    "or",
    "for",
    "of",
    "to",
    "in",
    "on",
    "at",
    "by",
    "with",
    "from",
    "into",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "can",
    "could",
    "should",
    "would",
    "will",
    "this",
    "that",
    "these",
    "those",
    "if",
    "then",
    "not",
    "no",
    "such",
    "than",
    "please",
    "use",
    "using",
    "used",
    "via",
    "make",
    "take",
    "give",
    "also",
    "just",
})

MAX_SKILL_KEYWORDS: int = 5

_PROTECTED_SPAN_PATTERNS: list[re.Pattern[str]] = [
    # Already-tokenized placeholders (e.g. <EMAIL_0>, <REDACTED_SECRET_1>)
    re.compile(r"<[A-Z][A-Z0-9_]*_\d+>"),
    # Slack user/channel/subteam mentions (<@U...>, <!subteam^...>, <#C...>)
    re.compile(r"<[@#!][A-Za-z0-9_|.-]+>"),
    # Bracketed agent tags and slash directives: /[Visionary], [agent-10001], /max, etc.
    re.compile(r"/?\[[^\]\r\n]+\]"),
    re.compile(r"(?:^|(?<=\s))/[a-zA-Z0-9_-]+"),
    # Quantitative bound expressions where max/min precedes or follows numbers/units
    re.compile(
        r"\b(?:max|min|maximum|minimum)\b(?:\s*[:=]?\s*\d+|\s+(?:words?|chars?|characters?|lines?|sentences?|paragraphs?|tokens?|rounds?|messages?|turns?)\b)",
        re.IGNORECASE,
    ),
]


def extract_skill_exclusion_terms(skill: Any) -> tuple[list[str], list[str]]:
    """
    Extracts (global_terms, sentence_start_keywords) for a SkillDefinition.
    - global_terms: exact skill name, multi-word display name, and all-caps acronyms.
    - sentence_start_keywords: bare slash triggers and natural language keywords (max 5).
    Only extracts terms for auto-detected skills or agent-scoped skills.
    """
    triggers = getattr(skill, "triggers", {}) or {}
    is_auto = bool(triggers.get("auto_detect", False))
    scope = getattr(skill, "scope", "")
    if not (is_auto or scope == "agent"):
        return [], []

    global_terms: list[str] = []
    s_name = getattr(skill, "name", "").strip().lower()
    if s_name and s_name not in global_terms:
        global_terms.append(s_name)

    d_name = getattr(skill, "display_name", "").strip()
    if d_name:
        d_lower = d_name.lower()
        if d_lower not in global_terms:
            global_terms.append(d_lower)
        # Acronyms (e.g. RAG, PDF, API, SQL) in display name
        for word in d_name.split():
            clean_word = word.strip(" \t\r\n`'\".,;:!?()[]{}<>/")
            if clean_word.isupper() and len(clean_word) >= 2:
                w_lower = clean_word.lower()
                if w_lower not in global_terms:
                    global_terms.append(w_lower)

    # Collect sentence-start keyword candidates
    candidates: list[str] = []

    # 1. Explicit triggers.keywords
    triggers = getattr(skill, "triggers", {}) or {}
    explicit_kw = triggers.get("keywords") or []
    if isinstance(explicit_kw, (list, tuple)):
        for kw in explicit_kw:
            if isinstance(kw, str):
                candidates.append(kw.strip().lower())

    # 2. Slash command stems
    slash_list = triggers.get("slash") or []
    if isinstance(slash_list, str):
        slash_list = [slash_list]
    for slash_cmd in slash_list:
        bare = str(slash_cmd).strip().lstrip("/")
        if bare:
            candidates.append(bare.lower())
            for sub in re.split(r"[_\-]+", bare):
                if sub:
                    candidates.append(sub.lower())

    # 3. Meaningful non-stopword tokens from display_name
    if d_name:
        for word in re.split(r"[\s\W_]+", d_name):
            if word:
                candidates.append(word.lower())

    # 4. Name subtokens
    if s_name:
        for sub in re.split(r"[_\-]+", s_name):
            if sub:
                candidates.append(sub.lower())

    # 5. Extraction rule / description words for auto-detect or agent skills
    scope = getattr(skill, "scope", "")
    is_auto = bool(triggers.get("auto_detect", False))
    if is_auto or scope == "agent":
        ext_rule = getattr(skill, "extraction_rule", "") or ""
        quoted = re.findall(r"['\"]([^'\"]+)['\"]", ext_rule)
        for q in quoted:
            for w in re.split(r"[\s\W_]+", q):
                if w:
                    candidates.append(w.lower())
        desc = getattr(skill, "description", "") or ""
        for w in re.split(r"[\s\W_]+", desc)[:15]:
            if w:
                candidates.append(w.lower())

    # Filter & deduplicate
    sentence_start_keywords: list[str] = []
    seen: set[str] = set()

    for cand in candidates:
        token = cand.strip(" \t\r\n`'\".,;:!?()[]{}<>/")
        if (
            len(token) >= 3
            and token.isalpha()
            and token not in seen
            and token not in _SKILL_STOPWORDS
            and token not in _STATIC_GLOBAL_ALLOWLIST_LOWER
            and token not in global_terms
        ):
            seen.add(token)
            sentence_start_keywords.append(token)
            if len(sentence_start_keywords) >= MAX_SKILL_KEYWORDS:
                break

    return global_terms, sentence_start_keywords


def _is_at_sentence_or_clause_start(text: str, span_start: int) -> bool:
    """
    Checks whether span_start in text is at the beginning of the prompt or following
    a sentence or clause boundary, ignoring leading whitespace, Slack mentions,
    bracketed agent tags, and common prompt prefixes.
    """
    prefix = text[:span_start]
    # Strip optional 'User message:' prompt wrapper prefix
    prefix = re.sub(r"^\s*User(?:\s+message)?:\s*", "", prefix, flags=re.IGNORECASE)

    # Iteratively strip trailing Slack mentions and bracketed tags
    while True:
        stripped = prefix.rstrip(" \t")
        m_slack = re.search(r"<[@#!][A-Za-z0-9_|.-]+>\s*$", stripped)
        if m_slack:
            prefix = stripped[:m_slack.start()]
            continue
        m_tag = re.search(r"/?\[[^\]\r\n]+\]\s*$", stripped)
        if m_tag:
            prefix = stripped[:m_tag.start()]
            continue
        break

    clean_prefix = prefix.rstrip(" \t")
    if not clean_prefix:
        return True
    last_char = clean_prefix[-1]
    return last_char in {".", "!", "?", "\n", "\r", ":", ";", "-", "—", "(", "[", '"', "'", "`", "*"}


_PRESIDIO_CACHE_LOCK = threading.Lock()
_PRESIDIO_ANALYZER_CACHE: dict[tuple[str, ...], tuple[Any, list[str]]] = {}


class PIIMasker:
    """
    Sanitizes documents and search results to prevent PII and secrets
    from reaching LLMs or vector indices. Supports two-way tokenization.
    """

    def __init__(self, *, enable_ner: bool = True) -> None:
        self._presidio_analyzer: Any = None
        self._presidio_initialized = False
        self._ner_enabled: bool = bool(enable_ner)
        self._init_lock = threading.Lock()
        self._custom_exclusions_file: Path | None = None
        self._exclusions_data: dict[str, Any] = {}
        self._global_allowlist: frozenset[str] = _STATIC_GLOBAL_ALLOWLIST_LOWER
        self._sentence_start_allowlist: frozenset[str] = _STATIC_SENTENCE_START_ALLOWLIST_LOWER
        self.refresh_allowlist()

    @property
    def ner_enabled(self) -> bool:
        """Whether Presidio/spaCy NER masking is active alongside deterministic regex scrubbing."""
        return self._ner_enabled

    def configure_ner_enabled(self, enabled: bool) -> None:
        """Enables or disables Presidio/spaCy NER initialization and analysis."""
        self._ner_enabled = bool(enabled)

    @property
    def active_exclusions_file(self) -> Path:
        return self._custom_exclusions_file or PRESIDIO_SKILL_EXCLUSIONS_FILE

    def configure_paths(self, exclusions_file: Path | str | None = None) -> None:
        """Configures an in-memory exclusions file override for test isolation."""
        self._custom_exclusions_file = Path(exclusions_file) if exclusions_file else None
        self._exclusions_data = {}
        self.refresh_allowlist()

    def reset_paths(self) -> None:
        """Resets the exclusions file back to the canonical state file."""
        self._custom_exclusions_file = None
        self._exclusions_data = {}
        self.refresh_allowlist()

    def refresh_allowlist(self, *, agents_config: dict[str, Any] | None = None) -> None:
        """
        Reconstructs in-memory frozenset allowlists by combining:
        1. Static technical & directive vocabularies
        2. Configured agent IDs, usernames, and display names
        3. Persisted skill keywords from presidio_skill_exclusions.json
        4. Any user manual_include / manual_exclude overrides
        """
        global_terms: set[str] = set(_STATIC_GLOBAL_ALLOWLIST_LOWER)
        sentence_terms: set[str] = set(_STATIC_SENTENCE_START_ALLOWLIST_LOWER)
        manual_excludes: set[str] = set()

        # 1. Agent names from config (injected or configured)
        if agents_config is not None:
            for k, v in agents_config.items():
                global_terms.add(str(k).lower())
                if isinstance(v, dict):
                    if v.get("username"):
                        global_terms.add(str(v["username"]).lower())
                    if v.get("displayname"):
                        global_terms.add(str(v["displayname"]).lower())
        else:
            try:
                from core.config import AGENTS_CONFIG

                for k, v in AGENTS_CONFIG.items():
                    global_terms.add(k.lower())
                    if isinstance(v, dict):
                        if v.get("username"):
                            global_terms.add(v["username"].lower())
                        if v.get("displayname"):
                            global_terms.add(v["displayname"].lower())
            except (ImportError, AttributeError, KeyError, TypeError) as e:
                logger.debug(f"[PII Masker] Skipping AGENTS_CONFIG allowlist load: {e}")

            try:
                from config_store.agent_settings import settings_manager

                cfg = settings_manager.get_agents_config()
                if cfg:
                    for k, v in cfg.items():
                        global_terms.add(k.lower())
                        if isinstance(v, dict):
                            if v.get("username"):
                                global_terms.add(v["username"].lower())
                            if v.get("displayname"):
                                global_terms.add(v["displayname"].lower())
            except (ImportError, AttributeError, KeyError, TypeError) as e:
                logger.debug(f"[PII Masker] Skipping settings_manager allowlist load: {e}")

        # 2. Skill terms from exclusions registry
        ex_file = self.active_exclusions_file
        if ex_file.exists():
            try:
                with open(ex_file, "r", encoding="utf-8") as f:
                    self._exclusions_data = json.load(f)
            except (OSError, json.JSONDecodeError, ValueError, TypeError) as e:
                logger.debug(f"[PII Masker] Could not read exclusions file {ex_file}: {e}")

        skills_dict = self._exclusions_data.get("skills", {})
        if isinstance(skills_dict, dict):
            for s_name, s_info in skills_dict.items():
                if isinstance(s_info, dict):
                    for gt in s_info.get("global_terms", []):
                        global_terms.add(gt.lower())
                    for st in s_info.get("sentence_start_keywords", []):
                        sentence_terms.add(st.lower())
                    for mi in s_info.get("manual_include", []):
                        sentence_terms.add(mi.lower())
                    for me in s_info.get("manual_exclude", []):
                        manual_excludes.add(me.lower())

        self._global_allowlist = frozenset(global_terms)
        self._sentence_start_allowlist = frozenset(sentence_terms - manual_excludes)

    def sync_skill_exclusions(self, force: bool = False) -> dict[str, Any]:
        """
        Scans registered skills, updates presidio_skill_exclusions.json atomically
        if new or modified skills are detected, and refreshes in-memory frozenset caches.
        """
        ex_file = self.active_exclusions_file
        existing: dict[str, Any] = {}
        if ex_file.exists():
            try:
                with open(ex_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        existing = data
            except (OSError, json.JSONDecodeError, ValueError, TypeError) as e:
                logger.warning(f"[PII Masker] Failed to read {ex_file}: {e}")

        skills_data = existing.get("skills", {}) if isinstance(existing.get("skills"), dict) else {}
        stats = {"new": 0, "updated": 0, "deleted": 0, "unchanged": 0}
        has_changes = False

        try:
            from core.registry import get_skill_registry

            skill_registry = get_skill_registry()
            current_skills = skill_registry.list_skills()
        except (ImportError, RuntimeError, AttributeError, TypeError) as e:
            logger.warning(f"[PII Masker] Could not get skill registry for exclusions sync: {e}")
            current_skills = []

        eligible_names = set()

        for skill in current_skills:
            is_auto = bool(skill.triggers.get("auto_detect", False))
            is_agent = getattr(skill, "scope", "") == "agent"
            if not (is_auto or is_agent):
                continue
            eligible_names.add(skill.name)
            rec = skills_data.get(skill.name)
            if rec and not force and rec.get("content_hash") == skill.content_hash:
                stats["unchanged"] += 1
                continue

            # Extract terms
            global_terms, sentence_start_kw = extract_skill_exclusion_terms(skill)
            existing_rec = rec or {}
            skills_data[skill.name] = {
                "content_hash": skill.content_hash,
                "display_name": skill.display_name,
                "scope": skill.scope,
                "auto_detect": is_auto,
                "global_terms": global_terms,
                "sentence_start_keywords": sentence_start_kw,
                "manual_include": existing_rec.get("manual_include", []),
                "manual_exclude": existing_rec.get("manual_exclude", []),
            }
            if rec:
                stats["updated"] += 1
            else:
                stats["new"] += 1
            has_changes = True

        # Check for deleted or ineligible skills
        for old_name in list(skills_data.keys()):
            if old_name not in eligible_names:
                del skills_data[old_name]
                stats["deleted"] += 1
                has_changes = True

        if has_changes or not ex_file.exists():
            payload = {
                "last_synced_at": datetime.now(timezone.utc).isoformat(),
                "skills": skills_data,
            }
            try:
                atomic_write_json(ex_file, payload)
                self._exclusions_data = payload
                logger.info(
                    f"[PII Masker] Synced skill exclusions ({stats['new']} new, {stats['updated']} updated, "
                    f"{stats['deleted']} deleted, {len(skills_data)} total) to {ex_file.name}"
                )
            except (OSError, TypeError, ValueError) as e:
                logger.error(f"[PII Masker] Failed to persist skill exclusions: {e}")
                self._exclusions_data = payload
        else:
            self._exclusions_data = existing

        self.refresh_allowlist()
        stats["total"] = len(skills_data)
        return stats

    def reset_presidio(self) -> None:
        """Resets lazy Presidio initialization state so configured NER models are re-evaluated."""
        with self._init_lock:
            self._presidio_analyzer = None
            self._presidio_initialized = False
            self._supported_languages = ["en"]

    def _init_presidio_if_available(self) -> None:
        if not self._ner_enabled or self._presidio_initialized:
            return
        with self._init_lock:
            if self._presidio_initialized:
                return
            try:
                from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
                from presidio_analyzer.nlp_engine import NlpEngineProvider
                import spacy.util

                from config_store.system_settings import DEFAULT_PII_NER_MODELS, get_pii_ner_models

                configured_models = get_pii_ner_models() or list(DEFAULT_PII_NER_MODELS)
                cache_key = tuple(str(m).strip() for m in configured_models if str(m).strip())
                with _PRESIDIO_CACHE_LOCK:
                    cached = _PRESIDIO_ANALYZER_CACHE.get(cache_key)
                if cached is not None:
                    self._presidio_analyzer, cached_langs = cached
                    self._supported_languages = list(cached_langs)
                    return

                models_cfg: list[dict[str, str]] = []
                supported_languages: list[str] = []
                for model_name in configured_models:
                    clean_model = str(model_name).strip()
                    if not clean_model:
                        continue
                    if not spacy.util.is_package(clean_model):
                        logger.warning(
                            "[PII Masker] Configured spaCy NER model '%s' is not installed; skipping.",
                            clean_model,
                        )
                        continue
                    lang_code = clean_model.split("_", 1)[0].lower() or "en"
                    if lang_code not in supported_languages:
                        supported_languages.append(lang_code)
                        models_cfg.append({"lang_code": lang_code, "model_name": clean_model})

                if not models_cfg:
                    logger.warning(
                        "[PII Masker] No installed spaCy NER models from %s; falling back to regex-only masking.",
                        configured_models,
                    )
                    self._presidio_analyzer = None
                    self._supported_languages = []
                    return

                provider = NlpEngineProvider(
                    nlp_configuration={
                        "nlp_engine_name": "spacy",
                        "models": models_cfg,
                        "ner_model_configuration": {
                            "labels_to_ignore": [
                                "CARDINAL",
                                "ORDINAL",
                                "MONEY",
                                "QUANTITY",
                                "PERCENT",
                                "WORK_OF_ART",
                                "LANGUAGE",
                                "LAW",
                                "EVENT",
                                "FAC",
                                "PRODUCT",
                                "NORP",
                                "DATE",
                                "TIME",
                                "ORGANIZATION",
                                "ORG",
                            ]
                        },
                    }
                )
                nlp_engine = provider.create_engine()
                self._supported_languages = supported_languages
                registry = RecognizerRegistry(supported_languages=supported_languages)
                registry.load_predefined_recognizers(
                    languages=supported_languages,
                    nlp_engine=nlp_engine,
                )
                self._presidio_analyzer = AnalyzerEngine(
                    registry=registry,
                    nlp_engine=nlp_engine,
                    supported_languages=supported_languages,
                )
                with _PRESIDIO_CACHE_LOCK:
                    _PRESIDIO_ANALYZER_CACHE[cache_key] = (self._presidio_analyzer, list(supported_languages))
                logger.info(
                    "[PII Masker] Microsoft Presidio initialized with models=%s.",
                    [m["model_name"] for m in models_cfg],
                )
            except ImportError:
                logger.warning("[PII Masker] Presidio or spaCy not installed; falling back to regex-only masking.")
            except Exception as e:  # noqa: BLE001 - Preserve regex fallback if NLP engine fails to load
                logger.warning(f"[PII Masker] Presidio initialization failed, falling back to regex-only: {e}")
            finally:
                self._presidio_initialized = True

    @property
    def mode(self) -> str:
        """Returns the current masking mode ('AT_INGESTION', 'AT_RETRIEVAL', 'NONE')."""
        return get_pii_masking_mode()

    def should_mask_at_ingestion(self) -> bool:
        """True if PII masking should happen when documents are parsed and chunked."""
        return self.mode == "AT_INGESTION"

    def should_mask_at_retrieval(self) -> bool:
        """True if PII masking should happen on search results before LLM prompt formatting."""
        return self.mode == "AT_RETRIEVAL"

    def is_enabled(self) -> bool:
        """True if any masking is configured."""
        return self.mode in {"AT_INGESTION", "AT_RETRIEVAL"}

    @staticmethod
    def _init_mask_state(
        text: str,
        existing_mapping: dict[str, str] | None = None,
    ) -> tuple[dict[str, str], dict[str, int]]:
        token_mapping: dict[str, str] = dict(existing_mapping or {})
        counts: dict[str, int] = {}

        # Pre-reserve any literal <TOKEN_N> placeholders already present in user/input text
        # so fresh masks never collide with forged placeholder tags (C5 / TKT-1209).
        for lit_match in re.finditer(r"<([A-Z][A-Z0-9_]*)_(\d+)>", text):
            lit_base, lit_idx = lit_match.group(1), lit_match.group(2)
            counts[lit_base] = max(counts.get(lit_base, 0), int(lit_idx) + 1)

        if existing_mapping:
            for token_key in existing_mapping:
                m = re.match(r"^<([A-Za-z0-9_]+)_(\d+)>$", token_key)
                if m:
                    base_type, idx_str = m.group(1), m.group(2)
                    counts[base_type] = max(counts.get(base_type, 0), int(idx_str) + 1)
        return token_mapping, counts

    @staticmethod
    def _apply_regex_patterns(
        text: str,
        patterns: list[tuple[re.Pattern[str], str]],
        token_mapping: dict[str, str],
        counts: dict[str, int],
    ) -> str:
        def get_replacer(base_token: str) -> Callable[[re.Match[str]], str]:
            base_token_bare = base_token.strip("<>")

            def replacer(match: re.Match[str]) -> str:
                original = match.group(0)

                if base_token in (r"\1\2 <REDACTED_SECRET>", r"\1\2 <TOKEN_HASH>") and len(match.groups()) == 3:
                    g1, g2, secret_val = match.group(1), match.group(2), match.group(3)
                    prefix = f"{g1}{g2}" if g2.endswith((" ", "\t", "\n", "\r", '"', "'")) else f"{g1}{g2} "
                    token_name = "TOKEN_HASH" if "TOKEN_HASH" in base_token else "REDACTED_SECRET"

                    token = _lookup_or_create_token(token_name, token_name, secret_val, token_mapping, counts)
                    return prefix + token

                # Deduplicate by canonical cross-whitespace / cross-format key
                token = _lookup_or_create_token(base_token_bare, base_token_bare, original, token_mapping, counts)
                return token

            return replacer

        masked_text = text
        for pattern, replacement in patterns:
            masked_text = pattern.sub(get_replacer(replacement), masked_text)
        return masked_text

    def mask_secrets_only(
        self,
        text: str,
        existing_mapping: dict[str, str] | None = None,
    ) -> tuple[str, dict[str, str]]:
        """Masks deterministic credentials/secrets (_SECRET_PATTERNS only) without PII/NER tokenization."""
        if not text or not isinstance(text, str):
            return text or "", dict(existing_mapping or {})

        token_mapping, counts = self._init_mask_state(text, existing_mapping)
        masked_text = self._apply_regex_patterns(text, _SECRET_PATTERNS, token_mapping, counts)
        return masked_text, token_mapping

    def mask(
        self,
        text: str,
        existing_mapping: dict[str, str] | None = None,
    ) -> tuple[str, dict[str, str]]:
        """
        Masks secrets, credentials, and PII in the given text.
        Applies deterministic pattern scrubbers first, followed by Presidio NER (if installed).
        Returns a tuple of (masked_text, token_mapping).
        Accepts optional existing_mapping to continue indexing without token collisions.
        """
        if not text or not isinstance(text, str):
            return text or "", dict(existing_mapping or {})

        token_mapping, counts = self._init_mask_state(text, existing_mapping)
        # 1. Mask deterministic secrets and credentials
        masked_text = self._apply_regex_patterns(text, _SECRET_PATTERNS, token_mapping, counts)
        # 2. Mask deterministic PII (emails, phones, SSNs, credit cards, IPs)
        masked_text = self._apply_regex_patterns(masked_text, _PII_PATTERNS, token_mapping, counts)

        # 3. Presidio enhancement (for NER: PERSON, LOCATION, ORGANIZATION)
        if self._ner_enabled:
            self._init_presidio_if_available()
        if self._ner_enabled and self._presidio_analyzer:
            try:
                supported_langs = getattr(self, "_supported_languages", None) or ["en"]
                # Analyze a structural-boundary-preserving shadow view so soft-wrapped and
                # tab-joined entities (Alice\r\nSmith, Contact\tElena\tVance) are recognized
                # as one entity, then map spans back to exact original offsets.
                shadow_text, shadow_map = _build_ner_shadow(masked_text)
                results: list[tuple[str, int, int, str, float]] = []
                for lang in supported_langs:
                    for res in self._presidio_analyzer.analyze(
                        text=shadow_text,
                        entities=[
                            "PERSON",
                            "LOCATION",
                            "PHONE_NUMBER",
                            "EMAIL_ADDRESS",
                            "IP_ADDRESS",
                            "US_SSN",
                            "CREDIT_CARD",
                            "IBAN_CODE",
                        ],
                        language=lang,
                    ):
                        if not (0 <= res.start < res.end <= len(shadow_map)):
                            continue
                        orig_start = shadow_map[res.start][0]
                        orig_end = shadow_map[res.end - 1][1]
                        results.append((lang, orig_start, orig_end, res.entity_type, res.score))
                if results:
                    # Pre-compute protected spans to avoid false positives or re-slicing
                    protected_intervals: list[tuple[int, int]] = []
                    for p_pat in _PROTECTED_SPAN_PATTERNS:
                        for m in p_pat.finditer(masked_text):
                            protected_intervals.append((m.start(), m.end()))

                    filtered_spans: list[_EntitySpan] = []
                    for span in self._normalize_presidio_spans(results, masked_text):
                        start, end = span.start, span.end

                        # Inward delimiter trimming for named entities: keep markdown
                        # delimiters intact and give duplicate occurrences exact inner offsets.
                        # First drop structured label/bullet lines that bled into the span.
                        if span.entity_type in ("PERSON", "LOCATION"):
                            start, end = _trim_structured_label_lines(masked_text, start, end)
                            while start < end and masked_text[start] in _SPAN_EDGE_TRIM_CHARS:
                                start += 1
                            while end > start and masked_text[end - 1] in _SPAN_EDGE_TRIM_CHARS:
                                end -= 1
                            if start >= end:
                                continue

                        original_str = masked_text[start:end]
                        # Reject span if it overlaps any protected pattern interval
                        if any(start < p_end and end > p_start for p_start, p_end in protected_intervals):
                            continue

                        # For named entities (PERSON, LOCATION), apply syntactic & semantic guards
                        if span.entity_type in ("PERSON", "LOCATION"):
                            stripped = original_str.strip(_SPAN_EDGE_TRIM_CHARS)
                            if len(stripped) <= 1 or (
                                len(stripped) == 2 and stripped.isalpha() and stripped.isupper()
                            ):
                                continue

                            # 1. Require at least one uppercase letter (named entities must not be pure lowercase)
                            if not any(ch.isupper() for ch in original_str):
                                continue

                            # 2. Reject code / syntax identifiers (containing underscores or kebab-case with digits)
                            if "_" in original_str or re.search(r"[a-z0-9]-[a-z0-9]", original_str, re.IGNORECASE):
                                continue

                            # 3. Check against static and dynamic allowlists (whitespace-normalized
                            #    so Aurora\tPostgreSQL / Aurora\r\nPostgreSQL match "aurora postgresql")
                            clean_norm = re.sub(r"\s+", " ", original_str.strip(_SPAN_EDGE_TRIM_CHARS)).lower()
                            if clean_norm in self._global_allowlist:
                                continue
                            if clean_norm in self._sentence_start_allowlist and _is_at_sentence_or_clause_start(masked_text, start):
                                continue

                        filtered_spans.append(_EntitySpan(start, end, span.entity_type, span.score))

                    def custom_anonymize(span: _EntitySpan) -> str:
                        entity_type = span.entity_type
                        original_str = masked_text[span.start : span.end]
                        return _lookup_or_create_token(entity_type, entity_type, original_str, token_mapping, counts)

                    # Deduplicate overlapping spans (keep longest/earliest)
                    sorted_spans = sorted(filtered_spans, key=lambda x: (x.start, -(x.end - x.start)))
                    non_overlapping = []
                    last_end = -1
                    for r in sorted_spans:
                        if r.start >= last_end:
                            non_overlapping.append(r)
                            last_end = r.end

                    # Sort non-overlapping spans descending by start index to replace from end to start
                    non_overlapping.sort(key=lambda x: x.start, reverse=True)
                    for span in non_overlapping:
                        replacement = custom_anonymize(span)
                        masked_text = masked_text[: span.start] + replacement + masked_text[span.end :]

            except Exception as e:  # noqa: BLE001
                logger.debug(f"[PII Masker] Presidio NER processing error: {e}")

        # Deterministic consistency pass: remask any remaining plaintext occurrences of
        # already-mapped entities (e.g. NER misses inside backticks) with their existing tokens
        if token_mapping:
            masked_text = self.remask_with_mapping(masked_text, token_mapping)

        return masked_text, token_mapping

    def _normalize_presidio_spans(
        self, results: list[tuple[str, int, int, str, float]], text: str
    ) -> list[_EntitySpan]:
        """
        Normalizes raw Presidio results (already mapped back to original-text offsets as
        (lang, start, end, entity_type, score) tuples) into _EntitySpan entries.

        PERSON/LOCATION spans that cross a line break (\r\n / \n / bare \r) are only split
        line-by-line when a structural boundary or field label sits inside the span (NER
        bleeding a line-ending name into the next line's label); genuine soft-wrapped
        entities (Alice\r\nSmith, New\r\nYork, San\r\n\tFrancisco) are preserved intact.
        """
        spans: list[_EntitySpan] = []
        line_cache: dict[tuple[str, int, int, str], list[Any]] = {}

        # Line bounds (excluding the line-break chars) across the whole text; handles
        # \r\n, \n, and bare \r uniformly.
        line_bounds: list[tuple[int, int]] = [(m.start(), m.end()) for m in re.finditer(r"[^\r\n]+", text)]

        for lang, start, end, entity_type, score in results:
            raw_span = text[start:end]
            if entity_type in ("PERSON", "LOCATION") and ("\n" in raw_span or "\r" in raw_span):
                # Only split when a structural boundary / field label sits INSIDE the span
                # (clip each overlapping line to the span so a label merely preceding the
                # span start, e.g. 'From:\tSarah', does not force a split).
                has_structural = False
                for ls, le in line_bounds:
                    if ls >= end or le <= start:
                        continue
                    line = text[max(ls, start) : min(le, end)]
                    if _STRUCTURAL_LINE_START_RE.match(line) or re.match(r"[ \t]*[:=]", line) or line.rstrip().endswith((":", "=")):
                        has_structural = True
                        break
                if not has_structural:
                    for m in _LINE_BREAK_RE.finditer(raw_span):
                        abs_pos = start + m.start()
                        if abs_pos > 0 and text[abs_pos - 1] in (":", "=", ";"):
                            has_structural = True
                            break
                if not has_structural:
                    # Genuine soft-wrapped entity: preserve intact
                    spans.append(_EntitySpan(start, end, entity_type, score))
                    continue
                for ls, le in line_bounds:
                    if ls >= end or le <= start:
                        continue
                    cache_key = (lang, ls, le, entity_type)
                    if cache_key not in line_cache:
                        line_cache[cache_key] = list(
                            self._presidio_analyzer.analyze(
                                text=text[ls:le].replace("\t", " "),
                                entities=[entity_type],
                                language=lang,
                            )
                        )
                    for sub in line_cache[cache_key]:
                        sub_start, sub_end = sub.start + ls, sub.end + ls
                        sub_text = text[sub_start:sub_end]
                        if "\n" in sub_text or "\r" in sub_text:
                            continue
                        spans.append(_EntitySpan(sub_start, sub_end, entity_type, sub.score))
            else:
                spans.append(_EntitySpan(start, end, entity_type, score))
        return spans

    def remask_with_mapping(self, text: str, token_mapping: dict[str, str]) -> str:
        """
        Deterministic single-pass consistency remasking: replaces every remaining plaintext
        occurrence of an already-mapped entity with its existing token, without re-running NER.
        Multi-line mapped entities (John\r\n\tMorrison, Elena\tVance) participate so cross-message
        back-patching works; multi-word entities also match whitespace-flexibly (parts joined
        with _WS_SEP) so `Elena Vance` / `Elena\r\nVance` / `John Morrison` collapse to the same
        canonical token. Contextual secret tokens (<REDACTED_SECRET_*>, <TOKEN_HASH_*>) are
        excluded so bare Git commit SHAs and generic words after password:/token: are never
        over-redacted. Protected spans and sentence-start directive keywords are preserved.
        """
        if not text or not token_mapping:
            return text

        raw_to_token: dict[str, str] = {}
        for token, raw_str in token_mapping.items():
            if token.startswith(_CONTEXTUAL_SECRET_TOKEN_PREFIXES):
                continue
            if not isinstance(raw_str, str):
                continue
            if len(raw_str) <= 1:
                continue
            if raw_str not in raw_to_token:
                raw_to_token[raw_str] = token
        if not raw_to_token:
            return text

        alternatives = sorted(raw_to_token.keys(), key=len, reverse=True)
        parts: list[str] = []
        group_tokens: list[str] = []

        def _boundaries(raw: str, pat: str) -> str:
            if raw[0].isalnum() or raw[0] == "_":
                pat = r"(?<!\w)" + pat
            if raw[-1].isalnum() or raw[-1] == "_":
                pat = pat + r"(?!\w)"
            return pat

        # Exact literal strings first (longest-first)
        for raw in alternatives:
            parts.append("(" + _boundaries(raw, re.escape(raw)) + ")")
            group_tokens.append(raw_to_token[raw])
        # Whitespace-flexible alternatives for multi-word non-contextual entities
        for raw in alternatives:
            words = re.split(r"\s+", raw.strip())
            if len(words) >= 2:
                alt = _WS_SEP.join(re.escape(w) for w in words)
                parts.append("(" + _boundaries(raw, alt) + ")")
                group_tokens.append(raw_to_token[raw])
        pattern = re.compile("|".join(parts))

        protected_intervals: list[tuple[int, int]] = []
        for p_pat in _PROTECTED_SPAN_PATTERNS:
            for m in p_pat.finditer(text):
                protected_intervals.append((m.start(), m.end()))

        def _sub(m: re.Match[str]) -> str:
            s, e = m.start(), m.end()
            if any(s < p_end and e > p_start for p_start, p_end in protected_intervals):
                return m.group(0)
            clean_norm = re.sub(r"\s+", " ", m.group(0).strip(_SPAN_EDGE_TRIM_CHARS)).lower()
            if clean_norm in self._sentence_start_allowlist and _is_at_sentence_or_clause_start(text, s):
                return m.group(0)
            lastindex = m.lastindex
            if lastindex is None:
                return m.group(0)
            return group_tokens[lastindex - 1]

        return pattern.sub(_sub, text)

    async def async_mask(self, text: str, existing_mapping: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
        """
        Asynchronously masks PII in text by offloading Presidio CPU-bound NER to a worker thread.
        """
        import asyncio

        if not self._presidio_initialized:
            await asyncio.to_thread(self._init_presidio_if_available)
        if self._presidio_analyzer is not None:
            return await asyncio.to_thread(self.mask, text, existing_mapping)
        return self.mask(text, existing_mapping)

    async def warm_up(self) -> None:
        """
        Eagerly initializes Presidio/spaCy and syncs skill exclusions off the event loop
        at startup so user turn latency is never impacted.
        """
        import asyncio

        if not self._presidio_initialized:
            await asyncio.to_thread(self._init_presidio_if_available)
        await asyncio.to_thread(self.sync_skill_exclusions)
        logger.info("[PII Masker] Warm-up complete (Presidio/spaCy pre-initialized & skill exclusions synced).")

    def unmask(self, text: str, token_mapping: dict[str, str]) -> str:
        """
        Restores tokenized PII back to original values in the text using a single-pass compiled regex.
        """
        if not text or not token_mapping:
            return text

        pattern = re.compile("|".join(re.escape(k) for k in sorted(token_mapping.keys(), key=len, reverse=True)))
        return pattern.sub(lambda m: token_mapping[m.group(0)], text)


# Global singleton instance
pii_masker = PIIMasker()
register_on_agents_changed(pii_masker.refresh_allowlist)

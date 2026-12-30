"""
Startup diagnostics manager (Layer 1.5).

Provides raw-byte archiving of invalid/duplicate config files to data/invalid_settings/
and bounded, date-grouped Markdown warning persistence to data/startup_warnings.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path
import re
import tempfile
import threading

from core.paths import INVALID_SETTINGS_DIR, STARTUP_WARNINGS_FILE

logger = logging.getLogger(__name__)

_HEADER_TITLE = "# Izvor Startup Warnings"
_SECTION_HEADING_RE = re.compile(r"(?m)^## ")

# DA1-17 (DEEP-317): structure-preserving redaction of credential-bearing archive bytes.
_ENV_REF_RE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
# DEEP-324 (T-3.5): only the *start* of a "headers"/"env" block is matched by regex; the block
# extent is determined by a brace-aware scan so unclosed (syntax-broken) blocks are still redacted.
_BLOCK_START_RE = re.compile(r'"(?:headers|env)"\s*:\s*\{')
_JSON_PAIR_RE = re.compile(r'("(?:[^"\\]|\\.)*")\s*:\s*("(?:[^"\\]|\\.)*")')
# Plan 299 (T-1.5): matches a trailing UNCLOSED "key": "value pair (value missing its
# closing quote because the JSON was truncated) anchored at the end of the block slice.
_UNCLOSED_JSON_PAIR_RE = re.compile(r'("(?:[^"\\]|\\.)*")\s*:\s*"([^"\r\n]*)\Z')


def _redact_pair_in_block(block: str) -> str:
    """Redacts literal string values in a "headers"/"env" block slice, preserving ${VAR} refs."""

    def _repl(pair: re.Match[str]) -> str:
        key, val = pair.group(1), pair.group(2)
        inner = val[1:-1]
        if _ENV_REF_RE.match(inner):
            return pair.group(0)
        return f'{key}: "[REDACTED]"'

    redacted = _JSON_PAIR_RE.sub(_repl, block)

    # Plan 299 (T-1.5): second pass for a truncated trailing pair whose value lost its
    # closing quote — still a literal secret and must not leak into the archive.
    def _repl_unclosed(pair: re.Match[str]) -> str:
        key, val = pair.group(1), pair.group(2)
        if _ENV_REF_RE.match(val):
            return pair.group(0)
        return f'{key}: "[REDACTED]"'

    return _UNCLOSED_JSON_PAIR_RE.sub(_repl_unclosed, redacted)


def _scan_block_end(text: str, i: int, depth: int) -> int:
    """Scans forward from index `i` with the given opening-brace `depth`, skipping string
    literals (with escaped quotes) and `${...}` env refs, until the matching `}` (returns
    the index just past it) or EOF (returns len(text)) for an unclosed, syntax-broken block."""
    n = len(text)
    in_string = False
    while i < n:
        ch = text[i]
        if in_string:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if ch == "$" and i + 1 < n and text[i + 1] == "{":
            j = text.find("}", i + 2)
            i = (j + 1) if j != -1 else n
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _redact_secret_blocks(text: str) -> str:
    """Redacts literal string values inside "headers"/"env" JSON-text blocks, preserving ${VAR} refs.

    DEEP-324 (T-3.5): a brace-aware scanner determines each block's extent, so a truncated
    (unclosed) block missing its closing `}` is still redacted up to EOF instead of leaking.
    """
    out: list[str] = []
    last = 0
    for m in _BLOCK_START_RE.finditer(text):
        start = m.start()
        if start < last:
            # Inside an already-consumed block (e.g. a nested "env" within "headers").
            continue
        end = _scan_block_end(text, m.end(), depth=1)
        out.append(text[last:start])
        out.append(_redact_pair_in_block(text[start:end]))
        last = end
    out.append(text[last:])
    return "".join(out)


def _redact_archive_bytes(raw_bytes: bytes) -> bytes:
    """
    DA1-17 (DEEP-317): returns redacted archive bytes — secret-scrubbed via logging_filters
    plus literal mcp_servers.*.{headers,env} values replaced with "[REDACTED]". Works on
    broken/duplicate-key JSON and leaves non-secret files byte-identical.
    """
    from core.logging_filters import redact_text

    text = raw_bytes.decode("utf-8", errors="replace")
    text = redact_text(text)
    text = _redact_secret_blocks(text)
    return text.encode("utf-8")


@dataclass(frozen=True)
class StartupWarning:
    """Represents a single deduplicated warning recorded during startup."""

    category: str
    message: str
    source: str = ""
    archived_copy: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "category": self.category,
            "message": self.message,
            "source": self.source,
            "archived_copy": self.archived_copy,
        }


class StartupDiagnosticsManager:
    """
    Thread-safe manager for raw invalid-settings archiving and startup warning logs.
    Supports path injection via configure_paths() / reset_paths() for test isolation.
    """

    def __init__(
        self,
        invalid_settings_dir: Path | None = None,
        warnings_file: Path | None = None,
        max_archives: int = 50,
        max_warning_runs: int = 100,
    ) -> None:
        self._default_invalid_settings_dir = (
            Path(invalid_settings_dir) if invalid_settings_dir is not None else INVALID_SETTINGS_DIR
        )
        self._default_warnings_file = (
            Path(warnings_file) if warnings_file is not None else STARTUP_WARNINGS_FILE
        )
        self.invalid_settings_dir: Path = self._default_invalid_settings_dir
        self.warnings_file: Path = self._default_warnings_file
        self.max_archives: int = max(1, int(max_archives))
        self.max_warning_runs: int = max(1, int(max_warning_runs))
        self._lock = threading.RLock()
        self._session_warnings: list[StartupWarning] = []
        self._seen_keys: set[tuple[str, str]] = set()

    def configure_paths(
        self,
        invalid_settings_dir: Path | str | None = None,
        warnings_file: Path | str | None = None,
    ) -> None:
        """Configures isolated output paths for tests and runtime overrides."""
        with self._lock:
            if invalid_settings_dir is not None:
                self.invalid_settings_dir = Path(invalid_settings_dir)
            if warnings_file is not None:
                self.warnings_file = Path(warnings_file)
            self._session_warnings.clear()
            self._seen_keys.clear()

    def reset_paths(self) -> None:
        """Resets paths back to canonical system defaults."""
        with self._lock:
            self.invalid_settings_dir = self._default_invalid_settings_dir
            self.warnings_file = self._default_warnings_file
            self._session_warnings.clear()
            self._seen_keys.clear()

    def begin_startup_session(self) -> None:
        """Clears buffered warnings before a new lifespan startup pass."""
        with self._lock:
            self._session_warnings.clear()
            self._seen_keys.clear()

    def record_warning(
        self,
        category: str,
        message: str,
        *,
        source: str = "",
        archived_copy: str = "",
    ) -> None:
        """Records a warning for the current startup session, deduplicating identical entries."""
        clean_cat = str(category or "general").strip() or "general"
        clean_msg = str(message or "").strip()
        if not clean_msg:
            return
        clean_src = str(source or "").strip()
        clean_arch = str(archived_copy or "").strip()
        dedup_key = (clean_cat, clean_msg)

        with self._lock:
            if dedup_key in self._seen_keys:
                # Enrich existing entry if archived_copy was discovered afterward
                if clean_arch:
                    for idx, existing in enumerate(self._session_warnings):
                        if (existing.category, existing.message) == dedup_key and not existing.archived_copy:
                            self._session_warnings[idx] = StartupWarning(
                                category=existing.category,
                                message=existing.message,
                                source=existing.source or clean_src,
                                archived_copy=clean_arch,
                            )
                            break
                return
            self._seen_keys.add(dedup_key)
            self._session_warnings.append(
                StartupWarning(
                    category=clean_cat,
                    message=clean_msg,
                    source=clean_src,
                    archived_copy=clean_arch,
                )
            )

    def get_session_warnings(self) -> list[dict[str, str]]:
        """Returns a thread-safe snapshot of warnings recorded in the active session."""
        with self._lock:
            return [w.to_dict() for w in self._session_warnings]

    def _atomic_write_bytes(self, target_path: Path, data: bytes, *, mode: int | None = None) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path_str = tempfile.mkstemp(
            dir=target_path.parent,
            prefix=f"{target_path.name}.tmp_",
        )
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            if mode is not None:
                try:
                    os.chmod(tmp_path_str, mode)
                except OSError:
                    pass
            os.replace(tmp_path_str, target_path)
        except Exception:
            if os.path.exists(tmp_path_str):
                try:
                    os.remove(tmp_path_str)
                except OSError:
                    pass
            raise

    def _prune_old_archives(self) -> None:
        if not self.invalid_settings_dir.is_dir():
            return
        files = [p for p in self.invalid_settings_dir.iterdir() if p.is_file() and not p.name.endswith(".tmp_")]
        if len(files) <= self.max_archives:
            return
        files.sort(key=lambda p: p.stat().st_mtime)
        excess = len(files) - self.max_archives
        for old_file in files[:excess]:
            try:
                old_file.unlink()
            except OSError as err:
                logger.debug("[STARTUP DIAGNOSTICS] Could not prune archive '%s': %s", old_file, err)

    def archive_file(self, source_path: Path | str, reason: str) -> Path | None:
        """
        Copies raw bytes of an invalid or duplicate configuration file into invalid_settings_dir
        prior to resolution or overwrite. Deduplicates identical content by SHA-256 prefix.
        Refuses .env* files to prevent copying secrets.
        """
        src = Path(source_path)
        if not src.is_file():
            return None
        if src.name.startswith(".env"):
            logger.warning("[STARTUP DIAGNOSTICS] Refused archiving protected env file '%s'.", src.name)
            return None

        try:
            raw_bytes = src.read_bytes()
        except OSError as err:
            logger.warning("[STARTUP DIAGNOSTICS] Failed reading '%s' for archiving: %s", src, err)
            return None

        # DA1-17 (DEEP-317): redact credentials before archiving; dedup over redacted bytes.
        redacted_bytes = _redact_archive_bytes(raw_bytes)
        sha12 = hashlib.sha256(redacted_bytes).hexdigest()[:12]
        with self._lock:
            self.invalid_settings_dir.mkdir(parents=True, exist_ok=True)
            existing = sorted(self.invalid_settings_dir.glob(f"{src.stem}_*_{sha12}{src.suffix}"))
            if existing:
                return existing[0]

            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            dest = self.invalid_settings_dir / f"{src.stem}_{timestamp}_{sha12}{src.suffix}"
            try:
                self._atomic_write_bytes(dest, redacted_bytes, mode=0o600)
                self._prune_old_archives()
            except OSError as err:
                logger.warning("[STARTUP DIAGNOSTICS] Failed archiving '%s' to '%s': %s", src, dest, err)
                return None

        logger.info(
            "[STARTUP DIAGNOSTICS] Archived raw file '%s' (%s) to '%s'.",
            src.name,
            reason,
            dest,
        )
        return dest

    def _split_markdown_sections(self, content: str) -> list[str]:
        matches = list(_SECTION_HEADING_RE.finditer(content))
        if not matches:
            return []
        sections: list[str] = []
        for idx, m in enumerate(matches):
            start = m.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(content)
            sec = content[start:end].strip()
            if sec:
                sections.append(sec)
        return sections

    def flush_to_markdown(self) -> Path | None:
        """
        Appends the current session's warnings as a date-stamped Markdown section
        in warnings_file, preserving historical runs up to max_warning_runs.
        Returns None without touching disk if no warnings were recorded.
        """
        with self._lock:
            if not self._session_warnings:
                return None
            warnings_snapshot = list(self._session_warnings)
            target = self.warnings_file

            now_local = datetime.now().astimezone()
            ts_label = now_local.strftime("%Y-%m-%d %H:%M:%S %Z").strip()
            lines = [f"## {ts_label} — {len(warnings_snapshot)} startup warning(s)", ""]
            for w in warnings_snapshot:
                entry = f"- **[{w.category}]** {w.message}"
                if w.source:
                    entry += f" _(source: `{w.source}`)_"
                if w.archived_copy:
                    entry += f" _(archived copy: `{w.archived_copy}`)_"
                lines.append(entry)
            new_section = "\n".join(lines).strip()

            existing_sections: list[str] = []
            if target.is_file():
                try:
                    existing_text = target.read_text(encoding="utf-8")
                    existing_sections = self._split_markdown_sections(existing_text)
                except OSError as err:
                    logger.warning("[STARTUP DIAGNOSTICS] Failed reading existing warnings log '%s': %s", target, err)

            combined = existing_sections + [new_section]
            if len(combined) > self.max_warning_runs:
                combined = combined[-self.max_warning_runs :]

            body = f"{_HEADER_TITLE}\n\n" + "\n\n".join(combined) + "\n"
            try:
                self._atomic_write_bytes(target, body.encode("utf-8"))
                return target
            except OSError as err:
                logger.warning("[STARTUP DIAGNOSTICS] Failed writing startup warnings to '%s': %s", target, err)
                return None


startup_diagnostics = StartupDiagnosticsManager()

__all__ = [
    "StartupDiagnosticsManager",
    "StartupWarning",
    "startup_diagnostics",
]

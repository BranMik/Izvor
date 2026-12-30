"""
Non-repudiable audit logging service for security-critical events in Izvor.

Features:
- Cryptographic SHA-256 hash chaining (Merkle-style chain) with optional HMAC verification.
- Monthly file partitioning (audit/audit_YYYY_MM.jsonl) with cross-month chain continuity.
- Append-only thread-safe writing with thread lock.
- Archival snapshot backups (audit/backups/) and SHA-256 integrity manifest.
- Comprehensive integrity verification engine detecting content tampering, line deletions,
  and chain disruptions.
- Standalone CLI interface for verification, snapshotting, and health stats.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import hmac
import json
import logging
import os
import sys
import threading
import time
from collections.abc import Coroutine, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

from core.paths import AUDIT_DIR

from contextlib import contextmanager

logger = logging.getLogger(__name__)

# Default directory paths
DEFAULT_AUDIT_DIR = AUDIT_DIR
DEFAULT_BACKUP_DIR = DEFAULT_AUDIT_DIR / "backups"
DEFAULT_MANIFEST_FILE = DEFAULT_AUDIT_DIR / "manifest.sha256"

# Genesis hash for the initial record (seq: 1)
GENESIS_HASH = "0" * 64

# Secret HMAC key from environment (optional defense against offline recalculation)
AUDIT_HMAC_SECRET = os.getenv("AUDIT_HMAC_SECRET", "").encode("utf-8")


@contextmanager
def _cross_process_file_lock(lock_path: Path) -> Iterator[BinaryIO]:
    """
    Cross-process file lock using msvcrt on Windows and fcntl on POSIX.
    Ensures safe serialization across multiple processes or CLI tools.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = open(lock_path, "a+b")
    try:
        if sys.platform == "win32":
            import msvcrt

            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"\x00")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        yield lock_file
    finally:
        try:
            if sys.platform == "win32":
                import msvcrt

                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except Exception as e:  # noqa: BLE001
            logger.debug("Failed to release audit file lock: %s", e)
        finally:
            try:
                lock_file.close()
            except Exception as e:  # noqa: BLE001
                logger.debug("Failed to close audit lock file descriptor: %s", e)


@dataclass
class AuditActor:
    type: str  # e.g., 'slack_admin', 'slack_user', 'agent', 'system', 'api_client'
    id: str
    ip: str | None = None


@dataclass
class AuditRecord:
    seq: int
    timestamp: str  # ISO 8601 UTC
    event_type: str
    severity: str  # 'INFO', 'WARNING', 'CRITICAL'
    actor: dict[str, Any]
    action: str
    target: str
    details: dict[str, Any]
    status: str  # 'SUCCESS', 'FAILED', 'BLOCKED'
    prev_hash: str
    entry_hash: str = ""
    key_id: str | None = None

    def to_canonical_dict(self) -> dict[str, Any]:
        """Returns the dictionary representation excluding entry_hash for canonical hashing."""
        data = asdict(self)
        data.pop("entry_hash", None)
        if self.key_id is None:
            data.pop("key_id", None)
        return data


def canonical_serialize(data: dict[str, Any]) -> str:
    """Serializes a dictionary to canonical JSON (sorted keys, compact separators, UTF-8)."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


_audit_hmac_secret_override: bytes | None = None
_audit_hmac_keyring_override: tuple[dict[str, bytes], str] | None = None


def set_audit_hmac_secret_override(secret: bytes | str | None) -> None:
    """Configures or clears an in-memory HMAC secret override for test isolation."""
    global _audit_hmac_secret_override
    if secret is None:
        _audit_hmac_secret_override = None
    elif isinstance(secret, bytes):
        _audit_hmac_secret_override = secret
    else:
        _audit_hmac_secret_override = str(secret).encode("utf-8")


def set_audit_hmac_keyring_override(
    keys: dict[str, bytes | str] | None,
    active_key_id: str | None = None,
) -> None:
    """Configures an in-memory HMAC keyring mapping {key_id: secret} for key rotation tests."""
    global _audit_hmac_keyring_override
    if keys is None:
        _audit_hmac_keyring_override = None
        return
    normalized: dict[str, bytes] = {}
    for k_id, raw_secret in keys.items():
        clean_id = str(k_id).strip()
        if not clean_id:
            continue
        sec_bytes = raw_secret if isinstance(raw_secret, bytes) else str(raw_secret).encode("utf-8")
        normalized[clean_id] = sec_bytes
    chosen_active = str(active_key_id).strip() if active_key_id else (next(iter(normalized), "default"))
    _audit_hmac_keyring_override = (normalized, chosen_active)


def reset_audit_hmac_keyring_override() -> None:
    """Clears any programmatic HMAC keyring override."""
    global _audit_hmac_keyring_override
    _audit_hmac_keyring_override = None


def _parse_keyring_env() -> tuple[dict[str, bytes], str] | None:
    """Parses AUDIT_HMAC_KEYS_JSON and active key ID from environment or SystemSettings."""
    raw_json = os.getenv("AUDIT_HMAC_KEYS_JSON", "").strip()
    if not raw_json:
        return None
    try:
        parsed = json.loads(raw_json)
    except (json.JSONDecodeError, ValueError) as e:
        logger.warning("[AUDIT] Invalid AUDIT_HMAC_KEYS_JSON format: %s", e)
        return None
    if not isinstance(parsed, dict):
        return None
    normalized: dict[str, bytes] = {}
    for k_id, val in parsed.items():
        clean_id = str(k_id).strip()
        if clean_id and val is not None:
            normalized[clean_id] = val.encode("utf-8") if not isinstance(val, bytes) else val
    if not normalized:
        return None
    active_id = os.getenv("AUDIT_HMAC_ACTIVE_KEY_ID", "").strip()
    if not active_id:
        try:
            from config_store.system_settings import get_audit_hmac_key_id

            active_id = get_audit_hmac_key_id()
        except (ImportError, AttributeError, ValueError, TypeError):
            active_id = ""
    if not active_id or active_id not in normalized:
        active_id = next(iter(normalized))
    return normalized, active_id


def get_audit_hmac_secret() -> bytes:
    """Returns the active HMAC secret from keyring, override, module global, or environment."""
    _, secret = get_active_audit_hmac_key()
    return secret


def get_active_audit_hmac_key() -> tuple[str, bytes]:
    """Returns the active (key_id, secret_bytes) pair for signing new audit records."""
    if _audit_hmac_keyring_override is not None:
        keys_map, active_id = _audit_hmac_keyring_override
        if active_id in keys_map:
            return active_id, keys_map[active_id]
        if keys_map:
            first_id = next(iter(keys_map))
            return first_id, keys_map[first_id]

    if _audit_hmac_secret_override is not None:
        return "default", _audit_hmac_secret_override

    env_keyring = _parse_keyring_env()
    if env_keyring is not None:
        keys_map, active_id = env_keyring
        return active_id, keys_map[active_id]

    configured_id = "default"
    try:
        from config_store.system_settings import get_audit_hmac_key_id

        configured_id = get_audit_hmac_key_id() or "default"
    except (ImportError, AttributeError, ValueError, TypeError):
        configured_id = "default"

    val = globals().get("AUDIT_HMAC_SECRET")
    if val:
        secret = val if isinstance(val, bytes) else str(val).encode("utf-8")
        if secret.strip():
            return configured_id, secret
    env_val = os.getenv("AUDIT_HMAC_SECRET", "").strip().encode("utf-8")
    if env_val:
        return configured_id, env_val
    return configured_id, b""


def get_hmac_key_for_id(key_id: str | None) -> bytes:
    """Resolves verification HMAC secret for a recorded key_id across rotated keyrings.

    Records without a key_id predate HMAC signing and were sealed with plain SHA-256, so they
    must verify against an empty key (b""), never against the active secret.
    """
    clean_id = str(key_id).strip() if key_id is not None else ""
    if not clean_id:
        return b""
    if _audit_hmac_keyring_override is not None:
        keys_map, _ = _audit_hmac_keyring_override
        if clean_id in keys_map:
            return keys_map[clean_id]
        return b""

    env_keyring = _parse_keyring_env()
    if env_keyring is not None:
        keys_map, _ = env_keyring
        if clean_id in keys_map:
            return keys_map[clean_id]
        if clean_id == "default":
            # Fall back to single static key if pre-rotation legacy entry lacked keyring entry
            val = globals().get("AUDIT_HMAC_SECRET") or os.getenv("AUDIT_HMAC_SECRET", "").strip().encode("utf-8")
            if val:
                return val if isinstance(val, bytes) else str(val).encode("utf-8")
        return b""

    return get_audit_hmac_secret()


_main_event_loop: Any = None
_background_audit_tasks: set[Any] = set()
# Plan 299 (T-3.4): _background_audit_tasks is mutated from event-loop and worker
# threads concurrently — every add/discard/snapshot must hold this lock.
_background_audit_tasks_lock = threading.Lock()


def _discard_background_audit_task(task_or_fut: Any) -> None:
    """Thread-safe done-callback removing a completed background audit task/future."""
    with _background_audit_tasks_lock:
        _background_audit_tasks.discard(task_or_fut)


def set_main_event_loop(loop: Any) -> None:
    """Sets the primary application event loop for cross-thread alert dispatching."""
    global _main_event_loop
    _main_event_loop = loop


def validate_audit_configuration() -> None:
    """Validates that audit security settings (such as AUDIT_HMAC_SECRET) are valid at startup."""
    secret = get_audit_hmac_secret()
    from core.config import is_production

    if not secret:
        if is_production():
            raise RuntimeError(
                "[SECURITY] AUDIT_HMAC_SECRET is required in production environment but is missing or empty."
            )
        logger.warning(
            "[AUDIT] AUDIT_HMAC_SECRET is not configured in environment. "
            "Audit records will be signed with standard SHA-256 without HMAC key."
        )


def _persist_audit_anchor(
    month: str, seq: int, entry_hash: str, timestamp: str, file_size: int | None = None
) -> None:
    """Persists a head-hash anchor (with optional predicted file size) to SQLite to detect subsequent tail truncations."""
    try:
        from core.database import db_manager

        with db_manager.transaction(immediate=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO audit_anchors (month, seq, entry_hash, anchored_at, file_size) VALUES (?, ?, ?, ?, ?)",
                (month, seq, entry_hash, timestamp, file_size),
            )
    except Exception as e:  # noqa: BLE001
        logger.error(f"[AUDIT] Failed to persist audit anchor (seq={seq}, month={month}): {e}")


def _delete_audit_anchors(month: str, *, seq_gt: int | None = None, seq_eq: int | None = None) -> None:
    """
    DA1-16 (DEEP-220): removes orphaned head anchors inside a transaction.
    seq_eq deletes a single anchor, seq_gt deletes all anchors above a seq, otherwise all for the month.
    """
    try:
        from core.database import db_manager

        with db_manager.transaction(immediate=True) as conn:
            if seq_eq is not None:
                conn.execute("DELETE FROM audit_anchors WHERE month = ? AND seq = ?", (month, seq_eq))
            elif seq_gt is not None:
                conn.execute("DELETE FROM audit_anchors WHERE month = ? AND seq > ?", (month, seq_gt))
            else:
                conn.execute("DELETE FROM audit_anchors WHERE month = ?", (month,))
    except Exception as e:  # noqa: BLE001
        logger.error(f"[AUDIT] Failed to delete audit anchors (month={month}, seq_gt={seq_gt}, seq_eq={seq_eq}): {e}")


def _dispatch_security_alert(record: AuditRecord | dict[str, Any]) -> None:
    """
    Dispatches an asynchronous security alert (CRITICAL or WARNING).
    Supports invocation from both the main async event loop and worker threads
    (e.g., inside asyncio.to_thread) via asyncio.run_coroutine_threadsafe.
    """
    rec = asdict(record) if isinstance(record, AuditRecord) else dict(record)
    try:
        import asyncio

        sev = str(rec.get("severity") or "CRITICAL").upper()

        def _make_coro() -> Coroutine[Any, Any, bool]:
            return send_admin_audit_alert(
                title=f"Security Alert: {rec.get('event_type')}",
                message=f"Action '{rec.get('action')}' on target '{rec.get('target')}' recorded with status '{rec.get('status')}'.",
                details=rec.get("details"),
                severity=sev,
            )

        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        if current_loop and current_loop.is_running():
            task = current_loop.create_task(_make_coro())
            with _background_audit_tasks_lock:
                _background_audit_tasks.add(task)
            task.add_done_callback(_discard_background_audit_task)
        elif _main_event_loop and _main_event_loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(_make_coro(), _main_event_loop)
            with _background_audit_tasks_lock:
                _background_audit_tasks.add(fut)
            fut.add_done_callback(_discard_background_audit_task)
        else:
            logger.debug("[AUDIT] No running event loop available to dispatch security alert.")
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[AUDIT] Failed to dispatch background security alert: {e}")


async def drain_background_audit_tasks(timeout: float = 2.0) -> int:
    """Drains in-flight background audit alert tasks on shutdown (DEEP-231 / T-3.8).

    `_background_audit_tasks` holds both `asyncio.Task` (dispatched on the running loop) and
    `concurrent.futures.Future` (from `asyncio.run_coroutine_threadsafe` on a worker thread).
    Each `concurrent.futures.Future` is wrapped with `asyncio.wrap_future` so both kinds can
    be awaited together. Returns the number of awaited tasks; bounded by `timeout`.

    Plan 299 (T-3.4): snapshots are taken under `_background_audit_tasks_lock` (worker
    threads add tasks concurrently), the drain loops against a shared monotonic deadline
    until no pending tasks remain, and `asyncio.Task`s bound to a foreign event loop are
    skipped with a debug log instead of raising `RuntimeError: attached to a different loop`.
    """
    import asyncio
    import concurrent.futures

    running_loop = asyncio.get_running_loop()
    deadline = time.monotonic() + timeout
    drained = 0
    while True:
        with _background_audit_tasks_lock:
            pending = [t for t in list(_background_audit_tasks) if not t.done()]
        if not pending:
            return drained
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            logger.warning(
                f"[AUDIT] Timed out draining {len(pending)} background audit task(s) after {timeout}s"
            )
            return drained
        awaitables: list[Any] = []
        for t in pending:
            if isinstance(t, concurrent.futures.Future):
                awaitables.append(asyncio.wrap_future(t))
            elif isinstance(t, asyncio.Task) and t.get_loop() is not running_loop:
                logger.debug(
                    "[AUDIT] Skipping background audit task attached to a different event loop during drain."
                )
                continue
            else:
                awaitables.append(t)
        if not awaitables:
            # Only foreign-loop tasks remain pending — nothing safe to await on this loop.
            return drained
        drained += len(awaitables)
        try:
            await asyncio.wait_for(
                asyncio.gather(*awaitables, return_exceptions=True),
                timeout=remaining,
            )
        except TimeoutError:
            logger.warning(
                f"[AUDIT] Timed out draining {len(awaitables)} background audit task(s) after {timeout}s"
            )
            return drained


def reset_background_audit_tasks() -> None:
    """Cancels and clears any stray background audit alert tasks (test-teardown helper).

    Plan 299 (T-4.3): called from tests/conftest.py teardown so an alert task leaked by one
    test never drains into the next. The set is snapshotted and cleared under
    `_background_audit_tasks_lock` first (done-callback discards become no-ops), then each
    stray task/future is cancelled best-effort outside the lock — cancellation from a foreign
    or closed loop raises, which is swallowed at debug level.
    """
    with _background_audit_tasks_lock:
        stray = list(_background_audit_tasks)
        _background_audit_tasks.clear()
    for task_or_fut in stray:
        try:
            task_or_fut.cancel()
        except Exception:  # noqa: BLE001
            logger.debug(
                "[AUDIT] Failed to cancel stray background audit task during reset.",
                exc_info=True,
            )


def compute_entry_hash(prev_hash: str, canonical_json: str, secret_key: bytes | None = None) -> str:
    """Computes SHA-256 (or HMAC-SHA256 if secret_key is provided) entry hash."""
    message = (prev_hash + canonical_json).encode("utf-8")
    key = secret_key if secret_key is not None else get_audit_hmac_secret()
    if key:
        return hmac.new(key, message, hashlib.sha256).hexdigest()
    return hashlib.sha256(message).hexdigest()


class AuditLogger:
    """
    Singleton service managing non-repudiable audit trails.
    Guarantees thread-safe append writes and sequence continuity.
    """

    _instance: AuditLogger | None = None
    _instance_lock = threading.Lock()
    _cached_last_state: tuple[int, str] | None
    _cached_file_size: int
    _cached_file_path: Path | None

    def __new__(cls, audit_dir: Path | None = None) -> AuditLogger:
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    @property
    def audit_dir(self) -> Path:
        return self._audit_dir

    @audit_dir.setter
    def audit_dir(self, val: Path) -> None:
        lock = getattr(self, "_write_lock", None)
        if lock is not None:
            with lock:
                self._audit_dir = Path(val)
                self.backup_dir = self._audit_dir / "backups"
                self.manifest_file = self._audit_dir / "manifest.sha256"
                self._cached_last_state = None
                self._cached_file_size = 0
                self._ensure_dirs()
        else:
            self._audit_dir = Path(val)
            self.backup_dir = self._audit_dir / "backups"
            self.manifest_file = self._audit_dir / "manifest.sha256"
            self._cached_last_state = None
            self._cached_file_size = 0
            self._ensure_dirs()

    def configure_paths(self, audit_dir: Path | None = None) -> None:
        """Configures in-memory paths for testing and DI."""
        if audit_dir is not None:
            self.audit_dir = Path(audit_dir)
        else:
            self.audit_dir = DEFAULT_AUDIT_DIR

    def invalidate_cached_state_for_tests(self) -> None:
        """Test-only: drops the cached last-state/file-size so the next read re-scans audit files."""
        self._cached_last_state = None
        self._cached_file_size = 0
        self._cached_file_path = None

    def init_fresh_instance_state_for_tests(self, audit_dir: Path) -> None:
        """Test-only: initializes a bare (object.__new__) instance's runtime state, simulating a second process."""
        self._write_lock = threading.RLock()
        self._cached_last_state = None
        self._cached_file_size = 0
        self._cached_file_path = None
        self._audit_dir = Path(audit_dir)
        self.backup_dir = self._audit_dir / "backups"
        self.manifest_file = self._audit_dir / "manifest.sha256"
        self._initialized = True
        self.invalidate_cache()

    def reset_paths(self) -> None:
        """Resets in-memory paths to default."""
        self.audit_dir = DEFAULT_AUDIT_DIR
        self.invalidate_cache()

    def __init__(self, audit_dir: Path | None = None) -> None:
        if getattr(self, "_initialized", False):
            if audit_dir is not None:
                self.audit_dir = audit_dir
            return

        self._write_lock = threading.RLock()
        self._cached_last_state = None
        self._cached_file_size = 0
        self._cached_file_path = None
        self.audit_dir = audit_dir or DEFAULT_AUDIT_DIR
        self._initialized = True

    def invalidate_cache(self) -> None:
        """Invalidates cached sequence and hash state, forcing file scan on next read."""
        with self._write_lock:
            self._cached_last_state = None
            self._cached_file_size = 0
            self._cached_file_path = None

    def _ensure_dirs(self) -> None:
        if hasattr(self, "_audit_dir"):
            self._audit_dir.mkdir(parents=True, exist_ok=True)
            self.backup_dir.mkdir(parents=True, exist_ok=True)

    def get_month_file_path(self, dt: datetime.datetime | None = None) -> Path:
        """Returns the monthly partitioned file path: audit/audit_YYYY_MM.jsonl."""
        timestamp = dt or datetime.datetime.now(datetime.timezone.utc)
        filename = f"audit_{timestamp.strftime('%Y_%m')}.jsonl"
        return self.audit_dir / filename

    def _get_sorted_audit_files(self) -> list[Path]:
        """Returns all monthly audit files sorted chronologically."""
        if not self.audit_dir.exists():
            return []
        files = list(self.audit_dir.glob("audit_*.jsonl"))
        files.sort(key=lambda p: p.name)
        return files

    def _read_last_nonempty_line(self, file_path: Path) -> str | None:
        """
        Reads the last non-empty line of a file using an exponential reverse seek buffer.
        Begins with an 8KB chunk and doubles until a complete line is captured or the
        entire file is read. This guarantees that large audit records exceeding 8KB
        do not fail JSON parsing or reset the hash chain.
        """
        if not file_path.exists():
            return None
        size = file_path.stat().st_size
        if size == 0:
            return None

        chunk_size = 8192
        with open(file_path, "rb") as f:
            while True:
                actual_chunk = min(size, chunk_size)
                f.seek(size - actual_chunk)
                data = f.read(actual_chunk)

                lines = [line.strip() for line in data.split(b"\n") if line.strip()]
                if not lines:
                    if actual_chunk >= size:
                        return None
                    chunk_size *= 2
                    continue

                if actual_chunk >= size:
                    return lines[-1].decode("utf-8", errors="replace")

                if len(lines) >= 2 or (len(lines) == 1 and data.startswith(b"\n")):
                    return lines[-1].decode("utf-8", errors="replace")

                chunk_size *= 2

    def _quarantine_corrupt_tail(self, file_path: Path) -> tuple[int, str] | None:
        """
        DA-303: scans the file from the end for the last valid JSON record. Any trailing
        corrupt bytes are quarantined to '<file>.corrupt' and the file is truncated back to
        the valid prefix, so the hash chain can resume from the last valid record instead of
        refusing to fork sequence IDs. Returns (seq, entry_hash) of the last valid record,
        or None when the file contains no valid record. Emits a CRITICAL alert. Never raises.
        """
        try:
            data = file_path.read_bytes()
        except OSError as e:
            logger.error(f"[AUDIT] Failed reading {file_path.name} for corrupt-tail quarantine: {e}")
            return None

        # DA1-16 (DEEP-220): month key for reconciling orphaned audit_anchors.
        month_str = file_path.stem.removeprefix("audit_")
        lines = data.splitlines(keepends=True)
        last_valid_idx = -1
        last_valid: tuple[int, str] | None = None
        for i in range(len(lines) - 1, -1, -1):
            text = lines[i].decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                record = json.loads(text)
                last_valid = (int(record["seq"]), str(record["entry_hash"]))
                last_valid_idx = i
                break
            except (json.JSONDecodeError, ValueError, KeyError, TypeError):
                continue

        corrupt_path = file_path.with_name(file_path.name + ".corrupt")
        try:
            if last_valid is None:
                if lines:
                    with open(corrupt_path, "ab") as cf:
                        cf.write(data)
                    file_path.write_bytes(b"")
                    _delete_audit_anchors(month_str)
                    logger.critical(
                        f"[AUDIT] Entire audit file {file_path.name} is corrupt; quarantined to "
                        f"{corrupt_path.name} and reset to empty."
                    )
                    _dispatch_security_alert(
                        {
                            "event_type": "AUDIT_LOG_CORRUPT_TAIL_QUARANTINED",
                            "severity": "CRITICAL",
                            "status": "DEGRADED",
                            "action": "quarantine_corrupt_file",
                            "target": file_path.name,
                            "actor": {"type": "system", "id": "audit_logger"},
                            "details": {
                                "file": file_path.name,
                                "corrupt_bytes": len(data),
                                "resume_seq": None,
                            },
                        }
                    )
                return None
            if last_valid_idx < len(lines) - 1:
                corrupt_tail = b"".join(lines[last_valid_idx + 1 :])
                with open(corrupt_path, "ab") as cf:
                    cf.write(corrupt_tail)
                file_path.write_bytes(b"".join(lines[: last_valid_idx + 1]))
                _delete_audit_anchors(month_str, seq_gt=last_valid[0])
                logger.critical(
                    f"[AUDIT] Corrupt tail ({len(corrupt_tail)} bytes) in {file_path.name} quarantined to "
                    f"{corrupt_path.name}; chain resumes from seq {last_valid[0]}."
                )
                _dispatch_security_alert(
                    {
                        "event_type": "AUDIT_LOG_CORRUPT_TAIL_QUARANTINED",
                        "severity": "CRITICAL",
                        "status": "DEGRADED",
                        "action": "quarantine_corrupt_tail",
                        "target": file_path.name,
                        "actor": {"type": "system", "id": "audit_logger"},
                        "details": {
                            "file": file_path.name,
                            "corrupt_bytes": len(corrupt_tail),
                            "resume_seq": last_valid[0],
                        },
                    }
                )
        except OSError as e:
            logger.error(f"[AUDIT] Failed quarantining corrupt tail of {file_path.name}: {e}")
            return None
        return last_valid

    def get_last_state(self) -> tuple[int, str]:
        """
        Determines the highest sequence ID and last entry_hash.
        Uses in-memory cache if available; otherwise performs an efficient reverse seek
        on the newest monthly audit file to avoid loading the entire file into memory.
        If no logs exist, returns (0, GENESIS_HASH).
        """
        with self._write_lock:
            if self._cached_last_state is not None:
                return self._cached_last_state

            sorted_files = self._get_sorted_audit_files()
            if not sorted_files:
                self._cached_file_size = 0
                self._cached_file_path = None
                self._cached_last_state = (0, GENESIS_HASH)
                return self._cached_last_state

            # Inspect newest file from the end
            newest_file = sorted_files[-1]
            last_line = self._read_last_nonempty_line(newest_file)
            if last_line:
                try:
                    record = json.loads(last_line)
                    self._cached_file_size = newest_file.stat().st_size
                    self._cached_file_path = newest_file
                    self._cached_last_state = (int(record["seq"]), str(record["entry_hash"]))
                    return self._cached_last_state
                except (json.JSONDecodeError, ValueError, KeyError) as e:
                    # DA-303: self-heal instead of refusing — quarantine the corrupt tail and
                    # resume chaining from the last valid record.
                    logger.critical(
                        f"[AUDIT] Corruption detected in latest audit file {newest_file.name}: {e}. "
                        "Quarantining corrupt tail and resuming chain from last valid record."
                    )
                    recovered = self._quarantine_corrupt_tail(newest_file)
                    if recovered is not None:
                        self._cached_file_size = newest_file.stat().st_size
                        self._cached_file_path = newest_file
                        self._cached_last_state = recovered
                        return self._cached_last_state
                    # DAR-10: entire newest_file was corrupt and quarantined to empty — fall through
                    # to inspect preceding partitions (or resume from GENESIS_HASH if none exist).

            # If newest file is empty (freshly created or quarantined above), inspect preceding partitions
            for file_path in reversed(sorted_files[:-1]):
                try:
                    last_line = self._read_last_nonempty_line(file_path)
                    if last_line:
                        record = json.loads(last_line)
                        # Cache newest_file path/size (still 0 bytes) because log_event appends to newest_file.
                        self._cached_file_size = newest_file.stat().st_size
                        self._cached_file_path = newest_file
                        self._cached_last_state = (int(record["seq"]), str(record["entry_hash"]))
                        return self._cached_last_state
                except (json.JSONDecodeError, ValueError, KeyError) as e:
                    recovered = self._quarantine_corrupt_tail(file_path)
                    if recovered is not None:
                        self._cached_file_size = newest_file.stat().st_size
                        self._cached_file_path = newest_file
                        self._cached_last_state = recovered
                        return self._cached_last_state
                    logger.error(f"[AUDIT] Failed to read last state from {file_path.name}: {e}")
                    continue

            self._cached_file_size = 0
            self._cached_file_path = newest_file
            self._cached_last_state = (0, GENESIS_HASH)
            return self._cached_last_state

    def log_event(
        self,
        event_type: str,
        actor: AuditActor | dict[str, Any],
        action: str,
        target: str,
        details: dict[str, Any] | None = None,
        severity: str = "INFO",
        status: str = "SUCCESS",
        timestamp: datetime.datetime | None = None,
    ) -> dict[str, Any]:
        """
        Records an audit event with cryptographic hash chaining.
        Thread-safe, append-only, cross-process locked, and synchronous.
        """
        now = timestamp or datetime.datetime.now(datetime.timezone.utc)
        iso_timestamp = now.isoformat()
        target_file = self.get_month_file_path(now)

        actor_dict = asdict(actor) if isinstance(actor, AuditActor) else dict(actor)
        clean_details = details or {}

        with self._write_lock, _cross_process_file_lock(self.audit_dir / ".audit.lock"):
            if not target_file.exists():
                self._cached_last_state = None
                self._cached_file_size = 0
                self._cached_file_path = None
            else:
                curr_size = target_file.stat().st_size
                if target_file != self._cached_file_path or curr_size != self._cached_file_size:
                    self._cached_last_state = None
                    self._cached_file_size = curr_size
                    self._cached_file_path = target_file

            last_seq, last_hash = self.get_last_state()
            current_seq = last_seq + 1
            prev_hash = last_hash

            active_key_id, active_secret = get_active_audit_hmac_key()
            record = AuditRecord(
                seq=current_seq,
                timestamp=iso_timestamp,
                event_type=event_type,
                severity=severity,
                actor=actor_dict,
                action=action,
                target=target,
                details=clean_details,
                status=status,
                prev_hash=prev_hash,
                # Seal-time rule: only tag a key_id when a secret is actually used, so a
                # missing key_id unambiguously means "sealed with plain SHA-256" (legacy).
                key_id=active_key_id if active_secret else None,
            )

            canonical = canonical_serialize(record.to_canonical_dict())
            record.entry_hash = compute_entry_hash(prev_hash, canonical, secret_key=active_secret)

            # Append atomic line to monthly audit file
            record_dict = asdict(record)
            if record_dict.get("key_id") is None:
                # Keep plain-sealed lines byte-identical in shape to legacy records (no key_id key)
                record_dict.pop("key_id", None)
            line_str = json.dumps(record_dict, ensure_ascii=False) + "\n"
            line_bytes = len(line_str.encode("utf-8"))
            current_size = target_file.stat().st_size if target_file.exists() else 0
            # DA-303: persist the head anchor for EVERY record BEFORE the append, with the
            # predicted post-append file size, so tail truncation of even the last INFO
            # records is detectable by verify_audit_log_integrity via the file_size anchor.
            month_str = now.strftime("%Y_%m")
            _persist_audit_anchor(
                month_str, record.seq, record.entry_hash, record.timestamp, file_size=current_size + line_bytes
            )
            try:
                with open(target_file, "a", encoding="utf-8", newline="\n") as f:
                    f.write(line_str)
                    f.flush()
                    os.fsync(f.fileno())
            except OSError:
                # DA1-16 (DEEP-220): roll back the pre-inserted anchor when the append
                # wrote 0 bytes, so no phantom anchor survives a failed JSONL write.
                actual_size = target_file.stat().st_size if target_file.exists() else 0
                if actual_size <= current_size:
                    _delete_audit_anchors(month_str, seq_eq=record.seq)
                raise

            self._cached_file_size = target_file.stat().st_size
            self._cached_file_path = target_file
            self._cached_last_state = (record.seq, record.entry_hash)

            if record.severity == "CRITICAL" or (
                record.severity == "WARNING"
                and record.event_type in ("ADMIN_CONFIG_CHANGE", "WORKFLOW_PRESET_MUTATION")
            ):
                _dispatch_security_alert(record)

            logger.info(
                f"[AUDIT] Seq {record.seq} ({record.event_type}) recorded by {actor_dict.get('id')} -> {target_file.name}"
            )
            return record_dict

    def create_snapshot(self) -> Path | None:
        """
        Creates an archival read-only snapshot of current month audit log in audit/backups/
        and updates audit/manifest.sha256.
        """
        current_file = self.get_month_file_path()
        if not current_file.exists():
            return None

        timestamp_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        snapshot_name = f"{current_file.stem}_{timestamp_str}.jsonl.snapshot"
        snapshot_path = self.backup_dir / snapshot_name

        with self._write_lock, _cross_process_file_lock(self.audit_dir / ".audit.lock"):
            content = current_file.read_bytes()
            snapshot_path.write_bytes(content)
            checksum = hashlib.sha256(content).hexdigest()

            # Append to manifest atomically using a dedicated sidecar lockfile so Windows locks never corrupt manifest
            manifest_line = f"{checksum}  {snapshot_name}\n"
            with _cross_process_file_lock(self.audit_dir / ".manifest.lock"):
                with open(self.manifest_file, "a", encoding="utf-8") as mf:
                    mf.write(manifest_line)
                    mf.flush()
                    os.fsync(mf.fileno())

            logger.info(f"[AUDIT] Created backup snapshot: {snapshot_name} (SHA-256: {checksum[:12]}...)")
            return snapshot_path

    def check_hmac_secret_continuity(self, secret_key: bytes | None = None) -> dict[str, Any]:
        """Validates whether the current AUDIT_HMAC_SECRET matches the latest audit record."""
        return check_hmac_secret_continuity(audit_dir=self.audit_dir, secret_key=secret_key)


# Global module singleton instance
audit_logger = AuditLogger()


def log_audit_event(
    event_type: str,
    actor: AuditActor | dict[str, Any],
    action: str,
    target: str,
    details: dict[str, Any] | None = None,
    severity: str = "INFO",
    status: str = "SUCCESS",
) -> dict[str, Any]:
    """Helper entrypoint for emitting non-repudiable audit events."""
    return audit_logger.log_event(
        event_type=event_type,
        actor=actor,
        action=action,
        target=target,
        details=details,
        severity=severity,
        status=status,
    )


async def log_audit_event_async(
    event_type: str,
    actor: AuditActor | dict[str, Any],
    action: str,
    target: str,
    details: dict[str, Any] | None = None,
    severity: str = "INFO",
    status: str = "SUCCESS",
) -> dict[str, Any]:
    """Asynchronous entrypoint for emitting non-repudiable audit events via asyncio.to_thread."""
    import asyncio

    return await asyncio.to_thread(
        log_audit_event,
        event_type=event_type,
        actor=actor,
        action=action,
        target=target,
        details=details,
        severity=severity,
        status=status,
    )


def get_audit_trail(audit_dir: Path | None = None, limit: int = 50) -> list[dict[str, Any]]:
    """Reads the last N audit log records from the monthly jsonl files."""
    base_dir = audit_dir or audit_logger.audit_dir
    if not base_dir.exists():
        return []
    sorted_files = sorted(list(base_dir.glob("audit_*.jsonl")), key=lambda p: p.name)
    records: list[dict[str, Any]] = []
    for file_path in reversed(sorted_files):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
                for line in reversed(lines):
                    records.append(json.loads(line))
                    if len(records) >= limit:
                        return records
        except (OSError, json.JSONDecodeError, ValueError) as e:
            logger.debug(f"[AUDIT] Error reading audit records from {file_path}: {e}")
            continue
    return records


# ---------------------------------------------------------------------------
# HMAC Secret Continuity & Verification Engine
# ---------------------------------------------------------------------------


def check_hmac_secret_continuity(
    audit_dir: Path | None = None,
    secret_key: bytes | None = None,
) -> dict[str, Any]:
    """
    Validates whether the current AUDIT_HMAC_SECRET matches the cryptographic key
    used for the latest existing audit record.

    Detects if the secret was changed, added, removed, or if records were altered.
    Returns:
        dict with keys: has_records, matches, status, message, last_seq, last_file, recorded_hash, computed_hash
    """
    base_dir = audit_dir or audit_logger.audit_dir
    if not base_dir.exists():
        return {
            "has_records": False,
            "matches": True,
            "status": "NO_RECORDS",
            "message": "Audit directory does not exist yet; HMAC secret accepted as genesis key.",
            "last_seq": 0,
            "last_file": None,
            "recorded_hash": None,
            "computed_hash": None,
        }

    sorted_files = sorted(list(base_dir.glob("audit_*.jsonl")), key=lambda p: p.name)
    last_record_dict: dict[str, Any] | None = None
    last_file: Path | None = None

    for file_path in reversed(sorted_files):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
                if lines:
                    last_record_dict = json.loads(lines[-1])
                    last_file = file_path
                    break
        except (OSError, json.JSONDecodeError, ValueError) as e:
            logger.error(f"[AUDIT] Failed to read record from {file_path.name}: {e}")
            continue

    if not last_record_dict or not last_file:
        return {
            "has_records": False,
            "matches": True,
            "status": "NO_RECORDS",
            "message": "No existing audit records found; HMAC secret accepted as genesis key.",
            "last_seq": 0,
            "last_file": None,
            "recorded_hash": None,
            "computed_hash": None,
        }

    seq = last_record_dict.get("seq", 0)
    prev_hash = last_record_dict.get("prev_hash", "")
    recorded_entry_hash = str(last_record_dict.get("entry_hash", ""))
    recorded_key_id = last_record_dict.get("key_id")

    record_obj = AuditRecord(
        seq=seq,
        timestamp=last_record_dict.get("timestamp", ""),
        event_type=last_record_dict.get("event_type", ""),
        severity=last_record_dict.get("severity", "INFO"),
        actor=last_record_dict.get("actor", {}),
        action=last_record_dict.get("action", ""),
        target=last_record_dict.get("target", ""),
        details=last_record_dict.get("details", {}),
        status=last_record_dict.get("status", "SUCCESS"),
        prev_hash=prev_hash,
        key_id=recorded_key_id,
    )
    canonical = canonical_serialize(record_obj.to_canonical_dict())

    # Active key (or explicit parameter override / recorded key_id lookup)
    active_key = (
        secret_key
        if secret_key is not None
        else (get_hmac_key_for_id(recorded_key_id) if recorded_key_id is not None else get_audit_hmac_secret())
    )
    computed_with_active = compute_entry_hash(prev_hash, canonical, secret_key=active_key)
    computed_plain = compute_entry_hash(prev_hash, canonical, secret_key=b"")

    if hmac.compare_digest(computed_with_active, recorded_entry_hash):
        return {
            "has_records": True,
            "matches": True,
            "status": "MATCH",
            "message": f"Active secret matches the key used to sign the latest audit record (seq {seq}).",
            "last_seq": seq,
            "last_file": last_file.name,
            "recorded_hash": recorded_entry_hash,
            "computed_hash": computed_with_active,
        }

    # Discrepancy detected
    has_active_secret = bool(active_key)
    recorded_is_plain = hmac.compare_digest(recorded_entry_hash, computed_plain)

    if has_active_secret and recorded_is_plain:
        status = "SECRET_ADDED"
        msg = (
            f"AUDIT_HMAC_SECRET is configured, but the latest audit record "
            f"(seq {seq} in {last_file.name}) was sealed with plain SHA-256 without HMAC."
        )
    elif not has_active_secret and not recorded_is_plain:
        status = "SECRET_REMOVED"
        msg = (
            f"AUDIT_HMAC_SECRET is not set, but the latest audit record "
            f"(seq {seq} in {last_file.name}) was sealed with an HMAC key."
        )
    elif has_active_secret:
        status = "SECRET_CHANGED"
        msg = (
            f"The active AUDIT_HMAC_SECRET does not match the HMAC key used to seal the latest audit record "
            f"(seq {seq} in {last_file.name}). Has the secret been rotated or altered?"
        )
    else:
        status = "TAMPERED"
        msg = (
            f"Latest audit record (seq {seq} in {last_file.name}) hash mismatch: "
            f"recorded '{recorded_entry_hash}', computed '{computed_with_active}'."
        )

    return {
        "has_records": True,
        "matches": False,
        "status": status,
        "message": msg,
        "last_seq": seq,
        "last_file": last_file.name,
        "recorded_hash": recorded_entry_hash,
        "computed_hash": computed_with_active,
    }


# ---------------------------------------------------------------------------
# Verification Engine
# ---------------------------------------------------------------------------


@dataclass
class AuditVerificationResult:
    valid: bool
    total_records: int
    scanned_files: list[str]
    errors: list[str]
    last_verified_seq: int
    last_verified_hash: str


def verify_audit_log_integrity(
    audit_dir: Path | None = None,
    month: str | None = None,
    check_anchors: bool = True,
) -> AuditVerificationResult:
    """
    Verifies the cryptographic hash chain across audit files.

    Checks:
    1. Sequence continuity (seq monotonically increasing by 1).
    2. Chain link continuity (current.prev_hash == previous.entry_hash).
    3. Content integrity (current.entry_hash == recomputed_hash).
    4. Head anchor continuity against SQLite audit_anchors (detects tail truncation).

    Args:
        audit_dir: Optional override for audit directory.
        month: Optional specific month to check (e.g., '2026_10' or '2026-10').
        check_anchors: Whether to verify tail truncation against SQLite head-hash anchors.
    """
    base_dir = audit_dir or audit_logger.audit_dir
    if not base_dir.exists():
        return AuditVerificationResult(
            valid=True,
            total_records=0,
            scanned_files=[],
            errors=[],
            last_verified_seq=0,
            last_verified_hash=GENESIS_HASH,
        )

    if month:
        clean_month = month.replace("-", "_")
        target_file = base_dir / f"audit_{clean_month}.jsonl"
        files = [target_file] if target_file.exists() else []
    else:
        files = sorted(list(base_dir.glob("audit_*.jsonl")), key=lambda p: p.name)

    if not files:
        if check_anchors:
            try:
                from core.database import db_manager

                with db_manager.get_connection() as conn:
                    if month:
                        clean_m = month.replace("-", "_")
                        rows = conn.execute(
                            "SELECT seq, entry_hash FROM audit_anchors WHERE month = ? ORDER BY seq DESC LIMIT 1",
                            (clean_m,),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT seq, entry_hash FROM audit_anchors ORDER BY seq DESC LIMIT 1"
                        ).fetchall()
                    if rows and int(rows[0]["seq"]) > 0:
                        return AuditVerificationResult(
                            valid=False,
                            total_records=0,
                            scanned_files=[],
                            errors=[
                                f"Tail truncation or anchor mismatch detected: SQLite anchor has seq {rows[0]['seq']}, "
                                f"but no audit files were found."
                            ],
                            last_verified_seq=0,
                            last_verified_hash=GENESIS_HASH,
                        )
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[AUDIT] Could not verify audit anchors from database: {e}")
                return AuditVerificationResult(
                    valid=False,
                    total_records=0,
                    scanned_files=[],
                    errors=[f"Audit anchor verification failed (database unavailable): {e}"],
                    last_verified_seq=0,
                    last_verified_hash=GENESIS_HASH,
                )

        return AuditVerificationResult(
            valid=True,
            total_records=0,
            scanned_files=[],
            errors=[],
            last_verified_seq=0,
            last_verified_hash=GENESIS_HASH,
        )

    expected_prev_hash = GENESIS_HASH
    expected_seq = 1
    total_records = 0
    scanned_file_names: list[str] = []
    errors: list[str] = []
    verified_hashes: dict[int, str] = {}
    hmac_chain_started = False

    # If checking a single month that is not the first, determine starting prev_hash from previous file
    if month and files:
        all_files = sorted(list(base_dir.glob("audit_*.jsonl")), key=lambda p: p.name)
        target_idx = all_files.index(files[0]) if files[0] in all_files else -1
        if target_idx > 0:
            prev_file = all_files[target_idx - 1]
            try:
                with open(prev_file, "r", encoding="utf-8") as pf:
                    p_lines = [line.strip() for line in pf if line.strip()]
                    if p_lines:
                        last_p = json.loads(p_lines[-1])
                        expected_seq = int(last_p["seq"]) + 1
                        expected_prev_hash = str(last_p["entry_hash"])
                        if last_p.get("key_id") and get_hmac_key_for_id(last_p.get("key_id")):
                            hmac_chain_started = True
            except (OSError, json.JSONDecodeError, ValueError) as e:
                errors.append(f"Could not read previous boundary file '{prev_file.name}': {e}")

    for file_path in files:
        scanned_file_names.append(file_path.name)
        line_num = 0
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line_num += 1
                    clean_line = line.strip()
                    if not clean_line:
                        continue

                    total_records += 1
                    try:
                        record_dict = json.loads(clean_line)
                    except json.JSONDecodeError as err:
                        errors.append(f"File '{file_path.name}', line {line_num}: Malformed JSON - {err}")
                        return AuditVerificationResult(
                            valid=False,
                            total_records=total_records,
                            scanned_files=scanned_file_names,
                            errors=errors,
                            last_verified_seq=expected_seq - 1,
                            last_verified_hash=expected_prev_hash,
                        )

                    seq = record_dict.get("seq")
                    prev_hash = record_dict.get("prev_hash")
                    recorded_entry_hash = record_dict.get("entry_hash", "")

                    # 1. Sequence check
                    if seq != expected_seq:
                        errors.append(
                            f"File '{file_path.name}', line {line_num}: Sequence mismatch. "
                            f"Expected seq {expected_seq}, but found {seq}."
                        )

                    # 2. Previous hash link check (constant-time comparison)
                    if not hmac.compare_digest(str(prev_hash or ""), str(expected_prev_hash or "")):
                        errors.append(
                            f"File '{file_path.name}', line {line_num}: Chain broken. "
                            f"Expected prev_hash '{expected_prev_hash}', but record has '{prev_hash}'."
                        )

                    # 3. Content integrity check
                    recorded_key_id = record_dict.get("key_id")
                    record_obj = AuditRecord(
                        seq=record_dict["seq"],
                        timestamp=record_dict["timestamp"],
                        event_type=record_dict["event_type"],
                        severity=record_dict.get("severity", "INFO"),
                        actor=record_dict["actor"],
                        action=record_dict["action"],
                        target=record_dict["target"],
                        details=record_dict.get("details", {}),
                        status=record_dict.get("status", "SUCCESS"),
                        prev_hash=prev_hash,
                        key_id=recorded_key_id,
                    )
                    canonical = canonical_serialize(record_obj.to_canonical_dict())
                    # Records sealed before HMAC existed carry no key_id and were sealed with plain
                    # SHA-256. Never fall back to plain SHA-256 for computed_keyed when verify_key
                    # is empty (unknown/removed key_id), and enforce monotonic HMAC once any HMAC
                    # record has appeared in the chain so later records cannot downgrade to plain.
                    verify_key = get_hmac_key_for_id(recorded_key_id) if recorded_key_id else b""
                    computed_plain = compute_entry_hash(prev_hash, canonical, secret_key=b"")
                    computed_keyed = (
                        compute_entry_hash(prev_hash, canonical, secret_key=verify_key)
                        if verify_key
                        else None
                    )
                    keyed_ok = computed_keyed is not None and hmac.compare_digest(computed_keyed, recorded_entry_hash)
                    plain_ok = hmac.compare_digest(computed_plain, recorded_entry_hash)
                    plain_allowed = (not hmac_chain_started) and (
                        not recorded_key_id or recorded_key_id == "default"
                    )
                    matched = keyed_ok or (plain_ok and plain_allowed)

                    if keyed_ok:
                        hmac_chain_started = True

                    if not matched:
                        if recorded_key_id and not verify_key:
                            errors.append(
                                f"File '{file_path.name}', line {line_num}: Content tampered or unknown/unavailable "
                                f"HMAC key for key_id '{recorded_key_id}'."
                            )
                        else:
                            computed_hash = computed_keyed if computed_keyed is not None else computed_plain
                            errors.append(
                                f"File '{file_path.name}', line {line_num}: Content tampered. "
                                f"Recorded entry_hash '{recorded_entry_hash}' does not match "
                                f"computed hash '{computed_hash}'."
                            )
                    else:
                        algo = "hmac" if keyed_ok else "plain"
                        logger.debug(
                            "[AUDIT] Verified %s seq %s with %s hash",
                            file_path.name,
                            seq,
                            algo,
                        )

                    if isinstance(seq, int):
                        verified_hashes[seq] = recorded_entry_hash
                    expected_seq = (seq if isinstance(seq, int) else expected_seq) + 1
                    expected_prev_hash = recorded_entry_hash

        except Exception as e:  # noqa: BLE001
            errors.append(f"File '{file_path.name}', line {line_num}: Read error - {e}")

    if check_anchors:
        try:
            from core.database import db_manager

            with db_manager.get_connection() as conn:
                if month:
                    clean_m = month.replace("-", "_")
                    rows = conn.execute(
                        "SELECT month, seq, entry_hash, file_size FROM audit_anchors WHERE month = ? ORDER BY seq ASC",
                        (clean_m,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT month, seq, entry_hash, file_size FROM audit_anchors ORDER BY seq ASC"
                    ).fetchall()
                last_verified_seq = expected_seq - 1
                for row in rows:
                    anchor_seq = int(row["seq"])
                    anchor_hash = str(row["entry_hash"])
                    if anchor_seq > last_verified_seq:
                        errors.append(
                            f"Tail truncation or anchor mismatch detected: SQLite anchor has seq {anchor_seq}, "
                            f"but verified JSONL log only reaches seq {last_verified_seq}."
                        )
                    elif anchor_seq in verified_hashes:
                        if not hmac.compare_digest(verified_hashes[anchor_seq], anchor_hash):
                            errors.append(
                                f"Anchor hash mismatch at seq {anchor_seq}: SQLite anchor has hash '{anchor_hash}', "
                                f"but verified JSONL record has hash '{verified_hashes[anchor_seq]}'."
                            )
                    else:
                        errors.append(
                            f"Anchor sequence missing in logs: SQLite anchor at seq {anchor_seq} "
                            f"was not found in verified JSONL records."
                        )
                # DA-303: file-size anchors detect tail truncation of even the last INFO records
                # (anchors are persisted for every record, not only every 10th).
                anchored_sizes: dict[str, int] = {}
                for row in rows:
                    row_keys = row.keys() if hasattr(row, "keys") else ()
                    fs = row["file_size"] if "file_size" in row_keys else None
                    if fs is not None:
                        m = str(row["month"])
                        anchored_sizes[m] = max(anchored_sizes.get(m, 0), int(fs))
                for m, expected_size in anchored_sizes.items():
                    audit_file = base_dir / f"audit_{m}.jsonl"
                    if audit_file.exists():
                        actual_size = audit_file.stat().st_size
                        if actual_size < expected_size:
                            errors.append(
                                f"Tail truncation detected: file '{audit_file.name}' is {actual_size} bytes "
                                f"but the anchored head expects >= {expected_size} bytes."
                            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[AUDIT] Could not verify audit anchors from database: {e}")
            errors.append(f"Audit anchor verification failed (database unavailable): {e}")

    is_valid = len(errors) == 0
    return AuditVerificationResult(
        valid=is_valid,
        total_records=total_records,
        scanned_files=scanned_file_names,
        errors=errors,
        last_verified_seq=expected_seq - 1,
        last_verified_hash=expected_prev_hash,
    )


async def send_admin_audit_alert(
    title: str,
    message: str,
    details: dict[str, Any] | None = None,
    severity: str = "CRITICAL",
) -> bool:
    """
    Sends a security alert in English directly to all administrators' Slack DMs
    using SLACK_ADMIN_USER_IDS in deterministic sorted order, with fallback to SLACK_TEST_CHANNEL_ID.
    Formats the alert text according to severity (CRITICAL, WARNING, INFO).
    """
    from core.config import (
        SLACK_TEST_CHANNEL_ID,
        get_admin_slack_user_ids,
        get_slack_bot_token,
    )
    from services.slack import open_dm_channel, post_agent_response

    sev = str(severity or "CRITICAL").upper()
    if sev == "WARNING":
        header_line = f"⚠️ *[SECURITY WARNING] {title}*"
        footer_line = "🔍 _Validation Action: Run `python -m services.audit_logger --verify` to verify audit trail integrity._"
    elif sev == "INFO":
        header_line = f"ℹ️ *[ADMIN NOTICE] {title}*"
        footer_line = "📋 _Audit Trail: Event signed and recorded._"
    else:
        header_line = f"🚨 *[SECURITY CRITICAL] {title}*"
        footer_line = "👉 _Action Required: Run `python -m services.audit_logger --verify` for forensic diagnostics._"

    token = get_slack_bot_token()
    if not token or token == "xoxb-your-bot-user-oauth-token":
        logger.warning(f"[MOCK SLACK ALERT] [{sev}] {title}\n{message}\nDetails: {details}")
        return True

    text_parts = [
        header_line,
        message,
    ]
    if details:
        for k, v in details.items():
            text_parts.append(f"• *{k}:* `{v}`")
    text_parts.append(footer_line)
    alert_text = "\n".join(text_parts)

    admin_ids = get_admin_slack_user_ids()
    sent_any = False

    for admin_id in sorted(admin_ids):
        try:
            target_channel = await open_dm_channel(admin_id)
            if target_channel:
                await post_agent_response(
                    channel_id=target_channel,
                    thread_ts="",
                    text=alert_text,
                    username="Security Audit Guard",
                )
                logger.info(f"[AUDIT] Dispatched security alert DM to admin {admin_id} ({target_channel})")
                sent_any = True
        except Exception as e:  # noqa: BLE001
            logger.error(f"[AUDIT] Failed to dispatch security alert DM to admin {admin_id}: {e}")

    if not sent_any:
        target_channel = SLACK_TEST_CHANNEL_ID
        if target_channel:
            try:
                await post_agent_response(
                    channel_id=target_channel,
                    thread_ts="",
                    text=alert_text,
                    username="Security Audit Guard",
                )
                logger.info(f"[AUDIT] Dispatched security alert to fallback channel {target_channel}")
                sent_any = True
            except Exception as e:  # noqa: BLE001
                logger.error(f"[AUDIT] Error dispatching security alert to fallback channel: {e}")

    if not sent_any:
        logger.warning("[AUDIT] No admin Slack target configured or reached for security alert.")
        return False
    return True


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def cli_main() -> None:
    parser = argparse.ArgumentParser(
        description="Izvor Non-Repudiable Audit Log CLI Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify the cryptographic integrity of audit logs across files.",
    )
    parser.add_argument(
        "--month",
        type=str,
        help="Filter verification or stats to a specific month (e.g. 2026-10 or 2026_10).",
    )
    parser.add_argument(
        "--check-secret",
        action="store_true",
        help="Validate whether the active AUDIT_HMAC_SECRET matches the latest audit record.",
    )
    parser.add_argument(
        "--snapshot",
        action="store_true",
        help="Create a backup snapshot and update the SHA-256 manifest.",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Display statistics and overview of audit logs.",
    )

    args = parser.parse_args()

    if args.check_secret:
        continuity = check_hmac_secret_continuity(audit_dir=audit_logger.audit_dir)
        print("\n=== Izvor AUDIT_HMAC_SECRET Validation ===")
        print(f"Status:       {continuity['status']}")
        print(f"Key Matches:  {continuity['matches']}")
        print(f"Message:      {continuity['message']}")
        if continuity["has_records"]:
            print(f"Last Seq:     {continuity['last_seq']}")
            print(f"Last File:    {continuity['last_file']}")
            print(f"Recorded:     {continuity['recorded_hash']}")
            print(f"Computed:     {continuity['computed_hash']}")
        print("================================================\n")
        if not continuity["matches"]:
            sys.exit(1)
        return

    if args.snapshot:
        logger.info("Triggering manual audit snapshot...")
        snap = audit_logger.create_snapshot()
        if snap:
            print(f"[OK] Archival snapshot created: {snap.name}")
        else:
            print("[INFO] No current audit log found to snapshot.")
        return

    if args.stats:
        files = audit_logger._get_sorted_audit_files()
        total_bytes = sum(f.stat().st_size for f in files)
        last_seq, last_hash = audit_logger.get_last_state()
        continuity = check_hmac_secret_continuity(audit_dir=audit_logger.audit_dir)
        print("\n=== Izvor Audit Log Statistics ===")
        print(f"Audit Directory:    {audit_logger.audit_dir}")
        print(f"Total Log Files:    {len(files)}")
        print(f"Total Size:         {total_bytes / 1024:.2f} KB ({total_bytes} bytes)")
        print(f"Total Events (Seq): {last_seq}")
        print(f"Latest Entry Hash:  {last_hash[:16]}...{last_hash[-8:]}")
        print(f"HMAC Key Status:    {continuity['status']} (matches={continuity['matches']})")
        print("Files:")
        for f in files:
            print(f"  - {f.name} ({f.stat().st_size} bytes)")
        print("=========================================\n")
        return

    # Default action or --verify
    continuity = check_hmac_secret_continuity(audit_dir=audit_logger.audit_dir)
    result = verify_audit_log_integrity(month=args.month)
    print("\n=== Izvor Audit Log Integrity Verification ===")
    print(f"Scanned Files:    {', '.join(result.scanned_files) or 'None'}")
    print(f"Total Records:    {result.total_records}")
    print(f"Last Seq Number:  {result.last_verified_seq}")
    print(f"Last Entry Hash:  {result.last_verified_hash}")
    print(f"HMAC Key Status:  {continuity['status']} ({continuity['message']})")

    if result.valid:
        print("\n[VERIFIED] All cryptographic audit chains are fully intact. No tampering detected.\n")
    else:
        print("\n[FAILED] INTEGRITY BREACH DETECTED!")
        print("Identified Violations:")
        for err in result.errors:
            print(f"  ❌ {err}")
        print("\nImmediate action required: Check backup snapshots or server security logs.\n")
        sys.exit(1)


if __name__ == "__main__":
    cli_main()

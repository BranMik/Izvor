from collections.abc import Callable, Mapping
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import threading
import time
from typing import Any

from core.paths import SYSTEM_SETTINGS_FILE

logger = logging.getLogger(__name__)

# Sliding window rate-limiting for AUTH_FAILURE audit logs to prevent disk/log flooding
_AUTH_FAILURE_WINDOW_SECONDS = 60.0
_AUTH_FAILURE_BURST_LIMIT = 5
_GLOBAL_AUTH_FAILURE_BURST_LIMIT = 25
_MAX_TRACKER_ENTRIES = 1000

_burst_limits_provider: Callable[[], dict[str, Any]] | None = None
_audit_logger_hook: Callable[..., Any] | None = None
_secret_scanner_hook: Callable[..., str | None] | None = None


def set_burst_limits_provider(provider: Callable[[], dict[str, Any]] | None) -> None:
    """Injectable provider for burst limits, decoupling core/slack_security from orchestration."""
    global _burst_limits_provider
    _burst_limits_provider = provider


def set_audit_logger_hook(hook: Callable[..., Any] | None) -> None:
    """Injectable audit logger hook, decoupling core/slack_security from services."""
    global _audit_logger_hook
    _audit_logger_hook = hook


def set_secret_scanner_hook(hook: Callable[..., str | None] | None) -> None:
    """Injectable secret scanner hook, decoupling core/slack_security from services."""
    global _secret_scanner_hook
    _secret_scanner_hook = hook


def _get_security_burst_limits() -> dict[str, Any]:
    if _burst_limits_provider is not None:
        try:
            return _burst_limits_provider()
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(f"[SECURITY] Burst limits provider fallback: {exc}")
    try:
        if SYSTEM_SETTINGS_FILE.exists():
            with open(SYSTEM_SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            sec = data.get("security_burst_limits")
            if isinstance(sec, dict):
                return sec
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.debug(f"[SECURITY] Failed reading security_burst_limits: {exc}")
    return {
        "auth_failure_window_seconds": _AUTH_FAILURE_WINDOW_SECONDS,
        "auth_failure_burst_limit": _AUTH_FAILURE_BURST_LIMIT,
        "global_auth_failure_burst_limit": _GLOBAL_AUTH_FAILURE_BURST_LIMIT,
        "max_tracker_entries": _MAX_TRACKER_ENTRIES,
    }


_auth_failure_lock = threading.Lock()
# Mapping of client_key -> {"window_start": float, "logged_count": int, "suppressed_count": int}
_auth_failure_tracker: dict[str, dict[str, Any]] = {}
_global_burst_window_start: float = 0.0
_global_burst_count: int = 0


def seed_auth_failure_tracker_for_tests(entries: dict[str, dict[str, Any]]) -> None:
    """Test-only seeding of the auth-failure tracker (DI instead of mutating module privates)."""
    global _global_burst_window_start, _global_burst_count
    with _auth_failure_lock:
        _auth_failure_tracker.clear()
        _auth_failure_tracker.update(entries)
        _global_burst_window_start = 0.0
        _global_burst_count = 0


def reset_auth_failure_tracker() -> None:
    """Resets the in-memory auth failure rate tracker for clean test isolation."""
    global _global_burst_window_start, _global_burst_count
    with _auth_failure_lock:
        _auth_failure_tracker.clear()
        _global_burst_window_start = 0.0
        _global_burst_count = 0


def age_auth_failure_window_for_tests(client_id: str, delta_seconds: float) -> None:
    """Shifts a client's sliding-window start backwards for deterministic unit tests."""
    with _auth_failure_lock:
        state = _auth_failure_tracker.get(client_id)
        if state is not None:
            state["window_start"] -= delta_seconds


_trust_proxy_headers_override: bool | None = None
_trusted_proxy_cidrs_override: str | None = None
_trusted_ip_header_override: str | None = None

_DEFAULT_TRUSTED_PROXY_CIDRS = "127.0.0.1/8,::1/128"
_DEFAULT_TRUSTED_IP_HEADER = "x-forwarded-for"
_ALLOWED_IP_HEADERS = {"x-forwarded-for", "cf-connecting-ip", "x-real-ip"}


def set_trust_proxy_headers_override(enabled: bool | None) -> None:
    """DI override for TRUST_PROXY_HEADERS used in unit/integration tests."""
    global _trust_proxy_headers_override
    _trust_proxy_headers_override = enabled


def set_trusted_proxy_cidrs_override(cidrs: str | None) -> None:
    """DI override for TRUSTED_PROXY_CIDRS used in unit/integration tests."""
    global _trusted_proxy_cidrs_override
    _trusted_proxy_cidrs_override = cidrs


def set_trusted_ip_header_override(header: str | None) -> None:
    """DI override for TRUSTED_IP_HEADER used in unit/integration tests."""
    global _trusted_ip_header_override
    _trusted_ip_header_override = header


def _get_effective_cidrs(env: Mapping[str, str] | None) -> str:
    if env is not None and "TRUSTED_PROXY_CIDRS" in env:
        return env["TRUSTED_PROXY_CIDRS"]
    if _trusted_proxy_cidrs_override is not None:
        return _trusted_proxy_cidrs_override
    return os.environ.get("TRUSTED_PROXY_CIDRS", _DEFAULT_TRUSTED_PROXY_CIDRS)


def _get_effective_ip_header(env: Mapping[str, str] | None) -> str | None:
    """Resolves the forwarded-IP header to inspect. Returns None on invalid config (fail closed)."""
    raw: str | None
    if env is not None and "TRUSTED_IP_HEADER" in env:
        raw = env["TRUSTED_IP_HEADER"]
    elif _trusted_ip_header_override is not None:
        raw = _trusted_ip_header_override
    else:
        raw = os.environ.get("TRUSTED_IP_HEADER")
    if raw is None or not str(raw).strip():
        return _DEFAULT_TRUSTED_IP_HEADER
    header = str(raw).strip().lower()
    if header not in _ALLOWED_IP_HEADERS:
        logger.warning(
            f"[SECURITY] Invalid TRUSTED_IP_HEADER {raw!r}; ignoring forwarded headers (fail closed)."
        )
        return None
    return header


_IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
_IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


def _parse_trusted_networks(cidrs_raw: str) -> list[_IPNetwork]:
    networks: list[_IPNetwork] = []
    for entry in cidrs_raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        try:
            networks.append(ipaddress.ip_network(entry, strict=False))
        except ValueError:
            logger.warning(f"[SECURITY] Ignoring malformed TRUSTED_PROXY_CIDRS entry: {entry!r}")
    return networks


def _is_trusted_proxy_peer(host: str, cidrs_raw: str) -> bool:
    """Returns True only when host is a valid IP literal inside one of the trusted CIDRs."""
    try:
        peer_ip = ipaddress.ip_address(host.strip())
    except ValueError:
        return False
    for net in _parse_trusted_networks(cidrs_raw):
        if peer_ip in net:
            return True
    return False


def _is_trust_proxy_headers_enabled(env: Mapping[str, str] | None) -> bool:
    """Resolves TRUST_PROXY_HEADERS honoring env mapping, DI override, then process env (fail closed)."""
    if env is not None:
        return env.get("TRUST_PROXY_HEADERS", "false").lower() in ("1", "true", "yes")
    if _trust_proxy_headers_override is not None:
        return _trust_proxy_headers_override
    return os.environ.get("TRUST_PROXY_HEADERS", "false").lower() in ("1", "true", "yes")


def is_trusted_proxy_request(
    fallback_host: str,
    env: Mapping[str, str] | None = None,
) -> bool:
    """
    Returns True only when TRUST_PROXY_HEADERS is enabled AND the TCP peer (fallback_host)
    is itself a trusted proxy IP inside the effective TRUSTED_PROXY_CIDRS.
    Single source of truth for proxy trust shared by client-IP extraction and origin checks.
    """
    if not _is_trust_proxy_headers_enabled(env):
        return False
    return _is_trusted_proxy_peer(fallback_host, _get_effective_cidrs(env))


def _extract_rightmost_untrusted_xff(xff: str, trusted_networks: list[_IPNetwork]) -> str | None:
    """Returns the rightmost untrusted valid IP from an X-Forwarded-For chain, or None."""
    hops = [h.strip() for h in xff.split(",") if h.strip()]
    valid_hops: list[_IPAddress] = []
    for hop in hops:
        try:
            valid_hops.append(ipaddress.ip_address(hop))
        except ValueError:
            continue
    if not valid_hops:
        return None
    for parsed_hop in reversed(valid_hops):
        if not any(parsed_hop in net for net in trusted_networks):
            return str(parsed_hop)
    return str(valid_hops[0])


def _extract_client_ip(
    headers: Mapping[str, str],
    env: Mapping[str, str] | None = None,
    fallback_host: str = "direct_client",
) -> str:
    """
    Extracts client IP from headers safely.
    Only inspects forwarded headers when TRUST_PROXY_HEADERS is enabled AND the TCP peer
    (fallback_host) is itself a trusted proxy IP inside TRUSTED_PROXY_CIDRS.
    Only the single header selected by TRUSTED_IP_HEADER is read (fail closed).
    """
    if not _is_trust_proxy_headers_enabled(env):
        return fallback_host

    effective_cidrs = _get_effective_cidrs(env)
    if not _is_trusted_proxy_peer(fallback_host, effective_cidrs):
        return fallback_host

    effective_header = _get_effective_ip_header(env)
    if effective_header is None:
        return fallback_host
    lower_headers = {str(k).lower(): str(v) for k, v in headers.items()} if headers else {}
    raw_value = lower_headers.get(effective_header, "").strip()
    if not raw_value:
        return fallback_host

    if effective_header == "x-forwarded-for":
        trusted_networks = _parse_trusted_networks(effective_cidrs)
        extracted = _extract_rightmost_untrusted_xff(raw_value, trusted_networks)
        return extracted if extracted is not None else fallback_host

    # cf-connecting-ip / x-real-ip: single candidate, must be a valid IP
    try:
        return str(ipaddress.ip_address(raw_value))
    except ValueError:
        return fallback_host


extract_client_ip = _extract_client_ip


def _record_auth_failure_audit(client_id: str) -> None:
    """Logs an AUTH_FAILURE audit event with sliding-window burst suppression and bounded tracker."""
    global _global_burst_window_start, _global_burst_count
    limits = _get_security_burst_limits()
    window_secs = float(limits.get("auth_failure_window_seconds", _AUTH_FAILURE_WINDOW_SECONDS))
    burst_limit = int(limits.get("auth_failure_burst_limit", _AUTH_FAILURE_BURST_LIMIT))
    global_burst_limit = int(limits.get("global_auth_failure_burst_limit", _GLOBAL_AUTH_FAILURE_BURST_LIMIT))
    max_entries = int(limits.get("max_tracker_entries", _MAX_TRACKER_ENTRIES))

    now = time.time()
    should_log = False
    summary_to_log: int | None = None

    with _auth_failure_lock:
        if now - _global_burst_window_start >= window_secs:
            _global_burst_window_start = now
            _global_burst_count = 0

        # Periodic cleanup of expired entries
        expired_keys = [
            k
            for k, v in _auth_failure_tracker.items()
            if now - v.get("window_start", 0.0) >= window_secs
        ]
        for k in expired_keys:
            if k != client_id:
                _auth_failure_tracker.pop(k, None)

        # Cap tracker capacity
        evicted_summaries: list[tuple[str, int]] = []
        collapsed_overflow_count = 0
        while len(_auth_failure_tracker) >= max_entries and client_id not in _auth_failure_tracker:
            oldest_key = min(
                _auth_failure_tracker.keys(),
                key=lambda k: _auth_failure_tracker[k].get("window_start", 0.0),
            )
            old_val = _auth_failure_tracker.pop(oldest_key, None)
            if old_val and old_val.get("suppressed_count", 0) > 0:
                if _global_burst_count < global_burst_limit:
                    _global_burst_count += 1
                    evicted_summaries.append((oldest_key, old_val["suppressed_count"]))
                else:
                    collapsed_overflow_count += int(old_val["suppressed_count"])

        state = _auth_failure_tracker.get(client_id)
        if not state or (now - state["window_start"]) >= window_secs:
            if state and state.get("suppressed_count", 0) > 0:
                summary_to_log = state["suppressed_count"]
            _auth_failure_tracker[client_id] = {
                "window_start": now,
                "logged_count": 1,
                "suppressed_count": 0,
            }
            if _global_burst_count < global_burst_limit:
                _global_burst_count += 1
                should_log = True
        else:
            if state["logged_count"] < burst_limit:
                state["logged_count"] += 1
                if _global_burst_count < global_burst_limit:
                    _global_burst_count += 1
                    should_log = True
                else:
                    state["suppressed_count"] += 1
            else:
                state["suppressed_count"] += 1

    if collapsed_overflow_count > 0:
        logger.warning(
            f"[SECURITY] Collapsed {collapsed_overflow_count} suppressed auth failure attempts "
            "from evicted tracker entries due to global burst limit."
        )

    log_fn = _audit_logger_hook
    if log_fn is not None:
        try:
            for ev_id, ev_count in evicted_summaries:
                details_payload: dict[str, Any] = {
                    "reason": "HMAC signature mismatch (cache eviction summary)",
                    "suppressed_attempts_count": ev_count,
                    "evicted_from_cache": True,
                }
                if collapsed_overflow_count > 0 and ev_id == evicted_summaries[-1][0]:
                    details_payload["collapsed_overflow_suppressed_count"] = collapsed_overflow_count
                    collapsed_overflow_count = 0
                log_fn(
                    event_type="AUTH_FAILURE",
                    actor={"type": "slack_webhook", "id": ev_id},
                    action="verify_slack_signature",
                    target="/slack/*",
                    details=details_payload,
                    severity="WARNING",
                    status="FAILED",
                )

            if summary_to_log:
                log_fn(
                    event_type="AUTH_FAILURE",
                    actor={"type": "slack_webhook", "id": client_id},
                    action="verify_slack_signature",
                    target="/slack/*",
                    details={
                        "reason": "HMAC signature mismatch (burst aggregation)",
                        "suppressed_attempts_count": summary_to_log,
                        "window_seconds": int(window_secs),
                    },
                    severity="CRITICAL",
                    status="FAILED",
                )

            if should_log:
                log_fn(
                    event_type="AUTH_FAILURE",
                    actor={"type": "slack_webhook", "id": client_id},
                    action="verify_slack_signature",
                    target="/slack/*",
                    details={"reason": "HMAC signature mismatch"},
                    severity="CRITICAL",
                    status="FAILED",
                )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[SECURITY] Failed to record auth failure audit: {e}")


def verify_slack_signature(
    body_bytes: bytes,
    headers: Mapping[str, str],
    signing_secret: str | None = None,
    *,
    client_host: str | None = None,
) -> bool:
    """
    Verifies that the incoming HTTP request is genuinely sent from Slack
    using HMAC SHA256 signature verification.
    Accepts an explicit signing_secret parameter for dependency injection in tests.
    client_host carries the real TCP peer IP so AUTH_FAILURE audits and per-peer
    burst buckets attribute the correct source IP.
    """
    if signing_secret is None:
        signing_secret = os.getenv("SLACK_SIGNING_SECRET", "")

    # If signing secret is not configured or is default placeholder, reject request
    if not signing_secret or signing_secret == "your-slack-signing-secret":
        logger.error(
            "SLACK_SIGNING_SECRET is not configured or has default placeholder. Rejecting request."
        )
        return False

    timestamp = headers.get(
        "x-slack-request-timestamp", headers.get("X-Slack-Request-Timestamp")
    )
    slack_signature = headers.get("x-slack-signature", headers.get("X-Slack-Signature"))

    if not timestamp or not slack_signature:
        logger.error("Missing Slack signature or timestamp in request headers.")
        return False

    # Protect against replay attacks (ignore requests older than 5 minutes)
    try:
        req_timestamp = int(timestamp)
        if abs(time.time() - req_timestamp) > 60 * 5:
            logger.error("Slack request timestamp is out of date (> 5 mins).")
            return False
    except ValueError:
        logger.error("Invalid Slack request timestamp header.")
        return False

    sig_basestring = (
        b"v0:"
        + str(timestamp).encode("utf-8")
        + b":"
        + (body_bytes if isinstance(body_bytes, bytes) else str(body_bytes).encode("utf-8"))
    )
    my_signature = (
        "v0="
        + hmac.new(
            signing_secret.encode("utf-8"),
            sig_basestring,
            hashlib.sha256,
        ).hexdigest()
    )

    is_valid = hmac.compare_digest(my_signature, slack_signature)
    if not is_valid:
        logger.error("Slack signature verification failed!")
        client_ip = _extract_client_ip(headers, fallback_host=client_host or "direct_client")
        _record_auth_failure_audit(client_ip)

    return is_valid


_BROADCAST_MENTION_PATTERN = re.compile(
    r"<!(channel|here|everyone|subteam\^[A-Z0-9]+)(\|[^>]*)?>", re.IGNORECASE
)


def sanitize_slack_broadcast_mentions(text: str) -> str:
    """
    Neutralizes broadcast mentions (<!channel>, <!here>, <!everyone>, <!subteam^...>)
    including labelled forms (<!here|here>) in outgoing text by converting them
    to safe plain text (@channel, @here, @everyone, @subteam^...).
    Prevents LLM outputs or automated messages from pinging entire workspaces or channels.
    """
    if not text:
        return text
    return _BROADCAST_MENTION_PATTERN.sub(r"@\1", text)


def sanitize_slack_blocks(
    blocks: list[dict[str, Any]] | None,
    user_id: str = "system",
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """
    Recursively scans and sanitizes Block Kit blocks for sensitive data / leaked secrets
    and neutralizes broadcast mentions (<!channel>, etc.).
    Returns: (sanitized_blocks, matched_secret_rule_name_or_None).
    """
    if not blocks:
        return blocks, None

    import copy

    scan_fn = _secret_scanner_hook
    blocks_copy = copy.deepcopy(blocks)
    matched_rule: str | None = None

    def _walk_and_sanitize(obj: Any) -> Any:
        nonlocal matched_rule
        if isinstance(obj, str):
            if matched_rule is None and scan_fn is not None:
                rule = scan_fn(obj, user_id=user_id)
                if rule:
                    matched_rule = rule
            return sanitize_slack_broadcast_mentions(obj)
        elif isinstance(obj, dict):
            return {k: _walk_and_sanitize(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_walk_and_sanitize(item) for item in obj]
        return obj

    sanitized = _walk_and_sanitize(blocks_copy)
    return (sanitized if isinstance(sanitized, list) else blocks_copy), matched_rule




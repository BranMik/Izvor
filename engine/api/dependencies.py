from __future__ import annotations

import logging
import secrets
from typing import Any
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from config_store.system_settings import system_settings_manager
from core.config import get_admin_password, get_admin_username, is_production
from core.slack_security import extract_client_ip, is_trusted_proxy_request
from services.rag.sync_engine import rag_sync_engine

logger = logging.getLogger("IzvorAPI")

# HTTP Basic Authentication security schemes for admin and docs endpoints
admin_security = HTTPBasic()
docs_security = HTTPBasic(auto_error=False)


def verify_admin_basic_auth(
    request: Request,
    credentials: HTTPBasicCredentials = Depends(admin_security),
) -> str:
    """
    Verifies HTTP Basic Auth credentials against ADMIN_USERNAME and ADMIN_PASSWORD.
    Enforces rate-limit lockout BEFORE credential verification so brute-forced IPs
    cannot succeed even with valid credentials during an active lockout window.
    Uses secrets.compare_digest to defend against timing attacks.
    """
    from services.audit_logger import log_audit_event
    from services.rate_limiter import ip_rate_limiter

    fallback_ip = request.client.host if request.client and request.client.host else "unknown_ip"
    client_ip = extract_client_ip(request.headers, fallback_host=fallback_ip)

    burst_limits = system_settings_manager.get_security_burst_limits()
    max_failures = int(burst_limits.get("auth_failure_burst_limit", 5))
    window_secs = float(burst_limits.get("auth_failure_window_seconds", 60.0))

    admin_pass = get_admin_password()
    admin_user = get_admin_username()

    if not admin_pass:
        logger.error("ADMIN_PASSWORD is not configured in environment/.env")
        log_audit_event(
            event_type="AUTH_FAILURE",
            actor={"type": "api_client", "id": credentials.username},
            action="admin_basic_auth",
            target="/api/*",
            details={"reason": "ADMIN_PASSWORD not configured on server", "client_ip": client_ip},
            severity="CRITICAL",
            status="FAILED",
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Admin authentication is not configured on the server",
        )

    is_blocked, attempts = ip_rate_limiter.is_blocked(
        client_ip=client_ip,
        max_requests=max_failures,
        window_seconds=window_secs,
    )
    if is_blocked:
        if ip_rate_limiter.mark_block_logged(client_ip):
            log_audit_event(
                event_type="AUTH_RATE_LIMITED",
                actor={"type": "api_client", "id": credentials.username},
                action="admin_basic_auth",
                target="/api/*",
                details={
                    "reason": "Excessive failed basic auth attempts (throttled)",
                    "attempts": attempts,
                    "client_ip": client_ip,
                },
                severity="CRITICAL",
                status="BLOCKED",
            )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed authentication attempts. Please wait before retrying.",
        )

    is_correct_username = secrets.compare_digest(credentials.username.encode("utf8"), admin_user.encode("utf8"))
    is_correct_password = secrets.compare_digest(credentials.password.encode("utf8"), admin_pass.encode("utf8"))

    if not (is_correct_username and is_correct_password):
        is_allowed, attempts, should_log = ip_rate_limiter.check_and_record(
            client_ip=client_ip,
            max_requests=max_failures,
            window_seconds=window_secs,
        )

        if not is_allowed:
            if should_log:
                log_audit_event(
                    event_type="AUTH_RATE_LIMITED",
                    actor={"type": "api_client", "id": credentials.username},
                    action="admin_basic_auth",
                    target="/api/*",
                    details={
                        "reason": "Excessive failed basic auth attempts (throttled)",
                        "attempts": attempts,
                        "client_ip": client_ip,
                    },
                    severity="CRITICAL",
                    status="BLOCKED",
                )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed authentication attempts. Please wait before retrying.",
            )

        log_audit_event(
            event_type="AUTH_FAILURE",
            actor={"type": "api_client", "id": credentials.username},
            action="admin_basic_auth",
            target="/api/*",
            details={"reason": "Invalid credentials provided", "client_ip": client_ip},
            severity="CRITICAL",
            status="FAILED",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Basic"},
        )

    ip_rate_limiter.reset(client_ip)
    return credentials.username


def verify_docs_auth_in_production(
    request: Request,
    credentials: HTTPBasicCredentials | None = Depends(docs_security),
) -> None:
    """Enforces Admin Basic Auth on OpenAPI/Swagger routes in production; open in dev/test."""
    if not is_production():
        return
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Basic"},
        )
    verify_admin_basic_auth(request, credentials)


def get_rag_sync_engine() -> Any:
    """FastAPI dependency provider returning the active RAG reconciliation engine."""
    return rag_sync_engine


_DEFAULT_PORTS = {"http": 80, "https": 443}
_STATE_CHANGING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def _normalize_host_authority(raw_host: str, default_scheme: str = "") -> str | None:
    """
    Normalizes a Host/Origin netloc into a comparable 'host[:port]' string.
    Lowercases, strips whitespace, drops default ports (:80 for http, :443 for https),
    and safely handles IPv6 bracket literals such as '[::1]:8000'.
    Returns None when malformed, empty, or containing whitespace/userinfo.
    """
    cleaned = str(raw_host or "").strip().lower()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return None
    if "@" in cleaned:
        return None
    if cleaned.startswith("["):
        closing = cleaned.find("]")
        if closing == -1:
            return None
        host_part = cleaned[: closing + 1]
        rest = cleaned[closing + 1 :]
        if rest and not rest.startswith(":"):
            return None
        port_part = rest[1:] if rest else ""
    else:
        if cleaned.count(":") > 1:
            # Bare IPv6 literal without brackets is not a valid Host authority
            return None
        host_part, sep, port_part = cleaned.partition(":")
        if not sep:
            port_part = ""
        if not host_part:
            return None
    if port_part:
        if not port_part.isdigit():
            return None
        default_port = _DEFAULT_PORTS.get(default_scheme.lower())
        if default_port is not None and int(port_part) == default_port:
            port_part = ""
    return f"{host_part}:{port_part}" if port_part else host_part


def _expected_request_hosts(request: Request) -> set[str]:
    """
    Computes the set of host authorities this request may legitimately claim as its own.
    Always includes the normalized Host header; when the TCP peer is a trusted proxy
    (TRUST_PROXY_HEADERS + TRUSTED_PROXY_CIDRS), also includes the first X-Forwarded-Host
    entry. Untrusted peers get no forwarded-host trust (fail closed).
    """
    expected: set[str] = set()
    host_header = request.headers.get("host")
    if host_header:
        normalized = _normalize_host_authority(host_header, request.url.scheme)
        if normalized:
            expected.add(normalized)

    client_host = request.client.host if request.client and request.client.host else ""
    if client_host and is_trusted_proxy_request(client_host):
        xfh = (request.headers.get("x-forwarded-host") or "").strip()
        if xfh:
            first_host = xfh.split(",")[0].strip()
            xfp = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip()
            scheme = xfp or request.url.scheme
            normalized = _normalize_host_authority(first_host, scheme)
            if normalized:
                expected.add(normalized)
    return expected


def _reject_cross_origin(request: Request, reason: str, sec_fetch_site: str, origin: str, referer: str) -> None:
    """Emits a structured ADMIN_CSRF_BLOCKED audit event and raises HTTP 403."""
    from services.audit_logger import log_audit_event

    fallback_ip = request.client.host if request.client and request.client.host else "unknown_ip"
    client_ip = extract_client_ip(request.headers, fallback_host=fallback_ip)
    log_audit_event(
        event_type="ADMIN_CSRF_BLOCKED",
        actor={"type": "api_client", "id": client_ip},
        action=f"{request.method.upper()} {request.url.path}",
        target="/api/*",
        details={
            "reason": reason,
            "sec_fetch_site": sec_fetch_site,
            "origin": origin,
            "referer": referer,
            "host": request.headers.get("host", ""),
            "client_ip": client_ip,
        },
        severity="CRITICAL",
        status="BLOCKED",
    )
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Cross-origin state-changing request rejected",
    )


def verify_admin_request_origin(request: Request) -> None:
    """
    Router-level CSRF/origin guard for mutating /api/* routes.
    Safe methods pass through. For POST/PUT/PATCH/DELETE, validates Sec-Fetch-Site,
    Origin (including rejecting 'Origin: null'), and Referer fallback against the
    expected request hosts (Host header, plus X-Forwarded-Host only from trusted
    proxies). Requests carrying none of the three browser headers pass through so
    non-browser clients (curl, CI, automation) keep working.
    """
    if request.method.upper() not in _STATE_CHANGING_METHODS:
        return

    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    origin = (request.headers.get("origin") or "").strip()
    referer = (request.headers.get("referer") or "").strip()
    expected_hosts = _expected_request_hosts(request)

    if sec_fetch_site and sec_fetch_site not in {"same-origin", "none"}:
        _reject_cross_origin(request, "disallowed_sec_fetch_site", sec_fetch_site, origin, referer)

    if origin:
        if origin.lower() == "null":
            _reject_cross_origin(request, "null_origin", sec_fetch_site, origin, referer)
        parsed = urlsplit(origin)
        if parsed.scheme.lower() not in {"http", "https"}:
            _reject_cross_origin(request, "origin_host_mismatch", sec_fetch_site, origin, referer)
        normalized = _normalize_host_authority(parsed.netloc, parsed.scheme)
        if normalized is None or normalized not in expected_hosts:
            _reject_cross_origin(request, "origin_host_mismatch", sec_fetch_site, origin, referer)
    elif referer:
        parsed = urlsplit(referer)
        if parsed.scheme.lower() not in {"http", "https"}:
            _reject_cross_origin(request, "referer_host_mismatch", sec_fetch_site, origin, referer)
        normalized = _normalize_host_authority(parsed.netloc, parsed.scheme)
        if normalized is None or normalized not in expected_hosts:
            _reject_cross_origin(request, "referer_host_mismatch", sec_fetch_site, origin, referer)

import base64
import pytest
from fastapi.testclient import TestClient

from main import app
import core.config as config


@pytest.fixture
def client():
    return TestClient(app)


def test_health_check_unauthenticated(client):
    """GET / and GET /health should remain public without authentication and without leaking agent lists."""
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["status"] == "healthy"
    assert r_root.json()["service"] == "Izvor Multi-Agent Hub"
    assert "agents" not in r_root.json()

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"
    assert r_health.json()["service"] == "Izvor Multi-Agent Hub"
    assert "agents" not in r_health.json()


def test_api_endpoints_reject_unauthenticated(client):
    """Admin /api/* endpoints must reject requests missing Authorization header."""
    r_health = client.get("/api/health")
    assert r_health.status_code == 401
    assert "WWW-Authenticate" in r_health.headers
    assert r_health.headers["WWW-Authenticate"] == "Basic"

    r_skills = client.get("/api/skills")
    assert r_skills.status_code == 401
    assert "WWW-Authenticate" in r_skills.headers
    assert r_skills.headers["WWW-Authenticate"] == "Basic"

    r_status = client.get("/api/rag/status")
    assert r_status.status_code == 401
    assert "WWW-Authenticate" in r_status.headers
    assert r_status.headers["WWW-Authenticate"] == "Basic"

    r_reconcile = client.post("/api/rag/reconcile")
    assert r_reconcile.status_code == 401
    assert r_reconcile.headers["WWW-Authenticate"] == "Basic"

    r_audit = client.get("/api/audit/status")
    assert r_audit.status_code == 401
    assert "WWW-Authenticate" in r_audit.headers
    assert r_audit.headers["WWW-Authenticate"] == "Basic"


def test_api_endpoints_reject_invalid_credentials(client):
    """Admin /api/* endpoints must return 401 on wrong username or password."""
    config.set_admin_credentials_override("testadmin", "secret123")
    try:
        bad_creds = base64.b64encode(b"wrong_user:wrong_pass").decode("ascii")
        headers = {"Authorization": f"Basic {bad_creds}"}

        r = client.get("/api/skills", headers=headers)
        assert r.status_code == 401
        assert r.json()["detail"] == "Incorrect username or password"
    finally:
        config.set_admin_credentials_override(None, None)


def test_api_endpoints_fail_closed_500_when_admin_password_unconfigured(client):
    """Admin /api/* endpoints must fail closed with 500 when ADMIN_PASSWORD is not configured."""
    config.set_admin_credentials_override("testadmin", "")
    try:
        creds = base64.b64encode(b"testadmin:any_pass").decode("ascii")
        headers = {"Authorization": f"Basic {creds}"}

        r = client.get("/api/skills", headers=headers)
        assert r.status_code == 500
        assert r.json()["detail"] == "Admin authentication is not configured on the server"
    finally:
        config.set_admin_credentials_override(None, None)


def test_api_endpoints_accept_valid_credentials(client):
    """Admin /api/* endpoints must succeed when valid Basic Auth credentials are provided."""
    test_user = "testadmin"
    test_pass = "secret123"

    config.set_admin_credentials_override(test_user, test_pass)
    try:
        good_creds = base64.b64encode(f"{test_user}:{test_pass}".encode()).decode("ascii")
        headers = {"Authorization": f"Basic {good_creds}"}

        r_health = client.get("/api/health", headers=headers)
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "healthy"
        assert r_health.json()["service"] == "Izvor Multi-Agent Hub"
        assert "agents" in r_health.json()
        assert isinstance(r_health.json()["agents"], list)

        r_skills = client.get("/api/skills", headers=headers)
        assert r_skills.status_code == 200
        assert "skills" in r_skills.json()

        r_status = client.get("/api/rag/status", headers=headers)
        assert r_status.status_code == 200
        assert r_status.json()["status"] == "ready"

        r_audit = client.get("/api/audit/status", headers=headers)
        assert r_audit.status_code == 200
        assert "valid" in r_audit.json()
        assert "total_records" in r_audit.json()
    finally:
        config.set_admin_credentials_override(None, None)


def test_trigger_rag_reconciliation_audit_event(client):
    """POST /api/rag/reconcile must emit RAG_RECONCILE_TRIGGERED audit event."""
    from unittest.mock import AsyncMock, patch

    test_user = "testadmin"
    test_pass = "secret123"

    config.set_admin_credentials_override(test_user, test_pass)
    try:
        from api.dependencies import get_rag_sync_engine
        import main

        logged_events = []
        def mock_log_event(**kwargs):
            logged_events.append(kwargs)
            return kwargs

        mock_engine = AsyncMock()
        mock_engine.reconcile = AsyncMock(return_value={"reconciled": 5})
        main.app.dependency_overrides[get_rag_sync_engine] = lambda: mock_engine
        try:
            with patch("services.audit_logger.log_audit_event", side_effect=mock_log_event):
                good_creds = base64.b64encode(f"{test_user}:{test_pass}".encode()).decode("ascii")
                headers = {"Authorization": f"Basic {good_creds}"}

                r = client.post("/api/rag/reconcile", headers=headers)
                assert r.status_code == 200
                assert r.json()["status"] == "reconciliation_complete"
                assert r.json()["stats"] == {"reconciled": 5}

                reconcile_events = [e for e in logged_events if e.get("event_type") == "RAG_RECONCILE_COMPLETED"]
                assert len(reconcile_events) >= 1
                assert reconcile_events[0]["actor"]["id"] == test_user
        finally:
            main.app.dependency_overrides.pop(get_rag_sync_engine, None)
    finally:
        config.set_admin_credentials_override(None, None)


def test_openapi_and_docs_gated_in_production_only(client):
    """TKT-1203: /docs, /redoc, and /openapi.json require Basic Auth in production, open in dev/test."""
    test_user = "testadmin"
    test_pass = "secret123"
    good_creds = base64.b64encode(f"{test_user}:{test_pass}".encode()).decode("ascii")
    auth_headers = {"Authorization": f"Basic {good_creds}"}

    config.set_admin_credentials_override(test_user, test_pass)
    try:
        # 1. Production mode: unauthenticated rejected with 401, authenticated allowed with 200
        config.set_production_override(True)
        for path in ("/docs", "/redoc", "/openapi.json"):
            unauth = client.get(path)
            assert unauth.status_code == 401
            assert unauth.headers.get("WWW-Authenticate") == "Basic"

            authed = client.get(path, headers=auth_headers)
            assert authed.status_code == 200

        # 2. Dev/test mode: unauthenticated returns 200
        config.set_production_override(False)
        for path in ("/docs", "/redoc", "/openapi.json"):
            dev_resp = client.get(path)
            assert dev_resp.status_code == 200
    finally:
        config.set_production_override(None)
        config.set_admin_credentials_override(None, None)


def test_verify_admin_basic_auth_proxy_ip_extraction_prevents_tunnel_collapse(client):
    """TKT-1203: Valid admin behind different proxy IP is unaffected when another IP locks out (fail-closed proxy trust)."""
    from core.slack_security import (
        _extract_client_ip,
        set_trust_proxy_headers_override,
        set_trusted_proxy_cidrs_override,
        set_trusted_ip_header_override,
    )
    from services.rate_limiter import ip_rate_limiter

    test_user = "testadmin"
    test_pass = "secret123"
    bad_creds = base64.b64encode(b"bad:creds").decode("ascii")
    good_creds = base64.b64encode(f"{test_user}:{test_pass}".encode()).decode("ascii")

    ip_rate_limiter.reset()
    config.set_admin_credentials_override(test_user, test_pass)
    set_trust_proxy_headers_override(False)
    try:
        # With TRUST_PROXY_HEADERS=false, all requests share the TestClient peer IP ("testclient"),
        # so the rate limiter locks out that single peer after 5 failures.
        for _ in range(5):
            r = client.get(
                "/api/skills",
                headers={"Authorization": f"Basic {bad_creds}"},
            )
            assert r.status_code == 401

        r_locked = client.get(
            "/api/skills",
            headers={"Authorization": f"Basic {good_creds}"},
        )
        assert r_locked.status_code == 429

        # --- Fail-closed proxy IP extraction unit checks ---
        set_trust_proxy_headers_override(True)
        set_trusted_proxy_cidrs_override("127.0.0.1/8,::1/128")
        set_trusted_ip_header_override("x-forwarded-for")
        # Trusted proxy peer -> rightmost untrusted XFF hop extracted
        assert (
            _extract_client_ip(
                {"X-Forwarded-For": "203.0.113.195, 70.41.3.18", "CF-Connecting-IP": "1.2.3.4"},
                fallback_host="127.0.0.1",
            )
            == "70.41.3.18"
        )
        # Untrusted peer -> forwarded headers ignored, peer IP returned
        assert (
            _extract_client_ip(
                {"X-Forwarded-For": "203.0.113.10"},
                fallback_host="198.51.100.99",
            )
            == "198.51.100.99"
        )
        # CF-Connecting-IP ignored when TRUSTED_IP_HEADER=x-forwarded-for
        assert (
            _extract_client_ip(
                {"CF-Connecting-IP": "1.2.3.4", "X-Forwarded-For": "203.0.113.10"},
                fallback_host="127.0.0.1",
            )
            == "203.0.113.10"
        )
    finally:
        set_trust_proxy_headers_override(None)
        set_trusted_proxy_cidrs_override(None)
        set_trusted_ip_header_override(None)
        config.set_admin_credentials_override(None, None)
        ip_rate_limiter.reset()


def _basic_auth_headers(user: str = "testadmin", pw: str = "secret123") -> dict:
    creds = base64.b64encode(f"{user}:{pw}".encode()).decode("ascii")
    return {"Authorization": f"Basic {creds}"}


def _make_request(
    method: str,
    path: str,
    headers: dict[str, str],
    client_host: str = "127.0.0.1",
    scheme: str = "http",
    server: tuple = ("testserver", 80),
):
    from starlette.requests import Request

    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()]
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "scheme": scheme,
        "path": path,
        "raw_path": path.encode("latin-1"),
        "query_string": b"",
        "root_path": "",
        "headers": raw_headers,
        "client": (client_host, 50000),
        "server": server,
    }
    return Request(scope)


def test_normalize_host_authority_default_ports_and_ipv6():
    from api.dependencies import _normalize_host_authority

    assert _normalize_host_authority("Example.COM:443", "https") == "example.com"
    assert _normalize_host_authority("example.com:443", "http") == "example.com:443"
    assert _normalize_host_authority("testserver:80", "http") == "testserver"
    assert _normalize_host_authority("testserver", "http") == "testserver"
    assert _normalize_host_authority("[::1]:8000", "http") == "[::1]:8000"
    assert _normalize_host_authority("[::1]:80", "http") == "[::1]"
    assert _normalize_host_authority("  Host.EXAMPLE  ", "https") == "host.example"
    # Malformed / hostile authorities fail closed to None
    assert _normalize_host_authority("", "http") is None
    assert _normalize_host_authority("exa mple.com", "http") is None
    assert _normalize_host_authority("user@example.com", "http") is None
    assert _normalize_host_authority("example.com:abc", "http") is None
    assert _normalize_host_authority("[::1", "http") is None
    assert _normalize_host_authority("a:b:c", "http") is None


def test_is_trusted_proxy_request_honors_overrides():
    from core.slack_security import is_trusted_proxy_request, set_trust_proxy_headers_override, set_trusted_proxy_cidrs_override

    set_trust_proxy_headers_override(False)
    try:
        assert is_trusted_proxy_request("127.0.0.1") is False
    finally:
        set_trust_proxy_headers_override(None)

    set_trust_proxy_headers_override(True)
    set_trusted_proxy_cidrs_override("127.0.0.1/8,::1/128")
    try:
        assert is_trusted_proxy_request("127.0.0.1") is True
        assert is_trusted_proxy_request("::1") is True
        assert is_trusted_proxy_request("198.51.100.99") is False
        assert is_trusted_proxy_request("testclient") is False
    finally:
        set_trust_proxy_headers_override(None)
        set_trusted_proxy_cidrs_override(None)


def test_verify_admin_request_origin_unit_matrix():
    """Direct Request-level checks: safe methods pass; browser cross-origin headers reject;
    trusted-proxy X-Forwarded-Host is honored only for trusted peers (fail closed)."""
    import pytest as _pytest
    from fastapi import HTTPException

    from api.dependencies import verify_admin_request_origin
    from core.slack_security import set_trust_proxy_headers_override, set_trusted_proxy_cidrs_override

    set_trust_proxy_headers_override(True)
    set_trusted_proxy_cidrs_override("127.0.0.1/8,::1/128")
    try:
        # Safe method unaffected even with cross-site headers
        req = _make_request("GET", "/api/skills", {"host": "testserver", "sec-fetch-site": "cross-site", "origin": "https://evil.example"})
        verify_admin_request_origin(req)  # no exception

        # Trusted proxy peer: X-Forwarded-Host honored
        req = _make_request(
            "POST", "/api/rag/reconcile",
            {
                "host": "internal.lan",
                "x-forwarded-host": "public.example",
                "x-forwarded-proto": "https",
                "sec-fetch-site": "same-origin",
                "origin": "https://public.example",
            },
            client_host="127.0.0.1",
        )
        verify_admin_request_origin(req)  # no exception

        # Same but untrusted peer: X-Forwarded-Host ignored -> origin host mismatch -> 403
        req = _make_request(
            "POST", "/api/rag/reconcile",
            {
                "host": "internal.lan",
                "x-forwarded-host": "public.example",
                "x-forwarded-proto": "https",
                "origin": "https://public.example",
            },
            client_host="198.51.100.99",
        )
        with _pytest.raises(HTTPException) as exc_info:
            verify_admin_request_origin(req)
        assert exc_info.value.status_code == 403

        # Origin: null rejected
        req = _make_request("POST", "/api/rag/reconcile", {"host": "testserver", "origin": "null"})
        with _pytest.raises(HTTPException) as exc_info:
            verify_admin_request_origin(req)
        assert exc_info.value.status_code == 403

        # Default port normalization: Host testserver vs Origin http://testserver:80
        req = _make_request("POST", "/api/x", {"host": "testserver", "origin": "http://testserver:80"})
        verify_admin_request_origin(req)

        # HTTPS default port: Host example.com:443 vs Origin https://example.com
        req = _make_request(
            "POST", "/api/x",
            {"host": "example.com:443", "origin": "https://example.com"},
            scheme="https", server=("example.com", 443),
        )
        verify_admin_request_origin(req)

        # No browser headers at all -> passes (non-browser clients)
        req = _make_request("DELETE", "/api/threads/C1/1.0", {"host": "testserver"})
        verify_admin_request_origin(req)

        # Referer fallback when Origin absent
        req = _make_request("POST", "/api/x", {"host": "testserver", "referer": "http://testserver/page"})
        verify_admin_request_origin(req)
        req = _make_request("POST", "/api/x", {"host": "testserver", "referer": "https://evil.example/page"})
        with _pytest.raises(HTTPException):
            verify_admin_request_origin(req)
    finally:
        set_trust_proxy_headers_override(None)
        set_trusted_proxy_cidrs_override(None)


def test_admin_csrf_negative_requests_blocked_with_audit_event(client):
    """F-1: Mutating /api/* routes reject cross-origin browser requests with 403 +
    ADMIN_CSRF_BLOCKED audit event; the underlying action is never executed."""
    from unittest.mock import AsyncMock, patch

    from api.dependencies import get_rag_sync_engine, reset_csrf_audit_tracker
    from core.slack_security import set_trust_proxy_headers_override, set_trusted_proxy_cidrs_override
    import main

    config.set_admin_credentials_override("testadmin", "secret123")
    set_trust_proxy_headers_override(True)
    set_trusted_proxy_cidrs_override("127.0.0.1/8,::1/128")
    reset_csrf_audit_tracker()
    logged_events = []

    def mock_log_event(**kwargs):
        logged_events.append(kwargs)
        return kwargs

    mock_engine = AsyncMock()
    mock_engine.reconcile = AsyncMock(return_value={"reconciled": 1})
    main.app.dependency_overrides[get_rag_sync_engine] = lambda: mock_engine
    try:
        with patch("services.audit_logger.log_audit_event", side_effect=mock_log_event):
            base = _basic_auth_headers()
            cross_site_headers = [
                {"Sec-Fetch-Site": "cross-site"},
                {"Sec-Fetch-Site": "same-site"},
                {"Origin": "https://evil.example"},
                {"Origin": "null"},
                {"Referer": "https://evil.example/page"},
                # Spoofed X-Forwarded-Host from untrusted TestClient peer ("testclient" is not an IP)
                {"X-Forwarded-Host": "trusted.example", "Origin": "https://trusted.example"},
            ]
            for extra in cross_site_headers:
                reset_csrf_audit_tracker()
                headers = {**base, **extra}
                r = client.post("/api/rag/reconcile", headers=headers)
                assert r.status_code == 403, f"headers={extra} body={r.text}"
                assert r.json()["detail"] == "Cross-origin state-changing request rejected"

                r_del = client.delete("/api/threads/C1/1.0", headers=headers)
                assert r_del.status_code == 403, f"headers={extra}"

            # Reconcile must never have been invoked
            mock_engine.reconcile.assert_not_called()

            blocked = [e for e in logged_events if e.get("event_type") == "ADMIN_CSRF_BLOCKED"]
            assert len(blocked) == len(cross_site_headers) * 2
            for ev in blocked:
                assert ev["severity"] == "CRITICAL"
                assert ev["status"] == "BLOCKED"
                assert ev["target"] == "/api/*"
                assert "reason" in ev["details"]
                assert ev["details"]["client_ip"]
    finally:
        reset_csrf_audit_tracker()
        main.app.dependency_overrides.pop(get_rag_sync_engine, None)
        set_trust_proxy_headers_override(None)
        set_trusted_proxy_cidrs_override(None)
        config.set_admin_credentials_override(None, None)


def test_t1_3_unauthenticated_cross_origin_returns_401_without_csrf_audit(client):
    """T-1.3 (DEEP-321): verify_admin_basic_auth runs before verify_admin_request_origin so
    unauthenticated cross-origin requests return 401 and emit zero ADMIN_CSRF_BLOCKED audits."""
    from unittest.mock import patch
    from api.dependencies import reset_csrf_audit_tracker

    config.set_admin_credentials_override("testadmin", "secret123")
    reset_csrf_audit_tracker()
    logged_events = []

    def mock_log_event(**kwargs):
        logged_events.append(kwargs)
        return kwargs

    try:
        with patch("services.audit_logger.log_audit_event", side_effect=mock_log_event):
            headers = {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}
            r_post = client.post("/api/rag/reconcile", headers=headers)
            assert r_post.status_code == 401
            r_del = client.delete("/api/threads/C1/1.0", headers=headers)
            assert r_del.status_code == 401
        assert [e for e in logged_events if e.get("event_type") == "ADMIN_CSRF_BLOCKED"] == []
    finally:
        reset_csrf_audit_tracker()
        config.set_admin_credentials_override(None, None)


def test_t1_3_csrf_burst_suppression_and_header_sanitization(client):
    """T-1.3 (DEEP-321): Bursting authenticated cross-origin requests returns 403 for all 10
    requests while capping ADMIN_CSRF_BLOCKED audits at auth_failure_burst_limit (5), and
    sanitizes/truncates referer (stripping query/fragment), origin, and control/mrkdwn chars."""
    from unittest.mock import patch
    from api.dependencies import reset_csrf_audit_tracker
    from config_store.system_settings import system_settings_manager

    config.set_admin_credentials_override("testadmin", "secret123")
    reset_csrf_audit_tracker()
    burst_limit = int(system_settings_manager.get_security_burst_limits().get("auth_failure_burst_limit", 5))
    logged_events = []

    def mock_log_event(**kwargs):
        logged_events.append(kwargs)
        return kwargs

    try:
        with patch("services.audit_logger.log_audit_event", side_effect=mock_log_event):
            long_origin = "https://evil.example/" + ("a" * 1000)
            dirty_referer = "https://evil.example/path?token=supersecret#frag"
            headers = {
                **_basic_auth_headers(),
                "Origin": long_origin,
                "Referer": dirty_referer,
                "Sec-Fetch-Site": "cross-site",
            }
            for _ in range(10):
                r = client.post("/api/rag/reconcile", headers=headers)
                assert r.status_code == 403

            blocked = [e for e in logged_events if e.get("event_type") == "ADMIN_CSRF_BLOCKED"]
            assert len(blocked) == burst_limit
            details = blocked[0]["details"]
            assert "supersecret" not in details["referer"]
            assert "#frag" not in details["referer"]
            assert details["referer"] == "https://evil.example/path"
            assert len(details["origin"]) <= 256
            assert "<" not in details["origin"] and ">" not in details["origin"]
            assert "\r" not in details["origin"] and "\n" not in details["origin"]

            # Direct sanitizer check for control chars & Slack mrkdwn links
            from api.dependencies import _sanitize_csrf_header_value

            cleaned = _sanitize_csrf_header_value("https://evil.example/\r\n<https://phish|click>?secret=1#x", strip_query=True)
            assert "\r" not in cleaned and "\n" not in cleaned
            assert "<" not in cleaned and ">" not in cleaned
            assert "secret=1" not in cleaned
    finally:
        reset_csrf_audit_tracker()
        config.set_admin_credentials_override(None, None)


def test_admin_csrf_positive_same_origin_and_cli_requests_allowed(client):
    """F-1: Valid Basic auth + same-origin/no browser headers -> 200 on POST /api/rag/reconcile."""
    from unittest.mock import AsyncMock

    from api.dependencies import get_rag_sync_engine
    import main

    config.set_admin_credentials_override("testadmin", "secret123")
    mock_engine = AsyncMock()
    mock_engine.reconcile = AsyncMock(return_value={"reconciled": 3})
    main.app.dependency_overrides[get_rag_sync_engine] = lambda: mock_engine
    try:
        base = _basic_auth_headers()
        allowed_headers = [
            {},  # curl / CI client: no Sec-Fetch-Site/Origin/Referer
            {"Sec-Fetch-Site": "same-origin", "Origin": "http://testserver"},
            {"Sec-Fetch-Site": "same-origin", "Origin": "http://testserver:80"},  # default port normalization
            {"Sec-Fetch-Site": "none"},
            {"Referer": "http://testserver/admin"},
        ]
        for extra in allowed_headers:
            headers = {**base, **extra}
            r = client.post("/api/rag/reconcile", headers=headers)
            assert r.status_code == 200, f"headers={extra} body={r.text}"
            assert r.json()["status"] == "reconciliation_complete"
        assert mock_engine.reconcile.call_count == len(allowed_headers)
    finally:
        main.app.dependency_overrides.pop(get_rag_sync_engine, None)
        config.set_admin_credentials_override(None, None)


def test_admin_csrf_safe_methods_unaffected(client):
    """F-1 boundary: GET /api/skills with cross-site browser headers still returns 200."""
    config.set_admin_credentials_override("testadmin", "secret123")
    try:
        headers = {
            **_basic_auth_headers(),
            "Sec-Fetch-Site": "cross-site",
            "Origin": "https://evil.example",
        }
        r = client.get("/api/skills", headers=headers)
        assert r.status_code == 200
        assert "skills" in r.json()
    finally:
        config.set_admin_credentials_override(None, None)



def test_t1_4_malformed_ipv6_origin_referer_returns_403_not_500(client):
    """Plan 299 (T-1.4) negative: malformed IPv6 Origin/Referer headers (urlsplit ValueError)
    must return 403 + a sanitized ADMIN_CSRF_BLOCKED audit — never an HTTP 500 — and the
    Referer query string must not leak into the audit details."""
    from unittest.mock import AsyncMock, patch

    from api.dependencies import get_rag_sync_engine, reset_csrf_audit_tracker
    import main

    config.set_admin_credentials_override("testadmin", "secret123")
    reset_csrf_audit_tracker()
    logged_events = []

    def mock_log_event(**kwargs):
        logged_events.append(kwargs)
        return kwargs

    mock_engine = AsyncMock()
    mock_engine.reconcile = AsyncMock(return_value={"reconciled": 1})
    main.app.dependency_overrides[get_rag_sync_engine] = lambda: mock_engine
    try:
        with patch("services.audit_logger.log_audit_event", side_effect=mock_log_event):
            # 1. Malformed IPv6 Origin -> 403 (TestClient would raise on a 500), audit emitted.
            reset_csrf_audit_tracker()
            logged_events.clear()
            r = client.post(
                "/api/rag/reconcile",
                headers={**_basic_auth_headers(), "Origin": "https://[::1"},
            )
            assert r.status_code == 403, f"body={r.text}"
            assert r.json()["detail"] == "Cross-origin state-changing request rejected"
            blocked = [e for e in logged_events if e.get("event_type") == "ADMIN_CSRF_BLOCKED"]
            assert len(blocked) == 1
            assert blocked[0]["details"]["reason"] == "origin_host_mismatch"
            assert blocked[0]["status"] == "BLOCKED"

            # 2. Malformed IPv6 Referer with an embedded query secret -> 403, and the audited
            # referer value is sanitized (query stripped) so "secret=1" never reaches the log.
            reset_csrf_audit_tracker()
            logged_events.clear()
            r2 = client.post(
                "/api/rag/reconcile",
                headers={**_basic_auth_headers(), "Referer": "https://[::1/path?secret=1"},
            )
            assert r2.status_code == 403, f"body={r2.text}"
            blocked2 = [e for e in logged_events if e.get("event_type") == "ADMIN_CSRF_BLOCKED"]
            assert len(blocked2) == 1
            assert blocked2[0]["details"]["reason"] == "referer_host_mismatch"
            audited_referer = blocked2[0]["details"]["referer"]
            assert "secret=1" not in audited_referer
            assert "?" not in audited_referer
    finally:
        reset_csrf_audit_tracker()
        main.app.dependency_overrides.pop(get_rag_sync_engine, None)
        config.set_admin_credentials_override(None, None)


def test_t1_4_csrf_userinfo_and_action_path_sanitization():
    """Plan 299 (T-1.4) negative: CSRF audit records must strip userinfo (user:pass@) and query
    strings from Referer values, and must sanitize Slack-mrkdwn angle brackets out of the
    audited action path."""
    import pytest as _pytest
    from fastapi import HTTPException

    from api.dependencies import reset_csrf_audit_tracker, verify_admin_request_origin
    from core.slack_security import set_trust_proxy_headers_override
    from unittest.mock import patch

    set_trust_proxy_headers_override(False)
    logged_events = []

    def mock_log_event(**kwargs):
        logged_events.append(kwargs)
        return kwargs

    try:
        with patch("services.audit_logger.log_audit_event", side_effect=mock_log_event):
            # 1. Referer with embedded userinfo credentials + query secret.
            reset_csrf_audit_tracker()
            logged_events.clear()
            req = _make_request(
                "POST",
                "/api/rag/reconcile",
                {
                    "host": "testserver",
                    "referer": "https://admin:hunter2@evil.example/p?k=v",
                },
                client_host="10.9.9.1",
            )
            with _pytest.raises(HTTPException) as exc_info:
                verify_admin_request_origin(req)
            assert exc_info.value.status_code == 403
            blocked = [e for e in logged_events if e.get("event_type") == "ADMIN_CSRF_BLOCKED"]
            assert len(blocked) == 1
            audited_referer = blocked[0]["details"]["referer"]
            assert audited_referer == "https://evil.example/p"
            assert "hunter2" not in audited_referer
            assert "admin@" not in audited_referer
            assert "k=v" not in audited_referer

            # 2. Request path containing Slack-mrkdwn angle brackets is sanitized out of the
            # audited action string.
            reset_csrf_audit_tracker()
            logged_events.clear()
            req2 = _make_request(
                "DELETE",
                "/api/threads/C1/<https://phish|click>",
                {"host": "testserver", "origin": "https://evil.example"},
                client_host="10.9.9.2",
            )
            with _pytest.raises(HTTPException) as exc_info2:
                verify_admin_request_origin(req2)
            assert exc_info2.value.status_code == 403
            blocked2 = [e for e in logged_events if e.get("event_type") == "ADMIN_CSRF_BLOCKED"]
            assert len(blocked2) == 1
            action = blocked2[0]["action"]
            assert action.startswith("DELETE /api/threads/C1/")
            assert "<" not in action
            assert ">" not in action
    finally:
        reset_csrf_audit_tracker()
        set_trust_proxy_headers_override(None)


def test_t1_4_global_limit_rollover_accounting(tmp_path):
    """Plan 299 (T-1.4) boundary: when the global burst limit is already exhausted, a new IP's
    first CSRF block must be accounted as suppressed (logged_count=0, suppressed_count=1) —
    never recorded as logged — and must surface later as a rollover summary audit event."""
    import json as _json
    import time

    import pytest as _pytest
    from fastapi import HTTPException

    import api.dependencies as deps_module
    from api.dependencies import reset_csrf_audit_tracker, verify_admin_request_origin
    from config_store.system_settings import system_settings_manager
    from core.slack_security import set_trust_proxy_headers_override
    from services.rate_limiter import ip_rate_limiter
    from unittest.mock import patch

    settings_file = tmp_path / "system_settings.json"
    settings_file.write_text(
        _json.dumps(
            {
                "security_burst_limits": {
                    "auth_failure_window_seconds": 0.25,
                    "auth_failure_burst_limit": 5,
                    "global_auth_failure_burst_limit": 2,
                    "max_tracker_entries": 1000,
                }
            }
        ),
        encoding="utf-8",
    )
    paths_snapshot = system_settings_manager.snapshot_paths()
    system_settings_manager.configure_paths(settings_file=settings_file)
    set_trust_proxy_headers_override(False)
    ip_rate_limiter.reset()
    reset_csrf_audit_tracker()
    logged_events = []

    def mock_log_event(**kwargs):
        logged_events.append(kwargs)
        return kwargs

    def _block(client_host: str) -> None:
        req = _make_request(
            "POST",
            "/api/rag/reconcile",
            {"host": "testserver", "origin": "https://evil.example"},
            client_host=client_host,
        )
        with _pytest.raises(HTTPException) as exc_info:
            verify_admin_request_origin(req)
        assert exc_info.value.status_code == 403

    try:
        with patch("services.audit_logger.log_audit_event", side_effect=mock_log_event):
            # IP A exhausts the global burst limit with two logged blocks.
            _block("10.0.0.1")
            _block("10.0.0.1")
            individual = [
                e for e in logged_events
                if e.get("event_type") == "ADMIN_CSRF_BLOCKED"
                and e.get("details", {}).get("reason") == "origin_host_mismatch"
            ]
            assert len(individual) == 2

            # IP B's first block lands while the global limit is exhausted: no individual
            # event, and the per-IP window honestly records suppressed_count == 1.
            logged_events.clear()
            _block("10.0.0.2")
            assert [e for e in logged_events if e.get("event_type") == "ADMIN_CSRF_BLOCKED"] == []
            state_b = deps_module._csrf_audit_tracker.get("10.0.0.2")
            assert state_b is not None
            assert state_b["logged_count"] == 0
            assert state_b["suppressed_count"] == 1

            # After the window rolls over, IP B's next block surfaces the suppressed attempt
            # as a rollover summary audit event with the exact suppressed count.
            time.sleep(0.35)
            logged_events.clear()
            _block("10.0.0.2")
            summaries = [
                e for e in logged_events
                if e.get("event_type") == "ADMIN_CSRF_BLOCKED"
                and e.get("details", {}).get("reason") == "csrf_burst_summary_rollover"
            ]
            assert len(summaries) == 1
            assert summaries[0]["details"]["suppressed_attempts_count"] == 1
            assert summaries[0]["actor"]["id"] == "10.0.0.2"
    finally:
        reset_csrf_audit_tracker()
        ip_rate_limiter.reset()
        set_trust_proxy_headers_override(None)
        system_settings_manager.restore_paths(paths_snapshot)

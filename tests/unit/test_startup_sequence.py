"""
Unit tests verifying the startup sequence and lifecycle warm-up ordering.
Ensures Presidio warm-up and cache reconciliations are completed before
the '[STARTUP] Application Startup Complete' log is emitted.
"""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock, patch
import pytest
from fastapi.testclient import TestClient

from main import app, lifespan

pytestmark = pytest.mark.presidio


@pytest.fixture(autouse=True)
def mock_pricing_refresh_during_startup():
    """Prevent lifespan pricing cache warm-up from making live LLM/web calls when cache lacks new models."""
    with patch("services.pricing_service.pricing_service.refresh_pricing", new_callable=AsyncMock, return_value={}):
        yield


@pytest.mark.anyio
async def test_lifespan_warmup_order_and_completion_log(caplog):
    """
    Verify that entering the application lifespan completes warmups
    and logs '[STARTUP] Application Startup Complete' before yielding.
    """
    caplog.set_level(logging.INFO)

    async with lifespan(app):
        # Once lifespan yields, all warmups must be complete
        from services.security.pii_masker import pii_masker

        assert pii_masker._presidio_initialized is True

        messages = [rec.getMessage() for rec in caplog.records]
        startup_complete_idx = None
        pii_warmup_idx = None

        for idx, msg in enumerate(messages):
            if "[PII Masker] Warm-up complete" in msg:
                pii_warmup_idx = idx
            if "[STARTUP] Application Startup Complete" in msg:
                startup_complete_idx = idx

        assert startup_complete_idx is not None, "Expected '[STARTUP] Application Startup Complete' in logs"
        if pii_warmup_idx is not None:
            assert pii_warmup_idx < startup_complete_idx, (
                f"Presidio warm-up log at {pii_warmup_idx} must precede startup complete log at {startup_complete_idx}"
            )


def test_testclient_startup_lifecycle():
    """
    Verify that TestClient successfully runs the full startup lifecycle without hanging or error.
    """
    with TestClient(app) as client:
        response = client.get("/docs")
        assert response.status_code == 200


@pytest.mark.anyio
async def test_lifespan_clean_repo_config_has_zero_config_warnings(tmp_path):
    """
    Verify that booting lifespan against the shipped repo configuration emits zero
    config/persona/workflow/skill integrity warnings and records config_integrity readiness.
    """
    from config_store.startup_diagnostics import startup_diagnostics
    from core.config import set_admin_credentials_override
    from services.readiness import readiness_registry

    warnings_md = tmp_path / "startup_warnings.md"
    invalid_dir = tmp_path / "invalid_settings"
    startup_diagnostics.configure_paths(invalid_settings_dir=invalid_dir, warnings_file=warnings_md)
    set_admin_credentials_override("admin", "test-pass")
    try:
        async with lifespan(app):
            summary = readiness_registry.get_summary()
            assert "config_integrity" in summary["components"]
            non_audit_warnings = [
                w for w in summary["startup_warnings"] if w.get("category") != "audit_integrity"
            ]
            assert non_audit_warnings == [], f"Unexpected startup config warnings: {non_audit_warnings}"
            if not summary["startup_warnings"]:
                assert summary["components"]["config_integrity"]["status"] == "ready"
                assert not warnings_md.exists()
            from config_store.agent_settings import settings_manager

            assert settings_manager.active_custom_settings_file.is_file()
            assert settings_manager.active_agent_state_file.is_file()
    finally:
        set_admin_credentials_override(None, None)


@pytest.mark.anyio
async def test_lifespan_flushes_startup_warnings_once_per_boot(tmp_path):
    """
    Verify that startup warnings detected during lifespan are flushed once to startup_warnings.md
    and surfaced on readiness_registry.
    """
    from config_store.agent_settings import settings_manager
    from config_store.startup_diagnostics import startup_diagnostics
    from core.config import set_admin_credentials_override
    from services.readiness import readiness_registry

    warnings_md = tmp_path / "startup_warnings.md"
    invalid_dir = tmp_path / "invalid_settings"
    startup_diagnostics.configure_paths(invalid_settings_dir=invalid_dir, warnings_file=warnings_md)

    # Inject a stray persona file into an isolated personas dir for this boot
    iso_personas = tmp_path / "personas"
    iso_personas.mkdir()
    for aid in settings_manager.agents_config:
        (iso_personas / f"{aid}.md").write_text(f"# {aid}", encoding="utf-8")
    (iso_personas / "stray_persona.md").write_text("# Stray", encoding="utf-8")

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(personas_dir=iso_personas)
    set_admin_credentials_override("admin", "test-pass")
    try:
        async with lifespan(app):
            summary = readiness_registry.get_summary()
            assert summary["components"]["config_integrity"]["status"] == "degraded"
            assert any("stray_persona.md" in w["message"] for w in summary["startup_warnings"])
            assert warnings_md.is_file()
            text = warnings_md.read_text(encoding="utf-8")
            assert text.count("## ") == 1
            assert "stray_persona.md" in text
    finally:
        set_admin_credentials_override(None, None)
        settings_manager.restore_paths(prev_paths)


"""Phase 5 regression tests: DA-307 (CancelledError re-raise), DA-406 (llm_utils settings-file
fallback isolation). DA-405 (MCP transient-error narrowing) lives in
tests/integration/test_mcp_client_integration.py; DA-407 parameterizes the intent/language
fallback tests in tests/unit/test_intent_extractor.py and tests/unit/test_language_detector.py.
"""

import ast
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------- DA-307 ----------


def test_da307_delayed_intermediate_post_reraises_cancelled_error():
    """The intermediate-status delay task must re-raise CancelledError (never swallow it),
    so the task ends in a true cancelled state; only the single await in the caller's
    finally may suppress it."""
    src = (REPO_ROOT / "engine" / "orchestration" / "stages" / "execution.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="execution.py")

    def _find_fn(node, name):
        for child in ast.walk(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == name:
                return child
        return None

    fn = _find_fn(tree, "_delayed_intermediate_post")
    assert fn is not None, "_delayed_intermediate_post not found in execution.py"

    cancelled_handlers = [
        h
        for h in ast.walk(fn)
        if isinstance(h, ast.ExceptHandler)
        and (
            (isinstance(h.type, ast.Attribute) and h.type.attr == "CancelledError")
            or (isinstance(h.type, ast.Name) and h.type.id == "CancelledError")
        )
    ]
    assert cancelled_handlers, "no CancelledError handler found in _delayed_intermediate_post"
    for handler in cancelled_handlers:
        raises = any(isinstance(stmt, ast.Raise) for stmt in handler.body)
        assert raises, (
            "DA-307 violation: CancelledError handler in _delayed_intermediate_post must re-raise, "
            "not swallow cancellation"
        )


# ---------- DA-406 ----------


def test_da406_llm_fallback_reads_overridden_settings_file(tmp_path):
    """With DI providers unset, llm_utils fallback reads must use the overridden settings
    file (wired by conftest), never the tracked production system_settings.json."""
    from core import llm_utils

    custom = tmp_path / "custom_system_settings.json"
    payload = {
        "llm_max_retries": 7,
        "llm_retry_backoff_base": 0.25,
        "strict_privacy_mode_enabled": False,
    }
    custom.write_text(json.dumps(payload), encoding="utf-8")

    old_retry_provider = llm_utils._llm_retry_config_provider
    old_privacy_provider = llm_utils._privacy_mode_provider
    llm_utils.set_llm_retry_config_provider(None)
    llm_utils.set_privacy_mode_provider(None)
    llm_utils.configure_llm_settings_file(custom)
    try:
        assert not llm_utils.llm_providers_are_set()
        assert llm_utils.llm_settings_file_is_overridden()
        assert llm_utils.get_llm_max_retries() == 7
        assert llm_utils.get_llm_retry_backoff_base() == 0.25
    finally:
        llm_utils.set_llm_retry_config_provider(old_retry_provider)
        llm_utils.set_privacy_mode_provider(old_privacy_provider)
        llm_utils.reset_llm_settings_file()

    assert not llm_utils.llm_settings_file_is_overridden()


def test_da406_llm_fallback_defaults_when_file_missing(tmp_path):
    """Fallback with no providers and no readable file returns built-in defaults (fail-closed)."""
    from core import llm_utils

    old_retry_provider = llm_utils._llm_retry_config_provider
    old_privacy_provider = llm_utils._privacy_mode_provider
    llm_utils.set_llm_retry_config_provider(None)
    llm_utils.set_privacy_mode_provider(None)
    llm_utils.configure_llm_settings_file(tmp_path / "does_not_exist.json")
    try:
        assert llm_utils.get_llm_max_retries() == 3
        assert llm_utils.get_llm_retry_backoff_base() == 1.5
    finally:
        llm_utils.set_llm_retry_config_provider(old_retry_provider)
        llm_utils.set_privacy_mode_provider(old_privacy_provider)
        llm_utils.reset_llm_settings_file()

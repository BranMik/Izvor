"""Phase 5 regression tests: DA-307 (CancelledError runtime cancellation), DA-406 (llm_utils
settings-file fallback isolation, strict privacy fallback, synthetic .env startup, guard).
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------- DA-307 ----------


@pytest.mark.anyio
async def test_da307_delayed_intermediate_post_cancels_cleanly_at_runtime():
    """Runtime structured-concurrency check: when ExecutionStage's LLM call finishes fast,
    its pending _delayed_intermediate_post background task is cancelled and ends with
    cancelled() is True rather than swallowing CancelledError."""
    from orchestration.protocols import PipelineDeps
    from orchestration.stages.execution import ExecutionStage
    from orchestration.turn_pipeline import TurnContext

    mock_response = MagicMock()
    choice = MagicMock()
    choice.message = MagicMock(content="fast reply", tool_calls=None)
    mock_response.choices = [choice]
    mock_response.usage = MagicMock(prompt_tokens=3, completion_tokens=4)

    async def fast_llm_executor(*args, **kwargs):
        await asyncio.sleep(0)
        return mock_response

    deps = PipelineDeps(
        llm_executor=fast_llm_executor,
        intermediate_delay_secs=10.0,
    )
    stage = ExecutionStage(deps)

    ctx = TurnContext(channel_id="C_DA307", thread_ts="da307.001", raw_text="ping")
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"name": "Visionary", "model": "gemini/gemini-2.5-flash", "skills": []}
    ctx.messages = [{"role": "user", "content": "ping"}]

    spawned_tasks: list[asyncio.Task] = []
    real_create_task = asyncio.create_task

    def recording_create_task(coro, *args, **kwargs):
        task = real_create_task(coro, *args, **kwargs)
        spawned_tasks.append(task)
        return task

    with patch("orchestration.stages.execution.asyncio.create_task", side_effect=recording_create_task):
        result = await stage.stage_execute_llm(ctx)

    assert result is None
    assert len(spawned_tasks) == 1
    assert spawned_tasks[0].cancelled() is True
    assert ctx.output.final_text == "fast reply"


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


@pytest.mark.anyio
async def test_da406_execute_llm_privacy_mode_fallback_reads_override_and_fails_closed(tmp_path):
    """execute_llm_with_retry reads strict_privacy_mode_enabled from overridden JSON when
    no privacy_mode_provider is set, and fails closed (strict=True) when the file is missing."""
    from types import SimpleNamespace

    from core import llm_utils
    from services.security.pii_masker import pii_masker

    permissive_file = tmp_path / "permissive_settings.json"
    permissive_file.write_text(json.dumps({"strict_privacy_mode_enabled": False}), encoding="utf-8")

    spy_masker = SimpleNamespace(async_mask=AsyncMock(return_value=("masked prompt", {})))
    ok_resp = MagicMock()
    ok_resp.choices = [MagicMock(message=MagicMock(content="ok", tool_calls=None))]
    ok_resp.usage = MagicMock(prompt_tokens=1, completion_tokens=1)

    async def fake_completion(**kwargs):
        return ok_resp

    old_retry_provider = llm_utils._llm_retry_config_provider
    old_privacy_provider = llm_utils._privacy_mode_provider
    llm_utils.set_llm_retry_config_provider(None)
    llm_utils.set_privacy_mode_provider(None)
    llm_utils.set_pii_masker_instance(spy_masker)
    try:
        # 1. Custom settings with strict_privacy_mode_enabled=False -> masker NOT invoked
        llm_utils.configure_llm_settings_file(permissive_file)
        await llm_utils.execute_llm_with_retry(
            fake_completion,
            {"model": "gemini/gemini-2.5-flash", "messages": [{"role": "user", "content": "alice@example.com"}]},
            agent_key="agent-10001",
            thread_key=("C_PRIV", "1"),
        )
        spy_masker.async_mask.assert_not_awaited()

        # 2. Missing settings file -> fail closed to strict=True -> masker IS invoked
        llm_utils.configure_llm_settings_file(tmp_path / "missing_settings.json")
        await llm_utils.execute_llm_with_retry(
            fake_completion,
            {"model": "gemini/gemini-2.5-flash", "messages": [{"role": "user", "content": "alice@example.com"}]},
            agent_key="agent-10001",
            thread_key=("C_PRIV", "2"),
        )
        spy_masker.async_mask.assert_awaited_once()
    finally:
        llm_utils.set_pii_masker_instance(pii_masker)
        llm_utils.set_llm_retry_config_provider(old_retry_provider)
        llm_utils.set_privacy_mode_provider(old_privacy_provider)
        llm_utils.reset_llm_settings_file()


def test_da406_synthetic_dotenv_loads_without_env_provider_mask(tmp_path):
    """Startup/model discovery parses a synthetic .env cleanly without needing _env_provider."""
    from core.model_catalog import _load_merged_env, get_active_providers

    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=sk-synthetic-da406-valid-key\n", encoding="utf-8")

    merged = _load_merged_env(env_path=env_file, environ={})
    assert merged.get("OPENAI_API_KEY") == "sk-synthetic-da406-valid-key"
    active = get_active_providers(env_dict=merged)
    assert "OpenAI" in active


def test_da406_isolation_guard_detects_unoverridden_fallback():
    """When system_settings_manager points to an isolated temp path, clearing both providers
    and llm_utils override (or pointing override at prod SYSTEM_SETTINGS_FILE) fails the guard."""
    from config_store.system_settings import SYSTEM_SETTINGS_FILE as REAL_SYS_SETTINGS_FILE
    from config_store.system_settings import system_settings_manager
    from core import llm_utils

    assert system_settings_manager.active_settings_file != REAL_SYS_SETTINGS_FILE
    old_retry_provider = llm_utils._llm_retry_config_provider
    old_privacy_provider = llm_utils._privacy_mode_provider
    orig_override = llm_utils.get_llm_settings_file_override()
    llm_utils.set_llm_retry_config_provider(None)
    llm_utils.set_privacy_mode_provider(None)
    try:
        llm_utils.reset_llm_settings_file()
        assert not (llm_utils.llm_providers_are_set() or llm_utils.llm_settings_file_is_overridden())

        llm_utils.configure_llm_settings_file(REAL_SYS_SETTINGS_FILE)
        override_path = llm_utils.get_llm_settings_file_override()
        assert override_path is not None
        assert override_path.resolve() == REAL_SYS_SETTINGS_FILE.resolve()
    finally:
        llm_utils.set_llm_retry_config_provider(old_retry_provider)
        llm_utils.set_privacy_mode_provider(old_privacy_provider)
        llm_utils.configure_llm_settings_file(orig_override)

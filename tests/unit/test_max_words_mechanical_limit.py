from unittest.mock import MagicMock, patch
import pytest

from orchestration.turn_pipeline import TurnContext, TurnPipeline
from orchestration.thread_state import thread_state_manager
from orchestration.stages.post_record import apply_mechanical_word_limit
from pipeline.discussion_scribe.scribe import discussion_scribe


def test_apply_mechanical_word_limit_preserves_trailing_tag():
    # 120 words followed by nomination tag
    words = [f"word{i}" for i in range(1, 121)]
    long_text = " ".join(words) + " /[agent-10007]"

    # max_words = 50 -> cutoff is 50 + 50 = 100 words
    result = apply_mechanical_word_limit(long_text, max_words=50)

    assert "/[agent-10007]" in result
    assert result.endswith("/[agent-10007]")
    # Extract body before tag
    body = result.replace("/[agent-10007]", "").strip()
    assert len(body.split()) == 100
    assert body.split()[0] == "word1"
    assert body.split()[-1] == "word100"


def test_apply_mechanical_word_limit_no_tag():
    words = [f"item{i}" for i in range(1, 115)]
    text = " ".join(words)
    result = apply_mechanical_word_limit(text, max_words=50)
    assert len(result.split()) == 100
    assert result.split()[-1] == "item100"


def test_apply_mechanical_word_limit_within_threshold():
    words = [f"word{i}" for i in range(1, 75)]
    text = " ".join(words) + " /[agent-10003]"
    result = apply_mechanical_word_limit(text, max_words=50)
    assert result == text


@pytest.mark.anyio
async def test_stage_execute_llm_does_not_artificially_choke_max_tokens():
    """Verify that stage_execute_llm does NOT set a tiny max_tokens on litellm,

    leaving reasoning models (Gemini) and multilingual texts unhindered.
    """
    mock_resp = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = "Short architecture summary."
    mock_choice.message.tool_calls = None
    mock_resp.choices = [mock_choice]
    mock_resp.usage = None

    captured_kwargs = {}

    async def mock_exec_retry(fn, completion_kwargs, **kwargs):
        captured_kwargs.update(completion_kwargs)
        return mock_resp

    pipeline = TurnPipeline(llm_executor=mock_exec_retry)
    ctx = TurnContext(
        channel_id="C123",
        thread_ts="1234.5678",
        raw_text="Explain architecture /max_words 50",
    )
    ctx.thread_key = ("C123", "1234.5678")
    ctx.agent_key = "agent-10008"
    ctx.agent_cfg = {"model": "gpt-4o", "skills": []}
    ctx.messages = [{"role": "user", "content": "Explain architecture"}]
    ctx.modifiers = {"max_words": 50}

    await pipeline.execution_stage.stage_execute_llm(ctx)

    # max_tokens should NOT be present in captured_kwargs for normal debate
    assert "max_tokens" not in captured_kwargs


@pytest.mark.anyio
async def test_stage_post_and_record_mechanical_truncation():
    """Verify that stage_post_and_record mechanically truncates responses

    exceeding (max_words + 50) words and preserves the nomination tag.
    """
    channel = "C_POST"
    thread_ts = "9999.0010"
    thread_state_manager.set_max_words(channel, thread_ts, 50)

    try:
        # Mock Slack post and sleep
        posted_payload = {}

        async def mock_post(channel_id, thread_ts, text, username, icon_url):
            posted_payload["text"] = text
            return {"ok": True, "ts": "1234.9999"}

        pipeline = TurnPipeline(
            slack_poster=mock_post,
            debate_turn_pacing_seconds=0,
            slack_post_pause_seconds=0,
        )
        ctx = TurnContext(
            channel_id=channel,
            thread_ts=thread_ts,
            raw_text="Test prompt",
        )
        ctx.thread_key = (channel, thread_ts)
        ctx.agent_key = "agent-10008"
        ctx.agent_cfg = {"username": "agent-10008", "model": "openai/gpt-4o"}
        ctx.eligible_remaining_agents = ["agent-10011"]
        ctx.remaining = ["agent-10011"]

        # 120 words followed by /[LegalAdvisor] tag
        words = [f"word{i}" for i in range(1, 121)]
        ctx.output.final_text = " ".join(words) + "\n\n/[LegalAdvisor]"

        res = await pipeline.post_record_stage.stage_post_and_record(ctx)
        assert res is None or res.get("ok", True)

        posted_text = posted_payload.get("text", "")
        # Must retain /[LegalAdvisor] nomination tag
        assert "/[LegalAdvisor]" in posted_text
        # Extract body (excluding token footer {model : p/c} and nomination tag)
        clean_body = posted_text.split("/[LegalAdvisor]")[0].strip()
        assert len(clean_body.split()) == 100
        assert clean_body.split()[-1] == "word100"
    finally:
        thread_state_manager.clear_max_words(channel, thread_ts)


@pytest.mark.anyio
async def test_stage_post_and_record_no_truncation_when_within_limit():
    channel = "C_POST_OK"
    thread_ts = "9999.0011"
    thread_state_manager.set_max_words(channel, thread_ts, 50)

    try:
        posted_payload = {}

        async def mock_post(channel_id, thread_ts, text, username, icon_url):
            posted_payload["text"] = text
            return {"ok": True, "ts": "1234.9999"}

        pipeline = TurnPipeline(
            slack_poster=mock_post,
            debate_turn_pacing_seconds=0,
            slack_post_pause_seconds=0,
        )
        ctx = TurnContext(
            channel_id=channel,
            thread_ts=thread_ts,
            raw_text="Test prompt",
        )
        ctx.thread_key = (channel, thread_ts)
        ctx.agent_key = "agent-10008"
        ctx.agent_cfg = {"username": "agent-10008", "model": "openai/gpt-4o"}
        ctx.eligible_remaining_agents = ["agent-10011"]
        ctx.remaining = ["agent-10011"]

        words = [f"word{i}" for i in range(1, 60)]
        original_content = " ".join(words)
        ctx.output.final_text = original_content + "\n\n/[LegalAdvisor]"

        await pipeline.post_record_stage.stage_post_and_record(ctx)

        posted_text = posted_payload.get("text", "")
        clean_body = posted_text.split("/[LegalAdvisor]")[0].strip()
        assert len(clean_body.split()) == 59
    finally:
        thread_state_manager.clear_max_words(channel, thread_ts)


@pytest.mark.anyio
async def test_discussion_scribe_mechanical_word_limit():
    """Verify that DiscussionScribe mechanically truncates brief in Python

    using proportional grace scaling (40 + 10 = 50 words) if the model exceeds it.
    """
    history = [
        {"role": "user", "content": "Let's summarize our progress"},
        {"role": "assistant", "content": "Here is what we did."},
    ]

    # Generate a brief with 120 words
    words = [f"briefword{i}" for i in range(1, 121)]
    overlong_brief = " ".join(words)

    mock_resp = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = overlong_brief
    mock_resp.choices = [mock_choice]
    mock_resp.usage = MagicMock(prompt_tokens=100, completion_tokens=150)

    with patch("pipeline.discussion_scribe.scribe.litellm.acompletion", return_value=mock_resp) as mock_litellm:
        # scribe_max_words = 40 -> proportional grace = min(50, max(10, 40 // 4)) = 10 -> cutoff = 50
        brief, tokens = await discussion_scribe.generate_brief(
            history=history,
            is_completed=True,
            scribe_max_words=40,
        )

        assert "max_tokens" not in mock_litellm.call_args.kwargs
        assert brief is not None
        brief_words = brief.raw_markdown.split()
        assert len(brief_words) == 50
        assert brief_words[-1] == "briefword50"


@pytest.mark.anyio
async def test_discussion_scribe_default_word_ceilings_and_preserves_markdown_newlines():
    """Verify automatic default ceilings apply without max_tokens caps and preserve markdown line breaks."""
    history = [
        {"role": "user", "content": "Analyze rollout trade-offs"},
        {"role": "assistant", "content": "[Architect]: Evaluate canary vs blue-green."},
    ]

    body_bullets = "\n".join(f"• point{i} detail{i}" for i in range(1, 210))  # ~630 words with newlines
    overlong_markdown = f"*Core Objective*\nAssess rollout safety.\n\n*Key Perspectives*\n{body_bullets}"

    mock_resp = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = overlong_markdown
    mock_resp.choices = [mock_choice]
    mock_resp.usage = MagicMock(prompt_tokens=120, completion_tokens=200)

    with patch("pipeline.discussion_scribe.scribe.litellm.acompletion", return_value=mock_resp) as mock_litellm:
        brief, _ = await discussion_scribe.generate_brief(
            history=history,
            is_completed=True,
            scribe_max_words=None,
        )
        assert "max_tokens" not in mock_litellm.call_args.kwargs
        assert len(brief.raw_markdown.split()) == 350
        assert "\n" in brief.raw_markdown

        conclusion, _ = await discussion_scribe.generate_conclusion(
            history=history,
            scribe_max_words=None,
        )
        assert "max_tokens" not in mock_litellm.call_args.kwargs
        assert len(conclusion.raw_markdown.split()) == 370
        assert "\n" in conclusion.raw_markdown


@pytest.mark.anyio
async def test_off_directives_clear_state_and_build_valid_prompt():
    """TKT-1211 (C8): '/max_words off <prompt>' / '/min_words off <prompt>' must clear the
    persistent thread limit and drop the 'off' marker from ctx.modifiers, so prompt building
    never raises TypeError or emits 'minimum length of off words'."""
    from types import SimpleNamespace

    from core.config import set_admin_slack_user_ids_override
    from orchestration.stages.directive_handlers import handle_slash_directives
    from prompts.builder import build_agent_prompt

    channel = "C_OFF_PROMPT"
    thread_ts = "8888.0001"
    set_admin_slack_user_ids_override("U_ADMIN")
    thread_state_manager.set_max_words(channel, thread_ts, 50)
    thread_state_manager.set_min_words(channel, thread_ts, 10)
    try:
        ctx = TurnContext(
            channel_id=channel,
            thread_ts=thread_ts,
            raw_text="/max_words off What is your view on X?",
            user_id="U_ADMIN",
        )
        ctx.thread_key = (channel, thread_ts)
        ctx.actions = []
        ctx.modifiers = {"max_words": "off", "min_words": "off"}

        async def noop_post_sys_msg(channel_id, thread_ts, text, **kwargs):
            return {"ok": True, "ts": thread_ts}

        res = await handle_slash_directives(ctx, SimpleNamespace(is_stop=False), noop_post_sys_msg)
        assert res is None
        assert "max_words" not in (ctx.modifiers or {})
        assert "min_words" not in (ctx.modifiers or {})
        assert thread_state_manager.get_max_words(channel, thread_ts) is None
        assert thread_state_manager.get_min_words(channel, thread_ts) is None

        # Defense-in-depth: a leaked 'off' string in modifiers must not crash prompt building
        prompt = build_agent_prompt("agent-10001", modifiers={"max_words": "off", "min_words": "off"})
        assert "off words" not in prompt
        assert "minimum length of off" not in prompt
    finally:
        set_admin_slack_user_ids_override(None)
        thread_state_manager.cleanup_thread(channel, thread_ts)


def test_discussion_scribe_strict_zero_grace_below_20_and_proportional_scaling():
    """Verifies strict 0 grace below 20, proportional scaling for >= 20, default ceiling preservation, and grace=0 respect."""
    from pipeline.discussion_scribe.scribe import _compute_scribe_word_cutoff

    assert _compute_scribe_word_cutoff(15, default_max_words=300, grace_buffer=50) == 15
    assert _compute_scribe_word_cutoff(40, default_max_words=300, grace_buffer=50) == 50
    assert _compute_scribe_word_cutoff(100, default_max_words=300, grace_buffer=50) == 125
    assert _compute_scribe_word_cutoff(250, default_max_words=300, grace_buffer=50) == 300
    assert _compute_scribe_word_cutoff(None, default_max_words=300, grace_buffer=50) == 350

    assert _compute_scribe_word_cutoff(40, default_max_words=300, grace_buffer=0) == 40
    assert _compute_scribe_word_cutoff(None, default_max_words=300, grace_buffer=0) == 300


@pytest.mark.anyio
async def test_discussion_scribe_compact_prompt_overrides_sections_without_action_items_conflict():
    """Tight /scribe_max_words <= 60 emits layout override without the contradictory 'core action items only' instruction."""
    history = [
        {"role": "user", "content": "Evaluate distributed transaction consistency."},
        {"role": "assistant", "content": "[SecurityArchitect]: Enforce BFT consensus and fail-closed quorums."},
    ]
    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock(message=MagicMock(content="Compact summary."))]
    mock_resp.usage = MagicMock(prompt_tokens=80, completion_tokens=10)

    with patch("pipeline.discussion_scribe.scribe.litellm.acompletion", return_value=mock_resp) as mock_litellm:
        await discussion_scribe.generate_brief(
            history=history,
            is_completed=True,
            scribe_max_words=40,
        )
        brief_sys = mock_litellm.call_args.kwargs["messages"][0]["content"]
        assert "core action items only" not in brief_sys
        assert "OVERRIDE: The explicit /scribe_max_words 40 directive SUPERSEDES" in brief_sys
        assert "including any status badge, headings, and speaker tags" in brief_sys

        await discussion_scribe.generate_conclusion(
            history=history,
            scribe_max_words=40,
        )
        concl_sys = mock_litellm.call_args.kwargs["messages"][0]["content"]
        assert "OVERRIDE: The explicit /scribe_max_words 40 directive SUPERSEDES" in concl_sys
        assert "including any status badge, headings, and speaker tags" in concl_sys


def test_discussion_scribe_truncation_closes_unbalanced_markdown():
    """Mechanical Scribe truncation balances open '*' and '**' emphasis without exceeding cutoff."""
    from pipeline.discussion_scribe.scribe import _apply_word_limit

    # Truncates mid-*italic* span after 15 words (scribe_max_words=15 -> 0 grace)
    italic_text = (
        "Summary: *critical distributed consensus failure mode across partitioned quorum nodes "
        "requiring immediate architectural mitigation and failover steps* extra trailing words"
    )
    out_italic = _apply_word_limit(italic_text, max_words=15, default_max_words=300, label="Scribe brief")
    assert len(out_italic.split()) == 15
    assert out_italic.endswith("*")
    assert out_italic.replace("**", "").count("*") % 2 == 0

    # Truncates mid-**bold** span while ignoring leading list bullet '* '
    bold_text = (
        "* **Critical distributed consensus failure mode across partitioned quorum nodes "
        "requiring immediate architectural strict mitigation steps** extra trailing words"
    )
    out_bold = _apply_word_limit(bold_text, max_words=15, default_max_words=300, label="Scribe brief")
    assert len(out_bold.split()) == 15
    assert out_bold.endswith("**")
    assert out_bold.count("**") % 2 == 0


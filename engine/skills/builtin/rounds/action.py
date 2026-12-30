"""
Action handler for the rounds skill.
Executes when /rounds [x] or /next_round is parsed.
Sets or adjusts remaining debate rounds in thread state.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


async def run(ctx: Any, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
    from core.registry import get_thread_state_manager

    thread_state_manager = getattr(ctx, "thread_state_manager", None) or get_thread_state_manager()
    params = params or {}
    inp = getattr(ctx, "input", ctx)
    channel_id = getattr(inp, "channel_id", "")
    thread_ts = getattr(inp, "thread_ts", "")
    slash_cmd = str(params.get("slash_cmd", "")).lower()

    is_next_round = bool(
        "next_round" in slash_cmd
        or "next-round" in slash_cmd
        or "nextround" in slash_cmd
        or params.get("is_next_round")
    )

    raw_rounds = params.get("rounds")
    if raw_rounds is not None:
        try:
            num_rounds = int(raw_rounds)
        except (ValueError, TypeError):
            num_rounds = 1 if is_next_round else 2
    else:
        num_rounds = 1 if is_next_round else 2

    num_rounds = min(5, max(1, num_rounds))

    logger.info(
        f"[ROUNDS ACTION] Setting {num_rounds} round(s) for thread {channel_id}:{thread_ts} "
        f"(cmd: {slash_cmd}, is_next_round: {is_next_round})"
    )

    thread_state_manager.set_rounds(channel_id, thread_ts, num_rounds)

    # R3-1 / DEEP-227: a standalone /rounds N on a stopped thread must halt instead of
    # falling through to launch a fresh discussion from initial_agents[0] (which would wipe
    # the stop_snapshot on completion). Persist the new rounds value, post a confirmation, and
    # halt so the paused discussion's stop_snapshot survives for a later /continue. Combined
    # "/rounds N /continue" (a slash continue_discussion action present) or a message with a
    # substantive prompt must NOT halt here.
    from pipeline.directive_parser.slash_parser import has_substantive_prompt

    has_resume_action = any(
        getattr(a, "name", "") == "continue_discussion" and getattr(a, "origin", "slash") == "slash"
        for a in (getattr(ctx, "actions", None) or [])
    )
    if (
        not is_next_round
        and not has_substantive_prompt(getattr(ctx, "raw_text_cleaned", ""))
        and not has_resume_action
        and thread_state_manager.get_stop_snapshot(channel_id, thread_ts) is not None
    ):
        from services.slack.messages import post_system_message

        msg = (
            f"🔄 *Rounds Updated*: Set to {num_rounds} round(s) for the paused discussion. "
            "Send `/continue` to resume."
        )
        try:
            await post_system_message(channel_id=channel_id, thread_ts=thread_ts, text=msg)
        except Exception as post_err:  # noqa: BLE001
            logger.error(f"[ROUNDS ACTION] Failed posting rounds-updated notice: {post_err}")
        return {"ok": True, "halted": True, "action": "rounds"}

    return None

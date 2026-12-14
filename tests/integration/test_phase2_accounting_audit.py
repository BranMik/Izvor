"""Phase 2 regression tests: DA-301 (fail-closed spend accounting), DA-303 (self-healing
audit chain + file-size anchors), DA-308 (redacted HITL audit args, GDPR FAILED audit)."""

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from core.database import get_connection
from core.llm_utils import configure_llm_completion_fn, execute_llm_with_retry
from orchestration.turn_pipeline import TurnContext
from pipeline.spend_governance import spend_governance
from services.audit_logger import audit_logger, verify_audit_log_integrity
from services.hitl import PendingHITLRequest, compute_args_hash


@pytest.mark.anyio
async def test_da301_cancelled_llm_call_records_attempted_marker_in_spend_ledger():
    """DA-301: a CancelledError mid-call still leaves an attempted-call row in spend_ledger."""
    channel_id, thread_ts = "C_DA301", "1700001000.0001"

    async def _boom(*args, **kwargs):
        raise asyncio.CancelledError()

    configure_llm_completion_fn(_boom)
    with pytest.raises(asyncio.CancelledError):
        await execute_llm_with_retry(
            _boom,
            {"model": "test-model"},
            agent_key="agent-10001",
            thread_key=(channel_id, thread_ts),
            max_attempts=1,
        )

    with get_connection() as conn:
        rows = conn.execute(
            "SELECT model_name, prompt_tokens, completion_tokens FROM spend_ledger "
            "WHERE channel_id = ? AND thread_ts = ?;",
            (channel_id, thread_ts),
        ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "test-model"
    assert rows[0][1] == 0 and rows[0][2] == 0


@pytest.mark.anyio
async def test_da301_recorder_failure_escalates_and_counts_in_fallback_budget():
    """DA-301: when the token recorder raises on the success path, the real cost is counted
    in the in-memory fallback (read by is_budget_exceeded) and a WARNING audit is emitted."""
    channel_id, thread_ts = "C_DA301B", "1700001000.0002"
    session_id = f"{channel_id}:{thread_ts}"
    spend_governance.reset_fallback_counters_for_tests()

    ctx = TurnContext(channel_id=channel_id, thread_ts=thread_ts, raw_text="x", is_bot_trigger=True)
    ctx.agent_cfg = {"model": "test-model"}

    def _raising_recorder(**kwargs):
        raise RuntimeError("db down")

    ctx.token_recorder = _raising_recorder
    resp = MagicMock()
    resp.usage = MagicMock(prompt_tokens=1000, completion_tokens=500)
    resp.model = "test-model"

    logged_events: list[dict] = []
    with patch("services.audit_logger.log_audit_event", side_effect=lambda **kw: logged_events.append(kw)):
        ctx.add_usage(resp)

    fallback_cost = spend_governance.get_fallback_cost_usd(session_id)
    assert fallback_cost > 0  # 1000 prompt tokens at test-model pricing (15/1M)
    assert any(
        ev.get("event_type") == "SPEND_LEDGER_WRITE_FAILED" and ev.get("severity") == "WARNING"
        for ev in logged_events
    )

    # The fail-closed read side counts the fallback cost
    tripped, cost, limit = spend_governance.is_budget_exceeded(
        session_id=session_id,
        threshold_usd=fallback_cost / 2,  # half the fallback cost -> must trip
        enabled=True,
        current_cost_usd=0.0,
        daily_budget_usd=0.0,  # disable daily gate
    )
    assert tripped is True
    spend_governance.reset_fallback_counters_for_tests()


def _audit_dir_fixture(tmp_path: Path):
    test_dir = tmp_path / "audit"
    test_dir.mkdir(parents=True, exist_ok=True)
    audit_logger.configure_paths(audit_dir=test_dir)
    return test_dir


def test_da303_corrupt_tail_quarantined_and_chain_resumes(tmp_path):
    """DA-303: a partial trailing line is quarantined to .corrupt and the next log_event
    chains from the last valid record instead of raising."""
    test_dir = _audit_dir_fixture(tmp_path)
    try:
        audit_logger.log_event(
            event_type="TEST_EVENT", actor={"type": "system", "id": "s"}, action="a", target="t"
        )
        r2 = audit_logger.log_event(
            event_type="TEST_EVENT", actor={"type": "system", "id": "s"}, action="a", target="t"
        )
        # Simulate crash mid-write: partial JSON line appended without newline
        f = audit_logger.get_month_file_path()
        with open(f, "a", encoding="utf-8") as fh:
            fh.write('{"seq": 3, "prev_hash": "partial-not-json')
        audit_logger.invalidate_cached_state_for_tests()

        r3 = audit_logger.log_event(
            event_type="TEST_EVENT", actor={"type": "system", "id": "s"}, action="a", target="t"
        )
        assert r3["seq"] == 3
        assert r3["prev_hash"] == r2["entry_hash"]
        assert (test_dir / (f.name + ".corrupt")).exists()
        assert "partial-not-json" in (test_dir / (f.name + ".corrupt")).read_text(encoding="utf-8")

        result = verify_audit_log_integrity(audit_dir=test_dir)
        assert result.valid is True
        assert result.total_records == 3
    finally:
        audit_logger.reset_paths()


def test_da303_file_size_anchor_detects_truncation_of_last_info_records(tmp_path):
    """DA-303: anchors are persisted for every record, so truncating even the last INFO
    record (seq < 10, previously unanchored) is detected by verification."""
    test_dir = _audit_dir_fixture(tmp_path)
    try:
        for _ in range(3):
            audit_logger.log_event(
                event_type="INFO_EVENT",  # INFO severity, seq < 10 -> previously no anchor
                actor={"type": "system", "id": "s"},
                action="a",
                target="t",
            )
        f = audit_logger.get_month_file_path()
        lines = f.read_bytes().splitlines(keepends=True)
        f.write_bytes(b"".join(lines[:-1]))  # truncate the last record

        result = verify_audit_log_integrity(audit_dir=test_dir)
        assert result.valid is False
        assert any("Tail truncation" in e for e in result.errors)
    finally:
        audit_logger.reset_paths()


@pytest.mark.anyio
async def test_da308_hitl_approve_audit_logs_hash_not_raw_args():
    """DA-308: HITL_APPROVED / HITL_DENIED audit details contain args_sha256 + arg keys,
    never the raw fn_args."""
    from fastapi import BackgroundTasks
    from adapters.slack.actions.hitl_actions import _handle_hitl_approve_tool, _handle_hitl_deny_tool

    secret_args = {"password": "hunter2-secret", "table": "users"}
    req = PendingHITLRequest(
        request_id="req_redact",
        channel_id="C_REDACT",
        thread_ts="1700003000.0001",
        agent_name="agent-10001",
        skill_name="db_admin",
        fn_name="delete_prod_data",
        fn_args=secret_args,
        args_hash=compute_args_hash(secret_args),
        initiator_user_id="U_INIT",
    )
    logged_events: list[dict] = []
    with (
        patch("services.hitl.get_pending_request", return_value=req),
        patch("services.hitl.approve_hitl_request", return_value=req),
        patch("services.hitl.deny_hitl_request", return_value=req),
        patch("services.audit_logger.log_audit_event", side_effect=lambda **kw: logged_events.append(kw)),
    ):
        await _handle_hitl_approve_tool(
            action={"value": "req_redact"},
            payload={"channel": {"id": "C_REDACT"}},
            user_id="U_INIT",
            background_tasks=BackgroundTasks(),
            view_state={},
        )
        await _handle_hitl_deny_tool(
            action={"value": "req_redact"},
            payload={"channel": {"id": "C_REDACT"}},
            user_id="U_INIT",
            background_tasks=BackgroundTasks(),
            view_state={},
        )

    hitl_events = [e for e in logged_events if e.get("event_type") in ("HITL_APPROVED", "HITL_DENIED")]
    assert len(hitl_events) == 2
    for ev in hitl_events:
        details = ev.get("details") or {}
        assert "args" not in details
        assert details.get("args_sha256") == compute_args_hash(secret_args)
        assert set(details.get("args_keys") or []) == {"password", "table"}
        assert "hunter2-secret" not in json.dumps(details)


@pytest.mark.anyio
async def test_da308_delete_thread_failure_emits_failed_gdpr_audit():
    """DA-308: when the GDPR purge raises, a GDPR_THREAD_FORGOTTEN/FAILED audit is emitted
    before the exception propagates."""
    from api.router import delete_thread_data

    logged_events: list[dict] = []
    with (
        patch("services.retention_service.forget_thread", side_effect=RuntimeError("disk gone")),
        patch("services.audit_logger.log_audit_event", side_effect=lambda **kw: logged_events.append(kw)),
    ):
        with pytest.raises(RuntimeError, match="disk gone"):
            await delete_thread_data("C_GDPR", "1700002000.0001", admin_user="admin")

    assert any(
        ev.get("event_type") == "GDPR_THREAD_FORGOTTEN"
        and ev.get("status") == "FAILED"
        and ev.get("severity") == "CRITICAL"
        and ev.get("target") == "C_GDPR:1700002000.0001"
        for ev in logged_events
    )


@pytest.mark.anyio
async def test_dar04_delete_thread_audit_failure_does_not_raise_name_error():
    """DAR-04: when both forget_thread and log_audit_event_async raise, router.logger is defined
    and the original purge exception propagates cleanly (not NameError)."""
    from api.router import delete_thread_data

    with (
        patch("services.retention_service.forget_thread", side_effect=RuntimeError("purge failed")),
        patch("services.audit_logger.log_audit_event", side_effect=OSError("audit disk full")),
    ):
        with pytest.raises(RuntimeError, match="purge failed"):
            await delete_thread_data("C_GDPR2", "1700002000.0002", admin_user="admin")


def test_dar09_daily_fallback_survives_clear_session_and_resets_on_daily_reset():
    """DAR-09: clear_session() clears per-session fallback but preserves daily fallback spend;
    reset_daily_spend() clears daily fallback spend."""
    spend_governance.reset_fallback_counters_for_tests()
    try:
        spend_governance.record_fallback_usage("C_D9:1.0", cost_usd=5.0)
        spend_governance.clear_session("C_D9:1.0")
        assert spend_governance.get_fallback_cost_usd("C_D9:1.0") == 0.0
        assert spend_governance.get_daily_fallback_cost_usd() == pytest.approx(5.0)

        tripped, cost, _ = spend_governance.is_budget_exceeded(
            session_id="C_D9:2.0",
            threshold_usd=100.0,
            enabled=True,
            current_cost_usd=0.0,
            daily_budget_usd=4.0,
        )
        assert tripped is True
        assert cost >= 5.0

        spend_governance.reset_daily_spend()
        assert spend_governance.get_daily_fallback_cost_usd() == 0.0
    finally:
        spend_governance.reset_fallback_counters_for_tests()


def test_dar10_all_corrupt_newest_file_quarantined_and_lf_anchor_size_exact(tmp_path):
    """DAR-10: an entirely corrupt newest audit file is quarantined without raising RuntimeError,
    resumes from preceding partition/genesis, and writes LF newlines matching anchored file_size."""
    test_dir = _audit_dir_fixture(tmp_path)
    try:
        r1 = audit_logger.log_event(
            event_type="TEST_EVENT", actor={"type": "system", "id": "s"}, action="a1", target="t"
        )
        f = audit_logger.get_month_file_path()
        # Check exact LF byte-size parity with anchor
        with get_connection() as conn:
            row = conn.execute(
                "SELECT file_size FROM audit_anchors WHERE seq = ?", (r1["seq"],)
            ).fetchone()
        assert row is not None and row[0] == f.stat().st_size

        # Corrupt the entire file (no valid lines remain)
        f.write_bytes(b"<<<TOTAL_CORRUPTION>>>\n")
        audit_logger.invalidate_cached_state_for_tests()

        r2 = audit_logger.log_event(
            event_type="TEST_EVENT", actor={"type": "system", "id": "s"}, action="a2", target="t"
        )
        assert r2["seq"] == 1
        assert (test_dir / (f.name + ".corrupt")).exists()
        assert verify_audit_log_integrity(audit_dir=test_dir, check_anchors=False).valid is True
    finally:
        audit_logger.reset_paths()


# ---------------------------------------------------------------------------
# DA1-16 (DEEP-220) required tests: audit_anchors reconciliation on failed
# JSONL writes and corrupt-tail / full-file quarantine.
# ---------------------------------------------------------------------------


def _da1_16_anchor_seqs(test_dir: Path) -> list[int]:
    f = audit_logger.get_month_file_path()
    month = f.stem.removeprefix("audit_")
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT seq FROM audit_anchors WHERE month = ? ORDER BY seq ASC;", (month,)
        ).fetchall()
    return [int(r["seq"]) for r in rows]


def test_da1_16_failed_jsonl_write_rolls_back_anchor(tmp_path):
    """Negative: a 0-byte failed JSONL append removes the pre-inserted anchor (seq_eq)."""
    import builtins

    test_dir = _audit_dir_fixture(tmp_path)
    try:
        audit_logger.log_event(
            event_type="TEST_EVENT", actor={"type": "system", "id": "s"}, action="a", target="t"
        )
        f = audit_logger.get_month_file_path()
        real_open = builtins.open

        def failing_open(file, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if str(file) == str(f) and "a" in mode:
                raise OSError("ENOSPC")
            return real_open(file, *args, **kwargs)

        with patch("builtins.open", side_effect=failing_open):
            with pytest.raises(OSError):
                audit_logger.log_event(
                    event_type="TEST_EVENT", actor={"type": "system", "id": "s"}, action="a", target="t"
                )

        seqs = _da1_16_anchor_seqs(test_dir)
        assert 1 in seqs  # seq 1 anchor retained
        assert 2 not in seqs  # failed seq 2 anchor rolled back
        result = verify_audit_log_integrity(audit_dir=test_dir, check_anchors=True)
        assert result.valid is True
    finally:
        audit_logger.reset_paths()


def test_da1_16_corrupt_tail_quarantine_reconciles_orphaned_anchors(tmp_path):
    """Positive: quarantining a multi-line corrupt tail deletes orphaned anchors seq > resume_seq."""
    test_dir = _audit_dir_fixture(tmp_path)
    try:
        for _ in range(4):
            audit_logger.log_event(
                event_type="TEST_EVENT", actor={"type": "system", "id": "s"}, action="a", target="t"
            )
        assert _da1_16_anchor_seqs(test_dir) == [1, 2, 3, 4]

        f = audit_logger.get_month_file_path()
        lines = f.read_bytes().splitlines(keepends=True)
        # Corrupt original lines 3 and 4 (0-indexed 2, 3).
        f.write_bytes(b"".join(lines[:2]) + b"corrupt-line-3\n" + b"corrupt-line-4\n")
        audit_logger.invalidate_cached_state_for_tests()

        r = audit_logger.log_event(
            event_type="TEST_EVENT", actor={"type": "system", "id": "s"}, action="a", target="t"
        )
        assert r["seq"] == 3  # resumes from last valid seq 2 -> next seq 3

        corrupt_text = (test_dir / (f.name + ".corrupt")).read_text(encoding="utf-8")
        assert "corrupt-line-3" in corrupt_text
        assert "corrupt-line-4" in corrupt_text

        seqs = _da1_16_anchor_seqs(test_dir)
        assert seqs == [1, 2, 3]  # old seq 3/4 orphans removed; new seq 3 anchored
        result = verify_audit_log_integrity(audit_dir=test_dir, check_anchors=True)
        assert result.valid is True
    finally:
        audit_logger.reset_paths()


def test_da1_16_full_file_corrupt_quarantine_clears_all_anchors(tmp_path):
    """Positive: full-file corrupt quarantine removes every orphaned anchor for the partition."""
    test_dir = _audit_dir_fixture(tmp_path)
    try:
        for _ in range(3):
            audit_logger.log_event(
                event_type="TEST_EVENT", actor={"type": "system", "id": "s"}, action="a", target="t"
            )
        assert _da1_16_anchor_seqs(test_dir) == [1, 2, 3]

        f = audit_logger.get_month_file_path()
        f.write_bytes(b"not-json-at-all\nalso-not-json\n")
        audit_logger.invalidate_cached_state_for_tests()

        r = audit_logger.log_event(
            event_type="TEST_EVENT", actor={"type": "system", "id": "s"}, action="a", target="t"
        )
        assert r["seq"] == 1  # file reset to empty -> chain restarts at seq 1
        assert (test_dir / (f.name + ".corrupt")).exists()

        seqs = _da1_16_anchor_seqs(test_dir)
        assert seqs == [1]  # all old anchors cleared; only the new seq 1 anchor remains
        result = verify_audit_log_integrity(audit_dir=test_dir, check_anchors=True)
        assert result.valid is True
    finally:
        audit_logger.reset_paths()

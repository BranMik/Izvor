"""
Unit tests for TurnCheckpointStore service.
Verifies ACID persistence, retrieval by various keys, status transitions, and expiration pruning.
"""

import time
import pytest
from core.domain import TurnCheckpoint
from services.turn_checkpoint_store import TurnCheckpointStore

checkpoint_store_ref = TurnCheckpointStore()


@pytest.fixture
def checkpoint_store():
    return TurnCheckpointStore()


def test_turn_checkpoint_save_and_retrieve(checkpoint_store):
    chk = TurnCheckpoint(
        checkpoint_id="chk_test_123",
        session_id="C_TEST:1700000001.000100",
        channel_id="C_TEST",
        thread_ts="1700000001.000100",
        agent_key="agent-10002",
        pause_reason="hitl",
        messages=[{"role": "user", "content": "Execute critical operation"}],
        pending_tool_call={"id": "call_1", "function": {"name": "restricted_tool", "arguments": "{}"}},
        active_tools=[{"type": "function", "function": {"name": "restricted_tool"}}],
        skills_used=["admin_tool"],
        token_mapping={"<PERSON_0>": "Alice Smith"},
        accumulated_history=[{"speaker": "User", "text": "Execute"}],
        prompt_tokens=120,
        completion_tokens=30,
        hitl_request_id="hitl_req_999",
        my_generation=3,
    )

    saved_id = checkpoint_store.save_checkpoint(chk)
    assert saved_id == "chk_test_123"
    assert checkpoint_store.has_active_checkpoint("C_TEST", "1700000001.000100") is True

    loaded = checkpoint_store.get_checkpoint("chk_test_123")
    assert loaded is not None
    assert loaded.session_id == "C_TEST:1700000001.000100"
    assert loaded.agent_key == "agent-10002"
    assert loaded.pause_reason == "hitl"
    assert loaded.hitl_request_id == "hitl_req_999"
    assert loaded.token_mapping == {"<PERSON_0>": "Alice Smith"}
    assert loaded.my_generation == 3
    assert len(loaded.messages) == 1
    assert loaded.pending_tool_call["id"] == "call_1"
    assert loaded.prompt_tokens == 120
    assert loaded.completion_tokens == 30
    assert loaded.status in ("ACTIVE", "PENDING")

    # Retrieve by HITL request id
    by_hitl = checkpoint_store.get_checkpoint_by_hitl_request("hitl_req_999")
    assert by_hitl is not None
    assert by_hitl.checkpoint_id == "chk_test_123"

    # Retrieve latest for thread
    latest = checkpoint_store.get_latest_checkpoint_for_thread("C_TEST", "1700000001.000100")
    assert latest is not None
    assert latest.checkpoint_id == "chk_test_123"

    # Status transition to RESUMED
    assert checkpoint_store.mark_resumed("chk_test_123") is True
    resumed = checkpoint_store.get_checkpoint("chk_test_123")
    assert resumed.status == "RESUMED"

    # HITL lookup should only return PENDING
    assert checkpoint_store.get_checkpoint_by_hitl_request("hitl_req_999") is None


def test_turn_checkpoint_expiration_pruning(checkpoint_store):
    expired_chk = TurnCheckpoint(
        checkpoint_id="chk_expired_01",
        session_id="C_TEST:1700000002.000200",
        channel_id="C_TEST",
        thread_ts="1700000002.000200",
        agent_key="agent-10001",
        pause_reason="circuit_breaker",
        expires_at=time.time() - 100.0,  # Already expired
    )
    checkpoint_store.save_checkpoint(expired_chk)

    active_chk = TurnCheckpoint(
        checkpoint_id="chk_active_01",
        session_id="C_TEST:1700000003.000300",
        channel_id="C_TEST",
        thread_ts="1700000003.000300",
        agent_key="agent-10001",
        pause_reason="circuit_breaker",
        expires_at=time.time() + 1000.0,
    )
    checkpoint_store.save_checkpoint(active_chk)

    pruned = checkpoint_store.prune_expired()
    assert pruned >= 1

    assert checkpoint_store.get_checkpoint("chk_expired_01") is None
    assert checkpoint_store.get_checkpoint("chk_active_01") is not None


def test_turn_checkpoint_claim_for_resume_atomic_and_prompt_redaction(checkpoint_store):
    """TKT-1201 & TKT-1210: Verify prompt persistence/redaction, CAS claim_for_resume, expiry rejection, and mark_failed_resume."""
    chk = TurnCheckpoint(
        checkpoint_id="chk_claim_01",
        session_id="C_CLAIM:1700000009.0001",
        channel_id="C_CLAIM",
        thread_ts="1700000009.0001",
        agent_key="agent-10001",
        pause_reason="circuit_breaker",
        prompt="Analyze architectural bottlenecks",
        messages=[{"role": "user", "content": "Analyze"}],
        status="ACTIVE",
        expires_at=time.time() + 1000.0,
    )
    checkpoint_store.save_checkpoint(chk)

    loaded = checkpoint_store.get_checkpoint("chk_claim_01")
    assert loaded is not None
    assert loaded.prompt == "Analyze architectural bottlenecks"

    # First CAS claim succeeds -> status becomes RESUMING; second claim returns False
    assert checkpoint_store.claim_for_resume("chk_claim_01") is True
    assert checkpoint_store.claim_for_resume("chk_claim_01") is False
    mid = checkpoint_store.get_checkpoint("chk_claim_01")
    assert mid is not None and mid.status == "RESUMING"

    # mark_resumed succeeds from RESUMING and redacts prompt + payloads
    assert checkpoint_store.mark_resumed("chk_claim_01") is True
    assert checkpoint_store.mark_resumed("chk_claim_01") is False
    done = checkpoint_store.get_checkpoint("chk_claim_01")
    assert done is not None and done.status == "RESUMED" and done.prompt == ""

    # Expired checkpoint cannot be claimed
    expired = TurnCheckpoint(
        checkpoint_id="chk_claim_exp",
        session_id="C_CLAIM:1700000009.0002",
        channel_id="C_CLAIM",
        thread_ts="1700000009.0002",
        agent_key="agent-10001",
        pause_reason="hitl",
        prompt="Expired",
        expires_at=time.time() - 5.0,
    )
    checkpoint_store.save_checkpoint(expired)
    assert checkpoint_store.claim_for_resume("chk_claim_exp") is False

    # Failed resume moves RESUMING -> ABANDONED and redacts prompt
    failed = TurnCheckpoint(
        checkpoint_id="chk_claim_fail",
        session_id="C_CLAIM:1700000009.0003",
        channel_id="C_CLAIM",
        thread_ts="1700000009.0003",
        agent_key="agent-10001",
        pause_reason="hitl",
        prompt="Confidential secret prompt",
        expires_at=time.time() + 500.0,
    )
    checkpoint_store.save_checkpoint(failed)
    assert checkpoint_store.claim_for_resume("chk_claim_fail") is True
    assert checkpoint_store.mark_failed_resume("chk_claim_fail") is True
    abandoned = checkpoint_store.get_checkpoint("chk_claim_fail")
    assert abandoned is not None and abandoned.status == "ABANDONED" and abandoned.prompt == ""

    # release_claim restores RESUMING -> ACTIVE without redacting payload; abandon_thread_checkpoints bulk-abandons
    rel = TurnCheckpoint(
        checkpoint_id="chk_rel_01",
        session_id="C_REL:1700000010.0001",
        channel_id="C_REL",
        thread_ts="1700000010.0001",
        agent_key="agent-10002",
        pause_reason="hitl",
        prompt="Keep me during release",
        my_generation=2,
        expires_at=time.time() + 500.0,
    )
    checkpoint_store.save_checkpoint(rel)
    assert checkpoint_store.claim_for_resume("chk_rel_01") is True
    assert checkpoint_store.release_claim("chk_rel_01") is True
    re_loaded = checkpoint_store.get_checkpoint("chk_rel_01")
    assert re_loaded is not None and re_loaded.status == "ACTIVE" and re_loaded.prompt == "Keep me during release"
    assert checkpoint_store.has_active_checkpoint("C_REL", "1700000010.0001") is True
    abandoned_count = checkpoint_store.abandon_thread_checkpoints("C_REL", "1700000010.0001")
    assert abandoned_count >= 1
    assert checkpoint_store.has_active_checkpoint("C_REL", "1700000010.0001") is False


def _da1_chk(checkpoint_id: str, channel_id: str, thread_ts: str, agent_key: str = "agent-10001",
             status: str = "ACTIVE", pause_reason: str = "hitl", my_generation: int | None = 1,
             initiator_user_id: str | None = None, intermediate_msg_ts: str | None = None,
             claimed_at: float | None = None) -> TurnCheckpoint:
    chk = TurnCheckpoint(
        checkpoint_id=checkpoint_id,
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key=agent_key,
        pause_reason=pause_reason,
        messages=[{"role": "user", "content": "go"}],
        status=status,
        my_generation=my_generation,
        initiator_user_id=initiator_user_id,
        intermediate_msg_ts=intermediate_msg_ts,
        expires_at=time.time() + 3600.0,
    )
    checkpoint_store_ref.save_checkpoint(chk)
    if claimed_at is not None:
        from core.database import get_db_transaction
        with get_db_transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE turn_checkpoints SET claimed_at = ? WHERE checkpoint_id = ?;",
                (claimed_at, checkpoint_id),
            )
    return chk



def test_da1_07_checkpoint_persists_initiator_and_intermediate_msg(checkpoint_store):
    """DA1-07/DA1-13: initiator_user_id and intermediate_msg_ts round-trip through save/hydrate."""
    chk = _da1_chk(
        "chk_da107_1", "C_DA107", "t.1",
        initiator_user_id="U_USER", intermediate_msg_ts="1700000000.0042",
    )
    loaded = checkpoint_store.get_checkpoint("chk_da107_1")
    assert loaded is not None
    assert loaded.initiator_user_id == "U_USER"
    assert loaded.intermediate_msg_ts == "1700000000.0042"
    as_dict = loaded.to_dict()
    assert as_dict["initiator_user_id"] == "U_USER"
    assert as_dict["intermediate_msg_ts"] == "1700000000.0042"
    assert chk.checkpoint_id == "chk_da107_1"


def test_da1_08_sibling_checkpoint_queries(checkpoint_store):
    """DA1-08 (DEEP-212): list_active_checkpoints_for_thread / has_other_active_checkpoints
    exclude the resumed checkpoint and respect my_generation."""
    _da1_chk("chk_sib_a", "C_SIB", "t.1", agent_key="agent-10002", my_generation=2)
    _da1_chk("chk_sib_b", "C_SIB", "t.1", agent_key="agent-10003", my_generation=2)
    _da1_chk("chk_sib_old_gen", "C_SIB", "t.1", agent_key="agent-10004", my_generation=1)
    _da1_chk("chk_sib_other_thread", "C_SIB", "t.2", agent_key="agent-10002", my_generation=2)

    siblings = checkpoint_store.list_active_checkpoints_for_thread(
        "C_SIB", "t.1", exclude_checkpoint_id="chk_sib_a", my_generation=2
    )
    assert {c.checkpoint_id for c in siblings} == {"chk_sib_b"}
    assert checkpoint_store.has_other_active_checkpoints(
        "C_SIB", "t.1", exclude_checkpoint_id="chk_sib_a", my_generation=2
    ) is True  # chk_sib_b is still pausing
    # Once chk_sib_a is resolved, the last sibling to resolve sees no remaining siblings
    assert checkpoint_store.mark_resumed("chk_sib_a") is True
    assert checkpoint_store.has_other_active_checkpoints(
        "C_SIB", "t.1", exclude_checkpoint_id="chk_sib_b", my_generation=2
    ) is False
    # Different generation sees nothing
    assert checkpoint_store.list_active_checkpoints_for_thread(
        "C_SIB", "t.1", exclude_checkpoint_id="chk_sib_a", my_generation=99
    ) == []


def test_da1_11_touch_claim_and_update_messages_heartbeat(checkpoint_store):
    """DA1-11 (DEEP-217): touch_claim refreshes claimed_at only on RESUMING rows; update_messages
    refreshes claimed_at on RESUMING rows and returns False on non-RESUMING rows."""
    _da1_chk("chk_hb_1", "C_HB", "t.1", status="ACTIVE")
    assert checkpoint_store.claim_for_resume("chk_hb_1") is True

    old_claimed = time.time() - 600.0
    from core.database import get_db_transaction
    with get_db_transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE turn_checkpoints SET claimed_at = ? WHERE checkpoint_id = ?;",
            (old_claimed, "chk_hb_1"),
        )

    assert checkpoint_store.touch_claim("chk_hb_1") is True
    with get_db_transaction(immediate=True) as conn:
        row = conn.execute(
            "SELECT claimed_at FROM turn_checkpoints WHERE checkpoint_id = 'chk_hb_1';"
        ).fetchone()
    assert row[0] is not None and row[0] > old_claimed + 500.0

    # update_messages refreshes claimed_at while RESUMING
    with get_db_transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE turn_checkpoints SET claimed_at = ? WHERE checkpoint_id = ?;",
            (old_claimed, "chk_hb_1"),
        )
    assert checkpoint_store.update_messages("chk_hb_1", [{"role": "user", "content": "x"}]) is True
    with get_db_transaction(immediate=True) as conn:
        row = conn.execute(
            "SELECT claimed_at FROM turn_checkpoints WHERE checkpoint_id = 'chk_hb_1';"
        ).fetchone()
    assert row[0] is not None and row[0] > old_claimed + 500.0

    # Non-RESUMING rows are rejected by touch_claim
    assert checkpoint_store.release_claim("chk_hb_1") is True
    assert checkpoint_store.touch_claim("chk_hb_1") is False


def test_da1_11_recover_stale_resuming_skips_live_claims_and_excluded_threads(checkpoint_store):
    """DA1-11 (DEEP-217): live_claim_scope and exclude_threads protect in-process claims from
    periodic recovery; rows outside both are still reclaimed."""
    _da1_chk("chk_live_1", "C_LIVE", "t.1", status="RESUMING", claimed_at=time.time() - 600.0)
    _da1_chk("chk_excl_1", "C_EXCL", "t.1", status="RESUMING", claimed_at=time.time() - 600.0)
    _da1_chk("chk_stale_1", "C_STALE", "t.1", status="RESUMING", claimed_at=time.time() - 600.0)

    with checkpoint_store.live_claim_scope("chk_live_1"):
        recovered = checkpoint_store.recover_stale_resuming(
            300.0, exclude_threads={("C_EXCL", "t.1")}
        )
        assert recovered == 1  # only the stale one
        assert checkpoint_store.get_checkpoint("chk_live_1").status == "RESUMING"
        assert checkpoint_store.get_checkpoint("chk_excl_1").status == "RESUMING"
        assert checkpoint_store.get_checkpoint("chk_stale_1").status == "ACTIVE"

    # Outside the live scope, the formerly-live claim is reclaimed too
    recovered2 = checkpoint_store.recover_stale_resuming(300.0)
    assert recovered2 == 2
    assert checkpoint_store.get_checkpoint("chk_live_1").status == "ACTIVE"
    assert checkpoint_store.get_checkpoint("chk_excl_1").status == "ACTIVE"

    # Startup recovery (older_than_seconds <= 0) reclaims unconditionally
    again = _da1_chk("chk_startup_1", "C_STARTUP", "t.1", status="RESUMING", claimed_at=time.time())
    with checkpoint_store.live_claim_scope(again.checkpoint_id):
        recovered3 = checkpoint_store.recover_stale_resuming(0.0, include_null_claimed_at=True)
    assert recovered3 >= 1
    assert checkpoint_store.get_checkpoint(again.checkpoint_id).status == "ACTIVE"


def test_da1_13_list_hitl_intermediate_msgs(checkpoint_store):
    """DA1-13 (DEEP-221): orphaned HITL status message ts values are listed before abandonment."""
    _da1_chk("chk_mid_1", "C_MID", "t.1", pause_reason="hitl", intermediate_msg_ts="111.222")
    _da1_chk("chk_mid_2", "C_MID", "t.1", pause_reason="circuit_breaker", intermediate_msg_ts="333.444")
    _da1_chk("chk_mid_3", "C_MID", "t.2", pause_reason="hitl", intermediate_msg_ts="555.666")

    pairs = checkpoint_store.list_hitl_intermediate_msgs("C_MID", "t.1")
    assert pairs == [("C_MID", "111.222")]  # circuit_breaker pause excluded
    # Both still-active checkpoints (hitl + circuit_breaker) on t.1 are abandoned
    assert checkpoint_store.abandon_thread_checkpoints("C_MID", "t.1") == 2
    # The other thread's checkpoint is untouched
    assert checkpoint_store.get_checkpoint("chk_mid_3").status == "ACTIVE"


def test_deep224_isolated_branch_round_trip(checkpoint_store):
    """Plan 295 T-2.3 (DEEP-224, schema v18): isolated_branch persists through
    save_checkpoint (INSERT + ON CONFLICT DO UPDATE) and hydrates on read as a bool."""
    chk_branch = TurnCheckpoint(
        checkpoint_id="chk_iso_1",
        session_id="C_ISO:t.1",
        channel_id="C_ISO",
        thread_ts="t.1",
        agent_key="agent-10002",
        pause_reason="hitl",
        isolated_branch=True,
        expires_at=time.time() + 3600.0,
    )
    checkpoint_store.save_checkpoint(chk_branch)
    loaded = checkpoint_store.get_checkpoint("chk_iso_1")
    assert loaded is not None
    assert loaded.isolated_branch is True
    assert loaded.to_dict()["isolated_branch"] is True

    chk_main = TurnCheckpoint(
        checkpoint_id="chk_iso_2",
        session_id="C_ISO:t.2",
        channel_id="C_ISO",
        thread_ts="t.2",
        agent_key="agent-10001",
        pause_reason="circuit_breaker",
        isolated_branch=False,
        expires_at=time.time() + 3600.0,
    )
    checkpoint_store.save_checkpoint(chk_main)
    loaded_main = checkpoint_store.get_checkpoint("chk_iso_2")
    assert loaded_main.isolated_branch is False

    # ON CONFLICT DO UPDATE flips the flag on re-save
    chk_branch.isolated_branch = False
    checkpoint_store.save_checkpoint(chk_branch)
    assert checkpoint_store.get_checkpoint("chk_iso_1").isolated_branch is False


def test_deep225_abandon_checkpoints_for_hitl_requests(checkpoint_store):
    """Plan 295 T-2.4 (DEEP-225): abandon_checkpoints_for_hitl_requests marks only the
    PENDING/ACTIVE checkpoints tied to the given hitl request ids as ABANDONED with redacted
    payloads; RESUMING/RESOLVED rows and other requests are untouched."""
    from core.database import get_connection

    def _mk(chk_id: str, hitl_id: str | None, status: str) -> None:
        chk = TurnCheckpoint(
            checkpoint_id=chk_id,
            session_id=f"C_AB:{chk_id}",
            channel_id="C_AB",
            thread_ts="t.1",
            agent_key="agent-10002",
            pause_reason="hitl" if hitl_id else "circuit_breaker",
            hitl_request_id=hitl_id,
            messages=[{"role": "user", "content": "secret"}],
            status=status,
            expires_at=time.time() + 3600.0,
        )
        checkpoint_store.save_checkpoint(chk)

    _mk("chk_ab_1", "req_a", "ACTIVE")
    _mk("chk_ab_2", "req_a", "PENDING")
    _mk("chk_ab_3", "req_b", "ACTIVE")
    _mk("chk_ab_4", "req_a", "RESUMING")
    _mk("chk_ab_5", None, "ACTIVE")

    abandoned = checkpoint_store.abandon_checkpoints_for_hitl_requests(["req_a"])
    assert abandoned == 2  # only the ACTIVE + PENDING rows of req_a

    assert checkpoint_store.get_checkpoint("chk_ab_1").status == "ABANDONED"
    assert checkpoint_store.get_checkpoint("chk_ab_2").status == "ABANDONED"
    # Payload redacted on abandonment
    assert checkpoint_store.get_checkpoint("chk_ab_1").messages == []
    # Other request / RESUMING / non-hitl rows untouched
    assert checkpoint_store.get_checkpoint("chk_ab_3").status == "ACTIVE"
    assert checkpoint_store.get_checkpoint("chk_ab_4").status == "RESUMING"
    assert checkpoint_store.get_checkpoint("chk_ab_5").status == "ACTIVE"

    # include_expired lookup finds an expired-but-still-ACTIVE paired checkpoint
    with get_connection() as conn:
        conn.execute(
            "UPDATE turn_checkpoints SET expires_at = ? WHERE checkpoint_id = 'chk_ab_3';",
            (time.time() - 10.0,),
        )
    assert checkpoint_store.get_checkpoint_by_hitl_request("req_b") is None  # expired filtered out
    found = checkpoint_store.get_checkpoint_by_hitl_request("req_b", include_expired=True)
    assert found is not None and found.checkpoint_id == "chk_ab_3"

    # Empty input is a no-op
    assert checkpoint_store.abandon_checkpoints_for_hitl_requests([]) == 0

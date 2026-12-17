import logging
from typing import Any

from core.models import OrchestrationMode

logger = logging.getLogger(__name__)


class SandwichOrchestrator:
    """
    State machine orchestrator managing panel debate topology across Sandwich and Fixed configurations.
    Builds the initial agent execution sequence and computes phase routing information
    (start_chain, middle_pool, end_chain) for turn-taking and nomination enforcement.
    """

    def __init__(
        self,
        mode: OrchestrationMode | str = OrchestrationMode.SANDWICH,
        start_chain: list[str] | None = None,
        end_chain: list[str] | None = None,
        fixed_chain: list[str] | None = None,
        agents_map: dict[str, dict[str, Any]] | None = None,
        standby_agents: set[str] | None = None,
    ):
        mode_val = mode.value if isinstance(mode, OrchestrationMode) else str(mode)
        self.mode = mode_val.lower()
        self.start_chain = list(start_chain or [])
        self.end_chain = list(end_chain or [])
        self.fixed_chain = list(fixed_chain or [])
        self.agents_map = agents_map or {}
        self.standby_agents = set(standby_agents or [])

    def build_initial_sequence(
        self,
        available_agents: list[str],
        active_exclusions: list[str] | None = None,
    ) -> list[str]:
        """
        Builds the initial ordered list of remaining agents for the session,
        filtering out any excluded agents.
        """
        exclusions = set(active_exclusions or [])
        valid_available = [a for a in available_agents if a not in exclusions]

        if self.mode == OrchestrationMode.FIXED:
            # If fixed chain is defined, follow it strictly
            if self.fixed_chain:
                return [a for a in self.fixed_chain if a in valid_available]
            return valid_available

        # Sandwich Mode: start_chain -> middle_pool -> end_chain
        start = [a for a in self.start_chain if a in valid_available]
        end = [a for a in self.end_chain if a in valid_available]

        start_set = set(start)
        end_set = set(end)
        standby_set = set(self.standby_agents)

        middle = [a for a in valid_available if a not in start_set and a not in end_set and a not in standby_set]

        # Combine into complete remaining sequence (standby agents enter dynamically via stress-test)
        return start + middle + end

    def _resolve_pool_phase(
        self,
        pool: list[str],
        *,
        is_custom_flow: bool,
        is_open_debate: bool,
        standby_set: set[str],
    ) -> tuple[str | None, list[str]]:
        """
        Explicit set-based phase partitioning of a pool: start_chain -> middle -> end_chain.
        Replaces the fragile first-middle-index heuristic so workflow topology order is
        honored regardless of where members sit inside the pool.
        """
        if not pool:
            return None, []

        if is_open_debate:
            return (pool[0] if len(pool) == 1 else None), list(pool)

        if is_custom_flow or self.mode == OrchestrationMode.FIXED:
            return pool[0], [pool[0]]

        start_set = set(self.start_chain)
        end_set = set(self.end_chain)
        end_counts = {k: self.end_chain.count(k) for k in end_set}

        # An agent appearing in BOTH start_chain and end_chain belongs to pool_start
        # while pool still holds more copies of it than end_chain expects (i.e. its
        # opening copy has not yet been popped); once popped, surviving copies belong
        # strictly to pool_end. Non-overlapping start_chain members have end_counts == 0.
        # Members are taken in configured self.start_chain order, not pool order, so a
        # mangled pool still honors the configured chain ordering.
        pool_start = [
            k for k in self.start_chain
            if pool.count(k) > end_counts.get(k, 0)
        ]
        if pool_start:
            return pool_start[0], [pool_start[0]]

        pool_middle = [k for k in pool if k not in start_set and k not in end_set and k not in standby_set]
        if pool_middle:
            return (pool_middle[0] if len(pool_middle) == 1 else None), list(pool_middle)

        pool_set = set(pool)
        pool_end = [k for k in self.end_chain if k in pool_set]
        if pool_end:
            return pool_end[0], [pool_end[0]]

        return pool[0], [pool[0]]

    def get_phase_info(
        self,
        remaining_pool: list[str],
        is_custom_flow: bool = False,
        is_open_debate: bool = False,
        current_speaker: str | None = None,
        skill_priority_tiers: list[list[str]] | None = None,
    ) -> tuple[str | None, list[str]]:
        """
        Determines the designated next agent and eligible remaining agents for prompt injection
        and nomination enforcement based on the current topology phase.
        `skill_priority_tiers` is a read-only per-round priority filter: the first tier that still
        has members in `remaining_pool` is phase-partitioned first, decoupling skill-authorized
        prioritization from the workflow queue order held in `remaining_pool`.
        Returns: (designated_next_agent, eligible_remaining_agents)
        """
        if not remaining_pool:
            return None, []

        challenger_key: str | None = None
        arbitrator_key: str | None = None
        try:
            from config_store.agent_settings import get_challenger_agent, get_arbitrator_agent

            challenger_key = get_challenger_agent()
            arbitrator_key = get_arbitrator_agent()
        except Exception as e:  # noqa: BLE001
            logger.debug("Failed to retrieve dialectical agents: %s", e)

        standby_set = set(self.standby_agents)
        if challenger_key:
            standby_set.add(challenger_key)
        if arbitrator_key:
            standby_set.add(arbitrator_key)

        # 1. Handoff Enforcement Between Challenger and Arbitrator (TKT-823)
        # When remaining_pool begins with arbitrator_key (Challenger is currently speaking and arbitrator_key is at remaining_pool[0])
        if remaining_pool and (
            (arbitrator_key and remaining_pool[0] == arbitrator_key) or remaining_pool[0] in standby_set
        ):
            return remaining_pool[0], [remaining_pool[0]]

        start_set = set(self.start_chain)
        end_set = set(self.end_chain)

        # 2. When Arbitrator is currently speaking and middle pool specialists remain:
        # Allow nominating any remaining middle-pool specialist (Verdict B) or closing chain (Verdict A)
        if (
            current_speaker
            and not is_open_debate
            and not is_custom_flow
            and self.mode != OrchestrationMode.FIXED
            and (current_speaker in standby_set or current_speaker == arbitrator_key)
        ):
            remaining_middle = [
                k for k in remaining_pool if k not in start_set and k not in end_set and k not in standby_set
            ]
            if remaining_middle:
                eligible = list(remaining_middle) + (self.end_chain[:1] if self.end_chain else [])
                return None, eligible

        # 3. Skill-priority pass: first persisted tier that still has speakers left in the pool wins.
        for tier in skill_priority_tiers or ():
            tier_set = set(tier)
            active_priority = [k for k in remaining_pool if k in tier_set]
            if active_priority:
                return self._resolve_pool_phase(
                    active_priority,
                    is_custom_flow=is_custom_flow,
                    is_open_debate=is_open_debate,
                    standby_set=standby_set,
                )

        # 4. Normal workflow phase partitioning on the pristine remaining pool.
        return self._resolve_pool_phase(
            remaining_pool,
            is_custom_flow=is_custom_flow,
            is_open_debate=is_open_debate,
            standby_set=standby_set,
        )

    def select_first_speaker(
        self,
        full_pool: list[str],
        *,
        is_custom_flow: bool = False,
        is_open_debate: bool = False,
        skill_priority_tiers: list[list[str]] | None = None,
    ) -> str | None:
        """
        Picks the deterministic first speaker for a fresh turn: the designated agent from
        get_phase_info, else the first eligible agent, else the first member of full_pool.
        """
        designated, eligible = self.get_phase_info(
            full_pool,
            is_custom_flow=is_custom_flow,
            is_open_debate=is_open_debate,
            skill_priority_tiers=skill_priority_tiers,
        )
        return designated or (eligible[0] if eligible else (full_pool[0] if full_pool else None))

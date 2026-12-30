# Spend Governance & Pricing Engine

This document details how **Izvor** monitors LLM token usage, calculates real-time inference expenses across multiple providers, logs transactions to SQLite, reserves parallel branch budgets, and enforces two-tiered budget circuit breakers.

---

## 💰 Architecture Overview

Izvor orchestrates multiple LLM personas across providers such as OpenRouter, OpenAI, Anthropic, Google Gemini, and Mistral. To protect against runaway costs or looped tool executions, the platform includes an autonomous spend governance subsystem:

```mermaid
graph TD
    Turn[Completed Agent Turn / Embedding / Pricing Call] --> PostRecord[Token & Spend Accounting]
    PostRecord --> Usage[Extract Token Counts: Prompt & Completion]
    Usage --> PricingService[PricingService (services/pricing_service.py)]
    
    subgraph Pricing Lookup & Researcher
        PricingService --> CacheCheck{Valid data/pricing/model_pricing_cache.json?}
        CacheCheck -->|Yes| DiskCache[Read data/pricing/model_pricing_cache.json]
        CacheCheck -->|No / Miss| BaselineExact{Exact/bare match in data/pricing/baseline_prices.json?}
        BaselineExact -->|Yes (Within Bounds)| ValidateBounds["Validate Bounds ($0.005 - $500.00 / 1M)"]
        BaselineExact -->|No| LiteLLMCost{In litellm.model_cost?}
        LiteLLMCost -->|Yes (Within Bounds)| ValidateBounds
        LiteLLMCost -->|No| BaselinePrefix{Prefix/substring match in baseline_prices.json?}
        BaselinePrefix -->|Yes (Within Bounds)| ValidateBounds
        BaselinePrefix -->|No| FailExpensive["Fail-Expensive Default ($15.00 in / $75.00 out per 1M)"]
        CacheCheck -->|Stale / Missing| AsyncRefresh[Async Refresh: pricing_feeds.py structured JSON feeds]
        AsyncRefresh -->|Feed Miss| Researcher[Autonomous Pricing Researcher Agent (PricingAgent)]
        Researcher --> WebQuery[Query Provider Official Rate Tables]
        Researcher --> ValidateBounds
        ValidateBounds -->|Out of Bounds / Offline| FailExpensive
    end
    
    PricingService --> ComputeUSD[Compute Exact USD Cost]
    ComputeUSD --> SQLiteLedger[(SQLite spend_ledger)]
    SQLiteLedger --> DailyAccumulator[Update Daily & Thread Spend USD]
    
    subgraph Pre-Turn & Intra-Turn Resolution Check
        NextTurn[Incoming Turn / Parallel Branch] --> DailyCheck{Today Spend + Reserved >= Daily Budget?}
        DailyCheck -->|Yes (Unconditional)| TripBreaker[Halt Debate, Save Checkpoint, Log Audit & Post Alert]
        DailyCheck -->|No| CBCheck{Thread Circuit Breaker Enabled?}
        CBCheck -->|Yes| ThreadCheck{Thread Spend + Reserved >= Thread Threshold?}
        ThreadCheck -->|Yes| TripBreaker
        ThreadCheck -->|No| Proceed[Proceed to Turn Execution]
        CBCheck -->|No| Proceed
    end
```

---

## 🤖 Multi-Tier Pricing Resolution & Fail-Expensive Guardrails

Implemented in [`services/pricing_service.py`](file:///engine/services/pricing_service.py), Izvor resolves per-token costs through a hardened multi-tier lookup pipeline:

1. **Tier 1 — Disk Cache Lookup (`data/pricing/model_pricing_cache.json`)**:
   - Checks `data/pricing/model_pricing_cache.json` first (TTL configured via `pricing_cache_ttl_days`, default `7` days) for a valid cached entry.
2. **Tier 2 — Exact/Bare Baseline Lookup (`data/pricing/baseline_prices.json`)**:
   - Queries `data/pricing/baseline_prices.json` for an exact or bare-model exact match (validated within bounds).
3. **Tier 3 — Primary Registry Lookup (`litellm.model_cost`)**:
   - Queries LiteLLM's built-in `model_cost` registry (checking both the full `provider/model` string and the normalized model slug) for immediate, zero-latency pricing.
4. **Tier 4 — Prefix/Substring Baseline Lookup (`data/pricing/baseline_prices.json`)**:
   - Falls back to longest-prefix key-in-norm and norm-in-key substring matches in `data/pricing/baseline_prices.json` (validated within bounds).
5. **Async Refresh — Structured JSON Feeds & Autonomous Pricing Researcher Agent**:
   - On cache miss/staleness, asynchronously tries structured JSON feeds ([`services/pricing_feeds.py`](file:///engine/services/pricing_feeds.py)) before dispatching the autonomous **Pricing Researcher Agent** ([`prompts/system_agents/Pricing_Agent.md`](file:///engine/prompts/system_agents/Pricing_Agent.md)), which researches rates from `pricing_benchmark_url` (`"https://artificialanalysis.ai/models"`). Token usage incurred by the Pricing Researcher Agent itself is also recorded in the spend ledger.
6. **Strict Price Bounds Validation (`$0.005` – `$500.00` per 1M tokens)**:
   - Any researched or cached rate outside the sanity bounds of **`$0.005` to `$500.00` per 1,000,000 tokens** (`MIN_VALID_PRICE_PER_1M` / `MAX_VALID_PRICE_PER_1M`) is rejected to prevent poisoned web results or zero-cost bypasses.
7. **Conservative Fail-Expensive Fallback (`$15.00` / `$75.00` per 1M)**:
   - If a model is unknown and live research fails or returns out-of-bounds values, `PricingService` defaults to a conservative **fail-expensive** rate of **`$15.00` per 1M input tokens** and **`$75.00` per 1M output tokens**, ensuring unknown models can never silently bypass budget circuit breakers.

---

## 📊 Transactional Ledgers (`spend_ledger` & `test_spend_ledger`)

All production token usage and USD costs are written immediately to the SQLite database (`data/izvor.db`, configurable via `IZVOR_DB_PATH`) in table `spend_ledger` (while live-LLM E2E/Eval runs sync into `test_spend_ledger` — see below):

```sql
CREATE TABLE IF NOT EXISTS spend_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id TEXT NOT NULL,
    thread_ts TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    timestamp REAL NOT NULL
);
```

In addition to standard persona turns recorded by [`orchestration/stages/post_record.py`](file:///engine/orchestration/stages/post_record.py), Izvor also records spend for:
- **RAG Embedding Calls** ([`services/rag/embeddings.py`](file:///engine/services/rag/embeddings.py))
- **Autonomous Pricing Researcher Calls** ([`services/pricing_service.py`](file:///engine/services/pricing_service.py))

$$\text{Cost} = \frac{\text{Prompt Tokens} \times \text{Rate}_{\text{prompt}} + \text{Completion Tokens} \times \text{Rate}_{\text{completion}}}{1{,}000{,}000}$$

---

## ⚡ Two-Tiered Circuit Breaker & Parallel Reservation Protection

Managed by [`SpendGovernance`](file:///engine/pipeline/spend_governance/circuit_breaker.py) and configured via `data/state/app_settings.json` (or Slack App Home):
- **`daily_budget_usd`**: Global cap on total **production** workspace spending across all threads within the current calendar day aligned to `IZVOR_TIMEZONE` (default `Europe/Zagreb`, e.g., `$10.00`). **Enforced unconditionally on every turn**, even if the per-thread `circuit_breaker_enabled` toggle is set to `false`. Live test expenses in `test_spend_ledger` do **not** count toward `daily_budget_usd`.
- **`circuit_breaker_enabled`**: `true` (Enabled by default; controls per-thread threshold enforcement).
- **`circuit_breaker_threshold_usd`**: Maximum allowed USD cost per individual thread (e.g., `$1.50`).

### 1. Pre-Turn Gatekeeping in Stage 2 (`ResolutionStage`)
Before allocating compute or dispatching to an LLM, [`orchestration/stages/resolution.py`](file:///engine/orchestration/stages/resolution.py) invokes `spend_governance.is_budget_exceeded()`:
1. Computes today's `IZVOR_TIMEZONE` calendar-day start via `get_period_bounds("day")` and evaluates `spend_ledger` aggregate spend (`timestamp >= start_ts`) + active in-flight reservations against `daily_budget_usd` (**unconditional**).
2. If `circuit_breaker_enabled` is `true`, evaluates cumulative thread spend + active thread reservations against `circuit_breaker_threshold_usd`.
3. If either threshold is breached:
   - Emits a structured audit log event (`CIRCUIT_BREAKER_TRIGGERED`).
   - Posts an interactive warning block to the Slack thread with a `"Continue Sequence"` (`action_id: "resume_sequence_action"`) button.
   - Terminates the turn immediately without dispatching an LLM call.

### 2. Parallel Dialectic Budget Reservations (`reserve_budget` / `release_reservation`)
When running `OrchestrationMode.SCATTER_GATHER` in [`DiscussionLoop`](file:///engine/orchestration/discussion_loop.py), multiple specialist branches execute concurrently in an `asyncio.TaskGroup`. To prevent N parallel branches from simultaneously passing the pre-turn check and overshooting the budget:
- Each branch calls `reserve_id = spend_governance.reserve_budget(session_id, estimated_cost_usd)` prior to LLM execution.
- In-flight reservations are included in all thread and daily budget checks.
- Reservations are deterministically released in a `finally` block via `spend_governance.release_reservation(session_id, reserve_id)` once actual spend is committed to `spend_ledger`.
- When `reserve_budget` is denied, the branch persists a Stage-2 checkpoint (`isolated_branch=True`), pauses, emits `CIRCUIT_BREAKER_TRIGGERED`, and posts a single budget-halt card.

### 3. Administrative Override & Resume Action
When a deliberation is paused by the circuit breaker, authorized workspace administrators (`is_slack_admin`) can click `"Continue Sequence"` (`resume_sequence_action`), handled via [`adapters/slack/actions/governance_actions.py`](file:///engine/adapters/slack/actions/governance_actions.py), to grant an incremental budget override and resume the paused checkpoint or remaining agent queue. The **Continue Sequence** action checks live `hitl_approvals` and abandons orphaned HITL checkpoints while preserving live approved ones.

### 4. Intra-Turn Tool-Loop Governance in Stage 4 (`ToolLoopRunner`)
To prevent multi-step tool iterations from exceeding budgets mid-turn, [`orchestration/stages/tool_loop_runner.py`](file:///engine/orchestration/stages/tool_loop_runner.py) (`_is_mid_turn_budget_exceeded()`) calculates incremental token spend after each tool iteration. If the circuit breaker threshold or daily budget is breached during execution, `ToolLoopRunner` saves a durable snapshot in `TurnCheckpointStore` and halts gracefully before the next LLM call.

---

## 🧪 Dual-Ledger Spend Isolation (`spend_ledger` vs `test_spend_ledger`)

Added in SQLite Migration 14 ([`core/database.py`](file:///engine/core/database.py)), Izvor separates live test spending from production budgets using a dedicated `test_spend_ledger` table:

```sql
CREATE TABLE IF NOT EXISTS test_spend_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,          -- 'e2e' | 'eval'
    run_id TEXT,                   -- scenario/eval run identifier
    channel_id TEXT NOT NULL,
    thread_ts TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    timestamp REAL NOT NULL
);
```

- **Live E2E Teardown Sync ([`tests/e2e/runner.py`](file:///tests/e2e/runner.py))**: When running with full live LLMs (`allow_all_live_llm` without `--mock` or `--hybrid-mocked-llm`), the runner records the initial `spend_ledger` high-water mark (`initial_spend_id`) and, on teardown, calls `sync_spend_ledger_to_test_ledger(..., source="e2e", min_id=initial_spend_id)` to copy new rows into the canonical DB's `test_spend_ledger`.
- **Live Eval & `RubricJudge` Sync ([`tests/evals/isolation.py`](file:///tests/evals/isolation.py), [`tests/evals/scorers.py`](file:///tests/evals/scorers.py))**: `RubricJudge.evaluate()` records live judge tokens via `spend_governance.record_usage()` when `completion_fn is None`, and `eval_isolation()` syncs all isolated `spend_ledger` rows into `test_spend_ledger` (`source="eval"`) during teardown.
- **Circuit Breaker Isolation**: `get_daily_spend()` and `is_budget_exceeded()` read only `spend_ledger`, so automated tests never trip production workspace limits. Both `spend_ledger` and `test_spend_ledger` honor opt-in retention cleanup via `retention_spend_ledger_days` ([`services/retention_service.py`](file:///engine/services/retention_service.py)).

---

## 📈 Zero-LLM Usage Reporting (`/usage`) & Slack App Home Integration

- **Deterministic `/usage` Skill ([`engine/skills/builtin/usage_summary/action.py`](file:///engine/skills/builtin/usage_summary/action.py))**: Executes directly via [`SpendGovernance`](file:///engine/pipeline/spend_governance/circuit_breaker.py) (`get_usage_summary()` / `get_multi_period_usage_summary()` using `get_period_bounds()` in `IZVOR_TIMEZONE`) with **zero LLM calls** and halts further agent turns.
  - Supports `/usage [day | today | week | month | all] [detailed | detail | details]` in any order (bare `/usage` returns Today, This Week, and This Month grand totals).
  - Queries both `ledger="production"` (`spend_ledger`) and `ledger="testing"` (`test_spend_ledger`), displaying **Production** vs **Testing (E2E & Evals)** (omitting the Testing section when `0`) and a **Combined Total**.
- **Slack App Home Today's Spend ([`services/slack_home/governance_tab.py`](file:///engine/services/slack_home/governance_tab.py))**: Queries `get_daily_spend()` and `get_daily_test_spend()` in `IZVOR_TIMEZONE` and displays **Production (Prod + Test) / Cap** (when `test_spend > 0`), with the status icon (`🟢` <80%, `🟡` 80–99.9%, `🔴` ≥100%) and utilization percentage computed strictly from **Production** spend against `daily_budget_usd`.

# E2E Behavioral Testing Harness

This document describes the design, architecture, and operation of **Izvor**'s End-to-End (E2E) Behavioral Testing Harness located in [`tests/e2e/`](file:///tests/e2e).

---

## 🎯 Purpose & Philosophy

Testing multi-agent conversational platforms against live Slack servers is slow, costly, and non-deterministic. To solve this, Izvor includes an in-process, high-fidelity synthetic testing harness that emulates Slack Events, Interactivity webhooks, and Slack WebClient responses with millisecond precision.

The harness validates complex behavioral flows such as:
- Sandwich mode chain transitions and dynamic peer nominations.
- Mid-debate human interruptions and generation superseding.
- Circuit breaker tripping under simulated token costs.
- Delayed tool status messages (<5s vs ≥5s) and in-place message edits.

---

## 🏗️ Harness Architecture

```mermaid
graph TD
    Runner["Test Runner (tests/e2e/runner.py)"] --> Scenarios["Test Scenarios (tests/e2e/scenarios.py)"]
    Scenarios --> ProtocolClient["Synthetic Protocol Client (protocol_client.py)"]
    
    subgraph Emulation & Interception
        ProtocolClient -->|Signed HTTP POST| WebhookServer["FastAPI Ingress (/slack/events)"]
        WebhookServer --> AppPipeline["Izvor Turn Pipeline"]
        AppPipeline -->|Slack WebClient Calls| Interceptor["Hybrid Interceptor (hybrid_interceptor.py)"]
        Interceptor --> StateValidation["Assertions: Message Order, Edits, Costs, Avatars"]
    end
    
    StateValidation --> Runner
```

---

## 🧩 Core Harness Components

### 1. The Protocol Client (`protocol_client.py`)
- **File**: [`tests/e2e/protocol_client.py`](file:///tests/e2e/protocol_client.py)
- **Role**: Synthesizes authentic Slack Events API payloads (`app_mention`, `message`, `block_actions`).
- Computes valid HMAC-SHA256 signatures with timestamps, exercising the complete security verification path.

### 2. The Hybrid Interceptor (`hybrid_interceptor.py`)
- **File**: [`tests/e2e/hybrid_interceptor.py`](file:///tests/e2e/hybrid_interceptor.py)
- **Role**: Intercepts outbound calls to the Slack WebClient (`chat.postMessage`, `chat.update`, `views.publish`, etc.).
- Records every posted message, placeholder, edit, and avatar override for post-test assertions.
- Supports configurable latency injection to simulate slow or fast LLM/tool executions.

### 3. Scenario Catalog (`scenarios.py`)
- **File**: [`tests/e2e/scenarios.py`](file:///tests/e2e/scenarios.py)
- Implements **45 behavioral scenarios** (`TC-01`–`TC-45`) mapped directly to [`SLACK_BEHAVIOURAL_TEST_CASES.md`](file:///tests/e2e/SLACK_BEHAVIOURAL_TEST_CASES.md).

### 4. The Guardrail Stub (`guardrail_stub.py`)
- **File**: [`tests/e2e/guardrail_stub.py`](file:///tests/e2e/guardrail_stub.py)
- **Role**: Fail-closed guardrail stub for `--mock` E2E runs — pre-seeds the isolated LanceDB `guardrail_signatures` table with a 1-row orthogonal sentinel signature and installs deterministic unit-norm mock embeddings so both heuristic and semantic guardrail layers stay genuinely active with zero false-positive `GUARDRAIL_DEGRADED_OPEN` alerts.

### 5. The Workspace Adapter (`workspace_adapter.py`)
- **File**: [`tests/e2e/workspace_adapter.py`](file:///tests/e2e/workspace_adapter.py)
- **Role**: In-memory workspace adapter isolating `local_tools` file operations (`agents_resources/`) inside the temporary E2E environment.

### 6. E2E Fixtures & CLI Flags (`conftest.py`)
- **File**: [`tests/e2e/conftest.py`](file:///tests/e2e/conftest.py)
- **Role**: Pytest fixtures and CLI parser flags (`--mock`/`--offline`, `--hybrid-mocked-llm`) plus the fail-closed unmocked-LLM guard wiring shared with `tests/conftest.py`.

---

## 🏃 Running E2E Harness Tests

The harness implements **45 behavioral scenarios** (`TC-01`–`TC-45`). Execute the full suite using `pytest`:

```bash
cmd /c .venv\Scripts\python.exe -u -m pytest tests/e2e/test_e2e_suite.py -v
```

Or run the standalone scenario runner — **live LLMs are the default** (real provider calls incur token cost; pass `--mock` for zero-cost offline simulation):

```bash
# Offline in-memory simulation (no real Slack or LLM APIs)
cmd /c .venv\Scripts\python.exe -u -m tests.e2e.runner --mock

# Single scenario with live LLMs (in-memory Slack bus)
cmd /c .venv\Scripts\python.exe -u -m tests.e2e.runner --case TC-01

# Hybrid mode: mocked LLMs with live Slack dispatch
cmd /c .venv\Scripts\python.exe -u -m tests.e2e.runner --hybrid-mocked-llm --live-slack

# Live Slack + live LLMs (uses SLACK_TEST_CHANNEL_ID from .env, or pass --channel <ID>)
cmd /c .venv\Scripts\python.exe -u -m tests.e2e.runner --live-slack --channel C0123456789 --pacing 1.0
```

Standalone runner flags (`tests/e2e/runner.py`): `--case <TC-ID>` (single scenario), `--mock`/`--offline` (offline simulation), `--hybrid-mocked-llm` (mocked LLMs with live Slack), `--live-slack`/`--no-live-slack` (live Slack dispatch toggle), `--channel <ID>` (target channel, defaults to `SLACK_TEST_CHANNEL_ID`), `--pacing <seconds>` (delay between Slack posts; default `1.0s` live / `0.0s` offline), `--no-live-llm` (disable live LLM fallback for system agents), and `--run-num`/`--run-id` (testing-round prefix).

### Live-LLM Spend Isolation (`test_spend_ledger`)
When running full live-LLM E2E scenarios (`allow_all_live_llm` without `--mock` or `--hybrid-mocked-llm`), [`tests/e2e/runner.py`](file:///tests/e2e/runner.py) snapshots the initial `spend_ledger` high-water mark (`initial_spend_id`) before scenario execution and calls `sync_spend_ledger_to_test_ledger(..., source="e2e", min_id=initial_spend_id)` in teardown. This copies newly incurred live token/USD rows into the canonical DB's `test_spend_ledger` table so E2E spending is visible under **Testing (E2E & Evals)** in `/usage` and inside brackets (`Production (Prod + Test) / Cap`) in Slack App Home without affecting production circuit breakers. When the harness runs **under `pytest`** (`PYTEST_CURRENT_TEST` set), E2E/Eval suites write spend to an isolated temporary `test_spend_target_db` instead and never sync into the canonical `data/izvor.db`; standalone CLI runs continue syncing to the canonical `test_spend_ledger`. Additionally, live (non-mock) E2E runs use the **real** embedding service and real `guardrail_signatures.lance` LanceDB table (copied into the isolated environment) rather than deterministic mock embeddings, so live scenarios exercise real semantic guardrails.

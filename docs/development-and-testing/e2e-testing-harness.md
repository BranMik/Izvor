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
- Implements comprehensive test suites mapped directly to [`SLACK_BEHAVIOURAL_TEST_CASES.md`](file:///tests/e2e/SLACK_BEHAVIOURAL_TEST_CASES.md).

---

## 🏃 Running E2E Harness Tests

Execute the full behavioral harness suite using `pytest`:

```bash
pytest tests/e2e/test_e2e_suite.py -v
```

Or run the standalone scenario runner script:

```bash
python -m tests.e2e.runner --all
```

### Live-LLM Spend Isolation (`test_spend_ledger`)
When running full live-LLM E2E scenarios (`allow_all_live_llm` without `--mock` or `--hybrid-mocked-llm`), [`tests/e2e/runner.py`](file:///tests/e2e/runner.py) snapshots the initial `spend_ledger` high-water mark (`initial_spend_id`) before scenario execution and calls `sync_spend_ledger_to_test_ledger(..., source="e2e", min_id=initial_spend_id)` in teardown. This copies newly incurred live token/USD rows into the canonical DB's `test_spend_ledger` table so E2E spending is visible under **Testing (E2E & Evals)** in `/usage` and inside brackets (`Production (Prod + Test) / Cap`) in Slack App Home without affecting production circuit breakers. When the harness runs **under `pytest`** (`PYTEST_CURRENT_TEST` set), E2E/Eval suites write spend to an isolated temporary `test_spend_target_db` instead and never sync into the canonical `data/izvor.db`; standalone CLI runs continue syncing to the canonical `test_spend_ledger`. Additionally, live (non-mock) E2E runs use the **real** embedding service and real `guardrail_signatures.lance` LanceDB table (copied into the isolated environment) rather than deterministic mock embeddings, so live scenarios exercise real semantic guardrails.

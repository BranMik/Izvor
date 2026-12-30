# Test Suite & Quality Assurance

This document details the test suites, testing practices, and quality assurance mechanisms for **Izvor** located in [`tests/`](file:///tests).

---

## 🧪 Test Suite Overview

Izvor organizes its tests into a clean, 4-tier hierarchy:
1. **Unit Tests** ([`tests/unit/`](file:///tests/unit)): Fast, isolated component test files verifying models, parsers, policies, security sanitizers, pricing logic, eval framework schemas/scorers, and architectural rules.
2. **Integration Tests** ([`tests/integration/`](file:///tests/integration)): Multi-component test files verifying SQLite engines, Turn Pipeline lifecycle, Slack interactivity endpoints, RAG Vector DB, HITL checkpoints, and multi-agent loops.
3. **E2E Behavioral Simulation Harness** ([`tests/e2e/`](file:///tests/e2e)): 45 comprehensive Slack event, WebClient interception, and dialectical scenario simulations (`TC-01`–`TC-45`, **10** harness modules, executed explicitly via `test_e2e_suite.py` or `tests.e2e.runner`).
4. **Live AI Evaluation & Rating Suite** ([`tests/evals/`](file:///tests/evals)): Live-LLM & live-embedding quality ratings (1–5 LLM-as-judge rubrics, InternalRevisor precision/recall/F1, RAG Recall@K/MRR/scope isolation, and Guardrail holdout metrics) with cost budget circuit breakers and baseline diffing. See the [AI Evaluation & Rating Suite Guide](eval-suite.md).

```
tests/
├── conftest.py                                # Global test fixtures, path isolation & stub registries
├── unit/                                      # Tier 1: Fast isolated unit tests & static checkers
│   ├── test_admin_auth.py                     # HTTP Basic Auth & timing attack defense
│   ├── test_agent_settings_ssot.py            # Settings manager, atomic writes & backups
│   ├── test_architecture_layers.py            # AST 5-tier DAG & lateral boundary guard (core, config_store, nlp, pipeline, services, orchestration, adapters, api)
│   ├── test_async_llm_enforcement.py          # Enforces async acompletion/aembedding across runtime
│   ├── test_audit_logger.py                   # Cryptographic hash chaining, HMAC keyring rotation, SQLite anchors & tail truncation
│   ├── test_code_hygiene.py                   # Code hygiene, README/docs markdown link verification, version-sync & brand guards
│   ├── test_directive_slash_parser.py         # Regex directive extraction & slash commands
│   ├── test_document_parser.py                # PDF, text & markdown parsing (code-fence-aware)
│   ├── test_intent_extractor.py               # Unified pre-flight NLP directive & language detection
│   ├── test_pricing_service.py                # Token cost lookup, price bounds & fail-expensive fallback
│   ├── test_rate_limiter.py                   # Token bucket / rate limiter tests
│   └── ...                                    # (85 unit test files total)
├── integration/                               # Tier 2: Multi-component & lifecycle integration tests
│   ├── test_db_migrations.py                  # SQLite PRAGMA user_version numbered MIGRATIONS tests
│   ├── test_discussion_loop.py                # DiscussionLoop multi-turn routing & continuation tests
│   ├── test_domain_state_stores.py            # SQLite discussion & context domain stores
│   ├── test_fast_forward_convergence.py       # Convergence threshold & Challenger/Arbitrator fast-forward
│   ├── test_hitl_checkpoint_resume.py         # Durable TurnCheckpoint pause/resume & atomic HITL transitions
│   ├── test_integration.py                    # Multi-agent turn integration tests
│   ├── test_local_tools.py                    # Local tool sandbox & directory traversal guards
│   ├── test_local_tools_security.py           # Windows device names, ADS blocking & max_write_bytes cap
│   ├── test_phase4_control_plane_and_dialectic.py # control_plane tools & Arbitrator verdict gate
│   ├── test_phase5_parallel_dialectic.py      # Parallel Dialectic (scatter_gather) & anchor isolation
│   ├── test_rag.py                            # LanceDB vector search & retrieval tests
│   ├── test_slack_client.py                   # Modular Slack WebClient wrapper tests
│   ├── test_slack_interactivity.py            # ActionSpec whole-payload pre-authorization & actions
│   ├── test_sqlite_engine.py                  # SQLite WAL mode, pragmas & concurrent transactions
│   ├── test_turn_pipeline_di.py               # 5-stage pipeline dependency injection isolation
│   ├── test_turn_pipeline_hooks.py            # PipelineDeps hooks & telemetry trace recording
│   ├── test_web_tools_security.py             # PinnedIPTransport DNS rebinding, IPv6/NAT64 & fetch cap
│   └── ...                                    # (46 integration test files total)
└── e2e/                                       # Tier 3: Synthetic Slack event & behavioral harness
    ├── conftest.py                            # E2E CLI parser flags (--mock, --hybrid-mocked-llm)
    ├── guardrail_stub.py                      # Fail-closed guardrail stub for --mock E2E runs
    ├── hybrid_interceptor.py                  # Intercepts outbound WebClient calls & records assertions
    ├── protocol_client.py                     # Synthesizes authentic HMAC-signed Slack Events API POSTs
    ├── runner.py                              # Standalone CLI test runner
    ├── scenarios.py                           # 45 behavioral scenario specifications (TC-01–TC-45)
    ├── test_e2e_suite.py                      # Pytest runner wrapper
    ├── test_guardrail_stub.py                 # Guardrail stub unit tests
    ├── test_mock_guard.py                     # Fail-closed mock-guard enforcement tests
    ├── workspace_adapter.py                   # In-memory workspace adapter
    └── SLACK_BEHAVIOURAL_TEST_CASES.md        # Comprehensive scenario specifications
└── evals/                                     # Tier 4: Live AI evaluation & rating suite
    ├── conftest.py                            # Unlocks live LLM/embedding calls under pytest
    ├── datasets/                              # Curated JSONL golden benchmarks (debate, revisor, rag, guardrail)
    ├── isolation.py                           # Temporary path/DB/LanceDB isolation context manager
    ├── models.py                              # Pydantic evaluation reports, RubricJudgment & SpendTracker
    ├── reporting.py                           # JSON/Markdown reports & baseline regression diffing
    ├── runner.py                              # CLI orchestrator (`python -m tests.evals.runner`)
    ├── scorers.py                             # Classification, retrieval & async LLM-as-judge scorers
    ├── suites/                                # Modular suite runners (debate, revisor, rag, guardrail)
    └── test_evals_suite.py                    # Pytest integration wrapper
```

---

## 🏃 Running the Tests

### 1. Default Regression Suite (Unit & Integration)
By default, running `pytest` automatically executes all tests in `tests/unit/` and `tests/integration/`, while cleanly bypassing `tests/e2e/` and `tests/evals/`:

```bash
# Parallel execution with pytest-xdist (recommended; ~2m20s on Windows 8-core)
cmd /c .venv\Scripts\python.exe -u -m pytest -n auto --dist loadscope

# Balanced 4-worker parallel run (~2m36s on Windows 8-core)
cmd /c .venv\Scripts\python.exe -u -m pytest -n 4 --dist loadscope

# Sequential execution
cmd /c .venv\Scripts\python.exe -u -m pytest
```

Direct `pytest` invocations choose `-n` explicitly as above. In contrast, [`scripts/ci_checks.py`](file:///scripts/ci_checks.py) (and therefore GitHub Actions CI and the [`.githooks/pre-push`](file:///.githooks/pre-push) hook, which delegate to it) size the xdist worker count **memory-aware on Linux/WSL2** via `resolve_pytest_workers()` reading `/proc/meminfo`: **<6 GiB → `-n 2`**, **6–10 GiB → `-n 4`**, **≥10 GiB or non-Linux → `-n auto`** — preventing OOM kills on memory-constrained hosts (e.g. a 3.7 GiB WSL2 VM) where 8 workers would load spaCy/Presidio/LanceDB/pyarrow simultaneously. Override with `scripts/ci_checks.py --stage all --pytest-workers <N|auto>` (or the `IZVOR_PYTEST_WORKERS` env var), skip the dependency audit with `--skip-audit` (same as `SKIP_PIP_AUDIT=1`), and override the pre-push hook's sizing per push with `IZVOR_PYTEST_WORKERS=<N|auto> git push`.

### 1.1 Static Linting, Type Checking, Lockfile & Vulnerability Audit (CI Gates)
GitHub Actions CI ([`.github/workflows/ci.yml`](file:///.github/workflows/ci.yml)) runs the full quality gate suite on pushes to `main` and `dev` and on pull requests targeting `main`. Every gate is defined exactly once in the canonical runner [`scripts/ci_checks.py`](file:///scripts/ci_checks.py), which each CI job delegates to — run the same stages locally with:

```bash
# All stages (lint + audit + test) in one go — exactly what CI jobs and the pre-push hook run
cmd /c .venv\Scripts\python.exe scripts/ci_checks.py --stage all

# Individual stages
cmd /c .venv\Scripts\python.exe scripts/ci_checks.py --stage lint
cmd /c .venv\Scripts\python.exe scripts/ci_checks.py --stage audit
cmd /c .venv\Scripts\python.exe scripts/ci_checks.py --stage test
```

The individual gates executed by those stages are:

```bash
cmd /c .venv\Scripts\python.exe -m ruff check .
cmd /c .venv\Scripts\python.exe -m mypy engine
cmd /c .venv\Scripts\python.exe -m pip_audit
cmd /c uv lock --check
```

The `mypy engine` gate enforces top-level `strict = true` across the full engine package; the only `follow_imports = "skip"` override is scoped to `litellm`.

[`scripts/ci_checks.py`](file:///scripts/ci_checks.py) prints the active Python version before running any stage and, on step failure, replays the last 80 lines of the failing step's output to `stderr` so IDE Git Sync surfaces failing pytest tracebacks.

The same stages also run locally on every `git push` via the tracked clean-Linux pre-push hook [`.githooks/pre-push`](file:///.githooks/pre-push), which rejects direct pushes to `refs/heads/main` fail-fast before any CI runs (activate once per clone with `git config --local core.hooksPath .githooks`). Direct local commits on `main` are blocked by the tracked [`.githooks/pre-commit`](file:///.githooks/pre-commit) hook (bypass once with `git commit --no-verify`). The hook verifies each pushed **branch** commit (`refs/heads/*`) with `scripts/ci_checks.py --stage all` inside a clean Linux checkout of that commit — on Windows via WSL2 Ubuntu (`wsl.exe -d "${IZVOR_WSL_DISTRO:-Ubuntu}"`), on native Linux/macOS directly — matching the `ubuntu-latest` environment of `.github/workflows/ci.yml` exactly, free of git-ignored state files, `.env`, and uncommitted edits. Tag refs (`refs/tags/*`) are skipped for parity with `.github/workflows/ci.yml` (which never triggers on tag pushes), so `push.followTags = true` and `git push --tags` verify pushed branch commits only; the fail-fast `refs/heads/main` guard still fires first, including for tag-to-`main` pushes. Bypass once with `git push --no-verify`; skip the dependency audit with `SKIP_PIP_AUDIT=1 git push`.

### 2. Running E2E Behavioral Simulation Suite
The behavioral harness (45 scenarios, `TC-01`–`TC-45`) can be executed deliberately via pytest or the standalone runner. The standalone runner executes with **live LLMs by default** (pass `--mock` for zero-cost offline simulation):

```bash
# Via pytest:
cmd /c .venv\Scripts\python.exe -u -m pytest tests/e2e/test_e2e_suite.py -v

# Via CLI runner (live LLMs by default):
cmd /c .venv\Scripts\python.exe -u -m tests.e2e.runner --case TC-01

# Offline in-memory simulation (no real Slack or LLM APIs):
cmd /c .venv\Scripts\python.exe -u -m tests.e2e.runner --mock

# Live Slack dispatch (uses SLACK_TEST_CHANNEL_ID from .env, or pass --channel <ID>):
cmd /c .venv\Scripts\python.exe -u -m tests.e2e.runner --live-slack --channel C0123456789 --pacing 1.0

# Hybrid mode (mocked LLMs with live Slack):
cmd /c .venv\Scripts\python.exe -u -m tests.e2e.runner --hybrid-mocked-llm --live-slack
```

### 3. Running Live AI Evaluation & Rating Suite
The live evaluation suite measures graded debate quality (1–5 LLM-as-judge), InternalRevisor precision/recall/F1, RAG Recall@K/MRR/scope isolation, and Guardrail holdout accuracy against real models. By default it loads your active `config/settings/agent_settings_custom.json` overlay in an isolated temp directory (pass `--base-settings-only` for tracked OOB defaults only) and persists full debate transcripts to `tests/evals/results/eval_<run_id>_transcripts.md` (see [AI Evaluation & Rating Suite](eval-suite.md)):

```bash
# CLI runner across all 4 suites with $1.00 spend cap and baseline snapshot
cmd /c .venv\Scripts\python.exe -u -m tests.evals.runner --suite all --max-cost-usd 1.00 --save-baseline baseline

# Targeted low-cost smoke run
cmd /c .venv\Scripts\python.exe -u -m tests.evals.runner --suite rag,guardrail --case RAG-01,GRD-01 --max-cost-usd 0.25

# Stream live debate eval turns to SLACK_TEST_CHANNEL_ID (zero extra LLM/Slack cost)
cmd /c .venv\Scripts\python.exe -u -m tests.evals.runner --suite debate --case DEB-01 --live-slack --max-cost-usd 0.30

# Evaluate strictly against base agent_settings.json defaults and compare against baseline
cmd /c .venv\Scripts\python.exe -u -m tests.evals.runner --suite all --base-settings-only --compare-baseline baseline --regression-tolerance 0.05 --fail-on-regression

# Via pytest:
cmd /c .venv\Scripts\python.exe -u -m pytest tests/evals/test_evals_suite.py -v
```

### 4. Run Specific Subsystems
```bash
# Run security, tool sandboxing & authentication tests
cmd /c .venv\Scripts\python.exe -u -m pytest tests/unit/test_admin_auth.py tests/integration/test_web_tools_security.py tests/integration/test_local_tools_security.py tests/integration/test_slack_interactivity.py

# Run SQLite migrations, transaction safety & retention tests
cmd /c .venv\Scripts\python.exe -u -m pytest tests/integration/test_db_migrations.py tests/integration/test_sqlite_engine.py tests/unit/test_retention_service.py

# Run orchestration, DiscussionLoop, checkpoints & dialectic tests
cmd /c .venv\Scripts\python.exe -u -m pytest tests/integration/test_discussion_loop.py tests/integration/test_hitl_checkpoint_resume.py tests/integration/test_phase4_control_plane_and_dialectic.py tests/integration/test_phase5_parallel_dialectic.py

# Run pricing & spend governance tests
cmd /c .venv\Scripts\python.exe -u -m pytest tests/unit/test_pricing_service.py tests/unit/test_spend_governance.py tests/integration/test_router_circuit_breaker.py

# Run code hygiene & architecture layer checks
cmd /c .venv\Scripts\python.exe -u -m pytest tests/unit/test_code_hygiene.py tests/unit/test_architecture_layers.py
```

---

## 🛡️ Testing Conventions & Principles

1. **Deterministic Mocking, Fail-Closed LLM Guard & `InMemoryWorkspaceAdapter`**: Real LLM API calls and Slack HTTP calls must never be executed in standard unit/integration tests. [`tests/conftest.py`](file:///tests/conftest.py) enforces both a fail-closed `_UnmockedSlackClientGuard` and `guard_unmocked_llm_calls_for_tests` (via `configure_default_llm_guard` in [`llm_utils.py`](file:///engine/core/llm_utils.py)), failing any test that triggers an unmocked `litellm.acompletion` or `litellm.aembedding` call even behind `try/except` fallbacks. The fail-closed LLM guard scope is shared via [`tests/_llm_guard_helper.py`](file:///tests/_llm_guard_helper.py), wired into both [`tests/conftest.py`](file:///tests/conftest.py) and [`tests/e2e/conftest.py`](file:///tests/e2e/conftest.py) so `--mock` E2E runs remain fail-closed. The `pytest_runtest_call` hookwrapper in both conftest files surfaces any recorded unmocked LLM guard hits after the call phase as a clean call-phase `FAILED` (when the test body swallowed the `RuntimeError` behind `try/except`) or as a report section (when the test already failed), clearing the stash to prevent duplicate teardown errors. Live eval runs execute inside `eval_isolation()` ([`tests/evals/isolation.py`](file:///tests/evals/isolation.py)), whose try/finally teardown restores the exact pre-entry `env_provider`, `embeddings_fn`, and `default_llm_guard` on every exit path. Its `make_mock_acompletion()` helper automatically intercepts system-agent prompts (`Language_Detector`, `Intent_Extractor`, `InternalRevisor`, and `Discussion_Scribe_Live` / `Discussion_Scribe_Conclusion`), and router/orchestration integration suites stub `trigger_thread_notes_update` in autouse fixtures to prevent background Scribe races. Use [`InMemoryWorkspaceAdapter`](file:///engine/adapters/slack/workspace_adapter.py), [`PipelineDeps`](file:///engine/orchestration/protocols.py), `configure_llm_completion_fn(...)`, `configure_intent_extractor(...)` (e.g. `noop_intent_extractor`), and `conftest.py` stubs.
2. **Scoped Presidio NER (`@pytest.mark.presidio`)**: Heavy spaCy/Presidio NER initialization (`en_core_web_md`) is disabled by default on the global `pii_masker` singleton during unit/integration tests (running deterministic regex scrubbing in `<0.1ms`). Tests exercising real Presidio NER on the singleton must be marked `@pytest.mark.presidio`.
3. **Generation Divergence Tests**: Concurrency tests must verify that incrementing thread generation aborts ongoing background tasks without dangling coroutines.
4. **Clean Fixture Teardown**: Async tests using `ThreadStateManager`, `TurnTraceRecorder`, or SQLite connections must cleanly close background worker coroutines and reset database connections upon teardown.
5. **Hygiene & Layer Asserts**: All source and documentation files must conform to [`test_code_hygiene.py`](file:///tests/unit/test_code_hygiene.py) and [`test_architecture_layers.py`](file:///tests/unit/test_architecture_layers.py), preventing debug print statements, broken markdown file links, legacy brand strings, and upward layer imports. `test_code_hygiene.py` additionally enforces config-to-backup/docs model sync (`test_model_configs_backups_and_docs_synced`), keeping `config/settings/agent_settings.json`, its backups, and README/docs model references consistent with the active model provider catalog, plus version-reference sync with the `pyproject.toml` SSOT.

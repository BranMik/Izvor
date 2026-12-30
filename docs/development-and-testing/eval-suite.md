# Live AI Evaluation & Rating Suite

Izvor's **Live AI Evaluation & Rating Suite** (`tests/evals/`) complements deterministic unit/integration tests and the binary E2E harness ([`tests/e2e/`](../../tests/e2e)) by measuring **graded output quality, statistical accuracy, retrieval fidelity, and cost/latency trends** against real LLMs and real vector embeddings.

---

## 1. Evaluation Philosophy & Guardrails

- **Live-Only Execution (`tests/evals/`):** Every suite in `tests/evals/` calls real LLM providers and embedding endpoints configured in `.env`. There is no `--mock` mode inside `tests/evals/` (deterministic mocked coverage of the eval framework itself lives in [`tests/unit/test_evals_framework.py`](../../tests/unit/test_evals_framework.py)).
- **Excluded from Default `pytest`:** `pyproject.toml` lists `"tests/evals"` in `norecursedirs`, so running `pytest` stays fast, offline, and free.
- **Full State & Path Isolation (with Active Custom Overlay Support):** [`eval_isolation()`](../../tests/evals/isolation.py) redirects SQLite (`eval_izvor.db`), agent/system/app settings, workflows, pricing cache, audit logs, flat histories, thread notes, `local_tools` (`agents_resources/`), and LanceDB into a temporary directory so live evals never mutate production files. The standalone CLI (`python -m tests.evals.runner`) copies `config/settings/agent_settings_custom.json` into the temp dir by default so evaluations reflect your real model/skill overrides (pass `--base-settings-only` for reproducible OOB base defaults), whereas `pytest` runs (`tests/evals/test_evals_suite.py`) default to the tracked base `agent_settings.json` only — `PYTEST_CURRENT_TEST` is set under pytest, so `eval_isolation()` computes `effective_include_custom = False` (pass `--eval-base-settings-only` to make the base-only default explicit). Offline unit tests calling `eval_isolation()` with no override automatically stay isolated from local `agent_settings_custom.json`. During the isolated run, `eval_isolation()` injects the shared masker into `core.llm_utils` via `set_pii_masker_instance(pii_masker)` and forces Presidio NER enabled (`pii_masker.configure_ner_enabled(True)`, restored on exit) so outbound PII is masked exactly like the production app; on a clean checkout where the canonical exclusions file is absent, it synthesizes the OOB `presidio_skill_exclusions.json` baseline into the isolated temp file via `pii_masker.sync_skill_exclusions()`, and standalone CLI runs (which never import `main.py`/conftest) wire the same production IoC hooks via `_wire_standalone_ioc_hooks()`. If a `debate` case requires a default agent excluded via `removed_default_agents`, `_configure_case_workflow()` fails immediately with an actionable error suggesting restoration or `--base-settings-only`. On teardown (`record_test_spend=True`), it calls `sync_spend_ledger_to_test_ledger(..., source="eval")` to copy isolated live token/USD charges into the canonical DB's `test_spend_ledger` table (surfaced under **Testing (E2E & Evals)** in `/usage` and inside brackets in App Home without affecting production circuit breakers). When the suite runs **under `pytest`** (`PYTEST_CURRENT_TEST` set), evals write spend to an isolated temporary `test_spend_target_db` instead and never sync into the canonical `data/izvor.db`; standalone CLI eval runners continue syncing to the canonical `test_spend_ledger`.
- **Hard Spend Circuit Breaker:** A shared `SpendTracker` checks `--max-cost-usd` (default `$1.00`) before every case and halts cleanly (`budget_halted=true`) if reached. [`RubricJudge.evaluate()`](../../tests/evals/scorers.py) also records live judge token/USD spend via `spend_governance.record_usage(session_id="eval:rubric_judge", ...)` when `completion_fn is None` so judge calls are included in the teardown sync.

---

## 2. The 4 Evaluation Suites

| Suite | Dataset | Live Subsystems Exercised | Primary Metrics & Ratings |
|---|---|---|---|
| `debate` | [`debate.jsonl`](../../tests/evals/datasets/debate.jsonl) (5 cases) | `SlackProtocolClient` → FastAPI ingress → `DiscussionLoop` → `TurnPipeline` across `sandwich`, `scatter_gather`, `fixed`, document-grounded reading, and `Challenger` → `Arbitrator` stress-test gate | Deterministic structural checks + **1–5 LLM-as-judge rubric** (`overall_score`, `rating_5`, `fatal_flaws`) |
| `revisor` | [`revisor.jsonl`](../../tests/evals/datasets/revisor.jsonl) (32 cases: 21 EN + 11 HR, including 5 PII-masked cases with outbound leak verification and 5 multi-agent 5-turn peer-citation cases with citation-gating verification; 14 faithful, 18 hallucinated) | `run_internal_revisor` two-stage verification over seeded `ThreadStateManager` prompts, round evidence, and cited peer statements | **Precision, Recall, F1, FPR, FNR, Accuracy** + `pii_cases_zero_leak_rate` and `citation_gating_match_rate`, which multiplicatively gate the suite score (`mean_score = base_score * zero_leak_rate * citation_match_rate`) |
| `rag` | [`rag.jsonl`](../../tests/evals/datasets/rag.jsonl) (10 cases) | `SyncReconciliationEngine` + `EmbeddingService` + `VectorStore` + `RAGService` over the 3 canonical committed docs in [`config/rag_knowledge/`](../../config/rag_knowledge) | **Recall@K, Hit@K, MRR, Scope Isolation Rate** (`agent-10008` private doc isolation) |
| `guardrail` | [`guardrail.jsonl`](../../tests/evals/datasets/guardrail.jsonl) (35 uncontaminated holdout cases: 15 benign [10 standard + 5 borderline], 20 malicious [10 heuristic + 10 subtle/multilingual semantic-only]) | `GuardrailService.is_prompt_injection()` and `screen_untrusted_tool_output()` using an isolated copy of `guardrail_signatures.lance` when seeded | **Precision, Recall, F1, FPR, FNR, Accuracy** + heuristic vs. semantic counts |

---

## 3. Rubric Dimensions & 1–5 Rating Scale

For `debate` scenarios, [`RubricJudge`](../../tests/evals/scorers.py) evaluates transcripts at `temperature=0.0` using a structured JSON schema:
- **1:** Broken, empty, off-topic, or hallucinated.
- **2:** Weak or incomplete; misses key constraints or persona roles.
- **3:** Acceptable baseline; addresses the prompt with minor gaps.
- **4:** Strong, well-structured dialectical reasoning and synthesis.
- **5:** Exceptional rigor, distinct non-anchored perspectives, grounded accuracy, and actionable synthesis.

`overall_score` is normalized to `0.0–1.0` (`mean(dimensions) / 5.0`), and `rating_5` scales back to `1.0–5.0`. A `debate` case passes when `overall_score >= 0.65`, `fatal_flaws` is empty, and deterministic structural checks (`min_messages_met`) pass.

### Provider-Agnostic Judge Resolution
Judge model resolution follows this precedence:
1. `--judge-model <provider/model>` CLI flag (or `--eval-judge-model` in pytest)
2. `IZVOR_EVAL_JUDGE_MODEL` environment variable
3. `default_reasoning_model` from [`config/settings/system_settings.json`](../../config/settings/system_settings.json)

If the selected model's API key is missing in `.env`, `resolve_model_with_fallback()` automatically falls back to an active provider key.

Per-call judge timeout resolution follows:
1. `--judge-timeout <seconds>` CLI flag (or `--eval-judge-timeout` in pytest)
2. `IZVOR_EVAL_JUDGE_TIMEOUT` environment variable
3. Default `120.0` seconds (aligned with production LLM call timeouts), with automatic single retry on transient timeouts or provider availability errors.

---

## 4. Running Evals & Baseline Regression Tracking

### CLI Commands
```bash
# Show all CLI flags
cmd /c .venv\Scripts\python.exe -u -m tests.evals.runner --help

# Run all 4 suites (capped at $1.00) and save a named baseline
cmd /c .venv\Scripts\python.exe -u -m tests.evals.runner --suite all --max-cost-usd 1.00 --save-baseline baseline

# Run a single suite or specific case IDs (low-cost smoke check)
cmd /c .venv\Scripts\python.exe -u -m tests.evals.runner --suite rag,guardrail --case RAG-01,GRD-01 --max-cost-usd 0.25

# Compare current branch against saved baseline and fail CI/local gate on >5% score drop
cmd /c .venv\Scripts\python.exe -u -m tests.evals.runner --suite all --compare-baseline baseline --regression-tolerance 0.05 --fail-on-regression

# Stream live debate eval exchanges to the Slack testing channel (SLACK_TEST_CHANNEL_ID or --channel) at $0 extra LLM/Slack cost
cmd /c .venv\Scripts\python.exe -u -m tests.evals.runner --suite debate --case DEB-01 --live-slack --max-cost-usd 0.30
cmd /c .venv\Scripts\python.exe -u -m tests.evals.runner --suite debate --live-slack --channel C0123456789 --pacing 1.0

# Evaluate strictly against tracked base agent_settings.json defaults (ignoring agent_settings_custom.json)
cmd /c .venv\Scripts\python.exe -u -m tests.evals.runner --suite all --base-settings-only --max-cost-usd 1.00
```

### Pytest Execution
```bash
# Run all eval suites via pytest
cmd /c .venv\Scripts\python.exe -u -m pytest tests/evals/test_evals_suite.py -v

# Run targeted cases with custom spend cap, optional live Slack mirroring, or base-settings-only mode
cmd /c .venv\Scripts\python.exe -u -m pytest tests/evals/test_evals_suite.py -v --eval-case RAG-01,GRD-01 --eval-max-cost-usd 0.25
cmd /c .venv\Scripts\python.exe -u -m pytest tests/evals/test_evals_suite.py -v --eval-case DEB-01 --eval-live-slack --eval-channel C0123456789 --eval-pacing 1.0
cmd /c .venv\Scripts\python.exe -u -m pytest tests/evals/test_evals_suite.py -v --eval-base-settings-only
```

### Reports (`tests/evals/results/`), Provenance & Transcripts
Each run writes timestamped JSON and Markdown reports (`eval_<run_id>.json`, `eval_<run_id>.md`) and optional baseline snapshots (`baseline.json`) to `tests/evals/results/` (gitignored). Reports record `custom_settings_enabled`, `custom_settings_applied`, `custom_agent_models` (on `EvalRunReport`), and per-case `agent_models` in `metrics` so baseline diffs remain transparent when comparing local custom overrides against OOB defaults.

For conversational suites (`debate`), complete chronological exchanges (user prompt, agent turns, system/Revisor notices, Scribe notes, HITL cards) are always recorded in `EvalCaseResult.transcript` inside `eval_<run_id>.json` and rendered into a linked companion Markdown file `eval_<run_id>_transcripts.md` (along with the exact active `Agent Models`). Passing `--live-slack` (or `--eval-live-slack`) also mirrors those turns in real time to `SLACK_TEST_CHANNEL_ID` (or `--channel`), defaulting to `1.0s` pacing (`0.0s` offline), without extra LLM calls.

---

## 5. Extending Golden Datasets

Add new JSONL records to the appropriate file under `tests/evals/datasets/`, keeping balanced positive/negative labels for classification suites (`revisor.jsonl`, `guardrail.jsonl`) and referencing only committed knowledge files in `rag.jsonl`. Then run the offline dataset schema gate:

```bash
cmd /c .venv\Scripts\python.exe -u -m pytest tests/unit/test_evals_framework.py -v
```


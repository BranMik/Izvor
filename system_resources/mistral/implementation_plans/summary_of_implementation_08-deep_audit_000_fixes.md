# Summary of Implementation — implementation_plan_235-deep_audit_000_fixes.md

Branch: `deep_audit_000` (base `19f789f`). Fixes the 25 unique findings (DEEP-304 = dup of DEEP-205)
from `system_resources/mistral/deep-audit_000.md`. Full regression: **1179 passed, 0 failed** (5m24s).

## Commits

| Commit | Phase | Tickets |
|---|---|---|
| `40670dd` | 0 — test infra | DA-401/402/403/404: DI-only test hygiene (AST rule vs private-attr assignment), `tsm.reset_all()`, real guardrail vectors + slow concurrency suite |
| `3948d2e` | 1a — persistence | DA-203 (DB-backed retry store, migrations 9), DA-210 (`claimed_at` migration 10 + stale-RESUMING recovery in lifespan), DA-202 (atomic claim+mark_resumed) |
| `3267879` | 1b — HITL/branches | DA-201 (claim checkpoint before tool exec + compensation audit), DA-204 (branch-local `branch_remaining`), DA-209 (budget gate on resume) |
| `5483dae` | 2 — accounting/audit | DA-301 (attempted-call markers, fallback spend accounting), DA-303 (audit-log file-size anchors + quarantine), DA-308 (redacted HITL/GDPR audit args) |
| `850a012` | 3 — security | DA-302 (loud fail-open guardrail per decision §11), DA-305 (injective MCP tool names), DA-306 (SSRF-pinned MCP URLs), DA-309 (503-and-retry dedup per decision §11) |
| `3802124` | 4 — DB robustness | DA-206 (off-loop serialized writer thread + `run_db_write`), DA-207 (tombstones, no orphaned thread_context), DA-208 (BaseException rollback), DA-205 (RAG manifest consistency healing) |
| `b594c49` | 5 — error shapes | DA-405 (RuntimeError/MCPError never retried), DA-406 (llm_utils settings fallback via `configure_llm_settings_file` + conftest guard), DA-407 (real litellm exception parametrization), DA-307 (CancelledError re-raise) |
| `c312819` | regression fixes | core.registry attempted-call hook (layer DAG), guardrail fixture unconditional install, tf07 `claim_held` mock |

## User decisions implemented (§11)

- **DA-302:** `guardrail_fail_mode` stays `"open"`, but degradation is loud: CRITICAL audit + Slack notice + `consume_last_evaluation_failure()` API.
- **DA-309:** dedup DB error → HTTP 503 so Slack retries; in-memory fallback removed entirely.

## New test files

`tests/integration/test_persistence_restart.py`, `test_hitl_claim_first_resume_gates.py`,
`test_phase2_accounting_audit.py`, `test_phase3_security_hardening.py`, `test_phase4_db_robustness.py`,
`tests/unit/test_phase5_error_shapes.py` (+ DA-405 tests in `test_mcp_client_integration.py`,
DA-407 parameterization in `test_intent_extractor.py` / `test_language_detector.py`).

## Notes

- No backward-compat shims (LOCAL CODE mode); all affected tests refactored in the same commits.
- No `monkeypatch.setattr` on module constants/singletons — DI `configure_*`/`reset_*` only.
- Nothing pushed; all commits local and signed (`-S`).

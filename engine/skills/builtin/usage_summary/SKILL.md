---
name: usage_summary
display_name: Usage Expense Summary
description: Summarize workspace token consumption and estimated USD expenses for the current day, week, and/or month (with optional per-model breakdown).
scope: orchestrator
triggers:
  slash:
    - /usage
    - /usage_summary
    - /usage-summary
    - /spend
  arg_type: token_list
  allowed_tokens:
    - day
    - today
    - week
    - month
    - all
    - detailed
    - detail
    - details
  max_tokens: 2
  param_name: args
  auto_detect: false
requires_human_ITL: false
requires_admin: false
---

### USAGE EXPENSE SUMMARY
Deterministically queries the SQLite `spend_ledger` for workspace token consumption and estimated USD expenses across calendar periods in `IZVOR_TIMEZONE` (default `Europe/Zagreb`), with zero LLM calls, and halts further agent turns.

Usage:
- `/usage` — Grand totals for Today, This Week (Mon–now), and This Month (1st–now).
- `/usage day` (or `/usage today`) — Grand total for Today.
- `/usage week` — Grand total for the current calendar week.
- `/usage month` — Grand total for the current calendar month.
- `/usage [day | week | month] detailed` (or `/usage detailed`) — Includes per-model token and USD breakdown.


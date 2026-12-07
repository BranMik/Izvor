---
name: list_workflows
display_name: List Workflows
description: List available built-in and custom workflow presets with active thread override status, orchestration mode, chain summary, and optional detailed breakdown (no LLM call).
scope: orchestrator
triggers:
  slash:
    - /list_workflows
    - /list-workflows
    - /workflows
  arg_type: token_list
  allowed_tokens:
    - all
    - active
    - system
    - custom
    - detailed
    - detail
    - details
  max_tokens: 2
  param_name: args
  auto_detect: false
requires_human_ITL: false
requires_admin: false
---

### LIST WORKFLOWS
Deterministically posts the available workflow presets directly from the workflow manager (zero LLM calls) and halts further agent turns.

Usage:
- `/list_workflows` — All workflow presets (default scope: `all`).
- `/list_workflows active` — Only the currently active workflow for this thread.
- `/list_workflows system` — Built-in system workflow presets only.
- `/list_workflows custom` — Custom (implementer-owned) workflow presets only.
- Append `detailed` (or `detail`/`details`) to any scope for resolved agent chains and cleaned descriptions.

Aliases: `/list-workflows`, `/workflows`.

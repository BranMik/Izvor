---
name: create_workflow_fixed
display_name: Create Fixed Workflow
description: Create a named custom fixed-mode workflow preset from Slack, persist it, set it as the workspace-wide default, and activate it immediately without restart (admin-only, zero LLM calls).
scope: orchestrator
triggers:
  slash:
    - /create_workflow_fixed
    - /create-workflow-fixed
  arg_type: workflow_fixed_def
  param_name: workflow_def
  auto_detect: false
requires_human_ITL: false
requires_admin: true
---

### CREATE WORKFLOW FIXED
Creates a named custom `fixed`-mode workflow preset, persists it to `config/workflows/<slug>.json`, sets it as the **workspace-wide default**, and activates it immediately without restarting the server. Strictly command-only — any trailing prompt text aborts the operation (admin-only, zero LLM calls).

Usage:
- `/create_workflow_fixed <name> <Ag1> <Ag2> ...` — Create and activate a fixed-chain workflow.
- `/create-workflow-fixed <name> <Ag1> <Ag2> ...` — Alias.

Aliases: `/create-workflow-fixed`.

---
name: select_workflow
display_name: Select Thread Workflow
description: Apply a workflow preset strictly to the current Slack thread (admin-only). Never mutates workspace App Home defaults.
scope: orchestrator
triggers:
  slash:
    - /select_workflow
    - /select-workflow
    - /workflow
  arg_type: workflow_target
  param_name: workflow
  auto_detect: false
requires_human_ITL: false
requires_admin: true
---

### SELECT WORKFLOW
Applies a workflow preset strictly to the current Slack thread. This never mutates Slack App Home, agent_settings, or agent_state.json — the override persists only within this thread.

Usage:
- `/select_workflow <id|name>` — Set a thread-local workflow override and halt.
- `/select_workflow <id|name> <prompt>` — Set the override and continue the discussion inline with that workflow.
- `/select_workflow off` (aliases: `default`, `reset`, `clear`, `none`) — Clear the thread override and revert to the workspace default.

Aliases: `/select-workflow`, `/workflow`.

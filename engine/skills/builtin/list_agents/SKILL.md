---
name: list_agents
display_name: List Agents
description: List agents across thread, workflow, active, system, or all scopes with optional detailed descriptions (no LLM call).
scope: orchestrator
triggers:
  slash:
    - /list_agents
    - /list-agents
    - /agents
  arg_type: token_list
  allowed_tokens:
    - thread
    - workflow
    - active
    - system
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

### LIST AGENTS
Deterministically posts the agent roster for the requested scope directly from thread state and workspace settings (zero LLM calls) and halts further agent turns.

Usage:
- `/list_agents` — Agents who will speak in this thread (default scope: `thread`).
- `/list_agents thread` — Operational speaking order for this thread (excludes `/exclude`d agents, appends `/include`d agents).
- `/list_agents workflow` — Active workflow blueprint with all configured chain members and inline badges.
- `/list_agents active` — Debate agents currently enabled workspace-wide in App Home.
- `/list_agents system` — Internal/system agents (Challenger, Arbitrator, DiscussionScribe, InternalRevisor, PricingAgent).
- `/list_agents all` — Complete catalog of all debate agents plus system agents.
- Append `detailed` (or `detail`/`details`) to any scope for model, output mode, skills, and a 1-sentence objective extracted from the persona/system prompt file.

Aliases: `/list-agents`, `/agents`.

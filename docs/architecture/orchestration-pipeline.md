# Turn Execution Pipeline & Discussion Loop Architecture

Multi-turn deliberation in **Izvor** is coordinated by [`DiscussionLoop`](file:///engine/orchestration/discussion_loop.py) (invoked via [`orchestration/agent_router.py`](file:///engine/orchestration/agent_router.py)), while the execution of every individual agent turn is orchestrated by [`TurnPipeline`](file:///engine/orchestration/turn_pipeline.py)—a decoupled, hexagonal 5-stage pipeline with durable mid-turn checkpointing and inline quality revision.

---

## 🌊 Pipeline Stage Overview

```mermaid
graph TD
    Input([Agent Turn Request]) --> Stage1[Stage 1: Validation & Directives]
    Stage1 --> Stage2[Stage 2: Resolution & Spend Governance]
    Stage2 --> Stage3[Stage 3: Context Preparation & 3-Tier Memory]
    Stage3 --> Stage4[Stage 4: Execution, Tool Loop & Checkpointing]
    Stage4 --> Stage5[Stage 5: Post-Record, Metrics & Control Plane]
    Stage5 --> Revisor[Inline InternalRevisor Barrier]
    Revisor --> Output([Workspace Dispatch & Next Turn in DiscussionLoop])
```

The pipeline operates on a structured state container: [`TurnContext`](file:///engine/orchestration/turn_pipeline.py), which organizes state into dedicated typed sub-containers (alongside top-level routing, history, and observability fields):
- **`TurnInput` (`ctx.input`)**: Immutable turn inputs (`channel_id`, `thread_ts`, `raw_text`, `user_id`, `bot_user_id`, `icon_url`, `is_bot_trigger`, `in_memory_history`, `target_agent_override`, `isolated_branch`, `my_generation`, `start_time`).
- **`TurnControlPlane` (`ctx.control`)**: Control-plane consensus, nomination, and clarification state (`consensus_signaled`, `consensus_summary`, `nomination`, `nomination_rationale`, `clarification_requested`, `clarification_question`, `convergence_summary`).
- **`TurnOutput` (`ctx.output`)**: Execution outputs, token accounting, and dispatch artifacts (`final_text`, `total_prompt_tokens`, `total_completion_tokens`, `persisted_prompt_tokens`, `persisted_completion_tokens`, `skills_used`, `generated_tags`, `slack_res`, `is_completed`, `halted`, `waiting_hitl`, `checkpoint_id`, `revisor_warning`, `is_deterministic_missing_skill`, `fallback_from_model`).
- **Top-level session & thread state fields**: `session`, `session_id`, `actions`, `modifiers`, `attachments`, `effective_history`, `full_history`, `file_context`, `thread_language`, `shared_round_evidence`, `authorized_skills`, `turn_token_mapping`, `turn_masked_text_cache`.

Each turn transitions through five distinct stages in [`orchestration/stages/`](file:///engine/orchestration/stages/), with stage latency and status spans recorded asynchronously via [`TurnTraceRecorder`](file:///engine/services/telemetry.py):

1. **Stage 1: Validation & Directives** ([`orchestration/stages/validation.py`](file:///engine/orchestration/stages/validation.py) & [`orchestration/stages/directive_handlers.py`](file:///engine/orchestration/stages/directive_handlers.py))
2. **Stage 2: Resolution & Governance** ([`orchestration/stages/resolution.py`](file:///engine/orchestration/stages/resolution.py))
3. **Stage 3: Context Preparation** ([`orchestration/stages/context_prep.py`](file:///engine/orchestration/stages/context_prep.py))
4. **Stage 4: Execution & Tool Calling Loop** ([`orchestration/stages/execution.py`](file:///engine/orchestration/stages/execution.py), [`tool_loop_runner.py`](file:///engine/orchestration/stages/tool_loop_runner.py), [`control_plane_handler.py`](file:///engine/orchestration/stages/control_plane_handler.py), [`turn_finalizer.py`](file:///engine/orchestration/stages/turn_finalizer.py))
5. **Stage 5: Post-Record & Metrics** ([`orchestration/stages/post_record.py`](file:///engine/orchestration/stages/post_record.py))

---

## 🔍 Stage-by-Stage Breakdown

### Stage 1: Validation & Directives (`validation.py` & `directive_handlers.py`)
- **Files**: [`orchestration/stages/validation.py`](file:///engine/orchestration/stages/validation.py), [`orchestration/stages/directive_handlers.py`](file:///engine/orchestration/stages/directive_handlers.py)
- **Responsibilities**:
  1. **Thread Generation Guard**: Checks whether the turn is superseded (`ctx.is_superseded()`) by verifying if a newer user prompt incremented the generation count in [`ThreadStateManager`](file:///engine/orchestration/thread_state.py). Superseded turns abort immediately.
  2. **Prompt Injection Guardrail & Unified Pre-Flight Intent/Language Extraction**: Human-triggered turns run `guardrail_service.is_prompt_injection()` (zero-cost heuristic pre-filter + capped sliding-window LanceDB embeddings) and [`IntentExtractor`](file:///engine/nlp/intent_extractor.py) in a single pre-flight LLM pass to extract both safe natural-language directives (`auto_detect: true`) and `detected_language`. Bot-triggered turns bypass these checks at zero token cost.
  3. **Directive Parsing & Slack Admin Authorization**: Extracts bracketed/slash directives (`/rounds`, `/max_words`, `/history`, `/stop`, `/continue` (`/resume`), `/forget_thread`), validating numeric clamps (`rounds ≤ 5`, `max_words ≤ 2000`, `history ≤ 50`). Privileged directives (`/grant_skill`, `/grant_skill_for_all`, `/revoke_skill_for_all`, `/revoke_constraint`, `/forget_thread`, and disabling constraints via `=off`) are gated by `is_slack_admin(ctx.input.user_id)` and `origin == "slash"` in [`directive_handlers.py`](file:///engine/orchestration/stages/directive_handlers.py). `/forget_thread` immediately triggers channel-scoped `forget_thread(channel_id, thread_ts)` GDPR erasure and halts the turn. `/continue` (`/resume`) restores a `/stop`-ped thread from its persisted `stop_snapshot`.
  4. **File Inspection**: If files are attached in the Slack thread, queries the workspace adapter, enforces extension neutralization (`SAFE_DOWNLOAD_EXTENSIONS`), marks the agent in-flight incrementally via `mark_agent_in_flight` before slow downloads, screens attachments passively via `screen_untrusted_tool_output()` (screening spoofable `[Error` / `[No attached file` prefixes unconditionally), and prepares `ctx.thread_files`. Stage-1 automatic file-read loading uses `_is_file_read_action()` ([`pipeline/directive_parser/parser.py`](file:///engine/pipeline/directive_parser/parser.py)) to exclude `document_authoring` (`handles_files: false`) — write-only skills never trigger automatic file-read context loading.
  5. **Dynamic Exclude/Include Lists**: Manages agent exclusion and inclusion filters specified in prompt directives.

### Stage 2: Resolution & Governance (`resolution.py`)
- **File**: [`orchestration/stages/resolution.py`](file:///engine/orchestration/stages/resolution.py)
- **Responsibilities**:
  1. **Agent Configuration Lookup**: Resolves `ctx.agent_key` against active persona configurations via [`AgentSettingsManager`](file:///engine/config_store/agent_settings.py).
  2. **Nomination Fallback Loop**: If the nominated agent key is unconfigured or invalid, iterates through the candidate queue in [`ThreadStateManager`](file:///engine/orchestration/thread_state.py) to select an eligible replacement, preventing runtime `KeyError` crashes.
  3. **Spend Governance & Circuit Breakers**:
     - Enforces the global `daily_budget_usd` ceiling **unconditionally** across all turns.
     - Evaluates thread-level spend against `circuit_breaker_threshold_usd` when the per-thread circuit breaker is enabled.
     - Halts execution, saves a resumable checkpoint, and posts an interactive warning if thresholds are exceeded.
  4. **Sandwich Queue & Topology Resolution**: Manages speaker sequencing for debate and collaboration topologies, popping next eligible candidates cleanly.

### Stage 3: Context Preparation (`context_prep.py`)
- **File**: [`orchestration/stages/context_prep.py`](file:///engine/orchestration/stages/context_prep.py)
- **Responsibilities**:
  1. **3-Tier Hierarchical Memory Assembly**:
     - **Tier 1 (Sliding Turn Window)**: Slices chronological Slack thread history to `history_limit` (`/history N`).
     - **Tier 2 (Episodic Thread Summary)**: When earlier turns are truncated by the sliding window, injects the latest Scribe note into `<episodic_thread_summary>` so long-horizon context is never lost.
     - **Tier 3 (Shared Round Evidence)**: Injects cached read-only tool outputs from [`RoundEvidenceStore`](file:///engine/orchestration/state/evidence_store.py) into `<shared_round_evidence>` so consecutive personas do not repeat identical web searches or RAG queries.
  2. **Dynamic Skill & Control Plane Injection**: Reads active thread skills from [`ThreadSkillsManager`](file:///engine/services/thread_skills_store.py) alongside the global `control_plane` skill (`nominate_next_speaker`, `request_user_clarification`, `signal_consensus_convergence`) and registers corresponding LiteLLM tool definitions.
  3. **Prompt Composition**: Employs [`prompts/builder.py`](file:///engine/prompts/builder.py) to assemble the persona system prompt, injecting debate rules, word count bounds (`min_words`, `max_words`), thread language context, and attached file context.
  4. **Non-Blocking PII Masking with Precomputed Allowlisting**: Pre-scans user input and context via `pii_masker.async_mask()` (offloading regex and Presidio NLP evaluation to a worker thread). Evaluates recognized entities against precomputed in-memory `_global_allowlist` and `_sentence_start_allowlist` frozensets (persisted in `data/state/presidio_skill_exclusions.json`), exempting skill directives and system terms at sentence/clause start while redacting true personal identifiers into synthetic tokens prior to LLM submission.

### Stage 4: Execution, Tool Loop & Durable Checkpointing (`execution.py` + Helpers)
- **Files**: [`orchestration/stages/execution.py`](file:///engine/orchestration/stages/execution.py), [`control_plane_handler.py`](file:///engine/orchestration/stages/control_plane_handler.py), [`tool_loop_runner.py`](file:///engine/orchestration/stages/tool_loop_runner.py), [`turn_finalizer.py`](file:///engine/orchestration/stages/turn_finalizer.py)
- **Responsibilities**:
  1. **LiteLLM Invocation with Resilient Retry & Per-Turn Masking Cache**: Submits the prepared message sequence to the configured model endpoint via [`core/llm_utils.py`](file:///engine/core/llm_utils.py), with jittered exponential backoff (`llm_max_retries: 3`). Outbound messages share `ctx.turn_masked_text_cache` across `execute_llm_with_retry()` calls within the turn (`_mask_text_with_cache()`), avoiding redundant regex/Presidio scans on unchanged history while bypassing the cache if any unmapped `<TYPE_N>` placeholder appears in input text.
  2. **In-Place Status Updates (5-Second Rule)**:
     - Implemented via [`orchestration/stages/tool_status.py`](file:///engine/orchestration/stages/tool_status.py).
     - If tool execution finishes within 5 seconds, no intermediate progress indicator is posted. If longer, an intermediate status message is posted and updated in-place via `chat.update`.
     - Before turn exit or checkpoint saves (`on_before_checkpoint`), intermediate status posts are settled within `INTERMEDIATE_POST_SETTLE_TIMEOUT_SECONDS = 5.0` ([`orchestration/stages/execution.py`](file:///engine/orchestration/stages/execution.py)) so placeholder messages never dangle after the turn ends.
  3. **Strict Tool Loop Security Ordering (`ToolLoopRunner`)**:
     For every tool call requested by the LLM (up to `max_tool_iterations: 3` and `tool_call_loop_timeout_seconds: 60.0`), [`ToolLoopRunner`](file:///engine/orchestration/stages/tool_loop_runner.py) enforces the ordered gates below. Pure `load_skill`-only turns do not consume `max_tool_iterations` and are capped separately by `MAX_SKILL_LOAD_ONLY_ITERATIONS = 3`:
     - **Step 1 — Fail-Closed `ToolPrincipal` Authorization**: Constructs a [`ToolPrincipal`](file:///engine/core/domain.py) (`agent_key`, `user_id`, `thread_ts`, `allowed_skills`) and verifies the tool belongs to an authorized skill via [`SkillRegistry`](file:///engine/skills/registry.py). Non-object JSON tool arguments fail closed across `ToolLoopRunner`, `SkillRegistry`, `local_tools`, `security_bridge`, `hitl_actions`, and `ControlPlaneHandler`. Unauthorized calls fail closed immediately; expired `/grant_skill` emits `WARNING` `SKILL_EXPIRED` (with renewal hint) instead of `CRITICAL` `SECURITY_POLICY_VIOLATION`.
     - **Step 2 — Atomic HITL Approval Gate**: Checks if the skill requires Human-in-the-Loop approval (`requires_human_ITL: true`). If unapproved, saves a durable mid-turn snapshot in [`TurnCheckpointStore`](file:///engine/services/turn_checkpoint_store.py) (synthesizing `TOOL EXECUTION DEFERRED` responses for any sibling tool calls in a multi-tool batch) and pauses the turn until an admin clicks Approve or Deny (`TurnPipeline.resume_from_checkpoint()`). Checkpoint resume re-filters `active_tools` against live `authorized_skills`, retaining authorized `mcp__*` tools on cold discovery cache.
     - **Step 3 — `RoundEvidenceStore` Cache Lookup**: Checks if an identical read-only tool call was already executed in the current round; if so, returns the cached output without re-invoking external APIs.
     - **Step 4 — Tool Execution & Single-Pass PII Unmasking**: Reverses synthetic tokens (`pii_masker.unmask()`) in a single regex pass and executes the tool inside a per-turn web request budget (`max_fetches_per_turn: 5`).
     - **Step 5 — Indirect Tool-Output Injection Screening**: Screens untrusted tool responses (web pages, local file reads, MCP tool outputs) via `guardrail_service.screen_untrusted_tool_output()` (heuristic pre-filter + optional opt-in embedding check via `guardrail_indirect_embedding_enabled`), neutralizing detected payloads and logging `INDIRECT_INJECTION_DETECTED` before returning content to the LLM context. Under `guardrail_fail_mode="closed"`, a screening-outage (embedding/LanceDB unavailable) fails closed with a `[CONTENT BLOCKED: ...]` placeholder and is never cached as round evidence.
     - **Step 6 — Evidence Cache Recording & Mid-Turn Budget Check**: Stores read-only tool results in `RoundEvidenceStore` (bounded LRU, with `search_knowledge_rag` scoped by `agent_key`) and checks `is_mid_turn_budget_exceeded()` before continuing the loop.
     - **Final-Iteration Synthesis Optimization & Finalization**: On the final allowed iteration (`substantive_iteration >= max_tool_iterations` or `skill_load_only_turns >= MAX_SKILL_LOAD_ONLY_ITERATIONS`, when not paused), `ToolLoopRunner` skips a redundant tool-enabled follow-up completion and transitions straight to tool-free synthesis (`TurnFinalizer.synthesize_if_needed(..., force_synthesis=True)`). [`ControlPlaneHandler`](file:///engine/orchestration/stages/control_plane_handler.py) extracts `nominate_next_speaker` / `request_user_clarification` / `signal_consensus_convergence` calls, while [`TurnFinalizer`](file:///engine/orchestration/stages/turn_finalizer.py) bounds final synthesis via `resolve_synthesis_timeout()` (honoring `PipelineDeps.timeout_secs` or `tool_call_loop_timeout_seconds`), logs exception class names on synthesis errors, and emits distinct timeout vs. non-timeout fallback messages when synthesis fails.

### Stage 5: Post-Record, Metrics & Inline Revisor (`post_record.py`)
- **File**: [`orchestration/stages/post_record.py`](file:///engine/orchestration/stages/post_record.py)
- **Responsibilities**:
  1. **Structured Control Plane & Nomination Extraction**: Processes structured `control_plane` tool calls (`nominate_next_speaker`, `request_user_clarification`, `signal_consensus_convergence`) with fallback to unicode-safe text nomination tags (`NOMINATION_TAG_RE`).
  2. **Workspace Thread Dispatch**: Posts the synthesized response via the [`WorkspaceAdapter`](file:///engine/adapters/slack/workspace_adapter.py) under the persona's bot profile, or updates the existing intermediate message. Intermediate status placeholders are cleared immediately after delivery (before the `slack_post_pause_seconds` post-send pause) so the thread never shows stale "thinking" indicators.
  3. **Token Accounting & Pricing**: Computes prompt and completion token usage, updating SQLite `spend_ledger` and `thread_usage_meta` via [`calculate_thread_costs`](file:///engine/agents/usage_agent.py).
  4. **Off-Thread Flat History Archival**: Invokes [`async_record_flat_history`](file:///engine/services/flat_history_recorder.py) to append the completed turn to `data/flat-histories/` without blocking the asyncio event loop.
  5. **Inline `InternalRevisor` Barrier**: At the end of `TurnPipeline.run()` and `resume_from_checkpoint()`, [`run_internal_revisor`](file:///engine/orchestration/revisor_service.py) evaluates the response against thread constraints with a `system_agent_inference_timeout_seconds` timeout (default `20.0`s). Any detected compliance warning is appended to accumulated thread history (`[Internal Revisor Warning]`) so subsequent speakers self-correct.

---

## 💉 Hexagonal Dependency Injection (`PipelineDeps` & `WorkspaceAdapter`)

`TurnPipeline` decouples orchestration from transport and storage via [`PipelineDeps`](file:///engine/orchestration/protocols.py) and [`WorkspaceAdapter`](file:///engine/adapters/slack/workspace_adapter.py) (`SlackWorkspaceAdapter` in production, `InMemoryWorkspaceAdapter` in tests):

```python
from orchestration.protocols import PipelineDeps
from orchestration.turn_pipeline import TurnPipeline

deps = PipelineDeps(
    workspace_adapter=in_memory_workspace_adapter,
    llm_executor=mock_llm_executor,
    token_recorder=mock_token_recorder,
    notes_updater=mock_notes_updater,
    usage_updater=mock_usage_updater,
    calc_costs_fn=mock_calc_costs,
)
pipeline = TurnPipeline(deps=deps)
```

Each stage and hook is tested in isolation ([`tests/integration/test_turn_pipeline_di.py`](file:///tests/integration/test_turn_pipeline_di.py), [`tests/integration/test_turn_pipeline_hooks.py`](file:///tests/integration/test_turn_pipeline_hooks.py), [`tests/unit/test_workspace_adapter_port.py`](file:///tests/unit/test_workspace_adapter_port.py), and [`tests/integration/test_hitl_checkpoint_resume.py`](file:///tests/integration/test_hitl_checkpoint_resume.py)).

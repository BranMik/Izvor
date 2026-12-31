# Izvor — Comprehensive System Specification, Features & Architecture Reference (`v0.15.2`)

## Table of Contents

- [1. Executive Definition & Platform Vision](#1-executive-definition--platform-vision)
  - [1.1 The Problem Izvor Solves](#11-the-problem-izvor-solves)
  - [1.2 How Izvor Solves It](#12-how-izvor-solves-it)
- [2. Physical & Layered Architecture](#2-physical--layered-architecture)
  - [Diagram 1: 3-Pillar Physical Layout & 5-Tier Unidirectional DAG Hierarchy](#diagram-1-3-pillar-physical-layout--5-tier-unidirectional-dag-hierarchy)
  - [2.1 The 3 Physical Pillars (engine/core/paths.py)](#21-the-3-physical-pillars-enginecorepathspy)
  - [2.2 Strict Layer Isolation & Inversion-of-Control (IoC) Wiring](#22-strict-layer-isolation--inversion-of-control-ioc-wiring)
- [3. Ingress Lifecycle, FastAPI Lifespan & Background Services](#3-ingress-lifecycle-fastapi-lifespan--background-services)
  - [Diagram 2: Webhook Ingress, FastAPI Lifespan & Background Daemons](#diagram-2-webhook-ingress-fastapi-lifespan--background-daemons)
  - [3.1 Startup Initialization & Lifespan Daemons (main.py)](#31-startup-initialization--lifespan-daemons-mainpy)
- [4. Agent Roster: Debate Personas & System Agents](#4-agent-roster-debate-personas--system-agents)
  - [4.1 The 17 Debate Panel Personas (config/settings/agent_settings.json)](#41-the-17-debate-panel-personas-configsettingsagent_settingsjson)
  - [4.2 The 5 System Agents & Orchestrator (engine/settings/system_agent_settings.json)](#42-the-5-system-agents--orchestrator-enginesettingssystem_agent_settingsjson)
- [5. Orchestration Engine: `DiscussionLoop` & 5-Stage `TurnPipeline`](#5-orchestration-engine-discussionloop--5-stage-turnpipeline)
  - [5.1 `DiscussionLoop` (engine/orchestration/discussion_loop.py)](#51-discussionloop-engineorchestrationdiscussion_looppy)
  - [Diagram 3: The 5-Stage `TurnPipeline` & Two-Stage `InternalRevisor` Barrier](#diagram-3-the-5-stage-turnpipeline--two-stage-internalrevisor-barrier)
  - [5.2 Key Stage Innovations Verified in Live Code](#52-key-stage-innovations-verified-in-live-code)
- [6. Deliberation Topologies, Workflows & Dialectical Convergence](#6-deliberation-topologies-workflows--dialectical-convergence)
  - [6.1 Two-Tier Workflow Preset Management (engine/config_store/workflow_manager.py)](#61-two-tier-workflow-preset-management-engineconfig_storeworkflow_managerpy)
  - [Diagram 4: Topologies & Challenger → Arbitrator Convergence State Machine](#diagram-4-topologies--challenger--arbitrator-convergence-state-machine)
- [7. Hybrid State Persistence & 3-Tier Context Memory](#7-hybrid-state-persistence--3-tier-context-memory)
  - [7.1 `ThreadStateManager` Facade (engine/orchestration/thread_state.py)](#71-threadstatemanager-facade-engineorchestrationthread_statepy)
  - [Diagram 5: 3-Tier Memory Architecture & 14-Table SQLite Schema (`data/izvor.db`)](#diagram-5-3-tier-memory-architecture--14-table-sqlite-schema-dataizvordb)
- [8. Declarative Skills Engine, Hybrid RAG & External MCP Integration](#8-declarative-skills-engine-hybrid-rag--external-mcp-integration)
  - [8.1 Declarative `SKILL.md` Architecture (engine/skills/registry.py)](#81-declarative-skillmd-architecture-engineskillsregistrypy)
  - [8.2 Hybrid Local RAG Engine (engine/services/rag/)](#82-hybrid-local-rag-engine-engineservicesrag)
  - [8.3 External Model Context Protocol (MCP) Client Integration (engine/services/mcp/)](#83-external-model-context-protocol-mcp-client-integration-engineservicesmcp)
- [9. Security, Privacy, HITL Checkpointing & Audit Architecture](#9-security-privacy-hitl-checkpointing--audit-architecture)
  - [Diagram 6: Progressive Skill Disclosure, HITL Durable Checkpointing & Security Boundary](#diagram-6-progressive-skill-disclosure-hitl-durable-checkpointing--security-boundary)
  - [9.1 Six-Layer Defense-in-Depth Security Model](#91-six-layer-defense-in-depth-security-model)
- [10. Spend Governance, Slack App Home & Admin REST API](#10-spend-governance-slack-app-home--admin-rest-api)
  - [10.1 Spend Governance & Autonomous Pricing (pricing_service.py, circuit_breaker.py)](#101-spend-governance--autonomous-pricing-pricing_servicepy-circuit_breakerpy)
  - [10.2 Slack App Home Control Plane (engine/services/slack_home/)](#102-slack-app-home-control-plane-engineservicesslack_home)
  - [10.3 HTTP & Admin REST API Endpoints (api/router.py, adapters/slack/router.py)](#103-http--admin-rest-api-endpoints-apirouterpy-adaptersslackrouterpy)
- [11. Test Suite Architecture & Verification Harness](#11-test-suite-architecture--verification-harness)

---

## 1. Executive Definition & Platform Vision

**Izvor** (`v0.15.2`, Python `>=3.11`) is an asynchronous **Multi-Agent Dialectical Deliberation & Slack Orchestration Platform**. It integrates Slack workspaces (via the Slack Events API, Interactive Block Kit Components, and Slack App Home) with heterogeneous Large Language Model (LLM) providers through [LiteLLM](https://github.com/BerriAI/litellm), an embedded ACID SQLite state engine (WAL mode), a serverless hybrid vector + full-text Retrieval-Augmented Generation (RAG) engine (LanceDB + Tantivy BM25), two-way privacy masking (Microsoft Presidio + deterministic regex), and external Model Context Protocol (MCP) tool servers.

### 1.1 The Problem Izvor Solves
Conventional single-agent chat assistants suffer from three structural limitations in complex decision-making:
1. **Single-Perspective Sycophancy**: A single assistant tends to agree with the user's framing rather than stress-testing assumptions across competing engineering, security, legal, financial, and product dimensions.
2. **Stateless Context Drift & Hallucination Propagation**: Long multi-turn threads either exceed context windows or allow unverified claims by one turn to be repeated as ground truth by subsequent turns.
3. **Unbounded Operational Risk**: Unmonitored tool loops, unmasked PII/secrets sent to third-party APIs, and runaway token spend create compliance and budget hazards.

### 1.2 How Izvor Solves It
Izvor replaces isolated prompt-response pairs with structured **dialectical panels** of **multiple domain-specialized personas** (17 default OOB) and **5 built-in system agents**:
- **Structured Topologies**: Supports *Sandwich*, *Parallel Dialectic (Scatter-Gather)*, *Fixed Chain*, *Open Debate*, and *Ad-Hoc Tagged* workflows.
- **Adversarial Stress-Testing**: Intercepts premature agreement streaks with a mandatory **Challenger → Arbitrator** gate before allowing a debate to conclude.
- **Cascading Hallucination Prevention**: Runs a post-turn **Two-Stage `InternalRevisor`** barrier that verifies every agent turn against isolated ground truth (`<initial_user_prompt>` and `<retrieved_evidence>`), preventing inter-agent hallucination contagion.
- **Zero-Infrastructure Durability**: Persists all session state, spend ledgers, Human-in-the-Loop (HITL) checkpoints, telemetry traces, and cryptographic audit anchors in standard-library SQLite (`data/izvor.db`) and atomic JSON stores with automated rolling backups.

---

## 2. Physical & Layered Architecture

Izvor combines a **3-Pillar Physical Separation** on disk ([engine/core/paths.py](../../engine/core/paths.py)) with a strict **5-Tier Unidirectional DAG Dependency Architecture** enforced via AST static analysis ([tests/unit/test_architecture_layers.py](../../tests/unit/test_architecture_layers.py)).

### Diagram 1: 3-Pillar Physical Layout & 5-Tier Unidirectional DAG Hierarchy

```mermaid
flowchart TD
    subgraph Pillars["3-Pillar Physical Filesystem Layout (engine/core/paths.py)"]
        direction LR
        P1["Pillar 1: config/\nImplementer Configuration\n• settings/ (agent & system JSON)\n• personas/ (17 Markdown prompts)\n• skills/ (4 tool skill bundles)\n• workflows/ (custom JSON presets)\n• rag_knowledge/ & avatars/"]
        P2["Pillar 2: engine/\nImmutable Core Engine (167 .py files, 11 pkgs)\n• core/, config_store/, orchestration/, pipeline/\n• services/, skills/, nlp/, prompts/\n• api/, adapters/, agents/\n• settings/system_agent_settings.json\n• workflows/ (3 golden seed presets)"]
        P3["Pillar 3: data/\nRuntime & Slack UI State\n• izvor.db (SQLite WAL - 14 tables)\n• state/ (app_settings.json, exclusions)\n• audit/ (HMAC-SHA256 JSONL logs)\n• .rag_cache/lancedb/\n• backups/, pricing/, flat-histories/, thread_notes/, downloads/"]
    end

    subgraph Layers["5-Tier Unidirectional DAG Dependency Hierarchy"]
        L4["Tier 4: Entrypoints, API & Adapters (main.py, engine/api/, engine/adapters/slack/)\nFastAPI Lifespan, Public & Admin REST API (/health/ready, /api/health/ready, /api/traces, /api/metrics, /api/* incl. GDPR delete), Slack Webhook Router, Actions & SlackWorkspaceAdapter"]
        L3["Tier 3: Orchestration & Support Agents (engine/orchestration/, engine/agents/)\nAgentRouter, DiscussionLoop, 5-Stage TurnPipeline (+ ToolLoopRunner/ControlPlaneHandler/TurnFinalizer), ThreadStateManager, RevisorService, ThreadNotesAgent, UsageAgent"]
        L2["Tier 2: Pipeline, Services, Skills, NLP & Prompts (engine/pipeline/, engine/services/, engine/skills/, engine/nlp/, engine/prompts/)\nDirectiveParser, SandwichOrchestrator, SpendGovernance, DiscussionScribe, ThreadSkillsManager, RAGService, McpClientManager, GuardrailService, PIIMasker, AuditLogger, ReadinessRegistry, Metrics, Telemetry Flusher, HITL, SkillRegistry, PromptBuilder"]
        L15["Tier 1.5: Config Store (engine/config_store/)\nAgentSettingsManager, AppSettingsManager, SystemSettingsManager, WorkflowManager, JsonSettingsStore, ConfigIntegrityValidator, StartupDiagnosticsManager"]
        L1["Tier 1: Core Domain & Infrastructure (engine/core/)\nZero Upward Imports — paths.py, config.py, database.py, domain.py, models.py, model_catalog.py, llm_utils.py, registry.py, slack_security.py, slash_boundary.py, security_utils.py, logging_filters.py, task_utils.py, thread_locks.py"]

        L4 --> L3 --> L2 --> L15 --> L1
        L4 -.-> L2 & L15 & L1
        L3 -.-> L15 & L1
        L2 -.-> L1
        L1 -.->|"IoC Callback Hooks Wired at Startup"| L2
    end
```

### 2.1 The 3 Physical Pillars ([engine/core/paths.py](../../engine/core/paths.py))

All filesystem paths are centrally anchored in [engine/core/paths.py](../../engine/core/paths.py) (which imports only Python's standard-library `os` and `pathlib.Path` to guarantee zero circular imports) and support `IZVOR_*` environment variable overrides for hermetic testing:

| Pillar | Canonical Path Constant | Contents & Responsibility |
| :--- | :--- | :--- |
| **`config/`** *(Implementer Tier)* | `CONFIG_DIR` | Declarative domain customization: [agent_settings.json](../../config/settings/agent_settings.json), [system_settings.json](../../config/settings/system_settings.json), 17 persona prompts in [config/personas/](../../config/personas), 4 configurable agent skills in [config/skills/](../../config/skills), custom workflow presets in [config/workflows/](../../config/workflows), RAG documents in [config/rag_knowledge/](../../config/rag_knowledge), and custom avatars in [config/avatars/](../../config/avatars). |
| **`engine/`** *(Core Engine Tier)* | `ENGINE_DIR` | Immutable application logic (**167 Python modules** across 11 packages), built-in system agent definitions in [engine/settings/system_agent_settings.json](../../engine/settings/system_agent_settings.json), 3 protected seed workflows in [engine/workflows/](../../engine/workflows), **24 built-in** directive/control-plane skills in [engine/skills/builtin/](../../engine/skills/builtin), system agent prompts in [engine/prompts/system_agents/](../../engine/prompts/system_agents), and fallback avatars in [engine/avatars/](../../engine/avatars). |
| **`data/`** *(Runtime & UI Tier)* | `DATA_DIR` | Mutable operational state: SQLite WAL database (`data/izvor.db`), Slack App Home settings ([data/state/app_settings.json](../../data/state/app_settings.json)), Presidio skill vocabulary exclusions (`data/state/presidio_skill_exclusions.json`), monthly HMAC audit logs (`data/audit/`), rolling backups (`data/backups/`), startup warnings (`data/startup_warnings.md`), credential-redacted (`0o600`) archived invalid settings (`data/invalid_settings/`), pricing cache (`data/pricing/`), exported Markdown transcripts (`data/flat-histories/`), Scribe thread notes (`data/thread_notes/`), thread-scoped attachment downloads (`data/downloads/`), and LanceDB vector indices (`data/.rag_cache/lancedb/`). |
| **`agents_resources/`** *(Sandbox)* | `AGENTS_RESOURCES_DIR` | Strictly sandboxed read/write workspace for agent document tools (`read_document`, `write_document`, `list_documents`). |

### 2.2 Strict Layer Isolation & Inversion-of-Control (IoC) Wiring
As verified by [test_architecture_layers.py](../../tests/unit/test_architecture_layers.py):
- **5-Tier Unidirectional DAG (`test_strict_five_tier_dag_layer_boundaries`)**: No module may import from a higher tier (`core` 1.0 → `config_store` 1.5 → `services`/`skills`/`nlp`/`prompts`/`pipeline` 2.0 → `orchestration`/`agents` 3.0 → `adapters`/`api`/`main.py` 4.0).
- **Lateral Tier-4 Isolation (`test_api_and_adapters_do_not_cross_import`)**: First-party HTTP transport ([engine/api/](../../engine/api/__init__.py)) and external messaging platform adapters ([engine/adapters/](../../engine/adapters/__init__.py)) never cross-import each other.
- **Zero Upward Imports in `engine/core/`**: Modules in `engine/core/` never import from `config_store`, `adapters`, `api`, `orchestration`, `agents`, `services`, `pipeline`, `skills`, or `prompts` (neither top-level nor deferred).
- **Startup IoC Hook Registration**: Higher-layer services inject callbacks into `engine/core/` and `services/retention_service.py` during startup in [main.py](../../main.py):
  - `set_audit_logger_hook(log_audit_event)` & `set_secret_scanner_hook(scan_output_for_secrets)`
  - `set_pii_masker_instance(pii_masker)` & `set_prompt_builder_hook(build_agent_prompt)`
  - `set_default_workspace_adapter_factory(SlackWorkspaceAdapter)` & `register_token_recorder(record_thread_tokens)`
  - `set_initial_agents_provider(get_initial_agents)` & `set_thread_state_provider(lambda: thread_state_manager)`
  - `register_thread_purge_hook(...)` (`usage_tracker`, `thread_notes`, `thread_state`)
  - `set_skill_registry_provider(...)` (wired in [engine/skills/registry.py](../../engine/skills/registry.py))
  - `set_db_busy_timeout_provider(...)` & `set_burst_limits_provider(...)` (wired in [engine/config_store/system_settings.py](../../engine/config_store/system_settings.py))
- **Sanitized Slack Egress Boundary**: Direct calls to `chat_postMessage`, `chat_update`, or `chat_postEphemeral` outside `engine/services/slack/` are prohibited by AST test `test_slack_client_chat_not_called_outside_allowed_modules`, ensuring every outbound message passes through mention sanitization (`<!here>`, `<!channel>`, `<!everyone>` neutralization) and secret scanning.
- **No `await` Inside Synchronous DB Transactions**: Enforced by AST test `test_no_await_inside_sync_db_transactions` across the entire repository to prevent SQLite connection lock deadlocks.

---

## 3. Ingress Lifecycle, FastAPI Lifespan & Background Services

Izvor enforces a strict single-worker (`WEB_CONCURRENCY=1`, failing fast if `> 1`) asynchronous ASGI lifecycle in [main.py](../../main.py) to coordinate in-memory `asyncio.Task` cancellation, generation-based turn superseding, and clean task draining on shutdown.

### Diagram 2: Webhook Ingress, FastAPI Lifespan & Background Daemons

```mermaid
sequenceDiagram
    autonumber
    participant Slack as Slack Platform
    participant Security as slack_security.py
    participant Dedup as EventDeduplicationCache (events.py)
    participant Router as ThreadStateManager / DiscussionLoop
    participant Lifespan as FastAPI Lifespan (main.py)
    participant DB as SQLite WAL (izvor.db)

    Note over Lifespan,DB: Server Startup & Shutdown Phase (main.py lifespan)
    Lifespan->>Lifespan: Fail-fast if WEB_CONCURRENCY > 1
    Lifespan->>DB: init_db() — WAL mode + 18 numbered migrations (14 tables); mark 'database' ready/failed
    Lifespan->>Lifespan: validate_audit_configuration() + skill_registry.reload()
    Lifespan->>Lifespan: Check audit log integrity (HMAC keyring continuity) & mark 'audit_integrity'
    Lifespan->>Lifespan: asyncio.gather(pricing warm-up, RAG reconcile, retention prune, Presidio warm-up, MCP discovery) + ReadinessRegistry
    Lifespan->>Lifespan: start_telemetry_flusher() + spawn periodic tasks; on shutdown: _drain_active_tasks_and_close_db() (incl. drain_turn_traces)

    Note over Slack,DB: Runtime Webhook Ingress (/slack/events, /slack/actions & /slack/interactivity)
    Slack->>Security: HTTP POST with X-Slack-Signature & X-Slack-Request-Timestamp
    Security->>Security: Verify 300s replay window & constant-time HMAC-SHA256
    alt Signature Invalid
        Security->>Security: Sliding-window burst limiter (5/60s per client)
        Security-->>Slack: HTTP 401/403 (Throttled AUTH_FAILURE audit event)
    else Signature Valid
        Security->>Dedup: Filter allowed subtypes + forward verified event
        Dedup->>DB: INSERT OR IGNORE event_id (bounded in-memory LRU fallback on DB error)
        alt Duplicate Event Retry
            Dedup-->>Slack: HTTP 200 OK (Ignored)
        else New Event
            Dedup->>Router: dispatch_discussion_task(process_and_respond)
            Dedup-->>Slack: Immediate HTTP 200 OK (<3s Slack timeout)
            Router->>DB: Increment thread generation & execute DiscussionLoop
        end
    end
```

### 3.1 Startup Initialization & Lifespan Daemons ([main.py](../../main.py#L236-L470))
During FastAPI `lifespan` startup and shutdown, Izvor executes fail-fast checks, concurrent warm-ups, readiness tracking, and clean draining:
1. **Single-Worker Enforcement & Explicit Skill Reload**: Rejects `WEB_CONCURRENCY > 1` with `RuntimeError` before DB initialization; explicitly invokes `skill_registry.reload()` (preserving lazy `auto_load=False` module imports).
2. **SQLite Schema & Migrations ([`init_db()`](../../engine/core/database.py#L809-L839))**: Initializes `data/izvor.db` in `WAL` mode, runs 18 numbered `PRAGMA user_version` migrations across 14 tables ([`MIGRATIONS`](../../engine/core/database.py#L469-L487)), and marks `database` as `critical=True` in `readiness_registry` ([readiness.py](../../engine/services/readiness.py)).
3. **Audit Configuration & Startup Integrity Verification**: Calls `validate_audit_configuration()` (requiring `AUDIT_HMAC_SECRET` or `AUDIT_HMAC_KEYS_JSON` in production), `AppIntegrityValidator.validate_skills_and_cross_references()`, and `AppIntegrityValidator.check_audit_log_integrity()` ([integrity_checks.py](../../engine/orchestration/integrity_checks.py)), archives credential-redacted (`0o600`, secrets and literal `mcp_servers.*.{headers,env}` values replaced with `[REDACTED]`) duplicate/invalid config files to `data/invalid_settings/`, flushes startup warnings to `data/startup_warnings.md` via `StartupDiagnosticsManager`, and records `config_integrity` and `audit_integrity` (`critical=False`) in `readiness_registry`. If hash chain corruption or key discrepancies are detected, dispatches an immediate DM alert to `SLACK_ADMIN_USER_IDS`.
4. **Concurrent Warm-Up Gather, Readiness, Telemetry Flusher & Shutdown Drain**: Concurrently awaits `pricing_service.warm_up_cache()`, `rag_sync_engine.reconcile()`, `prune_expired_records()`, `pii_masker.warm_up()`, `guardrail_service.ensure_seeded()` (automatic guardrail seeding / re-embedding from the committed 1,000-signature `engine/services/security/guardrail_seed.jsonl` corpus, tracked as the `guardrail_seed` readiness component), and `mcp_client_manager.discover_all_enabled_servers()`, marking each non-critical component in `readiness_registry` (`"ready"` or `"degraded"`), then starts the loop-aware single-flight telemetry batch flusher (`start_telemetry_flusher()` in [telemetry.py](../../engine/services/telemetry.py)) and marks startup complete. On shutdown, `readiness_registry.mark_startup_complete(False)` runs first and `_drain_active_tasks_and_close_db(timeout=5.0)` cancels active tasks, awaits completion, drains buffered traces via `drain_turn_traces(timeout=2.0)`, drains background audit tasks via `drain_background_audit_tasks(timeout=2.0)`, closes SQLite connections, and shuts down MCP sessions.
5. **Five Continuous Background Daemons**:
   - `keep_loop_alive()` (Windows `win32` only): Wakes `ProactorEventLoop` every `0.5s` so idle sockets never freeze.
   - `periodic_thread_state_cleanup()`: Runs every `600s` (`thread_cleanup_interval_seconds`) to evict expired **in-memory** thread tracking/evidence entries (`ttl_seconds=3600s`, `max_tracked_threads=500` — RAM-only since v0.14.0; SQLite thread state is pruned exclusively by `periodic_retention_prune`) and purge cached Slack downloads older than `retention_downloads_hours` (default `24h`).
   - `periodic_audit_integrity_guard()`: Runs every `43,200s` (12 hours, `audit_integrity_check_interval_seconds`) to verify cryptographic hash continuity and SQLite `audit_anchors` head hashes.
   - `periodic_retention_prune()`: Runs at `retention_prune_interval_seconds` (default `86,400s` / 24 hours) via [retention_service.py](../../engine/services/retention_service.py) across all 10 centralized retention policies (`turn_checkpoints`: 7d, `turn_traces`: 30d, `event_dedup`: 1d, `hitl_approvals`/`thread_skills` expired grace: 7d, aged `thread_sessions` cascade across 6 tables (`thread_context`, `thread_usage_meta`, `thread_notes_state`, `thread_retry_state`, `thread_generations`, `thread_sessions`) since v0.14.0 excluding live in-process tasks, paused threads, unexpired checkpoints, and pending HITL: 90d, safe closed-month `audit_anchors` compaction, `data/downloads/`: 24h, credential-redacted `data/invalid_settings/` archives: `retention_invalid_settings_days` 30d, plus opt-in `spend_ledger`/`test_spend_ledger` and `flat-histories`/`thread_notes` defaulting to `0`).
   - `periodic_skill_exclusions_sync()`: Runs every `86,400s` (24 hours, `skill_exclusions_sync_interval_seconds`) to reload `SkillRegistry` and synchronize skill/tool names into `data/state/presidio_skill_exclusions.json` so Presidio NER never masks legitimate skill or persona identifiers.

---

## 4. Agent Roster: Debate Personas & System Agents

### 4.1 The 17 Debate Panel Personas ([config/settings/agent_settings.json](../../config/settings/agent_settings.json))
Each persona is defined by a Markdown system prompt in [config/personas/](../../config/personas) (`agent-10001.md` through `agent-10017.md`) and configured in `config/settings/agent_settings.json`:

| Agent ID | Username | Display Name | Default Model | Short Output (`70w`) | Default Assigned Skills |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `agent-10001` | `Visionary` | Visionary | `gemini/gemini-helium` | No | *(None)* |
| `agent-10002` | `Innovator` | Innovator | `anthropic/claude-opus-5-6` | No | `document_authoring`, `document_reader`, `knowledge_base_rag` |
| `agent-10003` | `Sceptic` | Sceptic | `anthropic/claude-opus-5-6` | No | *(None)* |
| `agent-10004` | `CompliancePrivacyAndGovernanceOfficer` | Compliance, Privacy And Governance Officer | `mistral/mistral-large-latest` | **Yes** | *(None)* |
| `agent-10005` | `ScopeOptimizer` | Scope Optimizer | `mistral/mistral-large-latest` | **Yes** | *(None)* |
| `agent-10006` | `ROIStrategist` | ROI Strategist | `gemini/gemini-helium` | No | `document_authoring`, `document_reader`, `knowledge_base_rag` |
| `agent-10007` | `UserAdvocate` | User Advocate | `openai/gpt-6.1-terra` | No | *(None)* |
| `agent-10008` | `SecurityArchitect` | Security Architect | `mistral/mistral-large-latest` | No | `document_reader`, `knowledge_base_rag` |
| `agent-10009` | `MarketAndCompetitionResearchExpert` | Market & Competition Research Expert | `mistral/mistral-large-latest` | No | `web_research` |
| `agent-10010` | `SalesAdvisor` | Sales Advisor | `gemini/gemini-helium` | **Yes** | `knowledge_base_rag`, `web_research` |
| `agent-10011` | `LegalAdvisor` | Legal Advisor | `gemini/gemini-helium` | **Yes** | `knowledge_base_rag`, `web_research` |
| `agent-10012` | `ProductStrategist` | Product Strategist | `openai/gpt-6.1-terra` | No | *(None)* |
| `agent-10013` | `RiskAuditor` | Risk Auditor | `gemini/gemini-helium` | No | *(None)* |
| `agent-10014` | `Tactician` | Tactician | `gemini/gemini-helium` | No | *(None)* |
| `agent-10015` | `Revisor` | Revisor | `gemini/gemini-helium` | No | `web_research`, `knowledge_base_rag` |
| `agent-10016` | `CreativeAdvisor` | Creative Advisor | `gemini/gemini-helium` | No | `document_authoring`, `document_reader`, `knowledge_base_rag`, `web_research` |
| `agent-10017` | `EngineeringLead` | Engineering Lead | `gemini/gemini-helium` | No | `document_authoring`, `document_reader`, `knowledge_base_rag`, `web_research` |

### 4.2 The 5 System Agents & Orchestrator ([engine/settings/system_agent_settings.json](../../engine/settings/system_agent_settings.json))
System agents handle dialectical governance, verification, and synthesis, with prompt templates stored in [engine/prompts/system_agents/](../../engine/prompts/system_agents):
1. **`Challenger` (*Dialectical Challenger*, `mistral/mistral-large-latest`)**: Turn-taking dialectical system agent equipped with `document_reader`, `knowledge_base_rag`, and `control_plane`. Injected automatically when premature consensus is reached to attack unexamined assumptions.
2. **`Arbitrator` (*Arbitrator*, `mistral/mistral-large-latest`)**: Turn-taking dialectical judge equipped with `document_reader`, `knowledge_base_rag`, and `control_plane`. Evaluates the *Challenger*'s critique and renders **Verdict A** (consensus upheld → fast-forward to `end_chain`) or **Verdict B** (consensus failed → return to open debate).
3. **`InternalRevisor` (*Internal Revisor*, `anthropic/claude-haiku-5-5`)**: Post-turn fact-checker that screens every completed turn against `<authoritative_ground_truth>` and escalates flagged hallucinations to the reasoning confirmation model (`orchestrator.reasoning_model`).
4. **`DiscussionScribe` (*Discussion Scribe*, `mistral/mistral-small-latest`)**: Generates live pinned thread briefs (`Discussion_Scribe_Live.md`) and final structured conclusion notes (`Discussion_Scribe_Conclusion.md`), persisted to SQLite `thread_notes_state` and `data/thread_notes/` (channel-scoped filenames).
5. **`PricingAgent` (*Pricing Agent*, `gemini/gemini-helium`)**: Autonomous background pricing researcher that inspects official provider rate tables and structured JSON feeds to determine token pricing for new models (validated within `$0.005–$500.00/1M` bounds).
6. **Auxiliary NLP Prompts**: `Intent_Extractor.md` ([intent_extractor.py](../../engine/nlp/intent_extractor.py)) and `Language_Detector.md` ([language_detector.py](../../engine/nlp/language_detector.py)), driven by `orchestrator.fast_model` (`gemini/gemini-helium`) and `orchestrator.reasoning_model` (`mistral/mistral-large-latest`).

---

## 5. Orchestration Engine: `DiscussionLoop` & 5-Stage `TurnPipeline`

### 5.1 `DiscussionLoop` ([engine/orchestration/discussion_loop.py](../../engine/orchestration/discussion_loop.py))
`DiscussionLoop` executes multi-turn deliberations in-memory without relying on Slack webhook bounce-backs:
- **Workflow Snapshotting**: Snapshots the active workflow configuration at Turn 1 (`thread_state_manager.set_workflow_snapshot`) so mid-debate admin edits in Slack App Home never corrupt an in-flight thread.
- **Generation-Based Superseding**: When a human posts a new message in an active thread, `thread_state_manager.increment_generation` increments the thread's generation counter and cancels the prior `asyncio.Task`. In-flight stages check `ctx.is_superseded()` before LLM calls, tool loops, and Slack posts, aborting cleanly if superseded.
- **Re-Entrant Resumption**: Seamless continuation after a HITL approval or circuit-breaker override via `continue_discussion_from_turn_result` and `TurnPipeline.resume_from_checkpoint`.

### Diagram 3: The 5-Stage `TurnPipeline` & Two-Stage `InternalRevisor` Barrier

```mermaid
flowchart TD
    Start(["TurnPipeline.run(ctx: TurnContext)"]) --> GenCheck["Increment generation (if human trigger)\nRegister active asyncio.Task & reset web budget"]

    subgraph S1["Stage 1: ValidationStage (stages/validation.py)"]
        S1_Branch{"ctx.input.is_bot_trigger?"}
        S1_Human["User Turn Only:\n1. Heuristic + Sliding-Window Prompt Injection Guardrail\n2. Fetch Slack thread files & Hybrid DirectiveParser\n3. Admin/Slash Directives (/forget_thread GDPR purge, /grant_skill)\n4. Snapshot workflow & detect/update thread language\n5. Resolve initial target agent & pure-skill task filtering"]
        S1_Bot["Bot-Triggered Turn:\nZero-token fast path (skips guardrail, LLM intent\nextraction & file fetch).\nResolves next nominated/queued agent from remaining pool."]
        S1_Branch -->|"False (Human)"| S1_Human
        S1_Branch -->|"True (Agent)"| S1_Bot
    end

    GenCheck --> S1_Branch
    S1_Human & S1_Bot --> Trace1["Record 'validation' span in turn_traces"]

    subgraph S2["Stage 2: ResolutionStage (stages/resolution.py)"]
        S2_Lookup["Lookup agent_cfg in AgentSettingsManager\nFallback rotation if agent unconfigured"]
        S2_Spend["SpendGovernanceCircuitBreaker.is_budget_exceeded()\nCheck per-thread threshold ($1.50) & daily cap ($10.00)"]
        S2_Halt["If Tripped: Save TurnCheckpoint (pause_reason='circuit_breaker'),\npost Block Kit 'Continue Sequence' button & suspend thread"]
        S2_Lookup --> S2_Spend
        S2_Spend -->|"Exceeded"| S2_Halt
    end

    Trace1 --> S2_Lookup
    S2_Spend -->|"Within Budget"| Trace2["Record 'resolution' span in turn_traces"]

    subgraph S3["Stage 3: ContextPrepStage (stages/context_prep.py)"]
        S3_Hist["Slice history (/history N) & build 3-Tier Context:\n• Tier 1: Episodic Summary (DiscussionScribe)\n• Tier 2: Shared Round Evidence (RoundEvidenceStore)\n• Tier 3: Normalized sliding-window messages"]
        S3_Skills["Filter candidate skills via filter_skills_for_caller()\nDetect missing_required_skills & passive file_context"]
        S3_Prompt["build_agent_prompt() (prompts/builder.py):\nPersona + fixed_constraints + output_constraints (150w/70w or <60w compact)\n+ nomination_rules + workspace_context + thread-aware skills directory"]
        S3_Hist --> S3_Skills --> S3_Prompt
    end

    Trace2 --> S3_Hist
    S3_Prompt --> Trace3["Record 'context_prep' span in turn_traces"]

    subgraph S4["Stage 4: ExecutionStage, ToolLoopRunner & ControlPlaneHandler"]
        S4_Short{"Pure-skill task &\nmissing skill / file ACL?"}
        S4_DetNotice["Deterministic Missing-Skill Short-Circuit:\nZero-LLM-call concise refusal + single authorized\nagent username recommendation"]
        S4_LLM["execute_llm_with_retry() (core/llm_utils.py):\nPer-turn cached Presidio/Regex PII masking + LiteLLM acompletion"]
        S4_Tools["ToolLoopRunner (max 3 iterations, 60s timeout):\n• 5s delayed Slack status placeholder (tool_status.py)\n• load_skill + ToolPrincipal ACL + Indirect Output Screening\n• Final-iter tool-free synthesis + TurnFinalizer timeout/fallback\n• HITL pause -> save TurnCheckpoint (pause_reason='hitl')"]
        S4_Short -->|"Yes"| S4_DetNotice
        S4_Short -->|"No"| S4_LLM --> S4_Tools
    end

    Trace3 --> S4_Short
    S4_DetNotice & S4_Tools --> Trace4["Record 'execution' span in turn_traces"]

    subgraph S5["Stage 5: PostRecordStage (stages/post_record.py)"]
        S5_Word["apply_mechanical_word_limit() (max_words + 50w grace buffer)\nwhile preserving trailing /[Agent] nomination tags"]
        S5_Format["markdown_to_slack() + enforce_valid_nomination()\nAppend 'Skills used: [...]' & '{model : prompt/completion}' footer"]
        S5_Post["Post/update Slack message via SlackWorkspaceAdapter\nTrigger async ThreadNotesAgent, UsageAgent & FlatHistoryRecorder"]
        S5_Err["Centralized Error Handler:\n503 specialist deferral before end_chain | 429 retry queue"]
        S5_Word --> S5_Format --> S5_Post
    end

    Trace4 --> S5_Word
    S5_Post --> Trace5["Record 'post_record' span in turn_traces"]

    subgraph Rev["Post-Turn Barrier: Two-Stage InternalRevisor (revisor_service.py)"]
        R1["Stage 1 Fast Screen (anthropic/claude-haiku-5-5):\nVerify <target_message_to_verify> strictly against\n<initial_user_prompt> & <retrieved_evidence>"]
        R2{"Flagged\nATTENTION?"}
        R3["Stage 2 Confirmation (mistral-large-latest):\nFilter false positives; if confirmed, post warning\nto Slack & append [Internal Revisor Warning] to history"]
        R1 --> R2
        R2 -->|"Yes"| R3
    end

    Trace5 --> R1
```

### 5.2 Key Stage Innovations Verified in Live Code
- **User-Only Stage 1 Parsing & Guardrail Pre-Filtering**: Expensive operations—two-step prompt injection checks (`guardrail_service.is_prompt_injection`: zero-cost heuristic regex + capped sliding-window LanceDB embeddings), hybrid regex + LLM directive extraction (`directive_parser.parse`), dynamic per-turn language detection (the thread's active language updates on every substantive human prompt), `/forget_thread` GDPR purge short-circuiting, and Slack attachment downloads—execute **only** when `not ctx.input.is_bot_trigger`. Subsequent agent turns bypass these steps at zero token cost.
- **Stage 4 Collaboration Split (`ToolLoopRunner`, `ControlPlaneHandler`, `TurnFinalizer`)**: Interactive tool execution runs in [tool_loop_runner.py](../../engine/orchestration/stages/tool_loop_runner.py) (enforcing `ToolPrincipal` ACLs, mid-turn budget checks, indirect injection screening on tool outputs via `guardrail_service.screen_untrusted_tool_output()`, and skipping redundant tool-enabled follow-up completions on the final iteration when `substantive_iteration >= max_tool_iterations` or `skill_load_only_turns >= MAX_SKILL_LOAD_ONLY_ITERATIONS = 3` — pure `load_skill`-only turns are exempt from `max_tool_iterations` and capped separately), structured control-plane parsing runs in [control_plane_handler.py](../../engine/orchestration/stages/control_plane_handler.py), and response normalization runs in [turn_finalizer.py](../../engine/orchestration/stages/turn_finalizer.py) (`resolve_synthesis_timeout()` honors `tool_call_loop_timeout_seconds`, logs exception class names, and emits distinct timeout vs. non-timeout fallback text). Outbound LLM calls reuse `ctx.turn_masked_text_cache` in `execute_llm_with_retry()` (bypassing cache if unmapped `<TYPE_N>` placeholders appear).
- **Deterministic Missing-Skill Short-Circuit**: When a user prompt is a pure skill task (`is_pure_skill_task == True`, e.g., reading a document or searching the web) and the current agent lacks the required skill or file ACL (with no prior verified skill output in the round), `ExecutionStage` short-circuits the LLM call and emits a deterministic notice recommending a single best-fit authorized agent by `username` ([select_recommended_agent_from_keys](../../engine/skills/recommender.py)).
- **Dual-Layer Word Limit Enforcement**:
  1. *Prompt Layer ([builder.py](../../engine/prompts/builder.py#L187-L243))*: Injects `default_max_words` (`150`) or `short_max_words` (`70` for `is_short_output: true` agents), or switches to **Compact Override Mode** when `max_words < 60` (stripping multi-section `<output_contract>` blocks).
  2. *Mechanical Fail-Safe Layer ([post_record.py](../../engine/orchestration/stages/post_record.py#L61-L99))*: `apply_mechanical_word_limit` truncates responses exceeding `max_words + word_limit_grace_buffer` (`50` words, or `0` buffer when `max_words < 20`) while extracting and preserving trailing `/[Agent]` nomination tags so turn handoffs never break.
- **503 High-Demand Specialist Rotation & 429 Retry Queue**: If an LLM provider returns HTTP 503 during a *Sandwich* middle-pool turn, `PostRecordStage.handle_error` defers the faulted agent right before the `end_chain` and hands off to the next specialist so the discussion continues uninterrupted.

---

## 6. Deliberation Topologies, Workflows & Dialectical Convergence

### 6.1 Two-Tier Workflow Preset Management ([engine/config_store/workflow_manager.py](../../engine/config_store/workflow_manager.py))
`WorkflowManager` is a stateless file repository—reading JSON presets directly from disk on every `get_workflow()` / `list_workflows()` call and persisting custom presets atomically via `save_workflow()` (no in-memory preset cache or `reload()` method). It merges two directories of workflow presets while protecting reserved system default IDs (`REQUIRED_DEFAULT_WORKFLOW_IDS`):
1. **Immutable Engine Seed Workflows ([engine/workflows/](../../engine/workflows))**:
   - [default_review_flow.json](../../engine/workflows/default_review_flow.json) (`mode: "fixed"`): `Visionary` → `Innovator` → `Sceptic` → `EngineeringLead` → `ProductStrategist`.
   - [default_sandwich.json](../../engine/workflows/default_sandwich.json) (`mode: "sandwich"`):
     - `start_chain`: `ScopeOptimizer` (`agent-10005`), `Visionary` (`agent-10001`), `UserAdvocate` (`agent-10007`)
     - `middle_pool`: All remaining enabled debate personas (dynamic peer nomination)
     - `end_chain`: `SecurityArchitect` (`agent-10008`), `Sceptic` (`agent-10003`), `Revisor` (`agent-10015`)
   - [parallel_dialectic_flow.json](../../engine/workflows/parallel_dialectic_flow.json) (`mode: "scatter_gather"`):
     - `start_chain`: `Visionary` (`agent-10001`)
     - `scatter_agents`: All remaining non-end-chain specialists executing concurrently in isolated `asyncio.TaskGroup` branches
     - `end_chain`: `ROIStrategist` (`agent-10006`)
2. **Implementer Custom Workflows ([config/workflows/](../../config/workflows))**:
   - [idea_architecture_feasibility_review.json](../../config/workflows/idea_architecture_feasibility_review.json) (`mode: "fixed"`, 9-turn chain)
   - [idea_conceptual_feasibility_review.json](../../config/workflows/idea_conceptual_feasibility_review.json) (`mode: "fixed"`, 9-turn chain)
   - [quick_tech_triage.json](../../config/workflows/quick_tech_triage.json) (`mode: "fixed"`, `LegalAdvisor` → `SecurityArchitect`)

### Diagram 4: Topologies & Challenger → Arbitrator Convergence State Machine

```mermaid
stateDiagram-v2
    [*] --> Turn1_Routing: Human Prompt Arrives

    state "Workflow Mode Selection" as Turn1_Routing
    Turn1_Routing --> Fixed_Chain: mode == "fixed" or Explicit /[@Agent] Tags
    Turn1_Routing --> Scatter_Phase: mode == "scatter_gather" (after Turn 1 Start Agent)
    Turn1_Routing --> Sandwich_Start: mode == "sandwich"
    Turn1_Routing --> Open_Debate_Pool: /open_debate [Agent]

    state "Fixed Chain Execution" as Fixed_Chain {
        [*] --> Next_Fixed_Agent
        Next_Fixed_Agent --> Next_Fixed_Agent: Remaining in chain
        Next_Fixed_Agent --> [*]: Chain exhausted
    }

    state "Parallel Dialectic (Scatter-Gather)" as Scatter_Phase {
        [*] --> Concurrent_Branches: asyncio.TaskGroup fan-out (isolated_branch=True + $0.05 budget reservation)
        Concurrent_Branches --> Gather_Reducer: Deterministic history merge
        Gather_Reducer --> End_Chain_Synthesis: Execute end_chain sequentially
        End_Chain_Synthesis --> [*]
    }

    state "Sandwich & Open Debate Deliberation" as Sandwich_Start {
        [*] --> Start_Chain: Execute start_chain sequentially
        Start_Chain --> Middle_Pool: Enter dynamic specialist pool
        Open_Debate_Pool --> Middle_Pool

        state "Middle Pool (Peer Nomination via nominate_next_speaker or /[Agent])" as Middle_Pool
        Middle_Pool --> Convergence_Check: Agent calls signal_consensus_convergence

        state "Consecutive Convergence Counter >= Threshold (3)?" as Convergence_Check
        Convergence_Check --> Middle_Pool: Below threshold (< 3)
        Convergence_Check --> Challenger_Turn: Threshold met (>= 3) & stress_test.enabled

        state "Dialectical Challenger (System Agent)" as Challenger_Turn
        Challenger_Turn --> Arbitrator_Turn: Mandatory handoff to Arbitrator

        state "Arbitrator Verdict Gate (System Agent)" as Arbitrator_Turn
        Arbitrator_Turn --> End_Chain: Verdict A (Consensus Defended/Patched -> Fast-Forward)
        Arbitrator_Turn --> Middle_Pool: Verdict B (Consensus Failed -> Reset streak & resume debate)

        Middle_Pool --> End_Chain: All middle_pool specialists exhausted
        End_Chain --> [*]
    }

    Fixed_Chain --> Round_Check
    Scatter_Phase --> Round_Check
    Sandwich_Start --> Round_Check

    state "Multi-Round Check (/rounds N)" as Round_Check
    Round_Check --> Turn1_Routing: active_rounds > 1 & consensus not reached (decrement_rounds)
    Round_Check --> Scribe_Conclusion: Rounds complete or consensus reached
    Scribe_Conclusion --> [*]
```

---

## 7. Hybrid State Persistence & 3-Tier Context Memory

### 7.1 `ThreadStateManager` Facade ([engine/orchestration/thread_state.py](../../engine/orchestration/thread_state.py))
`ThreadStateManager` coordinates four specialized domain stores in [engine/orchestration/state/](../../engine/orchestration/state/__init__.py) backed by SQLite WAL transactions:
1. **`DiscussionStateStore` ([discussion_store.py](../../engine/orchestration/state/discussion_store.py))**: Tracks active `asyncio.Task` handles, `remaining_agents` (nullable to distinguish uninitialized vs. exhausted queues), `custom_flow`, `open_debate`, `stop_requested`, `rounds`, `round_sequence`, `workflow_snapshot`, `consensus_reached`, `convergence_speakers`, `initial_prompt`, `active_prompt`, and `is_pure_skill_task`.
2. **`TurnRetryStateStore` ([retry_store.py](../../engine/orchestration/state/retry_store.py))**: Manages per-thread generation counters (`get_generation`, `increment_generation`), 429 rate-limit retry queues, and 503 high-demand error tracking.
3. **`ThreadContextStore` ([context_store.py](../../engine/orchestration/state/context_store.py))**: Persists `/history` window cutoffs (`HistoryLimitConfig`), `max_words`, `min_words`, `scribe_max_words`, `scribe_min_words`, active thread `language`, `excluded_agents`, `included_agents`, `format_modifiers`, and attached `file_context` (`FileContext`).
4. **`RoundEvidenceStore` ([evidence_store.py](../../engine/orchestration/state/evidence_store.py))**: Caches read-only tool outputs (`web_search`, `fetch_web_page`, `read_document`, `list_documents`, `search_knowledge_rag`) per round so downstream agents and `InternalRevisor` share verified evidence without redundant tool calls.

### Diagram 5: 3-Tier Memory Architecture & 14-Table SQLite Schema (`data/izvor.db`)

```mermaid
flowchart LR
    subgraph Memory["3-Tier LLM Context Assembly (Stage 3 & message_builder.py)"]
        direction TB
        T1["Tier 1: Episodic Thread Summary\n<episodic_thread_summary>\nGenerated by DiscussionScribe when history is sliced"]
        T2["Tier 2: Shared Round Evidence\n<shared_round_evidence>\nDeduplicated read-only tool outputs (max 40,000 chars)"]
        T3["Tier 3: Sliding-Window Verbatim History\nNormalized user/assistant turns + passive <untrusted_file_content>"]
        T1 --> T2 --> T3
    end

    subgraph SQLite["SQLite WAL State Engine: data/izvor.db (engine/core/database.py — 14 Tables, Schema v18)"]
        direction TB
        TB1[("1. thread_sessions\n(status, remaining_agents, rounds,\nworkflow_snapshot, active_prompt,\nconvergence_speakers, is_pure_skill_task,\nskill_priority_tiers (v16), stop_snapshot (v17))")]
        TB2[("2. thread_context\n(history_limit_config, max/min_words,\nlanguage, excluded/included_agents,\nformat_modifiers, file_context)")]
        TB3[("3. spend_ledger\n(channel_id, thread_ts, model_name,\nprompt/completion_tokens, cost_usd)")]
        TB4[("4. hitl_approvals\n(request_id, agent_name, skill_name,\nfn_name, args_hash, status, expires_at)")]
        TB5[("5. thread_skills\n(channel_id, thread_ts, agent_id,\nskill_name, granted_at, expires_at)")]
        TB6[("6. event_dedup\n(event_id, received_at)\n+ in-memory LRU fallback\nGDPR: erased:<sha256> tombstones")]
        TB7[("7. thread_usage_meta\n(channel_name, usage_msg_ts,\nis_completed, last_updated)")]
        TB8[("8. thread_notes_state\n(live_note_ts/content,\nconclusion_note_ts/content, is_live_pinned)")]
        TB9[("9. turn_checkpoints\n(checkpoint_id, pause_reason, messages_json,\npending_tool_call_json, token_mapping_json, status,\nisolated_branch (schema v18), expires_at — HITL-paired rows align to the 600s hitl_approvals TTL)")]
        TB10[("10. turn_traces\n(trace_id, stage_name, duration_ms,\ntokens, tools_called, status)")]
        TB11[("11. audit_anchors\n(month, seq, entry_hash, anchored_at)")]
        TB12[("12. thread_retry_state\n(retry_queue_json, already_retried_json,\nerrored_503_json, updated_at)")]
        TB13[("13. thread_generations\n(channel_id, thread_ts, generation,\nupdated_at)")]
        TB14[("14. test_spend_ledger\n(source, run_id, model_name,\nprompt/completion_tokens, cost_usd)")]
    end

    TB1 & TB2 & TB8 --> Memory
```

---

## 8. Declarative Skills Engine, Hybrid RAG & External MCP Integration

### 8.1 Declarative `SKILL.md` Architecture ([engine/skills/registry.py](../../engine/skills/registry.py))
Every skill in Izvor is defined by a `SKILL.md` file with mandatory YAML frontmatter (`name`, `display_name`, `description`, `scope`, `requires_human_ITL`, `requires_admin`, `triggers`) and optional `action.py` (orchestrator/directive handler) or `tools.py` (custom tool schemas and handlers). Modularized across [parser.py](../../engine/skills/parser.py), [policy.py](../../engine/skills/policy.py), [recommender.py](../../engine/skills/recommender.py), and [registry.py](../../engine/skills/registry.py), `SkillRegistry` uses lazy initialization (`auto_load=False` at import time) populated cleanly during startup `reload()`.

#### A. Extensible Implementer-Configurable Agent Tool Skills (4 OOB in [config/skills/](../../config/skills))
| Skill Name | Scope | Slash Triggers | Requires Admin | Requires HITL | Bound Tools & Capabilities |
| :--- | :--- | :--- | :---: | :---: | :--- |
| [`document_reader`](../../config/skills/document_reader/SKILL.md) | `agent` | `/read_file`, `/read-file`, `/file`, `/attachment`, `/document_reader`, `/document-reader` | No | No | `list_documents`, `read_document` (sandboxed to `agents_resources/`, supports TXT/MD/PDF via `pypdf`, enforces per-file `authorized_agents` ACLs, `handles_files: true`). |
| [`document_authoring`](../../config/skills/document_authoring/SKILL.md) | `agent` | `/document_authoring`, `/authoring`, `/write_document`, `/write_doc`, `/document_writer`, `/document-authoring`, `/document-writer`, `/write-document`, `/write-doc` | No | **Yes** | `write_document` (supports `mode="overwrite"` and `mode="append"`, sandboxed to `agents_resources/`, blocks protected paths & >1MB writes, requires Slack HITL approval). |
| [`knowledge_base_rag`](../../config/skills/knowledge_base_rag/SKILL.md) | `agent` | `/rag`, `/search_docs`, `/search-docs`, `/knowledge` | No | No | `search_knowledge_rag` ([tools.py](../../config/skills/knowledge_base_rag/tools.py)) — queries `RAGService` across `scope="all"` (shared + agent knowledge) or `scope="self"`. |
| [`web_research`](../../config/skills/web_research/SKILL.md) | `agent` | `/web_research`, `/web-research`, `/webresearch` | No | No | `web_search` (multi-engine `ddgs` scraper) and `fetch_web_page` (DNS-pinned, SSRF/Slowloris-guarded HTTPX scraper, max 5 fetches/turn). |

#### B. 24 Built-in Control-Plane & Directive Skills ([engine/skills/builtin/](../../engine/skills/builtin))
| Skill Name | Scope | Registered Slash Triggers (`SKILL.md`) | Requires Admin | Purpose & Behavior |
| :--- | :--- | :--- | :---: | :--- |
| [`control_plane`](../../engine/skills/builtin/control_plane/SKILL.md) | `orchestrator` (`global: true`) | *(None — Agent Tool)* | No | Provides `nominate_next_speaker` (with dynamic non-self peer enum), `request_user_clarification`, and `signal_consensus_convergence`. |
| [`first`](../../engine/skills/builtin/first/SKILL.md) | `orchestrator` | `/first` | No | Designates the first speaker for the debate while preserving the remaining panel (`auto_detect: false`). |
| [`open_debate`](../../engine/skills/builtin/open_debate/SKILL.md) | `orchestrator` | `/open_debate`, `/open-debate`, `/opendebate` | No | Starts an open debate with a designated speaker without fixed start/end chains (`auto_detect: false`). |
| [`rounds`](../../engine/skills/builtin/rounds/SKILL.md) | `orchestrator` | `/rounds`, `/round`, `/next_round`, `/next-round`, `/nextround` | No | Sets or advances deliberation rounds (`1..5`) for the thread (`auto_detect: false`, slash-origin gated). |
| [`stop_discussion`](../../engine/skills/builtin/stop_discussion/SKILL.md) | `orchestrator` | `/stop` | No | Short-circuit stop command (`auto_detect: false`) that immediately halts active tasks in the thread and persists a resumable stop snapshot (shared round evidence + thread skill grants preserved). |
| [`continue_discussion`](../../engine/skills/builtin/continue_discussion/SKILL.md) | `orchestrator` | `/continue`, `/resume` | No | Resumes a `/stop`-ped thread from the interrupted speaker by restoring the persisted stop snapshot (`auto_detect: false`, slash-origin only, zero LLM cost). |
| [`exclude_agents`](../../engine/skills/builtin/exclude_agents/SKILL.md) | `orchestrator` | `/exclude` | No (`off`=Admin) | Excludes specified personas from participating in the thread (`auto_detect: true`). |
| [`include_agents`](../../engine/skills/builtin/include_agents/SKILL.md) | `orchestrator` | `/include` | No (`off`=Admin) | Explicitly adds personas to the thread's active deliberation pool (`auto_detect: true`). |
| [`grant_skill`](../../engine/skills/builtin/grant_skill/SKILL.md) | `orchestrator` | `/grant_skill`, `/grant-skill` | **Yes** | Grants an ephemeral thread-scoped skill to specific agent(s) (`auto_detect: false`). |
| [`grant_skill_for_all`](../../engine/skills/builtin/grant_skill_for_all/SKILL.md) | `orchestrator` | `/grant_skill_for_all`, `/grant-skill-for-all`, `/grant_for_all`, `/grant-for-all` | **Yes** | Grants skill(s) to all agents in the thread for `thread_skill_expiration_time` hours (`auto_detect: false`). |
| [`revoke_skill_for_all`](../../engine/skills/builtin/revoke_skill_for_all/SKILL.md) | `orchestrator` | `/revoke_skill_for_all`, `/revoke-skill-for-all`, `/revoke_for_all` | **Yes** | Revokes thread-scoped skill grants (`auto_detect: false`). |
| [`list_skills`](../../engine/skills/builtin/list_skills/SKILL.md) | `orchestrator` | `/list_skills`, `/list-skills`, `/skills` | No | Deterministically posts the thread-aware directory of skills and agent permissions directly from `SkillRegistry` (no system agent / LLM call) (`auto_detect: false`). |
| [`list_agents`](../../engine/skills/builtin/list_agents/SKILL.md) | `orchestrator` | `/list_agents`, `/list-agents`, `/agents` | No | Deterministically posts the agent roster across thread/workflow/active/system/all scopes (optional `detailed`) directly from thread state and workspace settings, chunked to fit Slack message limits (no LLM call) (`auto_detect: false`). |
| [`list_workflows`](../../engine/skills/builtin/list_workflows/SKILL.md) | `orchestrator` | `/list_workflows`, `/list-workflows`, `/workflows` | No | Deterministically posts built-in and custom workflow presets with active thread override/snapshot status (optional `detailed`), chunked to fit Slack limits (no LLM call) (`auto_detect: false`). |
| [`select_workflow`](../../engine/skills/builtin/select_workflow/SKILL.md) | `orchestrator` | `/select_workflow`, `/select-workflow`, `/workflow` | **Yes** | Applies a workflow preset strictly to the current thread via `thread_override` snapshot (never mutates App Home / `agent_state.json`); supports inline prompt continuation and `off` reset (`auto_detect: false`). |
| [`create_workflow_fixed`](../../engine/skills/builtin/create_workflow_fixed/SKILL.md) | `orchestrator` | `/create_workflow_fixed`, `/create-workflow-fixed` | **Yes** | Creates a named custom fixed-mode workflow preset, persists it, sets it as the workspace-wide default, and activates immediately without restart; strictly command-only (no trailing prompt, `auto_detect: false`). |
| [`usage_summary`](../../engine/skills/builtin/usage_summary/SKILL.md) | `orchestrator` | `/usage`, `/usage_summary`, `/usage-summary`, `/spend` | No | Deterministically summarizes Production (`spend_ledger`) vs. Testing (`test_spend_ledger`, omitted when `0`) token/USD spend across `IZVOR_TIMEZONE` periods (`auto_detect: false`, no LLM call). |
| [`max_words`](../../engine/skills/builtin/max_words/SKILL.md) | `prompt_modifier` | `/max_words`, `/max-words`, `/maxwords`, `/max` | No (`off`=Admin) | Sets maximum word limit per turn (`1..2000` or `off`, `auto_detect: true`). |
| [`min_words`](../../engine/skills/builtin/min_words/SKILL.md) | `prompt_modifier` | `/min_words`, `/min-words`, `/minwords`, `/min` | No (`off`=Admin) | Sets minimum word length per turn (`1..1000` or `off`, `auto_detect: true`). |
| [`scribe_max_words`](../../engine/skills/builtin/scribe_max_words/SKILL.md) | `orchestrator` | `/scribe_max_words`, `/scribe-max-words`, `/scribemaxwords` | No (`off`=Admin) | Sets word ceiling (`1..2000` or `off`) for Discussion Scribe notes (`auto_detect: true`). |
| [`scribe_min_words`](../../engine/skills/builtin/scribe_min_words/SKILL.md) | `orchestrator` | `/scribe_min_words`, `/scribe-min-words`, `/scribeminwords` | No (`off`=Admin) | Sets minimum word count (`1..2000` or `off`) for Discussion Scribe notes (`auto_detect: true`). |
| [`thread_history`](../../engine/skills/builtin/thread_history/SKILL.md) | `orchestrator` | `/history` | No | Truncates prior thread history window to the last `N` messages (`0..50`, `auto_detect: true`). |
| [`revoke_constraint`](../../engine/skills/builtin/revoke_constraint/SKILL.md) | `orchestrator` | `/revoke_constraint`, `/revoke-constraint`, `/revoke` | **Yes** | Clears thread word limits, thread language, inclusions, exclusions, modifiers, or `all` (`auto_detect: false`). |
| [`forget_thread`](../../engine/skills/builtin/forget_thread/SKILL.md) | `orchestrator` | `/forget_thread`, `/forget-thread` | **Yes** | Permanently purges persisted DB state, flat histories, Scribe notes, downloads, and caches for `(channel_id, thread_ts)` (`auto_detect: false`). |

### 8.2 Hybrid Local RAG Engine ([engine/services/rag/](../../engine/services/rag/service.py))
- **Incremental Sync & Auto-Reindex ([sync_engine.py](../../engine/services/rag/sync_engine.py), [document_parser.py](../../engine/services/rag/document_parser.py))**: Scans `config/rag_knowledge/shared/` and per-agent subdirectories (`config/rag_knowledge/agent-10008/`), tracks SHA-256 hashes + `__meta__.config_hash` in `data/.rag_cache/file_manifest.json` (auto-reindexing on embedding/PII/chunk config drift), parses Markdown outside fenced ` ``` ` / `~~~` blocks, uses collision-free 8-char SHA-256 `sanitize_id`, shares document-level PII `token_mapping` across chunks during `"AT_INGESTION"` masking, and generates 3072-dim embeddings via LiteLLM (`gemini/gemini-embedding-001` in [embeddings.py](../../engine/services/rag/embeddings.py)).
- **Hybrid Search ([vector_store.py](../../engine/services/rag/vector_store.py))**: Combines dense cosine similarity search in LanceDB (`data/.rag_cache/lancedb/`) with Tantivy BM25 full-text search using Reciprocal Rank Fusion (RRF), validates SQL filter literals with Unicode `_SAFE_ID_RE = ^[\w.:/ '-]{1,256}$`, and falls back gracefully to BM25 if embedding generation fails.
- **Retrieval-Time PII Masking**: Respects `rag.pii_masking` (`"AT_RETRIEVAL"`, `"AT_INGESTION"`, or `"NONE"`) and appends citation fidelity rules ([citation_instructions.md](../../engine/services/rag/citation_instructions.md)).

### 8.3 External Model Context Protocol (MCP) Client Integration ([engine/services/mcp/](../../engine/services/mcp/client_manager.py))
- **Transports**: Supports `stdio` subprocess servers and `sse` / `streamable_http` remote servers configured in `system_settings.json` (`mcp_servers`).
- **Process & Environment Hardening ([windows_process.py](../../engine/services/mcp/windows_process.py), [security_bridge.py](../../engine/services/mcp/security_bridge.py))**: Strips sensitive host environment variables (`SLACK_*`, `*_API_KEY`, `AUDIT_HMAC_SECRET`) before spawning `stdio` MCP servers, assigns child processes to a Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) to prevent orphan processes, namespaces tools as `mcp__{server}__{tool}`, and enforces HITL approval on mutating/destructive MCP tools.

---

## 9. Security, Privacy, HITL Checkpointing & Audit Architecture

### Diagram 6: Progressive Skill Disclosure, HITL Durable Checkpointing & Security Boundary

```mermaid
sequenceDiagram
    autonumber
    participant Agent as ToolLoopRunner (stages/tool_loop_runner.py)
    participant Masker as PIIMasker (pii_masker.py)
    participant LLM as LiteLLM Provider
    participant Registry as SkillRegistry & ToolPrincipal ACL
    participant HITL as HITL Manager & TurnCheckpointStore
    participant Guardrail as GuardrailService (guardrail.py)
    participant Slack as Slack Thread (Admin / User)

    Agent->>Masker: Mask outbound messages (Presidio NER + Regex -> <EMAIL_0>, <API_KEY>)
    Masker-->>Agent: Masked messages + turn_token_mapping
    Agent->>LLM: acompletion(messages, tools=[load_skill, control_plane])
    LLM-->>Agent: tool_call: load_skill("document_authoring")

    Agent->>Registry: Verify "document_authoring" in ctx.authorized_skills
    Registry-->>Agent: Unlock write_document schema & skill instructions
    Agent->>LLM: Follow-up acompletion with unlocked write_document schema
    LLM-->>Agent: tool_call: write_document(rel_path="report.md", content="...")

    Agent->>Masker: _unmask_argument_values(raw_args, turn_token_mapping)
    Agent->>Registry: Check requires_human_ITL ("document_authoring" == True)
    Agent->>HITL: Create PENDING approval in hitl_approvals (SHA-256 args_hash)
    Agent->>HITL: Save TurnCheckpoint in turn_checkpoints (pause_reason="hitl", sibling tool stubs)
    Agent->>Slack: Render Block Kit Approve / Deny interactive buttons & halt turn

    Note over Slack,HITL: Asynchronous Human-in-the-Loop Decision
    Slack->>HITL: POST /slack/interactivity (hitl_actions.py -> Approve)
    HITL->>HITL: Atomic UPDATE hitl_approvals WHERE status='PENDING' -> 'APPROVED' -> 'CONSUMED'
    HITL->>Registry: execute_tool_async("write_document", principal=ToolPrincipal("agent", agent_key))
    Registry-->>HITL: Wrapped <untrusted_file_content> tool output
    HITL->>Guardrail: screen_untrusted_tool_output(result)
    Guardrail-->>HITL: Clean result or sanitized warning (INDIRECT_INJECTION_DETECTED)
    HITL->>Agent: TurnPipeline.resume_from_checkpoint() -> LLM completion -> Stage 5 -> Resume DiscussionLoop
```

### 9.1 Six-Layer Defense-in-Depth Security Model
1. **Ingress Authentication, Burst Rate Limiting & Anti-IDOR**:
   - Slack requests require HMAC-SHA256 verification (`verify_slack_signature` in [slack_security.py](../../engine/core/slack_security.py)); admin-gated interactive actions enforce `SLACK_ADMIN_USER_IDS` and emit `ADMIN_ACTION_DENIED` on unauthorized attempts.
   - Scribe conclusion downloads ([scribe_actions.py](../../engine/adapters/slack/actions/scribe_actions.py)) verify workspace channel membership before file dispatch (`403` / `UNAUTHORIZED_SCRIBE_DOWNLOAD`).
   - Admin REST API endpoints (`/api/*` in [engine/api/router.py](../../engine/api/router.py) & [engine/api/dependencies.py](../../engine/api/dependencies.py)) require HTTP Basic Auth (`secrets.compare_digest`) protected by a sliding-window IP brute-force limiter ([rate_limiter.py](../../engine/services/rate_limiter.py), max 5 failures per 60s). Mutating `/api/*` routes additionally pass router-level proxy-aware Admin CSRF/origin validation (`verify_admin_request_origin`, ordered after `verify_admin_basic_auth`, emitting `ADMIN_CSRF_BLOCKED` with sliding-window burst suppression and HTTP 403 on malformed IPv6 `Origin`/`Referer`), and `/docs`, `/redoc`, `/openapi.json` require Admin Basic Auth via `verify_docs_auth_in_production` when `ENVIRONMENT=production`.
2. **Hybrid Prompt Injection & Indirect Tool-Output Guardrail ([guardrail.py](../../engine/services/security/guardrail.py))**:
   - Runs fast heuristic signature pre-checks (`PROMPT_INJECTION_BLOCKED`) on the raw input, normalizes strict Slack user/bot mentions (`<@U...>`, `<@U...|handle>`) before embedding sliding prompt windows (`800`-char window, `200`-char stride, max `8` windows; 500-entry LRU cache), and queries the LanceDB `guardrail_signatures` table using cosine distance (`threshold = 0.75`) with configurable `guardrail_fail_mode` (`"open"` or `"closed"`). Standalone allowlisted built-in control directives (with zero residual prose) skip semantic embedding via `is_standalone_control_command()` while still running the zero-cost heuristic pre-filter.
   - **Automatic seeding & re-embedding (`ensure_seeded`)**: On startup (and via `python scripts/seed_guardrails.py [--force]`), seeds the LanceDB `guardrail_signatures` table from the committed 1,000-signature corpus `engine/services/security/guardrail_seed.jsonl` (`GUARDRAIL_SEED_FILE`, override via `IZVOR_GUARDRAIL_SEED_FILE`). A metadata sidecar `<db_dir>/guardrail_signatures_meta.json` records `(schema_version, embedding_model, embedding_dim, seed_sha256, row_count, seeded_at_utc)`; when the table is missing or any of `(embedding_model, embedding_dim, seed_sha256)` drifts, the table is automatically re-embedded in the new vector space (embedding failures abort before touching existing state). Up-to-date installations hit a zero-API-call fast path.
   - Screens untrusted tool outputs (`screen_untrusted_tool_output`) inside the tool loop and HITL resume paths, replacing detected payloads with a sanitized warning and logging `INDIRECT_INJECTION_DETECTED`. Under `guardrail_fail_mode="closed"`, an unavailable embedding/LanceDB verification path fails closed: the output is replaced by a `[CONTENT BLOCKED: ...]` placeholder (`GUARDRAIL_FAIL_CLOSED_BLOCKED`, never cached as round evidence); under `"open"` it degrades to pass-through with `GUARDRAIL_DEGRADED_OPEN`. HITL `🛠️` output posted to Slack is additionally unmasked for human readers, backtick-escaped, truncated, posted as `username="Panel System"`, and excluded from `fetch_thread_history` re-ingestion.
3. **Two-Way PII, Secret Masking & Log Scrubbing ([pii_masker.py](../../engine/services/security/pii_masker.py), [logging_filters.py](../../engine/core/logging_filters.py))**:
   - When `strict_privacy_mode_enabled` is active, outbound LLM prompts are scrubbed via hardened deterministic regexes (API keys, padded JWTs, full PEM envelopes, `xox*` Slack tokens, emails, SSNs, Luhn-validated credit cards, international phone numbers, validated IPv4 octets) and a configurable multi-language `pii_ner_models` Microsoft Presidio NER registry (`PERSON`, `LOCATION`, `PHONE_NUMBER`, `EMAIL_ADDRESS`, `IP_ADDRESS`, `US_SSN`, `CREDIT_CARD`, `IBAN_CODE`, cached process-wide per model tuple in `_PRESIDIO_ANALYZER_CACHE`), replacing values with reversible 0-indexed placeholders (`<PERSON_0>`, `<EMAIL_0>`). Unchanged outbound history reuses `TurnContext.turn_masked_text_cache` in `execute_llm_with_retry()` (while bypassing the cache whenever an unmapped `<TYPE_N>` literal placeholder is detected). Tool arguments are unmasked via `turn_token_mapping`, and `TurnFinalizer` unmasks final Slack deliverables **only** when `strict_privacy_mode_enabled` is `true`; outbound responses are scanned by `scan_output_for_secrets`, and `logging_filters.py` attaches secret/Basic-auth scrubbing filters across root, `uvicorn*`, and `httpx` loggers.
4. **Prompt Injection Delimiter Containment ([security_utils.py](../../engine/core/security_utils.py))**:
   - All external file contents, web pages, RAG excerpts, and tool results are sanitized (neutralizing any embedded closing tags) and wrapped in `<untrusted_file_content>...</untrusted_file_content>` tags.
5. **Fail-Closed `ToolPrincipal` ACLs & SSRF/FS-Safe Tools ([local_tools.py](../../engine/services/local_tools.py), [web_tools.py](../../engine/services/web_tools.py))**:
   - Every tool invocation requires an explicit `ToolPrincipal(kind, id)` verified against `authorized_skills` and per-file `authorized_agents`.
   - `web_tools.py` serializes `DDGS` searches under `_DDGS_ENGINE_LOCK`, resolves DNS once, blocks private/loopback/link-local/cloud-metadata IP ranges (`169.254.169.254`, RFC1918, IPv6 unique-local), pins validated IPs at the transport layer, restricts default HTTP/HTTPS ports to `[80, 443]`, enforces fail-closed `Content-Type` allowlists, bounds slow responses with a monotonic Slowloris deadline, and caps response bodies at 2MB.
   - `local_tools.py` normalizes Unicode filenames, filters symlink escapes outside `agents_resources/`, caps reads at `MAX_READ_DOCUMENT_CHARS = 50000`, and performs atomic temp-file + `os.replace()` document writes.
6. **Non-Repudiable Cryptographic Audit Logging ([audit_logger.py](../../engine/services/audit_logger.py), [integrity_checks.py](../../engine/orchestration/integrity_checks.py))**:
   - Security and administrative events are written to monthly `data/audit/audit_YYYY_MM.jsonl` files protected by a cross-process file lock (`.audit.lock`).
   - Each entry contains a monotonic sequence number `seq`, `prev_hash`, `key_id`, and an `HMAC-SHA256` `entry_hash` signed via rotating multi-key keyring (`AUDIT_HMAC_KEYS_JSON`, `AUDIT_HMAC_ACTIVE_KEY_ID`, with single-key `AUDIT_HMAC_SECRET` fallback).
   - Head hashes are anchored in the SQLite `audit_anchors` table to detect log truncation or trailing-line deletion (compacted safely on closed past months via `retention_audit_anchors_compact_enabled` while preserving terminal `MAX(seq)` for on-disk files), and `CRITICAL` security events dispatch real-time Slack DM alerts to workspace admins.

---

## 10. Spend Governance, Slack App Home & Admin REST API

### 10.1 Spend Governance & Autonomous Pricing ([pricing_service.py](../../engine/services/pricing_service.py), [circuit_breaker.py](../../engine/pipeline/spend_governance/circuit_breaker.py))
- **Token & USD Accounting (Dual-Ledger Isolation)**: Every production LLM completion and embedding batch records prompt/completion tokens and USD cost into `spend_ledger`, while live-LLM E2E (`tests/e2e/runner.py`) and Eval (`tests/evals/isolation.py`, `tests/evals/scorers.py`) runs sync into `test_spend_ledger` on teardown so test expenses never trip production budgets.
- **3-Tier Pricing Resolution**: Resolves per-token rates from (1) `data/pricing/model_pricing_cache.json` (7-day TTL refreshed asynchronously by `PricingAgent` via structured JSON feeds in `pricing_feeds.py`), (2) exact/bare `data/pricing/baseline_prices.json`, (3) `litellm.model_cost`, then (4) prefix/substring `data/pricing/baseline_prices.json`, with a `$15.00`/`$75.00` fail-expensive fallback.
- **Two-Tiered Circuit Breaker & Zero-LLM `/usage`**: Enforces per-thread limits (`circuit_breaker_threshold_usd`, default `$1.50`) and `IZVOR_TIMEZONE`-aligned global workspace daily caps (`daily_budget_usd`, default `$10.00`), including mid-turn tool-loop budget checks (`_is_mid_turn_budget_exceeded` in [tool_loop_runner.py](../../engine/orchestration/stages/tool_loop_runner.py)) and atomic `$0.05` branch reservations during Scatter-Gather execution. Users can query deterministic Production/Testing summaries anytime via `/usage`.

### 10.2 Slack App Home Control Plane ([engine/services/slack_home/](../../engine/services/slack_home/__init__.py))
Workspace administrators (`SLACK_ADMIN_USER_IDS`) manage the platform live inside the Slack App Home UI across three modular tabs backed by [views.py](../../engine/services/slack/views.py) (per-user publish locks, Block Kit text sanitization, and payload-hash deduplication):
1. **Agents Tab ([agents_tab.py](../../engine/services/slack_home/agents_tab.py))**: Enable/disable debate personas, assign LLM models from `model_provider_catalog.json`, toggle short output mode (`is_short_output`), assign skills, and configure system agents (`Challenger`, `Arbitrator`, `InternalRevisor`, `DiscussionScribe`, `Orchestrator`).
2. **Workflows Tab ([workflows_tab.py](../../engine/services/slack_home/workflows_tab.py))**: Select/load the active workflow preset (`select_workflow_preset`, `load_workflow_preset_button`), or create/edit/delete custom `sandwich`, `fixed`, and `scatter_gather` workflows (all actions enforce `admin_required=True` and log `ADMIN_ACTION_DENIED` on unauthorized attempts).
3. **Governance & System Settings Tab ([governance_tab.py](../../engine/services/slack_home/governance_tab.py))**: Configure circuit breakers, daily USD budgets (displaying live Today's Spend as `Production (Prod + Test) / Cap` with Production-driven status), Scribe toggles, convergence fast-forward, strict privacy mode, output word limits, and one-click backup restores (`data/backups/`).

### 10.3 HTTP & Admin REST API Endpoints ([api/router.py](../../engine/api/router.py), [adapters/slack/router.py](../../engine/adapters/slack/router.py))

| Endpoint | Method | Auth | Handler | Description |
| :--- | :---: | :--- | :--- | :--- |
| `/`, `/health` | `GET` | Public | `api.router.health_check` | Lightweight liveness probe returning `{"status": "healthy", "service": "Izvor Multi-Agent Hub"}`. |
| `/health/ready` | `GET` | Public | `api.router.public_readiness_check` | Minimal readiness probe (`200` for `ready`/`degraded`, `503` for `starting`/`unhealthy`). |
| `/docs`, `/redoc`, `/openapi.json` | `GET` | Public (dev) / Basic Auth (`ENVIRONMENT=production`) | `verify_docs_auth_in_production` | OpenAPI/Swagger documentation routes; require Admin Basic Auth when `ENVIRONMENT=production`. |
| `/static/*`, `/avatars/*` | `GET` | Public | `MultiDirStaticFiles` | Serves persona avatars from `config/avatars/` with fallback to `engine/avatars/`. |
| `/slack/events` | `POST` | Slack HMAC | `events.handle_slack_events` | Receives Slack Events API webhooks (`app_mention`, `message`, `app_home_opened`). |
| `/slack/interactivity`, `/slack/actions` | `POST` | Slack HMAC | `interactivity.handle_slack_interactivity` | Processes Block Kit button clicks, modal submissions, HITL approvals, and App Home actions. |
| `/api/health` | `GET` | Basic Auth | `api.router.admin_health_check` | Returns service status and list of registered agent keys (`17` personas). |
| `/api/health/ready` | `GET` | Basic Auth | `api.router.admin_readiness_check` | Detailed subsystem readiness breakdown (`system_settings` and `database` as `critical=True` subsystems; `config_integrity`, `audit_integrity`, `pricing_cache`, `rag_sync`, `retention_prune`, `pii_masker`, `guardrail_seed`, `mcp_discovery` as non-critical) and `startup_warnings`. |
| `/api/traces` | `GET` | Basic Auth | `api.router.list_turn_traces` | Queries recorded `TurnPipeline` stage execution spans after flushing buffered telemetry. |
| `/api/metrics` | `GET` | Basic Auth | `api.router.get_prometheus_metrics` | Exposes Prometheus `text/plain; version=0.0.4` runtime, readiness, telemetry, session, spend, and checkpoint metrics. |
| `/api/skills` | `GET` | Basic Auth | `api.router.get_registered_skills` | Lists all `28` registered skills, descriptions, and LiteLLM tool schemas. |
| `/api/rag/status` | `GET` | Basic Auth | `api.router.get_rag_status` | Returns RAG manifest status and indexed document records. |
| `/api/rag/reconcile` | `POST` | Basic Auth | `api.router.trigger_rag_reconciliation` | Triggers on-demand `rag_sync_engine.reconcile()`, returning `new`/`modified`/`deleted`/`unchanged` counts and logging `RAG_RECONCILE_COMPLETED`. |
| `/api/audit/status` | `GET` | Basic Auth | `api.router.get_audit_status` | Runs `AppIntegrityValidator.check_audit_log_integrity()` and returns verification report. |
| `/api/threads/{channel_id}/{thread_ts}` | `DELETE` | Basic Auth | `api.router.delete_thread_data` | Permanently purges persisted DB state, flat histories, Scribe notes, downloads, and caches via `forget_thread()` and logs `GDPR_THREAD_FORGOTTEN`. |

---

## 11. Test Suite Architecture & Verification Harness

Izvor maintains a 4-tier automated test hierarchy in [tests/](../../tests) (**131** default unit + integration modules, plus **10** opt-in E2E modules and the live `tests/evals/` suite) enforced in GitHub Actions CI ([.github/workflows/ci.yml](../../.github/workflows/ci.yml)) via `ruff check .`, full-engine `mypy engine` (top-level `strict = true` across the full engine; `follow_imports = "skip"` limited to `litellm`), `pip-audit`, `uv lock --check`, and parallel `pytest -n auto --dist loadscope`:
1. **Unit Tests (`tests/unit/` — 85 modules)**: Fast, isolated tests verifying parsers, domain models, prompt construction, 5-tier AST layer invariants ([test_architecture_layers.py](../../tests/unit/test_architecture_layers.py)), documentation link and source hygiene ([test_code_hygiene.py](../../tests/unit/test_code_hygiene.py)), PII masking, nominate repair, and word-limit truncation.
2. **Integration Tests (`tests/integration/` — 46 modules)**: Multi-component tests validating the 5-stage `TurnPipeline`, `DiscussionLoop`, SQLite WAL migrations, HITL checkpoint resumption, RAG indexing/search, MCP client sessions, and FastAPI endpoints using dependency injection (`PipelineDeps`, `configure_paths()`, `IZVOR_*` overrides), fail-closed LLM/Slack guards, scoped `@pytest.mark.presidio` markers, and automatic `Discussion_Scribe_*` prompt interception in `make_mock_acompletion()`.
3. **End-to-End Behavioral Harness (`tests/e2e/` — 10 modules)**: Synthetic Slack webhook and multi-turn deliberation simulation harness ([docs/development-and-testing/e2e-testing-harness.md](../../docs/development-and-testing/e2e-testing-harness.md)) capable of exercising both mocked and live multi-provider LLM topologies.
4. **Live AI Evaluation & Rating Suite (`tests/evals/` — 4 suites, 82 cases, 7 top-level modules)**: Live-LLM & live-embedding quality ratings ([docs/development-and-testing/eval-suite.md](../../docs/development-and-testing/eval-suite.md)) — 1–5 LLM-as-judge rubrics, InternalRevisor precision/recall/F1 with multiplicative PII-leak and citation gating, RAG Recall@K/MRR/scope isolation, and Guardrail holdout metrics — with cost budget circuit breakers and baseline regression diffing.


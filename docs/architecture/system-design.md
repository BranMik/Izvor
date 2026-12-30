# System Design & Lifecycle Architecture

This document details the core architectural design, module boundaries, and execution lifecycle of **Izvor**.

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [The Ingress Lifecycle](#the-ingress-lifecycle)
  - [1. Slack Signature Verification](#1-slack-signature-verification)
  - [2. URL Verification Challenge](#2-url-verification-challenge)
  - [3. Event Deduplication & Subtype Filtering](#3-event-deduplication--subtype-filtering)
  - [4. Non-Blocking Fast Acknowledgment](#4-non-blocking-fast-acknowledgment)
  - [5. Amplification Defense & Sliding-Window Rate Limiting](#5-amplification-defense--sliding-window-rate-limiting)
- [FastAPI Lifespan Background Services](#fastapi-lifespan-background-services)
  - [1. Database Schema Initialization & Numbered Migrations](#1-database-schema-initialization--numbered-migrations)
  - [2. Windows Event Loop Heartbeat (`keep_loop_alive`)](#2-windows-event-loop-heartbeat-keep_loop_alive)
  - [3. Periodic Thread State Cleanup (`periodic_thread_state_cleanup`)](#3-periodic-thread-state-cleanup-periodic_thread_state_cleanup)
  - [4. Audit Log Integrity Guard (`periodic_audit_integrity_guard`)](#4-audit-log-integrity-guard-periodic_audit_integrity_guard)
  - [5. Data Retention & Privacy Pruner (`periodic_retention_prune`)](#5-data-retention--privacy-pruner-periodic_retention_prune)
  - [6. Model Pricing Cache Warmup (`warm_up_pricing_cache`)](#6-model-pricing-cache-warmup-warm_up_pricing_cache)
  - [7. RAG Knowledge Reconciliation (`rag_sync_engine.reconcile`)](#7-rag-knowledge-reconciliation-rag_sync_enginereconcile)
  - [8. Readiness Registry & Telemetry Batch Flusher](#8-readiness-registry--telemetry-batch-flusher)
- [3-Tier Codebase Architecture (`config/`, `engine/`, `data/`)](#3-tier-codebase-architecture-config-engine-data)
- [Module Directory Boundaries](#module-directory-boundaries)

---

## Architecture Overview

Izvor is built as an asynchronous, event-driven service leveraging Python 3.11+, [FastAPI](https://fastapi.tiangolo.com/), and [Slack Bolt / SDK](https://slack.dev/python-slack-sdk/). It is structured into clear, decoupled layers:

```mermaid
graph TD
    subgraph Ingress Layer
        SlackWebhook["POST /slack/events"] --> SignatureGuard["verify_slack_signature (HMAC-SHA256)"]
        SlackActions["POST /slack/actions & /slack/interactivity"] --> SignatureGuard
        SignatureGuard --> Dedup["Event Deduplication (SQLite EventDeduplicationCache + LRU Fallback)"]
    end

    subgraph Adapters Layer
        Dedup --> EventDispatcher["handle_slack_events (adapters/slack/events.py)"]
        EventDispatcher --> AsyncWorker["thread_state_manager.dispatch_discussion_task (safe_create_task)"]
    end

    subgraph Orchestration & Config Tiers
        AsyncWorker --> AgentRouter["orchestration/agent_router.py"]
        AgentRouter --> DiscussionLoop["DiscussionLoop (orchestration/discussion_loop.py)"]
        DiscussionLoop --> TurnPipeline["TurnPipeline (orchestration/turn_pipeline.py)"]
        TurnPipeline --> Stages["5 Pipeline Stages + ToolLoopRunner / ControlPlaneHandler / TurnFinalizer"]
        ConfigStore["config_store/ (Tier 1.5 SSOT: Workflows, Agent & System Settings)"] --> Stages
    end

    subgraph Persistence Layer
        Stages --> DBManager["DatabaseManager (core/database.py - SQLite WAL)"]
        DBManager --> SQLiteDB[("data/izvor.db (14 Tables)")]
        Stages --> FlatHistories["flat_history_recorder & thread_notes_writer (data/flat-histories/, data/thread_notes/, data/downloads/)"]
    end

    subgraph Background Services
        Lifespan["FastAPI Lifespan (main.py: WEB_CONCURRENCY==1 check + shutdown task & trace drain)"]
        Lifespan --> DBInit["Database Schema Migrations & WAL Init"]
        Lifespan --> SkillLoad["SkillRegistry.reload(), ReadinessRegistry & Pricing Cache Warm-up"]
        Lifespan --> Flusher["Telemetry Batch Flusher (50 spans / 5.0s) & Drain"]
        Lifespan --> ThreadPurge["Thread State & Downloads Cleanup (Every 10m)"]
        Lifespan --> AuditGuard["Audit Log Integrity Guard (Every 12h)"]
        Lifespan --> RetentionPrune["Data Retention Pruner (retention_prune_interval_seconds) & Skill Sync"]
        Lifespan --> RAGReconcile["RAG Knowledge Reconciliation"]
    end
```

---

## The Ingress Lifecycle

### 1. Slack Signature Verification
Every inbound HTTP request arriving at `/slack/*` must pass cryptographic validation in [`core/slack_security.py`](file:///engine/core/slack_security.py):
- The `X-Slack-Signature` and `X-Slack-Request-Timestamp` headers are inspected.
- The timestamp is verified to prevent replay attacks (tolerance window: 300 seconds).
- An HMAC-SHA256 signature is calculated using `SLACK_SIGNING_SECRET` over `v0:{timestamp}:{raw_body}`.
- Constant-time comparison (`hmac.compare_digest`) prevents timing side-channel attacks.

### 2. URL Verification Challenge
Slack sends a `url_verification` challenge during initial webhook setup. The handler immediately returns `{"challenge": req.challenge}` with HTTP 200 without invoking agent pipelines.

### 3. Event Deduplication & Subtype Filtering
Slack re-delivers events if a webhook does not respond within 3 seconds. To prevent duplicate executions and unwanted noise:
- [`adapters/slack/events.py`](file:///engine/adapters/slack/events.py) filters message events to `_ALLOWED_MESSAGE_SUBTYPES` (`{None, "file_share", "thread_broadcast"}`) and accepts file-only DM uploads (`has_files`) alongside text prompts.
- [`EventDeduplicationCache`](file:///engine/adapters/slack/events.py) claims each unique `event_id` in the SQLite `event_dedup` table and automatically degrades to a bounded in-memory `OrderedDict` LRU/TTL fallback cache if SQLite is temporarily unreachable. Duplicates return HTTP `200` immediately.

### 4. Non-Blocking Fast Acknowledgment
To satisfy Slack’s strict 3-second webhook timeout:
- The HTTP handler acknowledges the webhook immediately (`HTTP 200 OK`).
- The multi-agent debate is dispatched cleanly via `thread_state_manager.dispatch_discussion_task(...)` (using `safe_create_task`) for tracked cancellation on interruption or server shutdown.

### 5. Amplification Defense & Sliding-Window Rate Limiting
To protect against denial-of-service attempts or audit-log disk exhaustion attacks:
- Failed signature verifications (`AUTH_FAILURE`) are throttled using a 60-second sliding-window burst limiter.
- Up to 5 discrete failure events are logged per client within each 60-second window, after which subsequent attempts are suppressed and emitted as an aggregated summary event.

---

## FastAPI Lifespan Background Services

Izvor uses the modern async context manager lifespan pattern in [`main.py`](file:///main.py). During application startup and shutdown, several continuous support services are initialized:

### 1. Database Schema Initialization & Numbered Migrations
- **File**: [`core/database.py`](file:///engine/core/database.py)
- **Behavior**: Initializes `data/izvor.db` (configurable via `IZVOR_DB_PATH`) with WAL journal mode, 5,000ms (5.0s) busy timeout (managed via `db_busy_timeout_seconds` in system settings), dead-thread connection eviction, nested-transaction guards (`RuntimeError` on nested `transaction()` calls), and `PRAGMA user_version` numbered `MIGRATIONS` (18 migrations) across **14 schema tables**:
  1. `thread_sessions` (thread state & generation counters)
  2. `thread_context` (key-value dynamic session context)
  3. `spend_ledger` (production token and USD cost ledger)
  4. `hitl_approvals` (atomic Human-in-the-Loop approval records)
  5. `thread_skills` (ephemeral thread-scoped skill grants)
  6. `event_dedup` (Slack webhook event deduplication)
  7. `thread_usage_meta` (thread cost & message metadata managed by `ThreadUsageTracker`)
  8. `thread_notes_state` (Scribe live & conclusion note state managed by `ThreadNotesAgent`)
  9. `thread_retry_state` (transient retry queues & 503 state)
  10. `thread_generations` (durable per-thread generation counters)
  11. `turn_checkpoints` (durable mid-turn snapshots for HITL and circuit-breaker pauses)
  12. `turn_traces` (stage-by-stage execution telemetry spans with write-behind flushing)
  13. `audit_anchors` (cryptographic head-hash anchors for monthly JSONL audit logs)
  14. `test_spend_ledger` (isolated live-LLM E2E & Eval token and USD cost ledger)

### 2. Windows Event Loop Heartbeat (`keep_loop_alive`)
- **File**: [`main.py`](file:///main.py)
- **Purpose**: On Windows systems running `ProactorEventLoop`, an idle event loop with no active socket operations can freeze. A lightweight periodic coroutine wakes the loop every 500ms.

### 3. Periodic Thread State Cleanup (`periodic_thread_state_cleanup`)
- **File**: [`main.py`](file:///main.py)
- **Schedule**: Dynamically loaded from `thread_cleanup_interval_seconds` in `system_settings.json` (default: 600.0 seconds / 10 minutes).
- **Behavior**: Calls [`thread_state_manager.cleanup_expired_threads()`](file:///engine/orchestration/thread_state.py) and `cleanup_old_downloads()` using `retention_downloads_hours` (default: `24` hours). Evicts in-memory thread tracking and round-evidence caches that have exceeded their idle time-to-live (TTL) — RAM-only since v0.14.0; persisted SQLite thread state (`thread_sessions`, `thread_context`) is pruned exclusively by `periodic_retention_prune` (multi-day retention) or `/forget_thread`.

### 4. Audit Log Integrity Guard (`periodic_audit_integrity_guard`)
- **File**: [`main.py`](file:///main.py)
- **Schedule**: Dynamically loaded from `audit_integrity_check_interval_seconds` in `system_settings.json` (default: 43200.0 seconds / 12 hours).
- **Behavior**: Executes [`AppIntegrityValidator.check_audit_log_integrity()`](file:///engine/orchestration/integrity_checks.py). Verifies hash continuity and `audit_anchors` head-hash consistency across active and historical audit files. If a discrepancy or HMAC secret mismatch is found, a high-severity alert is dispatched to all configured Slack admins (`SLACK_ADMIN_USER_IDS`).

### 5. Data Retention & Privacy Pruner (`periodic_retention_prune`)
- **File**: [`services/retention_service.py`](file:///engine/services/retention_service.py)
- **Schedule**: Runs immediately at startup and periodically at `retention_prune_interval_seconds` (default: `86400.0` seconds / 24 hours).
- **Behavior**: Executes `prune_expired_records()`, pruning expired `turn_checkpoints` (`retention_checkpoints_days`: 7d), `turn_traces` (`retention_traces_days`: 30d), `event_dedup` (`retention_event_dedup_days`: 1d), `hitl_approvals` and `thread_skills` (`retention_expired_grace_days`: 7d past expiration), aged `thread_sessions` — including abandoned `'active'` rows with no live in-process task (since v0.14.0, excluding live in-process tasks, paused threads, unexpired checkpoints, and pending HITL) — cascaded across all 6 tables (`thread_context`, `thread_usage_meta`, `thread_notes_state`, `thread_retry_state`, `thread_generations`, `thread_sessions`) (`retention_thread_sessions_days`: 90d), opt-in `spend_ledger` and `test_spend_ledger` (`retention_spend_ledger_days`: 0 = disabled), cached downloads (`retention_downloads_hours`: 24h), opt-in `data/flat-histories/` and `data/thread_notes/` Markdown archives (`retention_flat_histories_days`: 0 = disabled), credential-redacted `data/invalid_settings/` archives (`retention_invalid_settings_days`: 30d, `0` = disabled), and safe closed-month `audit_anchors` compaction (`retention_audit_anchors_compact_enabled`: `true`). Also provides channel-scoped GDPR `forget_thread(channel_id, thread_ts)` erasure (purging DB tables, telemetry traces, flat histories, Scribe notes, `data/downloads/<cid>_<tts>/`, guardrail LRU embeddings, and registered purge hooks).

### 6. Model Pricing Cache Warmup (`warm_up_pricing_cache`)
- **File**: [`services/pricing_service.py`](file:///engine/services/pricing_service.py)
- **Behavior**: Validates whether `data/pricing/model_pricing_cache.json` exists and is fresher than 7 days. If missing or expired, triggers background pricing research asynchronously without blocking server readiness.

### 7. RAG Knowledge Reconciliation (`rag_sync_engine.reconcile`)
- **File**: [`services/rag/sync_engine.py`](file:///engine/services/rag/sync_engine.py)
- **Behavior**: Scans `config/rag_knowledge/` for new, changed, or deleted documents, updating manifest hashes, `__meta__.config_hash` drift re-indexing, and LanceDB/Tantivy index vectors.

### 8. Readiness Registry, Startup Diagnostics & Telemetry Batch Flusher
- **Files**: [`services/readiness.py`](file:///engine/services/readiness.py), [`config_store/startup_diagnostics.py`](file:///engine/config_store/startup_diagnostics.py), [`services/telemetry.py`](file:///engine/services/telemetry.py), [`services/metrics.py`](file:///engine/services/metrics.py)
- **Behavior**: `readiness_registry` tracks `database` (critical, HTTP 503 on failure) and non-critical subsystems (`config_integrity`, `audit_integrity`, `pricing_cache`, `rag_sync`, `retention_prune`, `pii_masker`, `guardrail_seed`, `mcp_discovery`) surfaced on `GET /health/ready` and `GET /api/health/ready`, while `GET /api/metrics` renders Prometheus text metrics. `StartupDiagnosticsManager` archives credential-redacted (`0o600`, secrets and literal `mcp_servers.*.{headers,env}` values replaced with `[REDACTED]`) duplicate/invalid configuration files to `data/invalid_settings/` prior to resolution and appends date-grouped startup warnings to `data/startup_warnings.md`. `start_telemetry_flusher()` runs a loop-aware single-flight batch worker (`50` spans / `5.0s`), drained cleanly on shutdown by `drain_turn_traces()`.

---

## 3-Tier Codebase Architecture (`config/`, `engine/`, `data/`)

Izvor enforces a strict 3-tier architectural separation to isolate **implementer configuration** from **immutable core engine logic** and **runtime operational state**:

1. **`config/` (Implementer Configuration Tier)**:
   - Contains all assets intended to be customized by implementers when deploying or tailoring Izvor to a specific domain or organization:
     - `config/settings/agent_settings.json` — Read-only OOB debate panel agent catalog (`agents`).
     - `config/settings/agent_settings_custom.json` — Gitignored local & Slack UI overlay (auto-scaffolded on startup) for `removed_default_agents`, OOB field/model/skill overrides, and custom `agent-20000+` definitions.
     - `config/settings/system_settings.json` — System operational parameters, timeouts, model defaults, RAG chunking/embedding settings, P2 guardrail/PII NER/audit keyring config, and security burst limits.
     - `config/personas/` — System prompt markdown templates for debate panel personas (`agent-10001.md` through `agent-10017.md`; custom agents recommended at `agent-20000+`).
     - `config/workflows/` — Implementer-defined custom workflow presets (`idea_architecture_feasibility_review.json`, `idea_conceptual_feasibility_review.json`, `quick_tech_triage.json`, etc.).
     - `config/skills/` — Implementer-configurable agent tool skills (`document_authoring`, `document_reader`, `knowledge_base_rag`, `web_research`).
     - `config/avatars/` — Custom persona avatar images served at `/static/*` and `/avatars/*`.
     - `config/rag_knowledge/` — Per-agent and shared knowledge base documents indexed by the RAG engine.
2. **`engine/` (Immutable Core Engine & Built-ins Tier)**:
   - Contains core application packages (**167 `.py` files** across **11 packages** enforced by a 5-tier unidirectional DAG) and built-in engine definitions:
     - `engine/settings/system_agent_settings.json` — Engine-level configuration for the `orchestrator` and internal `system_agents` (`InternalRevisor`, `Challenger`, `Arbitrator`, `DiscussionScribe`, `PricingAgent`).
     - `engine/workflows/` — Immutable seed workflow templates (`default_review_flow.json`, `default_sandwich.json`, `parallel_dialectic_flow.json`) used for integrity validation and factory resets.
     - `engine/skills/builtin/` — **24 built-in** orchestration modifier, directive, and control-plane skills (`control_plane`, `continue_discussion`, `first`, `forget_thread`, `rounds`, `max_words`, `min_words`, `open_debate`, `grant_skill`, `revoke_constraint`, `stop_discussion`, `usage_summary`, etc.).
     - `engine/avatars/` — Built-in fallback avatar assets (`image_99.png`).
     - Core Python packages across 5 tiers: `core` (`L1`), `config_store` (`L1.5`), `services`, `skills`, `nlp`, `prompts`, `pipeline` (`L2`), `orchestration`, `agents` (`L3`), `adapters`, `api` (`L4`).
3. **`data/` (Runtime & Slack UI State Tier)**:
   - Contains dynamic runtime state, databases, caches, and Slack App Home UI state:
     - `data/state/app_settings.json`, `data/state/agent_state.json` & `data/state/presidio_skill_exclusions.json` — Live Slack App Home toggles, active workflow, enablement deltas, and automated Presidio keyword exclusions.
     - `data/izvor.db` — SQLite WAL state database (14 tables).
     - `data/audit/` — Cryptographically chained, HMAC-keyring-verified monthly JSONL audit logs.
     - `data/backups/` — Automated rolling backups for `agent_settings_backup.json`, `agent_settings_custom_backup.json`, `agent_state_backup.json`, `system_agent_settings_backup.json`, `system_settings_backup.json`, `app_settings_backup.json`, and `workflows/`.
     - `data/flat-histories/`, `data/thread_notes/`, `data/downloads/`, `data/pricing/`, `data/thread/`, `data/.rag_cache/`.

---

## Module Directory Boundaries

```
Izvor/
├── config/                         # PILLAR 1: Implementer Configuration (Customizable)
│   ├── avatars/                    # Persona avatar images (image_01.png .. image_99.png)
│   ├── personas/                   # Debate persona system prompts (agent-10001.md .. agent-10017.md)
│   ├── rag_knowledge/              # Per-agent & shared RAG knowledge documents
│   ├── settings/                   # agent_settings.json, agent_settings_custom.json (gitignored) & system_settings.json
│   ├── skills/                     # Configurable agent tool skills (web_research, knowledge_base_rag, etc.)
│   └── workflows/                  # Custom workflow topology presets
├── engine/                         # PILLAR 2: Immutable Core Engine (167 .py files, 11 packages, 5 DAG Tiers)
│   ├── adapters/slack/             # Tier 4: Slack Webhook listeners, event routing, WorkspaceAdapter port
│   │   └── actions/                # agent_actions, governance_actions, hitl_actions, scribe_actions, workflow_presets
│   ├── agents/                     # Tier 3: System support agents (ThreadNotesAgent, UsageAgent)
│   ├── api/                        # Tier 4: First-party HTTP/REST API, OpenAPI docs gating, Pydantic DTOs & Basic Auth
│   ├── avatars/                    # Built-in fallback avatar assets
│   ├── config_store/               # Tier 1.5: Agent/App/System settings SSOT, JsonSettingsStore, WorkflowManager, Integrity
│   ├── core/                       # Tier 1: Paths SSOT, config, domain models, SQLite manager, security, logging_filters, thread_locks.py (per-thread ingress/sibling/IO locks & erasure epochs)
│   ├── nlp/                        # Tier 2: Pre-flight intent & language extractor, message builder
│   ├── orchestration/              # Tier 3: Agent router, DiscussionLoop, TurnPipeline, ThreadStateManager, RevisorService
│   │   ├── stages/                 # 5 pipeline stages + control_plane_handler, directive_handlers, tool_loop_runner, tool_status, turn_finalizer
│   │   └── state/                  # Domain state stores (discussion, context, evidence, retry stores)
│   ├── pipeline/                   # Tier 2: Entity resolver, directive parser, sandwich orchestrator, scribe, spend governance
│   ├── prompts/                    # Tier 2: Prompt builder, shared rules, and system_agents/ prompt templates
│   ├── services/                   # Tier 2: Pricing, audit logger, HITL, metrics, readiness, retention, telemetry, thread_skills_store, local/web/MCP tools
│   │   ├── rag/                    # Hybrid LanceDB/Tantivy BM25 RAG engine, parser, sync engine, vector store
│   │   ├── security/               # GuardrailService (heuristic + sliding-window + indirect screening) & PIIMasker
│   │   ├── slack/                  # Modular Slack WebClient wrapper (client_core, messages, files, views)
│   │   └── slack_home/             # Modular App Home tab builders (agents, workflows, governance tabs)
│   ├── settings/                   # system_agent_settings.json (Orchestrator & built-in system agents)
│   ├── skills/                     # Tier 2: parser.py, policy.py, recommender.py, registry.py & 24 builtin/ skills
│   └── workflows/                  # Immutable seed workflows (default_review_flow, default_sandwich, parallel_dialectic_flow)
├── data/                           # PILLAR 3: Runtime & Slack UI State
│   ├── state/                      # app_settings.json, agent_state.json & presidio_skill_exclusions.json
│   ├── audit/                      # Chained HMAC-SHA256 monthly audit logs (keyring-capable)
│   ├── backups/                    # Rolling JSON configuration backups
│   ├── downloads/                  # Thread-scoped Slack attachments (<channel_id>_<thread_ts>/)
│   ├── flat-histories/             # Exported channel-scoped Markdown thread transcripts
│   ├── pricing/                    # 7-day LLM token pricing cache
│   ├── thread/                     # Thread usage metadata
│   ├── thread_notes/               # Channel-scoped Scribe live & conclusion note exports
│   └── izvor.db                    # SQLite WAL state engine (14 tables)
└── tests/                          # Test suites (unit/, integration/, e2e/, evals/)
    ├── unit/                       # Isolated component tests, parsers, and static checkers (85 files)
    ├── integration/                # Multi-component, pipeline, SQLite, and Slack API tests (46 files)
    ├── e2e/                        # Synthetic Slack event and multi-turn behavioral simulation harness (10 files)
    └── evals/                      # Live AI evaluation & rating suite (7 top-level modules + 4 suite runners)
```

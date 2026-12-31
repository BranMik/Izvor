# Installation & Configuration Guide

This guide covers installing, configuring, and running **Izvor** locally or in production environments.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Step-by-Step Installation](#step-by-step-installation)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Set Up a Virtual Environment](#2-set-up-a-virtual-environment)
  - [3. Install Dependencies](#3-install-dependencies)
- [Environment Configuration](#environment-configuration)
  - [Configuration Variables Breakdown](#configuration-variables-breakdown)
- [Configuration vs. Engine Architecture Guide](#configuration-vs-engine-architecture-guide)
  - [1. Implementer Configuration (`config/`) — *Customize Freely*](#1-implementer-configuration-config--customize-freely)
  - [2. Core Engine & Built-ins (`engine/`) — *Do Not Modify During Configuration*](#2-core-engine--built-ins-engine--do-not-modify-during-configuration)
  - [3. Runtime & Slack UI State (`data/`) — *Managed Automatically at Runtime*](#3-runtime--slack-ui-state-data--managed-automatically-at-runtime)
  - [System Settings (`config/settings/system_settings.json`)](#system-settings-configsettingssystem_settingsjson)
- [Running the Application](#running-the-application)
  - [One-Command Startup (Server + Cloudflare Tunnel)](#one-command-startup-server--cloudflare-tunnel)
  - [Development Mode](#development-mode)
  - [Windows Proactor Loop Notice](#windows-proactor-loop-notice)
  - [Health Check Verification](#health-check-verification)
- [Public Ingress & Cloudflare Tunnel Setup](#public-ingress--cloudflare-tunnel-setup)
  - [Option A: Cloudflare Tunnel — Persistent Named Domain (Recommended)](#option-a-cloudflare-tunnel--persistent-named-domain-recommended)
  - [Option A1: Cloudflare Zero Trust Dashboard — Remotely-Managed Token Tunnel](#option-a1-cloudflare-zero-trust-dashboard--remotely-managed-token-tunnel)
  - [Option B: Cloudflare Quick Tunnel (Zero-Account Local Testing)](#option-b-cloudflare-quick-tunnel-zero-account-local-testing)
  - [Option C: `ngrok`](#option-c-ngrok)

---

## Prerequisites

- **Python**: Version 3.11 or newer (Python 3.14+ fully verified and supported).
- **Package Manager**: `pip` (or `uv` / `poetry`).
- **Slack Workspace**: Admin or Developer privileges to create and install a Slack App.
- **LLM API Access**: An API key for at least one supported provider (e.g., Google Gemini, Mistral, Anthropic, OpenAI, or OpenRouter).

---

## Step-by-Step Installation

### 1. Clone the Repository

```bash
git clone https://github.com/BranMik/Izvor.git izvor
cd izvor
```

### 2. Set Up a Virtual Environment

On Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

For production or runtime execution (`requirements.txt` or reproducible `uv.lock`):
```bash
pip install --upgrade pip
pip install -r requirements.txt
# Or with uv (reproducible lockfile):
uv sync --frozen --no-dev
```

For local development and running the test suite (managed via [`pyproject.toml`](file:///pyproject.toml), [`uv.lock`](file:///uv.lock), and [`requirements-dev.txt`](file:///requirements-dev.txt)):
```bash
pip install -r requirements-dev.txt
# Or with uv:
uv sync --frozen --group dev
```

Contributors should also activate the tracked local Git hooks (`git config --local core.hooksPath .githooks`) and run quality gates via `scripts/ci_checks.py`; see [contributing.md](../development-and-testing/contributing.md) for details.

Izvor utilizes:
- `fastapi`, `uvicorn`, and `python-multipart` for the asynchronous ASGI server and Slack form-encoded interactivity parsing.
- `slack-sdk` for Slack WebClient operations and Block Kit rendering.
- `litellm` for universal multi-provider LLM completions and embeddings.
- `lancedb`, `tantivy`, `pyarrow`, and `pandas` for serverless hybrid vector + BM25 RAG retrieval and prompt-injection guardrails.
- `presidio-analyzer` and `spacy` (`en_core_web_md` by default; configurable via `pii_ner_models` — if changed, also update the spaCy model wheel in [`pyproject.toml`](file:///pyproject.toml) and [`requirements.txt`](file:///requirements.txt) and install the model) for local NER + regex two-way PII masking.
- `mcp` for external Model Context Protocol (`stdio` / `sse` / `streamable_http`) client integration.
- `httpx`, `httpcore`, `ddgs`, `beautifulsoup4`, and `pypdf` for SSRF-guarded web research and document parsing.
- `pydantic` and `pyyaml` for domain models, configuration validation, and `SKILL.md` frontmatter parsing.
- Standard-library `sqlite3` (`WAL` mode) for zero-infrastructure ACID state persistence, plus `ruff`, `mypy`, `pytest-xdist`, and `pip-audit` (`[dependency-groups].dev` in [`pyproject.toml`](file:///pyproject.toml) and [`uv.lock`](file:///uv.lock)) for linting, full-engine type checking (top-level `strict = true` across the whole engine, with `follow_imports = "skip"` limited to `litellm`), parallel tests, and dependency vulnerability auditing.

---

## Environment Configuration

Create a `.env` file in the project root by copying [`.env.example`](file:///.env.example):

### Configuration Variables Breakdown
Refer to [`core/config.py`](file:///engine/core/config.py) and [`core/paths.py`](file:///engine/core/paths.py) for the full definitions:

| Variable | Required | Default | Description |
|---|---|---|---|
| `SLACK_BOT_TOKEN` | **Yes** | `""` | Bot user OAuth token (`xoxb-...`) with write/read scopes. |
| `SLACK_SIGNING_SECRET` | **Yes** | `""` | Slack signing secret for validating HMAC-SHA256 signatures. |
| `SLACK_ADMIN_USER_IDS` | Recommended | `""` | Comma-delimited list of Slack User IDs authorized for App Home admin actions and privileged directives. |
| `GEMINI_API_KEY` | Optional | `None` | API key for Google Gemini completions and RAG embeddings (`gemini/gemini-embedding-001`). |
| `MISTRAL_API_KEY` | Optional | `None` | API key for Mistral direct access. |
| `ANTHROPIC_API_KEY` | Optional | `None` | API key for Anthropic Claude direct access. |
| `OPENAI_API_KEY` | Optional | `None` | API key for OpenAI direct access. |
| `OPENROUTER_API_KEY` | Optional | `None` | API key for OpenRouter (plus optional `GROQ_API_KEY`, `DEEPSEEK_API_KEY`, `COHERE_API_KEY`, `PERPLEXITY_API_KEY`, `TOGETHER_API_KEY`, `META_API_KEY`, `META_API_BASE`). |
| `ADMIN_USERNAME` | No | `admin` | HTTP Basic Auth username for protected `/api/*` endpoints. |
| `ADMIN_PASSWORD` | **Yes** (for API) | `""` | HTTP Basic Auth password for protected `/api/*` endpoints. |
| `AUDIT_HMAC_SECRET` | **Yes** (in Prod unless keyring set) | `""` | Single secret key (`>= 32` chars) for signing non-repudiable HMAC-chained audit logs (fail-fast required when `ENVIRONMENT=production` unless `AUDIT_HMAC_KEYS_JSON` is provided). |
| `AUDIT_HMAC_KEYS_JSON` | Optional | `""` | JSON keyring mapping `{key_id: secret}` for zero-downtime HMAC key rotation across historical audit files. |
| `AUDIT_HMAC_ACTIVE_KEY_ID` | Optional | `""` | Active key identifier in `AUDIT_HMAC_KEYS_JSON` used for newly written audit records (falls back to `SystemSettings.audit_hmac_key_id`). |
| `ENVIRONMENT` | No | `development` | Runtime environment (aliases: `IZVOR_ENV`, `APP_ENV`). When `production`, `/docs`, `/redoc`, and `/openapi.json` require Admin Basic Auth and startup fails fast if `AUDIT_HMAC_SECRET`/`AUDIT_HMAC_KEYS_JSON` is missing. |
| `PORT` | No | `8000` | HTTP port on which FastAPI listens. |
| `CLOUDFLARE_TUNNEL_TOKEN` | Optional | `""` | Token for a Cloudflare Zero Trust Dashboard (remotely-managed) tunnel, read by [`scripts/start_server.py`](file:///scripts/start_server.py) and passed to `cloudflared` via the `TUNNEL_TOKEN` environment variable (never on the CLI). When set, the one-command startup scripts launch this tunnel automatically. |
| `CLOUDFLARE_TUNNEL_NAME` | Optional | `""` | Name of a CLI-created named tunnel (e.g. `izvor-hub`), used by the one-command startup scripts when `CLOUDFLARE_TUNNEL_TOKEN` is unset. When both are unset, the scripts launch an ephemeral Quick Tunnel. |
| `BASE_AVATAR_URL` | Recommended | `https://izvor.local/` | Public HTTPS URL of this deployment so Slack servers can fetch custom persona avatars at `/avatars/*`. |
| `TOOLS_WORKSPACE_DIR` | No | `.` | Workspace root directory (`IZVOR_WORKSPACE_DIR` also supported); agent document tools remain sandboxed to `agents_resources/`. |
| `IZVOR_DB_PATH` | No | `data/izvor.db` | Path to persistent SQLite WAL state database (part of the `IZVOR_*` path overrides in [`core/paths.py`](file:///engine/core/paths.py)). |
| `IZVOR_INVALID_SETTINGS_DIR` | No | `data/invalid_settings` | Directory where credential-redacted (`0o600`) snapshots of invalid/duplicate config files are archived before resolution (pruned after `retention_invalid_settings_days`). |
| `TRUST_PROXY_HEADERS` | No | `false` | Master switch for trusting forwarded IP headers and `X-Forwarded-Host`/`X-Forwarded-Proto` (used by mutating `/api/*` CSRF origin checks). When `true`, forwarded headers are read **only** if the TCP peer IP falls inside `TRUSTED_PROXY_CIDRS`; otherwise they are ignored (fail closed). |
| `TRUSTED_PROXY_CIDRS` | No | `127.0.0.1/8,::1/128` | Comma-separated IPv4/IPv6 addresses or CIDRs whose peers are allowed to supply forwarded IP and `X-Forwarded-Host`/`X-Forwarded-Proto` headers. Add your reverse-proxy subnet (e.g. Docker/LAN gateway) here. |
| `TRUSTED_IP_HEADER` | No | `x-forwarded-for` | Single header to read when proxy headers are trusted; allowed values: `x-forwarded-for`, `cf-connecting-ip`, `x-real-ip`. Cloudflare Tunnel operators should set `cf-connecting-ip`. |
| `IZVOR_STARTUP_WARNINGS_FILE` | No | `data/startup_warnings.md` | Path to the persistent date-grouped Markdown log of startup configuration warnings. |
| `WEB_CONCURRENCY` | No | `1` | Must remain `1`; Izvor coordinates in-memory `asyncio.Task` cancellation and thread state within a single worker process. |
| `THREAD_STATE_TTL_SECONDS` | No | `3600.0` | Idle TTL in seconds before inactive **in-memory** thread tracking/evidence entries are evicted (RAM-only; SQLite thread state persists until multi-day retention) (`MAX_TRACKED_THREADS` defaults to `500`). |
| `USAGE_CHANNEL_NAME` | No | `izvor-usage` | Default Slack channel name (`USAGE_CHANNEL_ID` optional) for posting thread token/cost summaries. |
| `IZVOR_TIMEZONE` | No | `Europe/Zagreb` | IANA timezone governing calendar day, week, and month boundaries for `daily_budget_usd` and `/usage`. |

> [!WARNING]
> If `ADMIN_PASSWORD` is left unset, all protected endpoints (`/api/*`) will reject incoming requests with HTTP 500/401 to prevent unauthenticated access. Always set a strong, random password.

---

## Configuration vs. Engine Architecture Guide

Izvor separates its codebase into three distinct physical pillars ([`core/paths.py`](file:///engine/core/paths.py)) so implementers know exactly what to customize and what to leave untouched:

### 1. Implementer Configuration (`config/`) — *Customize Freely*
All domain-specific customization lives inside `config/`:
- **Debate Panel Roster ([`config/settings/agent_settings.json`](file:///config/settings/agent_settings.json) + `config/settings/agent_settings_custom.json` + `data/state/agent_state.json`)**: `config/settings/agent_settings.json` ships the read-only out-of-the-box base catalog (17 default OOB personas: `agent-10001`..`agent-10017`) with their usernames, display names, LLM models, `is_short_output` flags, and assigned tool skills. Add custom agents (`agent-20000+`) or field overrides in gitignored `config/settings/agent_settings_custom.json`, while runtime `workflow_config` and `agent_enabled_overrides` live in gitignored `data/state/agent_state.json`.
- **Debate Persona Prompts ([`config/personas/`](file:///config/personas))**: Edit or add markdown system prompts (e.g., `config/personas/agent-10001.md`) to shape each agent's personality, domain expertise, and analytical style.
- **Workflow Topologies ([`config/workflows/`](file:///config/workflows))**: Create or modify custom multi-agent workflow JSON presets (Sandwich chains, Fixed sequences, Parallel Dialectic pools).
- **Agent Tool Skills ([`config/skills/`](file:///config/skills))**: Add or customize extensible tool-backed agent skills (4 OOB: `web_research`, `knowledge_base_rag`, `document_reader`, `document_authoring`).
- **System Operational Settings ([`config/settings/system_settings.json`](file:///config/settings/system_settings.json))**: Tune global model defaults, RAG parameters, timeouts, MCP servers, and rate limits.
- **Avatars & RAG Knowledge ([`config/avatars/`](file:///config/avatars), [`config/rag_knowledge/`](file:///config/rag_knowledge))**: Drop custom avatar PNGs into `config/avatars/` and domain markdown/text/PDF documents into `config/rag_knowledge/shared/` or `config/rag_knowledge/<agent_id>/`.

### 2. Core Engine & Built-ins (`engine/`) — *Do Not Modify During Configuration*
The `engine/` directory contains the core Python runtime (**167 modules** across **11 packages**, including `engine/config_store/` and `engine/api/`) and immutable system definitions. Avoid modifying files in `engine/` unless performing a deliberate architectural refactoring:
- **System Agents & Orchestrator ([`engine/settings/system_agent_settings.json`](file:///engine/settings/system_agent_settings.json))**: Read-only engine configuration for the `orchestrator` (`fast_model`, `reasoning_model`) and the **5 built-in `system_agents`** (`InternalRevisor`, `Challenger`, `Arbitrator`, `DiscussionScribe`, and `PricingAgent`), backed up to [`data/backups/system_agent_settings_backup.json`](file:///data/backups/system_agent_settings_backup.json) for emergency failover.
- **Built-in System Prompts ([`engine/prompts/system_agents/`](file:///engine/prompts/system_agents) & [`engine/prompts/shared/`](file:///engine/prompts/shared))**: Core prompt assembly rules, nomination syntax, and system prompt templates (`Arbitrator.md`, `Challenger.md`, `Discussion_Scribe_Live.md`, `Discussion_Scribe_Conclusion.md`, `InternalRevisor.md`, `Intent_Extractor.md`, `Language_Detector.md`, `Pricing_Agent.md`).
- **Built-in Control & Modifier Skills ([`engine/skills/builtin/`](file:///engine/skills/builtin))**: **24 built-in** orchestration and directive skills (`control_plane`, `continue_discussion`, `create_workflow_fixed`, `first`, `forget_thread`, `grant_skill`, `grant_skill_for_all`, `include_agents`, `exclude_agents`, `list_agents`, `list_skills`, `list_workflows`, `max_words`, `min_words`, `open_debate`, `revoke_constraint`, `revoke_skill_for_all`, `rounds`, `scribe_max_words`, `scribe_min_words`, `select_workflow`, `stop_discussion`, `thread_history`, `usage_summary`).
- **Seed Workflows ([`engine/workflows/`](file:///engine/workflows))**: Protected system default workflow presets (`default_review_flow.json`, `default_sandwich.json`, `parallel_dialectic_flow.json`).

### 3. Runtime & Slack UI State (`data/`) — *Managed Automatically at Runtime*
The `data/` directory stores live databases, caches, audit logs, and Slack UI state:
- **Slack App Home State ([`data/state/app_settings.json`](file:///data/state/app_settings.json))**: Stores runtime toggles (circuit breaker thresholds, daily USD budget, Scribe toggle, convergence fast-forward, workspace baseline context). **Modify these via the Slack App Home UI rather than editing the JSON file directly.**
- **Presidio Skill Exclusions (`data/state/presidio_skill_exclusions.json`)**: Automatically synchronized keyword allowlists for registered skills so Presidio NER never masks valid skill or tool identifiers.
- **SQLite State Engine (`data/izvor.db`)**, **Audit Logs (`data/audit/`)**, **LanceDB Indices (`data/.rag_cache/lancedb/`)**, **Pricing Cache (`data/pricing/`)**, **Backups (`data/backups/`)**, **Startup Warnings (`data/startup_warnings.md`)**, **Archived Invalid Settings (`data/invalid_settings/`)**, **Scribe Thread Notes (`data/thread_notes/`)**, **Thread Downloads (`data/downloads/`)**, and **Transcripts (`data/flat-histories/`)**.

---

### System Settings (`config/settings/system_settings.json`)

System operational parameters, security guardrails, and timeouts are managed by [`SystemSettingsManager`](file:///engine/config_store/system_settings.py) (backed by [`JsonSettingsStore`](file:///engine/config_store/settings_store.py)):

| Setting Key | Shipped Value (`system_settings.json`) | Description |
|---|---|---|
| `default_fast_model` | `"gemini/gemini-helium"` | System-level fallback model for fast routing/parsing tasks. |
| `default_reasoning_model` | `"mistral/mistral-large-latest"` | System-level fallback model for deep deliberation and Stage 2 revisor confirmation. |
| `log_level` | `"INFO"` | Application log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `strict_privacy_mode_enabled` | `true` | Enforces two-way Presidio + regex PII masking on outbound LLM prompts **and gates inbound MCP result PII masking** (when `false`, inbound MCP results still get unconditional secret scanning but are not irreversibly masked with `<PERSON_0>`-style placeholders). When `false`, outbound MCP arguments also restrict scrubbing to deterministic secrets via `PIIMasker.mask_secrets_only()` with a call-local mapping (never seeded from or propagated back to the turn's `token_mapping`), and `TurnFinalizer` skips unmasking placeholders back to plaintext. |
| `pii_ner_models` | `["en_core_web_md"]` | Configurable list of installed spaCy NER models validated via `spacy.util.is_package()` for multilingual Presidio detection. **If changed, you must also update the spaCy model dependency in [`pyproject.toml`](file:///pyproject.toml) (and [`requirements.txt`](file:///requirements.txt)) and install the model.** |
| `internal_revisor_enabled` | `true` | Enables Two-Stage `InternalRevisor` post-turn hallucination/contradiction verification. |
| `shared_evidence_max_chars` | `40000` | Maximum character budget for `<shared_round_evidence>` and `<retrieved_evidence>` blocks. |
| `debate_turn_pacing_seconds` | `3.0` | Delay between consecutive agent turns to prevent flooding. |
| `tool_call_loop_timeout_seconds` | `60.0` | Maximum wall-clock execution time for iterative tool calling loops and bounded final tool-free synthesis. |
| `slack_post_pause_seconds` | `2.0` | Brief pause after posting to Slack (before advancing to the next turn / post-turn processing) to allow human visual parsing. |
| `max_file_size_mb` | `50.0` | Maximum allowable file size (MB) for uploads and workspace document reading. |
| `max_write_bytes` | `1048576` | Hard ceiling in bytes (1 MB) for individual `write_document` workspace writes. |
| `guardrail_fail_mode` | `"open"` | Prompt-injection guardrail error fallback mode (`"open"` allows turn with warning, `"closed"` blocks execution and logs `GUARDRAIL_FAIL_CLOSED_BLOCKED`). With `"closed"`, indirect screening of untrusted tool output (`screen_untrusted_tool_output`) also fails closed: content is replaced by a `[CONTENT BLOCKED: ...]` placeholder and never reaches the LLM. |
| `guardrail_embedding_cache_size` | `500` | LRU cache capacity for prompt embedding similarity calculations. |
| `guardrail_chunk_chars` | `800` *(schema default)* | Maximum characters per sliding window during semantic prompt-injection checks. |
| `guardrail_chunk_overlap_chars` | `200` *(schema default)* | Overlap between adjacent prompt-injection sliding windows. |
| `guardrail_max_chunks` | `8` *(schema default)* | Maximum sampled sliding windows embedded per prompt (`head`/`middle`/`tail` sampling). |
| `guardrail_indirect_embedding_enabled` | `false` *(schema default)* | Opt-in embedding similarity check on untrusted tool outputs (`screen_untrusted_tool_output` always runs zero-cost heuristics; when this is enabled and `guardrail_fail_mode="closed"`, semantic-verification outages fail closed instead of passing raw untrusted content through). |
| `audit_hmac_key_id` | `"default"` *(schema default)* | Fallback active HMAC `key_id` when `AUDIT_HMAC_ACTIVE_KEY_ID` is unset. |
| `max_discussion_turns` | `20` | Hard ceiling for total agent turns in a single thread deliberation. |
| `max_tool_iterations` | `3` | Maximum tool execution iterations per single agent turn. |
| `tool_call_num_retries` | `2` | Number of retries permitted for transient tool invocation failures. |
| `word_limit_grace_buffer` | `50` | Word count buffer above `max_words` before mechanical truncation is applied (`0` when `max_words < 20`). |
| `output_constraints` | `{"default_max_words": 150, "short_max_words": 70}` | Configured prompt word ceilings (clamped `1..2000`; schema fallback `200`/`100`) appended via `output_constraints.md` for standard and short-output personas; limits `< 60` switch prompts to compact mode. |
| `system_agent_inference_timeout_seconds` | `20.0` | Wall-clock timeout in seconds for system agent inference (`InternalRevisor`, `DiscussionScribe`, `IntentExtractor`). |
| `system_agent_inference_retry_timeout_multiplier` | `1.5` | Timeout multiplier applied on system agent retry attempts. |
| `thread_cleanup_interval_seconds` | `600.0` | Frequency in seconds for pruning idle in-memory thread states (10 minutes). |
| `audit_integrity_check_interval_seconds` | `43200.0` | Frequency in seconds for verifying the cryptographic hash chain of audit logs (12 hours). |
| `skill_exclusions_sync_interval_seconds` | `86400.0` *(schema default)* | Frequency in seconds for periodic synchronization of Presidio skill keyword exclusions (24 hours, default in [`SystemSettingsModel`](file:///engine/config_store/system_settings.py)). |
| `pricing_cache_ttl_days` | `7` | Cache lifespan in days for LLM token pricing benchmarks. |
| `slack_file_download_timeout_seconds` | `30.0` | Timeout in seconds for downloading attached files from Slack. |
| `web_search_timeout_seconds` | `10.0` | Timeout in seconds for outbound `ddgs` web searches. |
| `web_fetch_timeout_seconds` | `12.0` | Timeout in seconds for fetching web pages via DNS-pinned HTTPX scraper. |
| `db_busy_timeout_seconds` | `5.0` | SQLite lock wait timeout in seconds (5,000ms) before raising database busy error. |
| `llm_max_retries` | `3` | Max automatic retries for transient LiteLLM provider errors. |
| `llm_retry_backoff_base` | `1.5` | Exponential backoff multiplier base for LLM retries. |
| `slack_rate_limit_per_second` | `10.0` | Outbound Slack API token bucket refill rate per second. |
| `slack_rate_limit_burst` | `15.0` | Maximum burst capacity for Slack API token bucket. |
| `pricing_benchmark_url` | `"https://artificialanalysis.ai/models"` | Endpoint for remote LLM token pricing benchmarks. |
| `web_fetch_user_agent` | Chrome/Mozilla UA string | HTTP `User-Agent` header for outbound web fetching. |
| `web_security` | `{...}` | Outbound web safety rules (`max_url_length: 2048`, `max_query_length: 1024`, `max_redirects: 5`, `max_body_bytes: 2097152`, `allowed_ports: [80, 443]`, `allowed_domains: []`, `strip_query_on_untrusted_domains: false`, `max_fetches_per_turn: 5`). |
| `security_burst_limits` | `{...}` | Sliding-window rate limiters for failed authentication (`auth_failure_window_seconds: 60.0`, `auth_failure_burst_limit: 5`, `global_auth_failure_burst_limit: 25`, `max_tracker_entries: 1000`). |
| `dialectical_stress_test` | `{"enabled": true, "consecutive_threshold": 3}` | Dialectical stress-test parameters governing when consecutive `signal_consensus_convergence` turns trigger the `Challenger` → `Arbitrator` gate. |
| `retention_checkpoints_days` | `7` | Retention window in days before expired `turn_checkpoints` rows are deleted. |
| `retention_traces_days` | `30` | Retention window in days before `turn_traces` telemetry spans are deleted. |
| `retention_event_dedup_days` | `1` | Retention window in days before `event_dedup` rows are purged. |
| `retention_expired_grace_days` | `7` | Grace window in days past expiration before `hitl_approvals` and `thread_skills` rows are deleted. |
| `retention_thread_sessions_days` | `90` | Retention window in days before aged `thread_sessions` — including abandoned `'active'` rows with no live in-process task (since v0.14.0, excluding live in-process tasks, paused threads, unexpired checkpoints, and pending HITL) — and linked `thread_context`, `thread_usage_meta`, `thread_notes_state`, `thread_retry_state`, `thread_generations` rows are purged (`0` disables). |
| `retention_spend_ledger_days` | `0` | Opt-in retention window in days before `spend_ledger` and `test_spend_ledger` rows are deleted (`0` = disabled by default). |
| `retention_downloads_hours` | `24` | TTL in hours before cached Slack attachments in `data/downloads/` are evicted (`0` disables). |
| `retention_flat_histories_days` | `0` | Opt-in retention window in days before `data/flat-histories/` and `data/thread_notes/` Markdown archives are deleted (`0` = disabled by default). |
| `retention_audit_anchors_compact_enabled` | `true` | Compacts intermediate `audit_anchors` rows on closed past months (always keeping terminal `MAX(seq)` for on-disk `audit_YYYY_MM.jsonl` files) and prunes orphaned months. |
| `retention_invalid_settings_days` | `30` | Retention window in days before credential-redacted archives in `data/invalid_settings/` are pruned (`0` disables). |
| `retention_prune_interval_seconds` | `86400.0` | Background interval in seconds between scheduled `prune_expired_records()` runs (24 hours). |
| `workspace_write_blacklist_additional` | `[]` | Additional filename patterns blocked from workspace `write_document` operations. |
| `rag` | `{...}` | Chunking and LanceDB embedding settings (`max_chunk_chars: 1500`, `chunk_overlap_chars: 300`, `min_chunk_chars: 80`, `default_top_k: 3`, `embedding_model: "gemini/gemini-embedding-001"`, `embedding_dim: 3072`, `embedding_batch_size: 32`, `pii_masking: "AT_RETRIEVAL"`, `guardrail_threshold: 0.75`). See [configuration-guide.md](configuration-guide.md#63-tuning-rag--security-parameters-configsettingssystem_settingsjson) for per-key details. |
| `mcp_servers` | `{}` | External MCP server configurations (`stdio`, `sse`, `streamable_http` transports). See [configuration-guide.md](configuration-guide.md#41-mcp_servers-configuration-reference-configsettingssystem_settingsjson) for all server fields. |

#### `web_security` Sub-Keys

| Key | Shipped Value | Description |
|---|---|---|
| `max_url_length` | `2048` | Maximum permitted character length of a URL passed to `fetch_web_page`. |
| `max_query_length` | `1024` | Maximum permitted character length of a search query passed to `web_search`. |
| `max_redirects` | `5` | Maximum HTTP redirect hops followed by `fetch_web_page` (each hop is independently SSRF-validated). |
| `max_body_bytes` | `2097152` | Hard cap in bytes (2 MB) on streamed HTTP response bodies downloaded by `fetch_web_page`. |
| `allowed_ports` | `[80, 443]` | Permitted destination TCP ports (including implicit default ports for `http`/`https`). |
| `allowed_domains` | `[]` | Optional domain allowlist (case-insensitive exact host or subdomain suffix match). Empty `[]` allows all public domains subject to SSRF IP filtering. |
| `strip_query_on_untrusted_domains` | `false` | When `true`, strips URL query strings and fragments from `fetch_web_page` requests targeting hosts outside `allowed_domains` (or all hosts when `allowed_domains` is empty). |
| `max_fetches_per_turn` | `5` | Per-turn cap on outbound web requests enforced via `contextvars.ContextVar`. |

#### `security_burst_limits` Sub-Keys

| Key | Shipped Value | Description |
|---|---|---|
| `auth_failure_window_seconds` | `60.0` | Sliding time window in seconds for counting failed authentication attempts (`AUTH_FAILURE`). |
| `auth_failure_burst_limit` | `5` | Maximum discrete `AUTH_FAILURE` audit events logged per client IP within the sliding window before excess events are aggregated. |
| `global_auth_failure_burst_limit` | `25` | Maximum discrete `AUTH_FAILURE` audit events logged globally across all IPs within the sliding window before aggregation. |
| `max_tracker_entries` | `1000` | Upper bound on tracked client IP entries in the in-memory burst tracker to prevent memory exhaustion. |

#### `dialectical_stress_test` Sub-Keys

| Key | Shipped Value | Description |
|---|---|---|
| `enabled` | `true` | Enables or disables the mandatory `Challenger` → `Arbitrator` dialectical stress-test gate before convergence fast-forwarding. When `false`, convergence fast-forward skips the stress-test gate. |
| `consecutive_threshold` | `3` | Consecutive turns emitting `signal_consensus_convergence` required to trigger the `Challenger` → `Arbitrator` gate (clamped `>= 1`). |

---

## Running the Application

> **Automatic first-boot guardrail seeding:** On first startup, Izvor automatically seeds the prompt-injection guardrail's LanceDB `guardrail_signatures` table from the committed 1,000-signature corpus `engine/services/security/guardrail_seed.jsonl` (no manual seeding or HuggingFace `datasets` install required). A metadata sidecar (`guardrail_signatures_meta.json`) triggers automatic re-embedding if the embedding model/dim or seed corpus ever changes. To seed manually or force a re-embed, run `python scripts/seed_guardrails.py [--force]`.

### One-Command Startup (Server + Cloudflare Tunnel)

The tracked startup scripts launch Uvicorn and a Cloudflare tunnel together with zero edits to tracked files — all configuration comes from your gitignored `.env`:

- Windows: [`scripts/start_server.bat`](file:///scripts/start_server.bat)
- Linux / macOS: [`scripts/start_server.sh`](file:///scripts/start_server.sh)
- Shared supervisor (stdlib-only Python): [`scripts/start_server.py`](file:///scripts/start_server.py)

```bash
# Windows
scripts\start_server.bat
# Linux / macOS
./scripts/start_server.sh
```

Both wrappers auto-detect the repo root, use the `.venv` Python, and read `PORT` plus either `CLOUDFLARE_TUNNEL_TOKEN` or `CLOUDFLARE_TUNNEL_NAME` from `.env` (process environment variables take precedence over `.env`). Tunnel selection: `CLOUDFLARE_TUNNEL_TOKEN` set → remotely-managed token tunnel (token passed via `TUNNEL_TOKEN` env var, never on the CLI); else `CLOUDFLARE_TUNNEL_NAME` set → named tunnel; else → ephemeral Quick Tunnel. `--reload` is disabled automatically when `ENVIRONMENT=production` (aliases `IZVOR_ENV`/`APP_ENV`), and on exit only the `cloudflared` process the script spawned is stopped.

Useful flags: `--no-tunnel` (start Uvicorn only), `--no-reload` / `--reload` (override auto-reload), `--port <int>`, `--host <addr>` (default: 127.0.0.1), `--env-file <path>`.

### Development Mode

Run the server with Uvicorn:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Windows Proactor Loop Notice

On Windows platforms, Python's Proactor event loop can occasionally stall when no incoming HTTP sockets are active. Izvor automatically starts a background heartbeat coroutine [`keep_loop_alive`](file:///main.py#L83-L90) to keep the loop responsive without measurable CPU overhead.

### Health Check Verification

Once running, verify service availability:

```bash
curl http://localhost:8000/health
```

Expected JSON response:
```json
{
  "status": "healthy",
  "service": "Izvor Multi-Agent Hub"
}
```

To view the active agent catalog, use the authenticated administrative endpoint:
```bash
curl -u admin:YourAdminPassword http://localhost:8000/api/health
```

---

## Public Ingress & Cloudflare Tunnel Setup

Because Slack delivers event notifications (`/slack/events`), interactive component payloads (`/slack/interactivity`), and server-side avatar fetches (`/avatars/*`) via HTTPS to a public URL, your Izvor server must be reachable from the internet **before** you verify your Slack App webhook URLs.

### Option A: Cloudflare Tunnel — Persistent Named Domain (Recommended)
If you manage a domain on Cloudflare, a named tunnel gives you a stable public hostname (so you do not have to update your Slack App URLs on every restart):

1. **Install `cloudflared`** ([Cloudflare Tunnel downloads](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)) and authenticate:
   ```bash
   cloudflared tunnel login
   ```
2. **Create a named tunnel** and route a DNS hostname to it:
   ```bash
   cloudflared tunnel create izvor-hub
   cloudflared tunnel route dns izvor-hub izvor.yourdomain.com
   ```
3. **Configure `~/.cloudflared/config.yml`**:
   ```yaml
   tunnel: <YOUR-TUNNEL-UUID>
   credentials-file: /path/to/.cloudflared/<YOUR-TUNNEL-UUID>.json

   ingress:
     - hostname: izvor.yourdomain.com
       service: http://localhost:8000
     - service: http_status:404
   ```
4. **Run the tunnel**:
   ```bash
   cloudflared tunnel run izvor-hub
   ```

### Option A1: Cloudflare Zero Trust Dashboard — Remotely-Managed Token Tunnel
If you prefer managing the tunnel from the Cloudflare dashboard instead of local config files, create a remotely-managed tunnel:

1. Open the [Zero Trust Dashboard](https://one.dash.cloudflare.com/) → **Networks → Tunnels → Add a tunnel** → select **Cloudflared**, name it (e.g. `izvor-hub`), and create it.
2. Copy the displayed tunnel token into your gitignored `.env`:
   ```ini
   CLOUDFLARE_TUNNEL_TOKEN=<your-secret-token>
   ```
3. Run [`scripts/start_server.bat`](file:///scripts/start_server.bat) (Windows) or [`scripts/start_server.sh`](file:///scripts/start_server.sh) (Linux/macOS) — the scripts pass the token to `cloudflared` via the `TUNNEL_TOKEN` environment variable (never on the command line, so it never appears in process listings or shell history) and start Uvicorn alongside it. No tracked file ever needs editing.

### Option B: Cloudflare Quick Tunnel (Zero-Account Local Testing)
For instant local testing without a custom domain, start an ephemeral TryCloudflare tunnel:
```bash
cloudflared tunnel --url http://localhost:8000
```
Copy the generated `https://<random-words>.trycloudflare.com` URL.

### Option C: `ngrok`
```bash
ngrok http 8000
```

> [!IMPORTANT]
> Once your tunnel is running, set `BASE_AVATAR_URL=https://<your-tunnel-hostname>/` in your `.env` file (Slack fetches agent avatar icons server-side from this URL) and configure your webhook URLs (`https://<your-tunnel-hostname>/slack/events` and `https://<your-tunnel-hostname>/slack/interactivity`) following the [Slack App Setup Guide](file:///docs/getting-started/slack-app-setup.md).

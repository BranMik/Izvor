# Security & Authentication Architecture

This document details the security posture, authentication protocols, privilege boundaries, atomic HITL state transitions, and cryptographic defenses implemented across **Izvor**.

## Table of Contents

- [Multi-Layer Defense-in-Depth Model](#multi-layer-defense-in-depth-model)
- [Slack Ingress: HMAC-SHA256 Signature Verification](#slack-ingress-hmac-sha256-signature-verification)
  - [1. Timestamp Freshness (Anti-Replay)](#1-timestamp-freshness-anti-replay)
  - [2. Signature Computation & Constant-Time Comparison](#2-signature-computation--constant-time-comparison)
- [Administrative API & Interactivity Pre-Authorization](#administrative-api--interactivity-pre-authorization)
  - [1. HTTP Basic Auth on `/api/*`](#1-http-basic-auth-on-api)
  - [2. Whole-Payload `ActionSpec` Interactivity Gate](#2-whole-payload-actionspec-interactivity-gate)
  - [3. Atomic Single-Statement HITL State Transitions](#3-atomic-single-statement-hitl-state-transitions)
- [Privilege Boundaries, File Neutralization & Prompt Safety](#privilege-boundaries-file-neutralization--prompt-safety)
  - [1. Declarative Admin Authorization SSOT & Dual Gate (`origin == "slash"` + `is_slack_admin`)](#1-declarative-admin-authorization-ssot--dual-gate-origin--slash--is_slack_admin)
  - [2. Slack Upload Extension Neutralization (`SAFE_DOWNLOAD_EXTENSIONS`)](#2-slack-upload-extension-neutralization-safe_download_extensions)
  - [3. PII Masking, Configurable NER Models & Automated Skill Exclusions](#3-pii-masking-configurable-ner-models--automated-skill-exclusions)
  - [4. LanceDB SQL Filter Validation (`_sql_literal`)](#4-lancedb-sql-filter-validation-_sql_literal)
  - [5. Slack Output Sanitization](#5-slack-output-sanitization)
- [Path Traversal, Web SSRF & Sandbox Isolation](#path-traversal-web-ssrf--sandbox-isolation)
- [Log Credential Sanitization & Data Protection](#log-credential-sanitization--data-protection)
- [Semantic Prompt Injection, Indirect Tool Screening & Jailbreak Guardrail](#semantic-prompt-injection-indirect-tool-screening--jailbreak-guardrail)
- [Denial of Service (DoS) Defense & Audit Rate-Limiting](#denial-of-service-dos-defense--audit-rate-limiting)

---

## Multi-Layer Defense-in-Depth Model

Izvor enforces rigorous security controls across all ingress, orchestration, execution, and storage layers:

```mermaid
graph TD
    subgraph Ingress Security
        SlackPOST["Slack Request (/slack/*)"] --> TimeCheck{"Timestamp < 300s?"}
        TimeCheck -->|No| ReplayRejection["HTTP 400: Replay Blocked"]
        TimeCheck -->|Yes| HMACCalc["HMAC-SHA256 Signature Verification"]
        HMACCalc -->|Mismatch| SigRejection["HTTP 401: Invalid Signature"]
        HMACCalc -->|Match| IngressOK["Pass to Event / Interactivity Handler"]
    end

    subgraph Administration, Interactivity & GDPR Security
        AdminReq["API Request (/api/*)"] --> BasicAuth["HTTP Basic Auth Header"]
        BasicAuth --> ConstantTimeCompare{"secrets.compare_digest"}
        ConstantTimeCompare -->|Mismatch| AuthFailAudit["Log AUTH_FAILURE (401) / AUTH_RATE_LIMITED (429 lockout)"]
        ConstantTimeCompare -->|Match| AuthMatchHandle["Handle Request (mutating routes emit action-specific audit events, e.g. RAG_RECONCILE_COMPLETED / GDPR_THREAD_FORGOTTEN)"]
        Interactivity["Slack Interactivity Payload"] --> ActionSpec["ActionSpec Whole-Payload Pre-Auth"]
        ActionSpec -->|Unauthorized| DenyAction["Fail Closed (403) & Log ADMIN_ACTION_DENIED"]
        ActionSpec -->|Authorized| ChannelIDOR{"Scribe Download Channel Match?"}
        ChannelIDOR -->|Mismatch| DenyIDOR["HTTP 403 & Log UNAUTHORIZED_SCRIBE_DOWNLOAD"]
        ChannelIDOR -->|Match| AllowMutation["Execute Action / Atomic HITL Transition"]
    end

    subgraph Guardrails, Privileges & Tool Isolation
        UserPrompt["Human Prompt & Directives"] --> GuardrailIn["Guardrail Pre-Filter + Sliding-Window LanceDB Check"]
        GuardrailIn -->|Blocked| BlockInj["Block Turn & Log PROMPT_INJECTION_BLOCKED"]
        GuardrailIn -->|Pass| OriginTagger["Tag Directive Origin: 'slash' vs 'inferred'"]
        OriginTagger --> PrivBoundary{"Privileged Directive (/forget_thread, /grant_skill, etc.)?"}
        PrivBoundary -->|Yes| AdminCheck{"origin=='slash' AND is_slack_admin?"}
        AdminCheck -->|No| BlockPriv["Block & Log UNAUTHORIZED_DIRECTIVE_ATTEMPT"]
        AdminCheck -->|Yes| SafeExecute["Execute & Log ADMIN_DIRECTIVE_EXECUTED"]
        PrivBoundary -->|No| SafeExecute
        AttachedFile["Slack Attached Files"] --> ExtSanitizer["Neutralize Unsafe Extensions (.txt) & Wrap &lt;untrusted_file_content&gt;"]
        ToolOut["Tool / MCP Output"] --> IndirectScreen["screen_untrusted_tool_output (Heuristic / Opt-In Embedding)"]
        IndirectScreen --> AgentOutput["Agent Output"] --> Sanitizer["Neutralize Broadcast Mentions & Secret Scan"]
    end
```

---

## Slack Ingress: HMAC-SHA256 Signature Verification

Every incoming HTTP request to `/slack/events`, `/slack/actions`, or `/slack/interactivity` is inspected by [`core/slack_security.py`](file:///engine/core/slack_security.py).

### 1. Timestamp Freshness (Anti-Replay)
The header `X-Slack-Request-Timestamp` is compared against current system epoch time:
```python
if abs(time.time() - int(timestamp)) > 300:
    raise HTTPException(status_code=400, detail="Request timestamp out of bounds.")
```
Requests older than 5 minutes are discarded immediately to protect against recorded replay attacks.

### 2. Signature Computation & Constant-Time Comparison
The raw request body is concatenated into `v0:{timestamp}:{raw_body}`, signed with `SLACK_SIGNING_SECRET` via HMAC-SHA256, and verified using `hmac.compare_digest`.

### 2a. Fail-Closed Reverse-Proxy Client IP Extraction
The real client IP used for `AUTH_FAILURE` audit attribution and per-IP burst buckets is extracted **fail closed** by `_extract_client_ip()`:
- Forwarded headers are inspected **only** when `TRUST_PROXY_HEADERS=true` **and** the TCP peer IP falls inside `TRUSTED_PROXY_CIDRS` (default `127.0.0.1/8,::1/128`; add your Docker/LAN proxy subnet for non-loopback reverse proxies).
- Only the single header selected by `TRUSTED_IP_HEADER` (default `x-forwarded-for`; allowed: `x-forwarded-for`, `cf-connecting-ip`, `x-real-ip`) is ever read — Cloudflare Tunnel operators should set `TRUSTED_IP_HEADER=cf-connecting-ip`. For `X-Forwarded-For`, the rightmost untrusted hop is used, so spoofed leftmost entries cannot forge the client IP.
- Untrusted peers, malformed headers, or invalid header values fall back to the direct peer IP; `verify_slack_signature()` receives the real peer host (`client_host`) so direct webhook failures still carry accurate `source_ip` in audits.

---

## Administrative API & Interactivity Pre-Authorization

### 1. HTTP Basic Auth on `/api/*`
Administrative REST endpoints (`/api/*`) in [`engine/api/router.py`](file:///engine/api/router.py) and [`engine/api/dependencies.py`](file:///engine/api/dependencies.py) require HTTP Basic Authentication validated via `secrets.compare_digest`. If `ADMIN_PASSWORD` is unset, all `/api/*` requests fail closed with HTTP 500/401.

Mutating `/api/*` routes (`POST`/`PUT`/`PATCH`/`DELETE`) additionally pass through the router-level `verify_admin_request_origin` dependency, a proxy-aware CSRF/origin check. On mutating routes the dependencies execute in a fixed order declared in [`engine/api/router.py`](file:///engine/api/router.py): `verify_admin_basic_auth` runs **before** `verify_admin_request_origin`, so unauthenticated callers are rejected with `AUTH_FAILURE` (HTTP 401) before the origin check ever runs and cannot flood `CRITICAL` `ADMIN_CSRF_BLOCKED` audits. The origin check validates `Sec-Fetch-Site` (only `same-origin`/`none` allowed), `Origin` (rejecting `Origin: null` and requiring the origin host to match the request's expected hosts), and falls back to `Referer` when `Origin` is absent. Expected hosts come from the `Host` header plus `X-Forwarded-Host` only when the TCP peer is a trusted proxy (`TRUST_PROXY_HEADERS=true` and peer inside `TRUSTED_PROXY_CIDRS`); untrusted peers get no forwarded-host trust (fail closed). Rejections emit a structured `ADMIN_CSRF_BLOCKED` audit event (severity `CRITICAL`, status `BLOCKED`) via `_record_csrf_blocked_audit()` in [`engine/api/dependencies.py`](file:///engine/api/dependencies.py) and return HTTP 403. Requests carrying none of these browser headers (curl, CI, automation) pass through to Basic Auth unchanged.

`_record_csrf_blocked_audit()` hardens the audit path itself:
- **Sliding-Window Burst Suppression**: A lock-guarded `_csrf_audit_tracker` (plus a global counter) applies the same `security_burst_limits` windows used for `AUTH_FAILURE` — up to `auth_failure_burst_limit` (5) discrete events per client IP and `global_auth_failure_burst_limit` (25) globally per `auth_failure_window_seconds` (60s) window; excess rejections are aggregated into single `WARNING` summary events (`csrf_burst_summary_rollover` / `csrf_burst_summary_evicted`) instead of one `CRITICAL` entry per request, and tracker memory is bounded at `max_tracker_entries` (1000).
- **Header Sanitization**: `_sanitize_csrf_header_value()` applies `strip_query=True` (query/fragment stripping plus URL userinfo `user:pass@` removal) only to the audited `Referer` value, while `Origin`, `Sec-Fetch-Site`, `Host`, and the request action path strip ASCII control characters and Slack mrkdwn angle brackets (`<`/`>`) and truncate to `max_len` (256), so attacker-controlled header content can never forge log entries or inject markup into the audit trail.
- **Fail-Closed Malformed Headers**: `urlsplit()` raises `ValueError` on malformed IPv6 authorities (e.g. `Origin: https://[::1`); these are caught and rejected as a host mismatch with HTTP **403** (plus a sanitized `ADMIN_CSRF_BLOCKED` audit) — never an unhandled HTTP 500.

When `ENVIRONMENT=production` (aliases `IZVOR_ENV`/`APP_ENV`), the OpenAPI/Swagger routes `/docs`, `/redoc`, and `/openapi.json` additionally require Admin Basic Auth via `verify_docs_auth_in_production`, and startup fails fast if `AUDIT_HMAC_SECRET` (or `AUDIT_HMAC_KEYS_JSON`) is missing.

### 2. Whole-Payload `ActionSpec` Interactivity Gate
In [`adapters/slack/interactivity.py`](file:///engine/adapters/slack/interactivity.py), every Slack interactive `action_id` and modal `callback_id` is registered in `ACTION_REGISTRY` with an `ActionSpec(handler, admin_required=True)`. The dispatcher pre-authorizes **all** actions in an incoming payload before executing any handler, preventing partial execution of mixed payloads.

### 3. Atomic Single-Statement HITL State Transitions
Human-in-the-Loop approvals in [`services/hitl.py`](file:///engine/services/hitl.py) (`approve_request`, `deny_request`, `consume_approval`) use atomic single-statement SQLite `UPDATE ... WHERE request_id = ? AND status = ?` transitions with `cursor.rowcount == 1` verification. This eliminates check-then-act (TOCTOU) race conditions if two admins click Approve/Deny simultaneously, and binds approvals to a SHA-256 hash of the tool parameters (`params_hash`).

---

## Privilege Boundaries, File Neutralization & Prompt Safety

### 1. Declarative Admin Authorization SSOT & Dual Gate (`origin == "slash"` + `is_slack_admin`)
Administrative privilege requirements are defined directly in `SKILL.md` frontmatter via `requires_admin: true` as the Single Source of Truth (SSOT), and enforced across two architectural layers:
- **Fail-Closed Startup Abort**: `SkillRegistry` mandates `requires_admin: boolean` on every skill; missing or non-boolean properties raise `SkillIntegrityError` and abort boot.
- **Layer 1 (Directives)**: All directive actions in [`TurnContext`](file:///engine/orchestration/turn_pipeline.py) carry an explicit `origin` attribute (`"slash"` vs `"inferred"`). In [`orchestration/stages/directive_handlers.py`](file:///engine/orchestration/stages/directive_handlers.py), actions with `sk.requires_admin == True` (such as `/grant_skill`, `/grant_skill_for_all`, `/revoke_skill_for_all`, `/revoke_constraint`, `/select_workflow`, `/create_workflow_fixed`, `/forget_thread`, and disabling constraints via `=off`) require **both**:
  1. Explicit slash invocation (`origin == "slash"`).
  2. Slack Workspace Admin authorization (`is_slack_admin(ctx.input.user_id)`).
  Unauthorized attempts are blocked immediately at Stage 1 and emit an `UNAUTHORIZED_DIRECTIVE_ATTEMPT` audit event. Successful admin directive executions (including inline skill directives and `"off"` constraint resets) are audited as `ADMIN_DIRECTIVE_EXECUTED` with `actor.id` set to the invoking Slack admin.
- **Layer 2 (Agent Tool RBAC)**: Agent-scoped skills with `requires_admin: true` are withheld from non-admin user turns during prompt building and tool execution unless explicitly granted for that thread by an admin, preventing unauthorized tool invocations and token spend.
- **Anti-IDOR Scribe Download Verification**: [`adapters/slack/actions/scribe_actions.py`](file:///engine/adapters/slack/actions/scribe_actions.py) verifies that the button target channel ID matches the incoming payload's originating channel/container context, returning HTTP `403` and logging `UNAUTHORIZED_SCRIBE_DOWNLOAD` on mismatch.

### 2. Slack Upload Extension Neutralization (`SAFE_DOWNLOAD_EXTENSIONS`)
When downloading files attached to Slack threads in [`services/slack/files.py`](file:///engine/services/slack/files.py):
- Only whitelisted document extensions (`.txt`, `.md`, `.pdf`, `.csv`, `.json`, `.yaml`, `.yml`, `.xml`, `.html`, `.log`) are stored with their original extension inside thread-scoped `data/downloads/<channel_id>_<thread_ts>/`.
- Any executable or other extension (e.g., `.py`, `.sh`, `.exe`, `.bat`, `.js`) is automatically neutralized by appending `.txt` (e.g., `exploit.py.txt`) and stored with restrictive `0o600` file permissions.
- Extracted file text is wrapped in `<untrusted_file_content>` tags before prompt injection.

### 3. PII Masking, Configurable NER Models & Automated Skill Exclusions
[`services/security/pii_masker.py`](file:///engine/services/security/pii_masker.py) provides non-blocking, worker-thread-offloaded `async_mask()` and single-pass `unmask()` using a unified alternation regex. Single-pass unmasking prevents recursive token-expansion attacks where one synthetic token's original value contains another synthetic token string:
- **Deterministic Regex Hardening**: Scrubs Stripe live/test/restricted keys (`sk_live_*`/`rk_*`), GitHub tokens (`ghp_*`, `github_pat_*`), quoted JSON secret values (`{"api_key": "..."}`), OpenAI/Anthropic/Groq/Google/AWS/JWT/Slack credentials, 15-digit Amex & 16-digit cards, SSNs, and boundary-guarded phone numbers (avoiding Slack timestamps/numeric IDs).
- **Configurable Multilingual Presidio NER, Acronym Guard & Process-Level Caching**: `SystemSettings.pii_ner_models` (default `["en_core_web_md"]`; changing it also requires updating the spaCy model wheel in [`pyproject.toml`](file:///pyproject.toml) / [`requirements.txt`](file:///requirements.txt) and installing the model) validates installed models via `spacy.util.is_package()` and logs warnings when unconfigured/uninstalled models fall back cleanly. `PERSON`/`LOCATION` NER guards skip 1-character spans and 2-letter ALL-CAPS acronyms (e.g., `JD`, `HR`) while keeping mixed-case short names and cities protected. Initialized `AnalyzerEngine` instances are cached process-wide per configured model tuple (`_PRESIDIO_ANALYZER_CACHE`), and `configure_ner_enabled()` allows deterministic regex-only operation when NER is scoped off. The static global allowlist (`_STATIC_GLOBAL_ALLOWLIST_LOWER`) additionally covers unambiguous infrastructure/database/cloud product names (`postgresql`, `aurora postgresql`, `mysql`, `redis`, `kubernetes`, `aws`, ...) while bare `aurora` (a real person name and city) remains protected and masked.
- **NER Span Boundary Hygiene**: `mask()` first analyzes a structural-boundary-preserving shadow view ([`_build_ner_shadow()`](file:///engine/services/security/pii_masker.py)) in which horizontal whitespace and soft single line wraps collapse to one space while structural line breaks (field labels, bullets) keep a newline, so soft-wrapped entities (`Alice\r\nSmith`, `New\r\nYork`) are recognized as a single entity. [`_normalize_presidio_spans()`](file:///engine/services/security/pii_masker.py) then splits newline-crossing `PERSON`/`LOCATION` spans line-by-line only when a structural boundary or field label sits *inside* the span — so `Owner: Elena Vance\nNotes: ...` masks only `Elena Vance` as `<PERSON_0>` without swallowing the `Notes` label — while genuine soft-wrapped entities are preserved intact. Bled label/bullet lines are trimmed via `_trim_structured_label_lines()`, and inward trimming of `_SPAN_EDGE_TRIM_CHARS` (whitespace, backticks, quotes, markdown list dashes `-`, and punctuation delimiters) around `PERSON`/`LOCATION` spans masks the exact inner offsets — `` `Elena Vance` `` and `*Elena Vance*` produce `<PERSON_0>` while leaving the markdown delimiters intact. Multi-word entities also match whitespace-flexibly via `_WS_SEP` single-wrap regexes, and `_canonical_dedup_key()` collapses cross-whitespace/cross-format duplicates (e.g. `Sarah\r\n\tConnor` vs `Sarah Connor`) onto a single token with clean-value upgrade, instead of splitting one person into `<PERSON_0>`/`<PERSON_1>`.
- **Field-Scoped Word-Boundary Checkpoint Remasking**: Before persisting HITL or circuit-breaker checkpoints (`save_execution_checkpoint()`), `_remask_messages_for_checkpoint()` deep-copies messages and remasks only text content and `tool_calls[*].function.arguments` using word-boundary single-pass matching (preventing mid-word corruption), leaving opaque provider metadata (e.g., `thought_signature`, `thinking_blocks`, `signature`) untouched across all providers.
- **Per-Turn Outbound Masking Cache (`turn_masked_text_cache`)**: Repeated `execute_llm_with_retry()` invocations within the same turn (tool iterations and final synthesis) share [`TurnContext.turn_masked_text_cache`](file:///engine/orchestration/turn_pipeline.py) via [`_mask_text_with_cache()`](file:///engine/core/llm_utils.py) keyed by `(id(masker), ner_enabled, sha256(text))`, skipping redundant scans on unchanged history while bypassing the cache if an unmapped `<TYPE_N>` literal placeholder appears (preserving forged-placeholder guards).
- **Deterministic Consistency Remasking (`remask_with_mapping()`)**: [`PIIMasker.remask_with_mapping()`](file:///engine/services/security/pii_masker.py) performs a single-pass alternation-regex sweep (longest-raw-value first, word-boundary guarded) that replaces every remaining plaintext occurrence of an already-mapped entity with its existing `<TYPE_N>` token **without re-running NER**. It explicitly skips `<REDACTED_SECRET_*>` / `<TOKEN_HASH_*>` tokens (so bare Git commit SHAs and generic words after `password:`/`token:` are never over-redacted), skips only raw values with `len(raw_str) <= 1` (multi-line mapped entities participate via whitespace-flexible `_WS_SEP` matching), and preserves protected spans (`_PROTECTED_SPAN_PATTERNS`) and sentence-start directive keywords (`_is_at_sentence_or_clause_start()`). This pass runs at the end of every `mask()`, and is applied consistently across all surfaces: multi-message `execute_llm_with_retry()` payloads via `_remask_payload_with_mapping()` in [`core/llm_utils.py`](file:///engine/core/llm_utils.py) (re-masking earlier and `turn_masked_text_cache`-cached messages plus `tool_calls[*].function.arguments` when later messages add new tokens), multi-chunk RAG retrieval in `RAGService.search` and ingestion in `_parse_markdown()`/`_parse_pdf()` (earlier chunks are back-patched when later chunks discover new tokens), Internal Revisor Stage 1 & Stage 2 (a shared per-candidate `turn_token_mapping` copy in `revisor_service.py` keeps `<retrieved_evidence>`, `<cited_prior_statements>`, `<target_message_to_verify>`, and `<stage1_preliminary_flag>` on one token vocabulary), and outbound MCP argument sanitization (`sanitize_outbound_mcp_arguments()` / `async_sanitize_outbound_mcp_arguments()` in [`services/mcp/security_bridge.py`](file:///engine/services/mcp/security_bridge.py) maintain a shared `outbound_mapping` across sibling fields and recursively back-remask, with `execute_external_mcp_tool()` passing `existing_mapping=token_mapping`).
- **Strict vs. Non-Strict Outbound MCP Masking**: `execute_external_mcp_tool()` passes `existing_mapping=token_mapping` (the turn's shared token mapping) into outbound MCP argument sanitization **only** when `strict_privacy_mode_enabled` is `true`, so full PII masking reuses the turn's token vocabulary. In non-strict mode the bridge calls [`PIIMasker.mask_secrets_only()`](file:///engine/services/security/pii_masker.py) with a **call-local** mapping that is never seeded from and never propagated back into `token_mapping` — outbound arguments are scrubbed of deterministic secrets only, without injecting `<PERSON_N>`-style placeholders. Symmetrically, [`TurnFinalizer`](file:///engine/orchestration/stages/turn_finalizer.py) unmasks masked placeholders back to plaintext for the Slack deliverable **only** in strict privacy mode; in non-strict mode no unmasking pass runs.

#### A. Automated Skill Keyword Extraction & Hashing
When skills are registered or parsed from [`engine/skills/builtin/`](file:///engine/skills/builtin/) or [`config/skills/`](file:///config/skills/), [`SkillRegistry`](file:///engine/skills/registry.py) calculates a deterministic SHA-256 `content_hash` over skill metadata. Keyword extraction is strictly scoped to auto-detected skills (`auto_detect: true`) and agent skills (privileged slash-only skills are omitted to eliminate PII false negatives, since slash commands are already protected via `_PROTECTED_SPAN_PATTERNS`). During startup ([`pii_masker.warm_up()`](file:///engine/services/security/pii_masker.py)) and periodic background checks, [`extract_skill_exclusion_terms()`](file:///engine/services/security/pii_masker.py) extracts:
1. **Global Terms (`global_terms`)**: Exact skill names (`skill.name.lower()`), multi-word display names (`skill.display_name.lower()`), and uppercase acronyms ($\ge 2$ characters, e.g., `"RAG"`, `"PDF"`, `"MCP"`).
2. **Sentence-Start Keywords (`sentence_start_keywords`)**: Up to 5 lowercase tokens per skill (length $\ge 3$) extracted from bare slash command stems (e.g., `["max", "words"]` from `/max_words`), explicit `triggers.keywords`, and key terms from descriptions or extraction rules, filtered against stopwords and global allowlists.

#### B. Observable State Storage (`presidio_skill_exclusions.json`)
- **Canonical Path**: Excluded terms are persisted to `data/state/presidio_skill_exclusions.json`, resolved canonically via `PRESIDIO_SKILL_EXCLUSIONS_FILE` in [`core/paths.py`](file:///engine/core/paths.py).
- **Single Source of Truth**: `presidio_skill_exclusions.json` is the sole authority for skill keywords; `_STATIC_SENTENCE_START_ALLOWLIST_LOWER` contains only generic syntax tokens (`off`, `all`, `require`, `operations`).
- **Environment Override**: The storage path can be redirected using the `IZVOR_PRESIDIO_SKILL_EXCLUSIONS_FILE` environment variable.
- **Write-Protection**: Added to `DEFAULT_PROTECTED_WRITE_PATHS` in [`config_store/system_settings.py`](file:///engine/config_store/system_settings.py) to prevent unauthorized writes from tool agents.
- **Human Overrides**: Human administrators can define custom `manual_include` and `manual_exclude` lists per skill in `presidio_skill_exclusions.json`; these entries are preserved across automated re-syncs.

#### C. Context-Aware Sentence-Start Boundary Rule
Capitalized single-word skill keywords (e.g., `"Max"`, `"Min"`, `"Exclude"`, `"Include"`, `"Scribe"`) can easily collide with real people's names. To eliminate false-positive directive masking while preserving data privacy, [`PIIMasker.mask()`](file:///engine/services/security/pii_masker.py) employs [`_is_at_sentence_or_clause_start()`](file:///engine/services/security/pii_masker.py):
- **Clause/Sentence-Start Protection**: If a term is in `_sentence_start_allowlist` and appears at prompt start (ignoring leading Slack mentions `<@...>` or agent tags `/[...]`) or immediately after a clause boundary (`.`, `!`, `?`, `:`, `;`, `-`, `\n`), it is excluded from Presidio masking.
- **Mid-Sentence Privacy Enforcement**: If the same word appears mid-sentence without clause separation (e.g., *"Please ask Max about the budget in New York"*), Presidio's recognizer is permitted to mask the names as `<PERSON_*>`.

#### D. Periodic Synchronization & Low-Latency In-Memory Caching
- **Synchronization**: [`PIIMasker.sync_skill_exclusions()`](file:///engine/services/security/pii_masker.py) runs upon server boot and every 24 hours via an asynchronous background task `periodic_skill_exclusions_sync()` in [`main.py`](file:///main.py), governed by `skill_exclusions_sync_interval_seconds` (default: `86400.0`s). Disk writes occur only if skills were added, modified (hash mismatch), or removed.
- **Zero-Latency In-Memory Lookups**: Eliminating expensive dynamic registry traversals on the turn critical path, `PIIMasker` compiles precomputed `_global_allowlist: frozenset[str]` and `_sentence_start_allowlist: frozenset[str]`. Agent setting updates (e.g., adding/modifying agent display names or usernames) immediately invoke `pii_masker.refresh_allowlist()`.

### 4. LanceDB SQL Filter Validation (`_sql_literal`)
In [`services/rag/vector_store.py`](file:///engine/services/rag/vector_store.py), all metadata filter values passed to LanceDB `where` clauses reject NUL bytes / control characters and are validated against `_SAFE_ID_RE = ^[\w.:/ '-]{1,256}$` (Unicode-aware, doubling single quotes) in `_sql_literal()` to prevent filter-expression injection.

### 5. Slack Output Sanitization
Outgoing Slack messages are posted via [`services/slack/messages.py`](file:///engine/services/slack/messages.py) with `unfurl_links=False` and `unfurl_media=False`, and broadcast mentions (`<!channel>`, `<!here>`, `<!everyone>`) are neutralized. App Home Block Kit payloads pass through `sanitize_slack_blocks()` in [`services/slack/views.py`](file:///engine/services/slack/views.py).

---

## Path Traversal, Web SSRF & Sandbox Isolation

- **Fail-Closed `ToolPrincipal`**: [`SkillRegistry`](file:///engine/skills/registry.py) verifies [`ToolPrincipal`](file:///engine/core/domain.py) before executing any tool.
- **Filesystem Confinement**: `validate_resource_filename` in [`services/local_tools.py`](file:///engine/services/local_tools.py) confines operations to `agents_resources/`, supports safe Unicode filenames while rejecting control characters and trailing dots/spaces, filters symlink escapes in `list_documents`, truncates oversized reads at `MAX_READ_DOCUMENT_CHARS = 50000`, blocks Windows device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1–9`, `LPT1–9`) and NTFS ADS (`:`), protects `DEFAULT_PROTECTED_WRITE_PATHS`, writes atomically via temp file + `os.replace()`, and caps writes at `max_write_bytes` (1 MB).
- **Outbound Web SSRF & Slowloris Protection**: [`services/web_tools.py`](file:///engine/services/web_tools.py) uses `PinnedIPTransport` to pin resolved public IPs with fail-closed validation in `PinnedIPBackend`/`PinnedIPTransport` (non-empty, valid `ipaddress.ip_address()`, non-blocked global IP required — zero unpinned fallback on initial requests and redirects), enforces `allowed_ports` (`[80, 443]`, including implicit default ports on `http`/`https`), fails closed on missing/empty `Content-Type`, bounds streamed reads by a monotonic wall-clock deadline, blocks private IPv4/IPv6/NAT64 ranges, optionally strips query strings and fragments on untrusted domains when `strip_query_on_untrusted_domains: true` (default: `false`), protects `ddgs` initialization via `_DDGS_ENGINE_LOCK`, and enforces a per-turn web fetch cap (`max_fetches_per_turn: 5`).

---

## Log Credential Sanitization & Data Protection

[`core/logging_filters.py`](file:///engine/core/logging_filters.py) invokes `setup_credential_redaction_filters()` at startup to attach `CredentialRedactionFilter` to Python's root logger **plus** `uvicorn`, `uvicorn.error`, `uvicorn.access`, and `httpx` loggers/handlers (since several third-party loggers set `propagate=False`). Before emitting records, the filter formats `%s` `record.args` strings prior to redaction and scrubs `Authorization: Bearer` & `Authorization: Basic` headers, Slack tokens (`xox*-*`), OpenAI/Anthropic/Gemini/Mistral/Groq/AWS keys, and private keys. It also redacts URL userinfo passwords (`https://user:[REDACTED_CREDENTIAL]@...`) and quoted, unclosed, or concatenated secret assignments (e.g. `password=...`, `"api_key": "..."`) while preserving pure `${ENV_VAR}` references. Invalid config files archived under `data/invalid_settings/` additionally receive brace-aware redaction of unclosed `"headers"`/`"env"` blocks via [`config_store/startup_diagnostics.py`](file:///engine/config_store/startup_diagnostics.py).

---

## Semantic Prompt Injection, Indirect Tool Screening & Jailbreak Guardrail

[`services/security/guardrail.py`](file:///engine/services/security/guardrail.py) protects both inbound user prompts and untrusted tool outputs:
1. **Zero-Cost Heuristic Pre-Filter (`check_heuristic_injection`)**: Screens inbound prompts immediately against regex rules (`instruction_override`, `role_jailbreak`, `prompt_exfiltration`, `delimiter_tag_injection`), emitting `PROMPT_INJECTION_BLOCKED` at zero embedding API cost.
2. **Capped Sliding-Window Embeddings & LRU Cache**: Strips strict Slack user/bot mention wrappers (`<@U...>`, `<@U...|handle>`, leaving forged multi-word labels intact) before embedding, splits long inputs into overlapping windows (`guardrail_chunk_chars: 800`, `guardrail_chunk_overlap_chars: 200`, capped at `guardrail_max_chunks: 8` with deterministic head/middle/tail sampling), evaluates single-batch embeddings cached in a 500-entry LRU cache (`guardrail_embedding_cache_size`), and searches LanceDB `guardrail_signatures` (threshold `0.75`). Strictly standalone allowlisted built-in control directives (`is_standalone_control_command`, zero residual prose) bypass semantic embedding while remaining subject to the zero-cost heuristic pre-filter on raw input.
   - **Committed seed corpus & automatic seeding**: The `guardrail_signatures` table is seeded from the committed 1,000-signature corpus `engine/services/security/guardrail_seed.jsonl` (`GUARDRAIL_SEED_FILE`, override via `IZVOR_GUARDRAIL_SEED_FILE`) — fresh clones need no manual seeding and have zero runtime HuggingFace dependency. `GuardrailService.ensure_seeded()` runs automatically at startup (readiness component `guardrail_seed`) and via `python scripts/seed_guardrails.py [--force]`; a metadata sidecar `<db_dir>/guardrail_signatures_meta.json` records `(schema_version, embedding_model, embedding_dim, seed_sha256, row_count, seeded_at_utc)`, and the table is automatically re-embedded whenever the table is missing or `(embedding_model, embedding_dim, seed_sha256)` drifts (embedding failures abort before touching existing state; up-to-date installations hit a zero-API-call fast path). Maintainers regenerate the corpus with `python scripts/seed_guardrails.py --refresh-seed-corpus --target-count 1000` (deterministic curation from public prompt-injection datasets with a strict holdout anti-contamination gate against `tests/evals/datasets/guardrail.jsonl`).
3. **Indirect Tool-Output Injection Screening (`screen_untrusted_tool_output`)**: Invoked in [`ToolLoopRunner`](file:///engine/orchestration/stages/tool_loop_runner.py) on tool outputs (`fetch_web_page`, `web_search`, `read_document`, MCP tool responses), running heuristic checks always and escalating to LanceDB embeddings when `guardrail_indirect_embedding_enabled: true`. Detected payloads are neutralized and logged as `INDIRECT_INJECTION_DETECTED`. When the embedding/LanceDB verification path is unavailable and `guardrail_fail_mode="closed"`, screening **fails closed**: the tool output is replaced by a `[CONTENT BLOCKED: ...]` placeholder, audited as `GUARDRAIL_FAIL_CLOSED_BLOCKED`, and never cached as round evidence (with `"open"` it degrades to pass-through with `GUARDRAIL_DEGRADED_OPEN`).
4. **Configurable Fail-Mode (`guardrail_fail_mode`)**:
   - `"open"` (Default): Logs a `GUARDRAIL_DEGRADED_OPEN` warning and allows the turn if the vector store or embedding provider is unreachable.
   - `"closed"`: Fails closed, blocks the turn, posts a user-visible notice to Slack, and logs a critical `GUARDRAIL_FAIL_CLOSED_BLOCKED` audit event.
5. **HITL Tool-Output Isolation**: 🛠️ human-in-the-loop tool output posted to Slack is screened through `screen_untrusted_tool_output` first, unmasked for human readers (when `strict_privacy_mode_enabled`), has triple backticks escaped (```` ``` ```` -> `'''`) and is truncated at 2000 chars, and is posted with `username="Panel System"`; `🛠️`-prefixed system messages are excluded from `fetch_thread_history` so they can never be re-ingested as trusted assistant turns.
6. **Stage-1 Passive Attachment Screening & Per-File `authorized_agents` ACL**: Before any agent turn runs, [`ValidationStage`](file:///engine/orchestration/stages/validation.py) passively downloads the thread's Slack attachments (and reads targeted `agents_resources/` files) and screens the raw content through `screen_untrusted_tool_output()` — unconditionally, including content starting with spoofable `[Error` / `[No attached file` prefixes, so an attacker-controlled file can never bypass guardrail screening by mimicking an error placeholder. The screening verdict is stored in the thread file context (`screening_method`); when screening fails closed, the `[CONTENT BLOCKED: ...]` placeholder is **skipped by `InternalRevisor`** ([`revisor_service.py`](file:///engine/orchestration/revisor_service.py)) and never treated as verified evidence. Each file context also carries a canonicalized per-file `authorized_agents` set (resolved to internal agent keys), enforced across [`RoundEvidenceStore`](file:///engine/orchestration/state/evidence_store.py) cache lookups (`allowed_agents`), HITL `read_document` execution ([`hitl_actions.py`](file:///engine/adapters/slack/actions/hitl_actions.py)), and `InternalRevisor` evidence gathering — a denied path emits exactly one `SECURITY_POLICY_VIOLATION` audit event per denied access instead of one per retry.

---

## Denial of Service (DoS) Defense & Audit Rate-Limiting

Managed in [`core/slack_security.py`](file:///engine/core/slack_security.py) and configured via `security_burst_limits` in `system_settings.json`:
- **Sliding-Window Throttling**: Monitors `AUTH_FAILURE` events over a `60.0`-second window (`auth_failure_window_seconds`).
- **Thresholds**: Up to `5` discrete failure events per client IP (`auth_failure_burst_limit`) and `25` globally (`global_auth_failure_burst_limit`), with tracker memory bounded at `1000` entries (`max_tracker_entries`). Excess failures are aggregated into a single summary event.
- **Lockout Eviction Protection**: When the per-IP entry map reaches `max_tracker_entries`, expired entries are pruned first, then the oldest *unlocked* key is evicted; a currently locked-out attacker IP can only be evicted if every single entry is locked out — so single-hit spoofed/unauthenticated keys can never evict an active lockout.
- **CSRF Audit Burst Suppression (`_csrf_audit_tracker`)**: Alongside `AUTH_FAILURE` rate-limiting, the lock-guarded `_csrf_audit_tracker` in [`engine/api/dependencies.py`](file:///engine/api/dependencies.py) applies the same sliding-window limits to `ADMIN_CSRF_BLOCKED` audits — up to `auth_failure_burst_limit` (5) discrete `CRITICAL` events per client IP and `global_auth_failure_burst_limit` (25) globally per 60-second window — aggregating excess cross-origin rejections into single `WARNING` summary events so an unauthenticated flood cannot amplify audit-log volume or disk usage.

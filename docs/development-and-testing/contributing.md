# Contributing & Engineering Guidelines

This document outlines the engineering principles, architectural constraints, and contribution policies for developers working on **Izvor**.

---

## 📜 Core Engineering Policies

When contributing to Izvor, you must strictly follow these established core policies:

### 1. Test Refactoring & Verification Rule
When removing, renaming, or modifying any codebase feature, **always check whether it is used or referenced in the test suite**. If it is, refactor or rewrite the tests accordingly. Code changes must never leave failing or obsolete tests in `tests/`.

### 2. Implementation Planning Rule
Always create an implementation plan first before writing code or modifying existing systems, unless the change is strictly trivial (e.g. fixing a typo or comment). If a change affects multiple files, modifies APIs/interfaces, adds new features, or refactors architecture, a documented plan is mandatory.

### 3. Production vs. Local Code Refactoring Rule
- **Local Code**: If a refactoring task targets local development code, do not preserve unnecessary backward compatibility shims or obsolete code paths. Refactor all references cleanly, and rewrite tests directly.
- **Production Code**: If refactoring touches production systems or public API surfaces, backward compatibility must be evaluated and detailed explicitly in the implementation plan.

### 4. Architectural Antipattern & Security Guard
If a requested solution represents poor engineering practice, an architectural antipattern, a security risk (e.g. path traversal, unverified webhooks), or a runaway token cost risk, **do not implement it blindly**. Warn about the downsides, explain why it is inadvisable, and propose 1–2 safer alternatives.

### 5. Strict 5-Tier DAG Boundaries & Async LLM Enforcement
- Lower architectural tiers (`L1 core`, `L1.5 config_store`, `L2 services/skills/nlp/prompts/pipeline`, `L3 orchestration/agents`) must never import upward across the 5-tier DAG (enforced by `test_strict_five_tier_dag_layer_boundaries` in [`tests/unit/test_architecture_layers.py`](file:///tests/unit/test_architecture_layers.py)).
- All runtime LLM and embedding invocations must use async `litellm.acompletion` and `litellm.aembedding` (enforced by [`tests/unit/test_async_llm_enforcement.py`](file:///tests/unit/test_async_llm_enforcement.py)).

---

### 6. 3-Tier Separation of Concerns (`config/`, `engine/`, `data/`)
- **Implementer Configuration (`config/`)**: Debate personas (`config/personas/`), debate panel settings (`config/settings/agent_settings.json`), system tuning (`config/settings/system_settings.json`), custom workflows (`config/workflows/`), agent tool skills (`config/skills/`), avatars (`config/avatars/`), and RAG documents (`config/rag_knowledge/`) belong in `config/`.
- **Immutable Engine (`engine/`)**: Core Python packages (`engine/core`, `engine/config_store`, `engine/orchestration`, `engine/agents`, `engine/pipeline`, `engine/nlp`, `engine/adapters`, `engine/api`, `engine/services`, `engine/prompts`, `engine/skills`), system agents (`engine/settings/system_agent_settings.json`), built-in modifier/control skills (`engine/skills/builtin/`), and seed workflows (`engine/workflows/`) belong in `engine/`.
- **Runtime & UI State (`data/`)**: Dynamic Slack UI settings (`data/state/app_settings.json`), SQLite databases (`data/izvor.db`), audit logs (`data/audit/`), backups (`data/backups/`), Scribe thread notes (`data/thread_notes/`), downloaded Slack attachments (`data/downloads/`), and exported transcripts (`data/flat-histories/`) belong in `data/`.

---

## ➕ Adding or Customizing a Persona

### A. Debate Panel Persona (`config/`)
To introduce or customize a debate panel persona:
1. **System Prompt**: Add a dedicated markdown prompt file in [`config/personas/`](file:///config/personas) (e.g., `config/personas/agent-10018.md`) matching the agent key.
2. **Avatar Image**: Place the avatar PNG in [`config/avatars/`](file:///config/avatars).
3. **Roster Registration**: Register the agent entry in `config/settings/agent_settings_custom.json` under `"agents"` (enabled by default unless overridden in `data/state/agent_state.json` `"agent_enabled_overrides"`):
   - `username`: Canonical identifier (e.g. `DataScientist`).
   - `displayname`: Formatted title (e.g. `Data Scientist`).
   - `model`: Default LLM router string (e.g. `gemini/gemini-helium`).
   - `icon_url`: Relative avatar path (e.g. `avatars/image_18.png`).
   - `is_short_output`: Boolean controlling concise output mode (`false` or `true`).
   - `skills`: Initial tool permissions (e.g. `["knowledge_base_rag", "web_research"]`).
4. **Entity Resolution**: Add aliases or nickname mappings to [`engine/pipeline/entity_resolver`](file:///engine/pipeline/entity_resolver).
5. **Tests**: Add unit test verification to [`tests/unit/test_agent_settings_ssot.py`](file:///tests/unit/test_agent_settings_ssot.py).

### B. Engine System Agent (`engine/`)
Internal support agents (`Orchestrator`, `Challenger`, `Arbitrator`, `Discussion_Scribe`, `Intent_Extractor`, `Language_Detector`, `Pricing_Agent`, `Thread_Notes_Agent`, `Usage_Agent`, `InternalRevisor`) are part of the core engine:
- Their configuration resides in [`engine/settings/system_agent_settings.json`](file:///engine/settings/system_agent_settings.json).
- Their prompt templates reside in [`engine/prompts/system_agents/`](file:///engine/prompts/system_agents).

---

## 🛠️ Adding a New Dynamic Skill or Directive

 [`SkillRegistry`](file:///engine/skills/registry.py) discovers skills from two directories:
- **Implementer Tool Skills (`config/skills/<skill_name>/`)**: Tool-backed capabilities (`scope: agent`) that debate personas invoke during deliberations (imported as `config.skills.<skill_name>.tools`).
- **Engine Built-in Directives & Modifiers (`engine/skills/builtin/<skill_name>/`)**: Core orchestration actions (`scope: orchestrator`), prompt modifiers (`scope: prompt_modifier`), and `control_plane` tools (imported as `skills.builtin.<skill_name>.action` or `.tools`).

To implement a new skill:
1. **Directory Structure**:
   - For a new agent tool skill, create [`config/skills/<skill_name>/`](file:///config/skills) (with an `__init__.py`, `SKILL.md`, and `tools.py`).
   - For a core engine directive or prompt modifier, create [`engine/skills/builtin/<skill_name>/`](file:///engine/skills/builtin).
2. **`SKILL.md` Manifest**: Define YAML frontmatter with `name`, `display_name`, `description`, `scope`, mandatory `requires_admin: true/false`, `triggers`, and tool schemas.
3. **Execution Logic**:
   - If tool-backed (`scope: agent`), implement `tools.py` and ensure `ToolPrincipal` authorization is respected.
   - If a slash directive, register the handler in [`engine/orchestration/stages/directive_handlers.py`](file:///engine/orchestration/stages/directive_handlers.py) (privileged directives set `requires_admin: true` in `SKILL.md` frontmatter which is centrally enforced by the Stage 1 gate).
   - If adding a Slack interactive button or modal, register an `ActionSpec` in [`engine/adapters/slack/interactivity.py`](file:///engine/adapters/slack/interactivity.py) and implement the handler under [`engine/adapters/slack/actions/`](file:///engine/adapters/slack/actions/).
4. **Validation Test**: Add corresponding test cases in [`tests/unit/test_agent_skills.py`](file:///tests/unit/test_agent_skills.py).

---

## 🎨 Code Style & Quality

- Python 3.11+ syntax with explicit type hints (`typing` / built-in generics) configured in [`pyproject.toml`](file:///pyproject.toml) and [`uv.lock`](file:///uv.lock) (`uv sync --frozen --group dev`).
- Enforce all quality gates before finalizing changes via the canonical CI runner [`scripts/ci_checks.py`](file:///scripts/ci_checks.py) — the single source of truth that GitHub Actions CI ([`.github/workflows/ci.yml`](file:///.github/workflows/ci.yml)) and the local pre-push hook both delegate to, so they can never drift apart:
  ```bash
  cmd /c .venv\Scripts\python.exe scripts/ci_checks.py --stage all
  ```
  which runs the individual gates:
  - `cmd /c .venv\Scripts\python.exe -m ruff check .` (also enforced automatically in [`test_code_hygiene.py`](file:///tests/unit/test_code_hygiene.py))
  - `cmd /c .venv\Scripts\python.exe -m mypy engine` (full-engine type checking with top-level `strict = true`; the only `follow_imports = "skip"` override covers `litellm`)
  - `cmd /c .venv\Scripts\python.exe -m pip_audit` and `cmd /c uv lock --check`
  - `cmd /c .venv\Scripts\python.exe -u -m pytest -n <workers> --dist loadscope` (adhering to fail-closed LLM/Slack test guards and `@pytest.mark.presidio` scoping for real spaCy/Presidio NER tests)

**Memory-Aware pytest-xdist Worker Sizing:** the `test` stage does not unconditionally use `-n auto`. [`scripts/ci_checks.py`](file:///scripts/ci_checks.py) (`resolve_pytest_workers()`) sizes the `-n` value from Linux `/proc/meminfo` so memory-constrained hosts (e.g. a 3.7 GiB WSL2 VM) do not spawn enough xdist workers to trip the OOM killer while loading spaCy/Presidio/LanceDB/pyarrow simultaneously: **<6 GiB → `-n 2`**, **6–10 GiB → `-n 4`**, **≥10 GiB or non-Linux (MemTotal unavailable) → `-n auto`**. Override the sizing explicitly with `cmd /c .venv\Scripts\python.exe scripts/ci_checks.py --stage all --pytest-workers <N|auto>` (or the `IZVOR_PYTEST_WORKERS` environment variable), and skip the optional dependency audit with `--skip-audit` (same as `SKIP_PIP_AUDIT=1`). The same memory-aware sizing applies inside the clean-Linux pre-push hook below — override it per push with `IZVOR_PYTEST_WORKERS=<N|auto> git push`.

**CI Diagnostics:** [`scripts/ci_checks.py`](file:///scripts/ci_checks.py) prints the active Python version banner before running any stage and, when a step fails, replays the last 80 lines of that step's output to `stderr` — so IDE Git Sync surfaces failing pytest tracebacks even when the hook's stdout is hidden.

---

## 🪝 Clean-Linux Pre-Push Hook (Local CI Parity)

The tracked hook [`.githooks/pre-push`](file:///.githooks/pre-push) runs the exact same stages (`scripts/ci_checks.py --stage all`) on every pushed **branch** commit (`refs/heads/*`) inside a hermetic **clean Linux checkout** of that commit (`git archive --format=tar` piped into a fresh disk-backed `$HOME/.cache/izvor-prepush/run-XXXXXX/work` dir with `TMPDIR` scoped to `.../tmp`): on Windows it goes through WSL2 (`wsl.exe -d "${IZVOR_WSL_DISTRO:-Ubuntu}"`, failing closed if WSL2/Ubuntu is missing — it never falls back to the dirty Windows working tree), and on native Linux/macOS it runs directly. This matches the `ubuntu-latest` environment of [`.github/workflows/ci.yml`](file:///.github/workflows/ci.yml) exactly: 100% of tracked files in the pushed commit, 0% git-ignored state files, `.env`, or uncommitted edits. **Tag refs (`refs/tags/*`) are skipped** (matched on the remote ref, so a tag pushed onto a remote branch still runs CI) for exact parity with `.github/workflows/ci.yml`, which never triggers on tag pushes — this lets `push.followTags = true` and `git push --tags` work cleanly without re-running today's CI suite on historical tag trees.

Direct pushes to `main` are rejected **fail-fast** by [`.githooks/pre-push`](file:///.githooks/pre-push) — before any tag-skip handling or WSL2/Linux CI dispatch — covering `git push origin main`, `dev:main` refspecs, tag-to-`main` pushes (e.g. `refs/tags/vX.Y.Z:refs/heads/main`), and remote `main` deletions. Direct local commits on `main` are blocked by the tracked [`.githooks/pre-commit`](file:///.githooks/pre-commit) hook, so all changes flow through `dev` (or feature branches) and Pull Requests targeting `main`.

Activate the hooks once per clone:

```bash
git config --local core.hooksPath .githooks
```

- Bypass the pre-push hook once: `git push --no-verify`
- Bypass the pre-commit hook once: `git commit --no-verify`
- Skip the dependency audit: `SKIP_PIP_AUDIT=1 git push`
- Override pytest-xdist worker sizing: `IZVOR_PYTEST_WORKERS=<N|auto> git push` (default: memory-aware sizing)

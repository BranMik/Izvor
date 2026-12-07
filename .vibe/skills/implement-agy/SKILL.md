---
name: implement-agy
description: Load when the user invokes /implement-agy <N> (e.g. /implement-agy 254) to implement the implementation plan file system_resources/agy/implementation_plans/implementation_plan_<N>-*.md in this project. Parses the integer argument, locates the matching plan file, reads it, and drives full implementation following the project AGENTS.md EXECUTION_PROTOCOL (clarification, plan review, code changes, test synchronization, summary, regression suite, signed commit).
---

# Implement AGY Plan

Use this skill when the user types `/implement-agy <N>` where `<N>` is an integer plan number.

## Steps

1. **Parse the plan number.** Extract the integer `<N>` from the user's message (e.g. `/implement-agy 254` → `254`). If no integer is present or it is not a positive integer, reply asking for the plan number and stop.

2. **Locate the plan file.** List `system_resources/agy/implementation_plans/` and find the file matching the glob `implementation_plan_<N>-*.md`. If zero matches, reply with the available plan numbers and stop. If multiple match (should not happen), pick the lexicographically last and note it.

3. **Read the plan.** Read the full plan file with `read_file`. Confirm it starts with the `REFACTORING MODE` banner and contains Goal / Architecture / Proposed File Changes / Verification Plan sections.

4. **Follow the project EXECUTION_PROTOCOL** from `AGENTS.md` (active in this repo):
   - Phase 1: ambiguity check (max 3 questions), engineering critique, suggestions.
   - Phase 2: the plan file already exists (that is the artifact); confirm the bold `REFACTORING MODE` banner and proceed. If the plan is trivial (single-line fix), skip directly to implementation.
   - Phase 3: apply code changes, synchronize all affected tests (zero stale references), create `summary_of_implementation_<N>-<slug>.md` in `system_resources/agy/implementation_plans/` (and mirror to `system_resources/mistral/implementation_plans/`), run the full regression suite non-interactively, then stage and execute `git commit -S -m "<conventional-commit> [implementation_plan_<N>-<slug>.md] ..."` with the required Mistral Vibe co-author trailer.

5. **Hard constraints** (from AGENTS.md, always active):
   - Never preserve backward compatibility for old unit tests — refactor tests alongside code.
   - Never use `monkeypatch.setattr` on module constants/paths/singletons — use DI, `configure_paths()`, or `IZVOR_*` env vars.
   - Never write to a git remote (`git push` etc.) — local operations only.
   - Route all generated `.md`/plan/summary files strictly under `system_resources/`.
   - Always sign commits with `-S`.

6. **Report.** After commit, give a concise summary: plan file implemented, commit hash, files changed, test results.

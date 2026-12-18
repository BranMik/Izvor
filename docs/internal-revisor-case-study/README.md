# Case Study: Human-in-the-Loop AI Engineering on InternalRevisor

This folder pairs a 2-page summary of an AI-assisted debugging and architecture session on **Izvor** (Python, FastAPI, MCP, Hybrid RAG, LiteLLM) with the underlying Antigravity chat transcript as primary evidence.

## Files

* **[Case_Study_Human-in-the-Loop_AI_Engineering_on_InternalRevisor.pdf](./Case_Study_Human-in-the-Loop_AI_Engineering_on_InternalRevisor.pdf)** — Concise 2-page summary with a Prompt Map, architecture changes, and before/after E2E metrics. Start here.
* **[chat_example.md](./chat_example.md)** — Full session transcript backing up the claims and prompt numbers referenced in the PDF *(local `file:///` paths, line-range anchors, and session-log prefixes were stripped before publishing).*

## Quick Highlights

* **Key engineering interventions:**
  * **Prompt 3:** Caught a cross-agent misattribution blind spot missed by the initial prompt-only fix proposal.
  * **Prompt 4:** Flagged context-bloat and stochastic over-flagging risk, steering the design to deterministic Python citation gating instead of a longer system prompt.
  * **Prompt 12:** Initiated a full sweep to externalize hardcoded prompts and fallback strings into `.md` and keyed `.json` templates with fail-fast loading.
* **Measured Live LLM + Live Slack E2E impact (`TEST_RUN_2420` → `TEST_RUN_2427`, re-verified on `TEST_RUN_2440`):**
  * False-positive Stage 1 flags: **24 → 0**
  * Spurious alerts posted to Slack: **4 → 0**
  * 20s Stage 2 barrier timeouts: **10 → 0**
  * Planted hallucinations caught: **1/1 (`TC-32`) → 2/2 (`TC-32`, `TC-39`)**
  * Final full suite (`TEST_RUN_2440`): **39/39 passed**, zero unexpected Stage 1 or Stage 2 flags
* **Commits referenced:** `5cfe754`, `9df13ce`, `fd45dc4`

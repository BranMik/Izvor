---
name: continue_discussion
display_name: Continue Discussion
description: Resume a previously stopped discussion thread from the interrupted speaker, restoring the saved stop snapshot.
scope: orchestrator
triggers:
  slash:
    - /continue
    - /resume
  auto_detect: false
  arg_type: none
requires_human_ITL: false
requires_admin: false
---

### CONTINUE DISCUSSION
Resumes a discussion previously halted with `/stop` from the interrupted speaker, restoring the saved stop snapshot (remaining agent queue, original prompt, file context, and discussion state).

Usage: `/continue` (alias `/resume`), optionally followed by extra continuation guidance, e.g. `/continue focus on security risks`.

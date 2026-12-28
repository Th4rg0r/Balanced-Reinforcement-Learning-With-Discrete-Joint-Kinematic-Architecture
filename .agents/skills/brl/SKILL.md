---
name: brl
description: Smart phase router for Balanced-Reinforcement-Learning-GMCTS. Maps an unprefixed instruction to the best /phase-<N> or /phase-<N>-boost skill and delegates planning to a fresh subagent.
---

# `/brl <instruction>` — Smart Phase Router

Invoked as `/brl <instruction>` (no `/phase-x` prefix).

## Workflow

1. **Read Routing Table**: Read `docs/working/phase-overview.md` (and `docs/working/overview.md` if ownership is not immediately obvious).
2. **Select Best Phase & Mode**:
   - Map `<instruction>` to the single best-matching `/phase-<N>` skill (or `/phase-<N>-boost` for deep, risky, numerical, cross-cutting, or invariant-sensitive work).
   - If genuinely ambiguous across unrelated phases, ask the user briefly which phase to target before spawning a subagent.
   - If the work spans two phases sequentially (e.g., shared contract in Phase 0 then consumer in Phase 2), state the ordered sequence and begin with the upstream phase.
3. **Spawn Fresh-Context Planner Subagent**:
   - Invoke `invoke_subagent(TypeName="self", Role="Phase <N> Planner", Prompt=...)` instructing it to read `.agents/skills/phase-<N>/SKILL.md` (or `.agents/skills/phase-<N>-boost/SKILL.md`) and execute **Steps 1–2 (Read & Plan only, stop for approval)** on `<instruction>`.
   - Note the returned `conversationId` for follow-up.
4. **Return Plan & Preserve Continuity**:
   - Present the subagent's plan cleanly to the user, including the phase/mode chosen and any **(Recommended)** options.
   - Once the user approves (or requests adjustments), forward their approval via `send_message` to that subagent's `conversationId` so it completes the remaining implementation, verification, living-doc update, and summary steps.

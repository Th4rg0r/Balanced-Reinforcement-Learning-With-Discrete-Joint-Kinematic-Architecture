---
name: swarm-brl
description: Batch parallel swarm runner for Balanced-Reinforcement-Learning-GMCTS. Executes tasks from @<task-file> concurrently using isolated workspace="share" swarm workers and two-tier phase subagents.
---

# `/swarm-brl @<path-to-task-file>` — Batch Parallel Swarm Runner

This skill explicitly authorizes calling Antigravity's `swarm` tool to coordinate parallel isolated workers across a task file.

## Input File Format
Each non-blank, non-comment (`#...`) line is one independent task:
- `/phase-<N> <instruction>` → route to `.agents/skills/phase-<N>/SKILL.md`
- `/phase-<N>-boost <instruction>` → route to `.agents/skills/phase-<N>-boost/SKILL.md`
- `<instruction>` (unprefixed) → treat as `/brl <instruction>`: resolve matching `/phase-<N>` (or `-boost`) via `docs/working/phase-overview.md` and `docs/working/overview.md`.

## Coordinator Workflow

1. **Parse & Validate**:
   - Read the `@<file>` task list preserving 1-based line numbers.
   - Classify each task line (`/phase-<N>`, `/phase-<N>-boost`, or unprefixed).
   - Record starting `git status --short` and `git rev-parse HEAD` (Windows PowerShell 5.1; use `;`, not bash `&&`/`||`).
2. **Resolve Unprefixed Lines**:
   - Read `docs/working/phase-overview.md` (and `docs/working/overview.md` if needed) to map unprefixed lines to `/phase-<N>` (or `-boost`).
   - If any line is genuinely ambiguous across unrelated phases, ask the user before spawning that worker.
3. **Spawn Parallel Isolated Workers**:
   - Call `swarm(action="title", title="Swarm Batch (brl)")`.
   - For each task, spawn one worker via `swarm(action="add", name="t<lineNum>-p<phaseNum>", workspace="share", brief=...)` giving each worker an isolated working copy of the repository.
4. **Two-Tier Worker Protocol (Worker → Fresh Phase Subagent)**:
   - Include these exact rules in each worker's `brief`:
     - **Fresh Subagent**: Inside its `workspace="share"` workspace, spawn a fresh-context subagent via `invoke_subagent(TypeName="self", Workspace="inherit", ...)` running `/phase-<N> <instruction>` (or `/phase-<N>-boost <instruction>`).
     - **Planning Gate**: The subagent reads living docs (`overview.md`, `phase<N>.md`, affected sibling docs), produces its structured Implementation Plan with **(Recommended)** options marked, edits **no** files yet, and returns the plan to the worker.
     - **Auto-Approval Gate**: The worker checks the plan against `<instruction>`, `docs/working/overview.md` invariants, and sibling phase contracts:
       - *No hard blockers*: Worker messages the subagent via `send_message` approving the plan with all **(Recommended)** options, instructing it to implement, run targeted fast `.venv\Scripts\pytest.exe` verification for its phase (no full-suite runs inside parallel workers), and update **only** its owned `docs/working/phase<N>.md`.
       - *Hard blocker* (missing credentials/keys, destructive deletion outside scope, or unavoidable invariant violation): Do **not** approve; post `@coordinator` with blocker details and wait.
     - **Hotspot Deferral & Commit/Report**: Workers must **never** edit shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, `requirements.txt`, `config/default_config.yaml`, `config/__init__.py`); list required edits under **Deferred Shared-Hotspot Updates**. The worker checks `git status --short` and `git diff --stat`, commits its clean isolated branch/worktree state locally (never pushing to remote), and posts a concise completion report (`Workspace path / branch / commit`, `Plan Decision`, `Key Files`, `Verification`, `Deferred Shared-Hotspot Updates`) mentioning `@coordinator`.
5. **Sequential Integration & Full Verification (Coordinator)**:
   - Wait reactively for all workers to report completion (never busy-poll).
   - For each completed worker sequentially: inspect and land/merge its isolated workspace commits/changes into the main workspace (`git merge` / `git cherry-pick` / patch integration), resolving any conflicts carefully, **before** calling `swarm(action="kill", name=...)` (since `kill` deletes the worker's `share` workspace).
   - Apply all **Deferred Shared-Hotspot Updates** (`docs/working/overview.md`, `docs/working/phase-overview.md`, etc.) in a single sequential pass.
   - Run the **full** repository test suite once sequentially: `.venv\Scripts\pytest.exe`.
   - Present a final summary table:
     `Line | Phase / Route | Task | Status | Plan Decision | Key Files | Verification`

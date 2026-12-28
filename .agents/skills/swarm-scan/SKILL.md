---
name: swarm-scan
description: >-
  Bootstrap living architecture documentation and generate phase-scoped multi-agent workflow skills (/phase-<N>, /phase-<N>-boost, /<name>, and /swarm-<name>). Activate when the user invokes /swarm-scan <name> (default slug: brl).
---

# `/swarm-scan <name>` — Repository Architecture Scan & Workflow Generator

Execute this skill when the user runs `/swarm-scan <name>` (or `/swarm-scan`).

- **Project Slug (`<name>`)**: Use the lowercase slug passed by the user (e.g., `/swarm-scan brl` → `brl`, `/swarm-scan gmcts` → `gmcts`). If no slug argument is provided, default to **`brl`**.
- **Read-Only Code Rule**: Throughout all four stages, **never edit application source code, configs, or tests**. Only create/update living documentation under `docs/working/` and Antigravity skill files under `.agents/skills/`.
- **Swarm Authorization**: This skill explicitly instructs you to call Antigravity's `swarm` tool to coordinate parallel workers in Stage 2 (and embeds `swarm` instructions into `/swarm-<name>` generated in Stage 4). Note also that the host shell on Windows is PowerShell 5.1 (avoid bash `&&`/`||` syntax in `run_command`; use `;` and PowerShell cmdlets).

Execute the following **four stages strictly in order**.

---

## Stage 1 — Top-Down Workbranch Tree Scan & Architecture Hypothesis

1. **Walk the repository tree top-to-bottom** meaningfully:
   - Ignore generated, cached, virtual-env, and output directories: `.git/`, `.venv/`, `.pytest_cache/`, `__pycache__/`, `*.egg-info/`, `outputs/`, `videos/`, `tmp/`, `bckps/`, `dist/`, `build/`, `target/`, `out/`, `node_modules/`, and large binary/checkpoint blobs.
   - Inspect top-level manifests (`pyproject.toml`, `requirements.txt`), configs (`config/`), README and design docs (`README.md`, `task.md`, `needle.md`, `paper/`), top-level scripts (`serve_charts.py`, `spider_viewer.py`), test layout (`tests/`), and every package/module directory (`brl_core/`, `la_mcts/`, `ant_morph_env/`, `dog_morph_env/`, `humanoid_morph_env/`, `experiments/`, etc.).
2. **Infer**:
   - Primary language(s), ML/simulation frameworks (PyTorch, Gymnasium, MuJoCo, Optuna, CMA-ES, SciPy), runtime targets, and Python environment/package setup (e.g., `.venv\Scripts\python.exe`, `.venv\Scripts\pytest.exe`).
   - Entry points (training runners, ablation/experiment scripts, visualization viewers/servers, core libraries, MuJoCo XML assets).
   - Test & verification commands (targeted fast inner-loop `pytest` commands per module vs. full test suite).
   - Hard project invariants (e.g., 100% raw benchmark rewards without reward shaping where required, morphological zero-shot invariance / limb-token kinematics contracts, differentiable bounded knapsack constraints, seed/determinism rules, MuJoCo XML asset boundaries).
   - **Shared hotspots** — files touched across multiple phases that must be serialized during parallel swarm runs (e.g., `docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, `requirements.txt`, shared `config/*.yaml` files, central registries).
   - Cohesive architectural subparts/phases. Start numbering at **Phase 0** if there is a clear foundation/config/schemas/contracts layer; otherwise start at **Phase 1**.
3. **Create `docs/working/overview.md`** containing:
   - System purpose & inferred hard global invariants.
   - High-level Mermaid architecture diagram (`flowchart TB` or `flowchart LR`; quote all node labels containing parentheses/brackets/special characters).
   - Hypothesized **Phase Index & Dependency Map** table:
     `Phase | Doc | Owned Paths | Responsibility | Read Also`
   - Identified shared hotspots and build/verification rules (including Windows PowerShell test invocations).
4. **Create skeleton placeholder files `docs/working/phase<N>.md`** for each hypothesized phase (headings only; Stage 2 workers will populate them).

---

## Stage 2 — Parallel Swarm Scans of Every Subpart

1. **Initialize the Swarm**:
   - Call `swarm(action="title", title="Swarm Scan (<name>)")`.
   - Launch **one parallel swarm worker per hypothesized phase** using `swarm(action="add", name="p<N>-scan", workspace="inherit", brief=...)` (keep worker names lowercase, `<= 24` chars, matching `[a-z0-9-_]+`).
2. **Worker Assignment & Guardrails** (include all of these explicitly in each worker's `brief`):
   - **Strict Read-Only on App Code**: The worker must **not** modify any source code, config, or test files.
   - **Deep Scan**: Inspect every relevant file in its assigned directories/files — public classes/functions, tensor shapes & contracts, configs, MuJoCo assets, state machines, entry points, tests, edge cases, TODOs, and pitfalls.
   - **Write Owned Living Doc**: Populate **only** its assigned `docs/working/phase<N>.md` using these exact 8 sections:
     1. `Scope & Owned Files / Packages`
     2. `Core Types, Interfaces & Contracts`
     3. `Current Architecture & Data Flow`
     4. `Configuration & Asset Dependencies`
     5. `Cross-Phase Dependencies` (Upstream / Downstream)
     6. `Invariants, Edge Cases & Gotchas`
     7. `Verification Commands`
     8. `Current Limitations / Manual Steps`
   - **No Concurrent Edits to `overview.md`**: Do **not** edit `docs/working/overview.md`. Instead, reply on the swarm board mentioning `@coordinator` with a structured list of **Proposed `overview.md` Updates** (corrected file ownership boundaries, newly discovered cross-phase dependencies, global invariants, exact `pytest` verification commands, or misclassified files).
3. **Wait Reactively**:
   - End your turn after spawning all scan workers so the reactive wakeup system notifies you as workers finish (never busy-poll).
   - Once every worker has written its `docs/working/phase<N>.md` and reported back, clean up all scan workers via `swarm(action="kill", name="p<N>-scan")`.

---

## Stage 3 — Consolidate Shared Docs & Create `docs/working/phase-overview.md`

1. **Merge into `docs/working/overview.md`** in a single sequential pass:
   - Reconcile any misclassified files/packages, update the Mermaid architecture diagram, refine the **Phase Index & Dependency Map** table, update shared hotspots, and record verified fast vs. full test commands.
2. **Create `docs/working/phase-overview.md`** — a concise, scannable quick-reference guide:

   ```markdown
   # Phase Command Overview

   Quick reference for choosing the right `/phase-<N>` command. For deep architecture details, see [overview.md](./overview.md).

   | Command | Area / Scope | Use When You Want To… |
   | :--- | :--- | :--- |
   | `/phase-0` | Foundation / Config / Contracts | Change shared schemas, configs, build metadata, or repo-wide contracts |
   | `/phase-1` | <Subpart 1> | <One-line summary> |
   | `/phase-2` | <Subpart 2> | <One-line summary> |
   ```
3. **Rebalance if Needed**: If scanning revealed any phase is overly broad or trivial, split or merge cleanly so `docs/working/overview.md`, `docs/working/phase-overview.md`, and all `docs/working/phase<N>.md` files remain 100% synchronized.

---

## Stage 4 — Generate All Workflow Commands

Only **after** Stages 1–3 are complete and `docs/working/{overview,phase-overview,phase*}.md` are finalized, generate the following Antigravity skills at `.agents/skills/<cmd>/SKILL.md` (each with valid YAML frontmatter `name` and `description` plus tailored instructions for this repository):

1. **`.agents/skills/phase-<N>/SKILL.md`** for every discovered phase (`N = 0, 1, ...` or `1, 2, ...`).
2. **`.agents/skills/phase-<N>-boost/SKILL.md`** for every discovered phase.
3. **`.agents/skills/<name>/SKILL.md`** (smart phase router).
4. **`.agents/skills/swarm-<name>/SKILL.md`** (batch parallel swarm runner over `@<file>`).

### Parallel-Safety Guardrails to Bake Into Generated Skills
- **Environment & Shell**: Commands run on Windows PowerShell 5.1 using the repository virtual environment (`.venv\Scripts\python.exe`, `.venv\Scripts\pytest.exe`) if present; never assume POSIX bash `&&` or `flock`.
- **Test Serialization & Cache Safety**: Avoid concurrent heavy MuJoCo/PyTorch full-suite runs or conflicting editable installs; workers run targeted fast `pytest` files for their owned phase, while the coordinator runs the full integration `pytest` gate once after sequential landing.
- **Single-Integrator Rule for Shared Hotspots**: Parallel workers may update their owned `docs/working/phase<N>.md`, but must **never** directly edit shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, shared central configs); those are deferred to the coordinator's single sequential integration pass.
- **Living Docs Only**: Keep `docs/working/` strictly as current architectural truth (store historical notes or experiment logs elsewhere, e.g., `docs/walkthroughs/`).
- **Scoped Formatting**: Format/lint only modified files rather than reformatting the entire repository.

### Required Templates for Stage 4 Skill Generation

#### A. `/phase-<N>` (`.agents/skills/phase-<N>/SKILL.md`)
Tailor each `/phase-<N>` skill with its specific phase title, owned paths, and fast verification command from `docs/working/phase<N>.md`, enforcing these 6 mandatory steps for `<task>`:
1. **Read Current Architecture**: Read `docs/working/overview.md` and `docs/working/phase<N>.md`. Check the dependency map in `overview.md` and read any affected sibling `docs/working/phaseY.md` files before planning.
2. **Plan & Wait for Approval (Mandatory Planning Mode)**:
   - Do **not** edit project files or run modifying commands yet.
   - Output a structured **Implementation Plan** covering: scope, sibling `phaseY.md` files read (and why), exact files/contracts/tensor shapes to change, verification commands, doc updates, and any open decisions with **(Recommended)** options clearly marked.
   - Stop and wait for explicit approval before implementing (in CLI/editor mode, ask the user to reply to approve; when invoked inside `/swarm-<name>`, pause for the parent swarm worker's auto-approval review).
3. **Implement Approved Changes**: Apply only approved changes strictly within scope, obeying all invariants in `docs/working/overview.md` (and `AGENTS.md` / `GEMINI.md` if present).
4. **Verify**: Run the phase's fast verification `pytest` command(s) (plus full suite if shared contracts changed, unless running inside a parallel swarm worker where full-suite verification is deferred to the coordinator).
5. **Update Living Docs**: Update `docs/working/phase<N>.md` (and affected sibling `phaseY.md` if standalone; defer shared hotspots if running inside `/swarm-<name>`). Update `docs/working/overview.md` (and `phase-overview.md` if scope changed) whenever cross-phase contracts, invariants, or dependencies change.
6. **Summarize**: Concise summary with clickable file links, verification results, updated living docs, and any manual follow-ups.

#### B. `/phase-<N>-boost` (`.agents/skills/phase-<N>-boost/SKILL.md`)
Same ownership and mandatory planning gate as `/phase-<N>`, plus high-rigor deep analysis:
1. **Deep Multi-Angle Analysis** (before planning): Read `docs/working/overview.md`, `docs/working/phase<N>.md`, **all** upstream and downstream sibling `docs/working/phaseY.md` files, and full call paths/tests touching the target code. Explicitly inspect numerical stability, tensor shape/device invariants, gradient/knapsack edge cases, morphology variation (e.g., 3/4/6-leg zero-shot invariants), determinism/seeding, backward compatibility, and performance impacts.
2. **Plan & Wait for Approval**: Include an **Alternatives Considered & Risks** section alongside the standard Implementation Plan, with **(Recommended)** options clearly marked. Wait for explicit approval.
3. **Implement with Defensive Coverage**: Add focused unit/regression tests covering both happy paths and discovered edge/failure cases.
4. **Independent Self-Review & Verification Pass**: Spawn a read-only `research` subagent via `invoke_subagent` (or critically review the full `git diff`) to check for missed edge cases, contract drift, scope creep, and broken invariants. Run the phase verification commands **and** affected downstream tests (plus full suite if standalone and shared contracts changed).
5. **Update Living Docs & Summarize**: Same as `/phase-<N>`, plus document verified edge cases and any residual risks.

#### C. `/<name>` (`.agents/skills/<name>/SKILL.md` — Smart Phase Router)
Invoked as `/<name> <instruction>` (no `/phase-x` prefix):
1. Read `docs/working/phase-overview.md` (and `docs/working/overview.md` if ownership isn't immediately obvious).
2. Map `<instruction>` to the single best-matching `/phase-<N>` skill (or `/phase-<N>-boost` for deep, risky, or cross-cutting work):
   - If genuinely ambiguous across unrelated phases, ask the user briefly which phase to target before spawning a subagent.
   - If the work spans two phases sequentially (e.g., shared contract in Phase 0 then consumer in Phase 2), state the ordered sequence and begin with the upstream phase.
3. Spawn a **fresh-context subagent** via `invoke_subagent(TypeName="self", Role="Phase <N> Planner", Prompt=...)` instructed to load `.agents/skills/phase-<N>/SKILL.md` (or `phase-<N>-boost`) and execute **Steps 1–2 (Read & Plan only, stop for approval)** on `<instruction>`.
4. Return the subagent's plan cleanly to the user, preserving its `conversationId` so that once the user approves (or requests adjustments), you forward approval via `send_message` to that subagent to complete Steps 3–6.

#### D. `/swarm-<name>` (`.agents/skills/swarm-<name>/SKILL.md` — Batch Parallel Swarm Runner)
Invoked as `/swarm-<name> @<path-to-task-file>`. Must explicitly authorize calling Antigravity's `swarm` tool.
- **Input File Format**: Each non-blank, non-comment (`#...`) line is one independent task:
  - `/phase-<N> <instruction>` → route to `.agents/skills/phase-<N>/SKILL.md`
  - `/phase-<N>-boost <instruction>` → route to `.agents/skills/phase-<N>-boost/SKILL.md`
  - `<instruction>` (unprefixed) → treat as `/<name> <instruction>`: resolve matching `/phase-<N>` (or `-boost`) via `docs/working/phase-overview.md` and `docs/working/overview.md`.
- **Coordinator Workflow**:
  1. **Parse & Validate**: Read the `@<file>` task list preserving 1-based line numbers. Classify each task line. Record starting `git status --short` and `git rev-parse HEAD`.
  2. **Resolve Unprefixed Lines**: Read `docs/working/phase-overview.md` (and `overview.md` if needed) to map unprefixed lines to `/phase-<N>` (or `-boost`). If any line is genuinely ambiguous across unrelated phases, ask the user before spawning that worker.
  3. **Spawn Parallel Isolated Workers**: Call `swarm(action="title", title="Swarm Batch (<name>)")`, then for each task spawn one worker via `swarm(action="add", name="t<lineNum>-p<phaseNum>", workspace="share", brief=...)` (giving each worker an isolated working copy of the repo).
  4. **Two-Tier Worker Protocol (Worker → Fresh Phase Subagent)**:
     - Inside its `workspace: "share"` workspace, the worker spawns a fresh-context subagent via `invoke_subagent(TypeName="self", Workspace="inherit", ...)` running `/phase-<N> <instruction>` (or `/phase-<N>-boost <instruction>`).
     - **Planning Gate**: The subagent reads living docs, produces its structured Implementation Plan with **(Recommended)** options marked, edits **no** files yet, and returns the plan to the worker.
     - **Auto-Approval Gate**: The worker checks the plan against `<instruction>`, `docs/working/overview.md` invariants, and sibling phase contracts:
       - *No hard blockers*: Worker messages the subagent via `send_message` approving the plan with all **(Recommended)** options, instructing it to implement, run targeted fast `pytest` verification, and update **only** its owned `docs/working/phase<N>.md` (deferring shared hotspots).
       - *Hard blocker* (missing credentials/keys, destructive deletion outside scope, or unavoidable invariant violation): Do **not** approve; post `@coordinator` with the blocker details and wait.
     - **Hotspot Deferral & Commit/Report**: Workers must **not** edit `docs/working/overview.md`, `docs/working/phase-overview.md`, or other shared hotspots; list required edits under **Deferred Shared-Hotspot Updates**. The worker checks `git status --short` and `git diff --stat`, commits its clean isolated branch/worktree state locally (never pushing to remote), and posts a concise completion report (`Workspace path / branch / commit`, `Plan Decision`, `Key Files`, `Verification`, `Deferred Shared-Hotspot Updates`) to `@coordinator`.
  5. **Sequential Integration & Full Verification (Coordinator)**:
     - Wait reactively for all workers to report completion.
     - For each completed worker sequentially: inspect and land/merge its isolated workspace commits/changes into the main workspace (`git merge` / `git cherry-pick` / patch integration), resolving any conflicts carefully, **before** calling `swarm(action="kill", name=...)` (since `kill` deletes the worker's `share` workspace).
     - Apply all **Deferred Shared-Hotspot Updates** (`docs/working/overview.md`, `docs/working/phase-overview.md`, etc.) in a single sequential pass.
     - Run the **full** repository test/verification suite (`.venv\Scripts\pytest.exe`).
     - Report a final summary table:
       `Line | Phase / Route | Task | Status | Plan Decision | Key Files | Verification`

---

## Final Output of `/swarm-scan <name>`

Once all four stages complete, present a concise summary containing:
1. The discovered **Phase Table** (`Phase | Command | Owned Scope | Responsibility`).
2. Clickable links to `docs/working/overview.md`, `docs/working/phase-overview.md`, and each `docs/working/phase<N>.md`.
3. Clickable links to all generated skill files under `.agents/skills/` (`/phase-<N>`, `/phase-<N>-boost`, `/<name>`, `/swarm-<name>`).

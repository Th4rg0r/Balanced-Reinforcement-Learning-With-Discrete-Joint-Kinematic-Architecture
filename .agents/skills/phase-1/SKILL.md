---
name: phase-1
description: Plan and implement changes in Phase 1 (BRL Core: brl_core/, tests/test_knapsack.py, tests/test_perception_brl.py).
---

# `/phase-1 <task>` — Balanced Reinforcement Learning (BRL) Core

- **Phase**: Phase 1
- **Owned Paths**: `brl_core/`, `tests/test_knapsack.py`, `tests/test_perception_brl.py`
- **Living Docs**: `docs/working/overview.md`, `docs/working/phase1.md`
- **Fast Verification (Windows PowerShell 5.1)**:
  ```powershell
  .\.venv\Scripts\pytest.exe tests/test_knapsack.py tests/test_perception_brl.py -v --tb=short
  ```
  (Ultra-fast knapsack gradcheck: `.\.venv\Scripts\pytest.exe tests/test_knapsack.py -v`)

## Parallel-Safety Guardrails
- **Shell & Env**: Windows PowerShell 5.1 with `.venv\Scripts\python.exe` and `.venv\Scripts\pytest.exe`. Do not assume bash `&&`/`||`.
- **Single-Integrator Rule**: Parallel workers may update `docs/working/phase1.md`, but must **never** edit shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, `requirements.txt`, `config/default_config.yaml`, `config/__init__.py`). Defer those to the coordinator.
- **Test Serialization**: Run only Phase 1 targeted `pytest` files inside swarm workers; defer full-suite runs to the coordinator.
- **Living Docs Only**: Keep `docs/working/` strictly as current architectural truth. Format/lint only modified files.

## Mandatory 6-Step Workflow

1. **Read Current Architecture**: Read `docs/working/overview.md` and `docs/working/phase1.md`. Check dependencies and read affected sibling `docs/working/phaseY.md` files (upstream: Phase 0; downstream: Phases 2, 3, 4).
2. **Plan & Wait for Approval (Mandatory Planning Mode)**:
   - Do **not** edit project files or run modifying commands yet.
   - Output a structured **Implementation Plan** covering: scope, sibling `phaseY.md` files read (and why), exact files/contracts/tensor shapes to change, verification commands, doc updates, and open decisions with **(Recommended)** options clearly marked.
   - Stop and wait for explicit approval before implementing (ask the user to reply in CLI/editor mode; pause for parent worker auto-approval inside `/swarm-brl`).
3. **Implement Approved Changes**: Apply only approved changes strictly within scope, obeying all invariants in `docs/working/overview.md` (18D perception slicing `t_in[:18]`, bounded knapsack projection `[0, param_max]` & `budget_max`, 18↔20 checkpoint compatibility).
4. **Verify**: Run the Phase 1 verification command(s) above (plus full suite if standalone and shared contracts changed).
5. **Update Living Docs**: Update `docs/working/phase1.md` (defer `overview.md` / `phase-overview.md` inside `/swarm-brl`). Update `overview.md` whenever cross-phase contracts, invariants, or dependencies change when standalone.
6. **Summarize**: Concise summary with clickable `file://` links, verification results, updated living docs, and any manual follow-ups.

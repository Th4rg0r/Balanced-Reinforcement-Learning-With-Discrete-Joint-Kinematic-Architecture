---
name: phase-2
description: Plan and implement changes in Phase 2 (LA-MCTS & Universal Limb-Geometry Networks: la_mcts/, tests/test_la_mcts.py, tests/test_morphological_limb_head.py).
---

# `/phase-2 <task>` — LA-MCTS & Universal Limb-Geometry Networks

- **Phase**: Phase 2
- **Owned Paths**: `la_mcts/`, `tests/test_la_mcts.py`, `tests/test_morphological_limb_head.py`
- **Living Docs**: `docs/working/overview.md`, `docs/working/phase2.md`
- **Fast Verification (Windows PowerShell 5.1)**:
  ```powershell
  .\.venv\Scripts\pytest.exe tests/test_la_mcts.py tests/test_morphological_limb_head.py -q
  ```

## Parallel-Safety Guardrails
- **Shell & Env**: Windows PowerShell 5.1 with `.venv\Scripts\python.exe` and `.venv\Scripts\pytest.exe`. Do not assume bash `&&`/`||`.
- **Single-Integrator Rule**: Parallel workers may update `docs/working/phase2.md`, but must **never** edit shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, `requirements.txt`, `config/default_config.yaml`, `config/__init__.py`).
- **Test Serialization**: Run only Phase 2 targeted `pytest` files inside swarm workers; defer heavy full-suite PyTorch/MuJoCo runs to the coordinator.
- **Living Docs Only**: Keep `docs/working/` strictly as current architectural truth. Format/lint only modified files.

## Mandatory 6-Step Workflow

1. **Read Current Architecture**: Read `docs/working/overview.md` and `docs/working/phase2.md`. Check dependencies and read affected sibling `docs/working/phaseY.md` files (upstream: Phases 0, 1; downstream: Phases 4, 5).
2. **Plan & Wait for Approval (Mandatory Planning Mode)**:
   - Do **not** edit project files or run modifying commands yet.
   - Output a structured **Implementation Plan** covering: scope, sibling `phaseY.md` files read (and why), exact files/contracts/tensor shapes to change, verification commands, doc updates, and open decisions with **(Recommended)** options clearly marked.
   - Stop and wait for explicit approval before implementing (ask the user to reply in CLI/editor mode; pause for parent worker auto-approval inside `/swarm-brl`).
3. **Implement Approved Changes**: Apply only approved changes strictly within scope, obeying all invariants in `docs/working/overview.md` (row-wise `min_max_normalize` to `[0, 1]^d`, `z_state`-only dynamics transitions, clean Critic root without `Point A` noise, morphology-invariant 27D limb tokens, checkpoint zero-padding compatibility).
4. **Verify**: Run the Phase 2 verification command(s) above (plus full suite if standalone and shared contracts changed).
5. **Update Living Docs**: Update `docs/working/phase2.md` (defer `overview.md` / `phase-overview.md` inside `/swarm-brl`). Update `overview.md` whenever cross-phase contracts, invariants, or dependencies change when standalone.
6. **Summarize**: Concise summary with clickable `file://` links, verification results, updated living docs, and any manual follow-ups.

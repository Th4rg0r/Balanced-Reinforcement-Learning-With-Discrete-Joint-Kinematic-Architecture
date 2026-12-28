---
name: phase-3
description: Plan and implement changes in Phase 3 (Morphological MuJoCo Environments: ant_morph_env/, dog_morph_env/, humanoid_morph_env/, and wrapper tests).
---

# `/phase-3 <task>` — Morphological MuJoCo Environments

- **Phase**: Phase 3
- **Owned Paths**: `ant_morph_env/`, `dog_morph_env/` (including `assets/unitree_go1.xml`), `humanoid_morph_env/`, `tests/test_ant_wrapper.py`, `tests/test_dog_wrapper.py`, `tests/test_humanoid_wrapper.py`
- **Living Docs**: `docs/working/overview.md`, `docs/working/phase3.md`
- **Fast Verification (Windows PowerShell 5.1)**:
  ```powershell
  .\.venv\Scripts\pytest.exe tests/test_ant_wrapper.py tests/test_dog_wrapper.py tests/test_humanoid_wrapper.py
  ```

## Parallel-Safety Guardrails
- **Shell & Env**: Windows PowerShell 5.1 with `.venv\Scripts\python.exe` and `.venv\Scripts\pytest.exe`. Do not assume bash `&&`/`||`.
- **Single-Integrator Rule**: Parallel workers may update `docs/working/phase3.md`, but must **never** edit shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, `requirements.txt`, `config/default_config.yaml`, `config/__init__.py`).
- **Test Serialization**: Run only Phase 3 targeted `pytest` files inside swarm workers; defer full-suite MuJoCo runs to the coordinator.
- **Living Docs Only**: Keep `docs/working/` strictly as current architectural truth. Format/lint only modified files.

## Mandatory 6-Step Workflow

1. **Read Current Architecture**: Read `docs/working/overview.md` and `docs/working/phase3.md`. Check dependencies and read affected sibling `docs/working/phaseY.md` files (upstream: Phase 1; config dataclasses in Phase 0; downstream: Phases 4, 5).
2. **Plan & Wait for Approval (Mandatory Planning Mode)**:
   - Do **not** edit project files or run modifying commands yet.
   - Output a structured **Implementation Plan** covering: scope, sibling `phaseY.md` files read (and why), exact files/contracts/XML assets/tensor shapes to change, verification commands, doc updates, and open decisions with **(Recommended)** options clearly marked.
   - Stop and wait for explicit approval before implementing (ask the user to reply in CLI/editor mode; pause for parent worker auto-approval inside `/swarm-brl`).
3. **Implement Approved Changes**: Apply only approved changes strictly within scope, obeying all invariants in `docs/working/overview.md` (raw benchmark reward modes, 27D `get_limb_kinematics()` contract, Ant non-mirrored limb-local joint axes & `actuator_gear[:, 0]` scaling, Humanoid all-geom friction scaling, valid MuJoCo XML assets).
4. **Verify**: Run the Phase 3 verification command(s) above (plus full suite if standalone and shared contracts changed).
5. **Update Living Docs**: Update `docs/working/phase3.md` (defer `overview.md` / `phase-overview.md` inside `/swarm-brl`). Update `overview.md` whenever cross-phase contracts, invariants, or dependencies change when standalone.
6. **Summarize**: Concise summary with clickable `file://` links, verification results, updated living docs, and any manual follow-ups.

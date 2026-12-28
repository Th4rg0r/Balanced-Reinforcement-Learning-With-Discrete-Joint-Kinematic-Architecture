---
name: phase-3-boost
description: High-rigor deep analysis, planning, implementation, and independent review for Phase 3 (Morphological MuJoCo Environments: ant/dog/humanoid_morph_env/).
---

# `/phase-3-boost <task>` — High-Rigor Phase 3 Workflow

Same scope, parallel-safety guardrails, and approval gate as `/phase-3` (`ant_morph_env/`, `dog_morph_env/`, `humanoid_morph_env/`, `tests/test_ant_wrapper.py`, `tests/test_dog_wrapper.py`, `tests/test_humanoid_wrapper.py`), plus deep multi-angle analysis and independent review.

- **Living Docs**: `docs/working/overview.md`, `docs/working/phase3.md`
- **Fast Verification (Windows PowerShell 5.1)**:
  ```powershell
  .\.venv\Scripts\pytest.exe tests/test_ant_wrapper.py tests/test_dog_wrapper.py tests/test_humanoid_wrapper.py
  ```

## Parallel-Safety Guardrails
- Windows PowerShell 5.1 with `.venv\Scripts\python.exe` / `.venv\Scripts\pytest.exe` (no bash `&&`/`||`).
- **Single-Integrator Rule**: Inside `/swarm-brl`, update only `docs/working/phase3.md`; defer shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, `requirements.txt`, `config/default_config.yaml`, `config/__init__.py`).
- Avoid concurrent heavy MuJoCo full-suite runs; format/lint only modified files; keep `docs/working/` strictly as current architectural truth.

## High-Rigor 5-Step Workflow

1. **Deep Multi-Angle Analysis** (before planning): Read `docs/working/overview.md`, `docs/working/phase3.md`, **all** upstream/downstream sibling docs (`phase0.md`, `phase1.md`, `phase4.md`, `phase5.md`), and full call paths/tests touching the target code/XML assets. Explicitly inspect: MuJoCo XML validity (`degree` vs `radian` conventions, mass/inertia/joint ranges, `mj_setConst`), non-mirrored limb-local joint axes, `actuator_gear[:, 0]` scaling, Humanoid all-geom friction scaling, 27D `get_limb_kinematics()` parity (incl. zeroed cols & `joint_ranges_rad`), 5-/6-leg canonical obs truncation, raw vs shaped reward modes, determinism/seeding, and backward compatibility.
2. **Plan & Wait for Approval**: Output the standard Implementation Plan **plus** an **Alternatives Considered & Risks** section, with **(Recommended)** options clearly marked. Do not edit files until explicitly approved (ask user in CLI/editor mode; pause for parent worker auto-approval inside `/swarm-brl`).
3. **Implement with Defensive Coverage**: Apply only approved changes and add focused unit/regression tests covering happy paths and discovered edge/failure cases.
4. **Independent Self-Review & Verification Pass**: Spawn a read-only `research` subagent via `invoke_subagent` (or critically review the full `git diff`) to check for missed edge cases, contract drift, scope creep, and broken invariants. Run Phase 3 verification commands **and** affected downstream tests (plus full `.venv\Scripts\pytest.exe` if standalone and shared contracts changed).
5. **Update Living Docs & Summarize**: Update `docs/working/phase3.md` (defer shared hotspots inside `/swarm-brl`), documenting verified edge cases and residual risks, with clickable `file://` links.

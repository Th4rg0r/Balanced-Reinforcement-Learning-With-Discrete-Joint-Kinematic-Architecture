---
name: phase-2-boost
description: High-rigor deep analysis, planning, implementation, and independent review for Phase 2 (LA-MCTS & Universal Limb-Geometry Networks: la_mcts/).
---

# `/phase-2-boost <task>` — High-Rigor Phase 2 Workflow

Same scope, parallel-safety guardrails, and approval gate as `/phase-2` (`la_mcts/`, `tests/test_la_mcts.py`, `tests/test_morphological_limb_head.py`), plus deep multi-angle analysis and independent review.

- **Living Docs**: `docs/working/overview.md`, `docs/working/phase2.md`
- **Fast Verification (Windows PowerShell 5.1)**:
  ```powershell
  .\.venv\Scripts\pytest.exe tests/test_la_mcts.py tests/test_morphological_limb_head.py -q
  ```

## Parallel-Safety Guardrails
- Windows PowerShell 5.1 with `.venv\Scripts\python.exe` / `.venv\Scripts\pytest.exe` (no bash `&&`/`||`).
- **Single-Integrator Rule**: Inside `/swarm-brl`, update only `docs/working/phase2.md`; defer shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, `requirements.txt`, `config/default_config.yaml`, `config/__init__.py`).
- Avoid concurrent heavy PyTorch/MuJoCo full-suite runs; format/lint only modified files; keep `docs/working/` strictly as current architectural truth.

## High-Rigor 5-Step Workflow

1. **Deep Multi-Angle Analysis** (before planning): Read `docs/working/overview.md`, `docs/working/phase2.md`, **all** upstream/downstream sibling docs (`phase0.md`, `phase1.md`, `phase4.md`, `phase5.md`), and full call paths/tests touching the target code. Explicitly inspect: numerical stability (symlog/symexp, entropy floors, log-std bounds), tensor shape/device invariants, `min_max_normalize` to `[0, 1]^d`, `z_state` vs `z_cum_state` semantics, clean Critic root without `Point A` noise, morphology variation (3/4/6-leg zero-shot invariance, 27D limb tokens, `hinge_ready_mask` / servo confidence gating), replay tiling & checkpoint zero-padding compatibility, determinism/seeding, and GPU/CPU performance.
2. **Plan & Wait for Approval**: Output the standard Implementation Plan **plus** an **Alternatives Considered & Risks** section, with **(Recommended)** options clearly marked. Do not edit files until explicitly approved (ask user in CLI/editor mode; pause for parent worker auto-approval inside `/swarm-brl`).
3. **Implement with Defensive Coverage**: Apply only approved changes and add focused unit/regression tests covering happy paths and discovered edge/failure cases.
4. **Independent Self-Review & Verification Pass**: Spawn a read-only `research` subagent via `invoke_subagent` (or critically review the full `git diff`) to check for missed edge cases, contract drift, scope creep, and broken invariants. Run Phase 2 verification commands **and** affected downstream tests (plus full `.venv\Scripts\pytest.exe` if standalone and shared contracts changed).
5. **Update Living Docs & Summarize**: Update `docs/working/phase2.md` (defer shared hotspots inside `/swarm-brl`), documenting verified edge cases and residual risks, with clickable `file://` links.

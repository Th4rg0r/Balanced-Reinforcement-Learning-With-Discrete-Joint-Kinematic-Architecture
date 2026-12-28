---
name: phase-1-boost
description: High-rigor deep analysis, planning, implementation, and independent review for Phase 1 (BRL Core: brl_core/).
---

# `/phase-1-boost <task>` — High-Rigor Phase 1 Workflow

Same scope, parallel-safety guardrails, and approval gate as `/phase-1` (`brl_core/`, `tests/test_knapsack.py`, `tests/test_perception_brl.py`), plus deep multi-angle analysis and independent review.

- **Living Docs**: `docs/working/overview.md`, `docs/working/phase1.md`
- **Fast Verification (Windows PowerShell 5.1)**:
  ```powershell
  .\.venv\Scripts\pytest.exe tests/test_knapsack.py tests/test_perception_brl.py -v --tb=short
  ```

## Parallel-Safety Guardrails
- Windows PowerShell 5.1 with `.venv\Scripts\python.exe` / `.venv\Scripts\pytest.exe` (no bash `&&`/`||`).
- **Single-Integrator Rule**: Inside `/swarm-brl`, update only `docs/working/phase1.md`; defer shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, `requirements.txt`, `config/default_config.yaml`, `config/__init__.py`).
- Avoid concurrent full-suite `pytest` runs; format/lint only modified files; keep `docs/working/` strictly as current architectural truth.

## High-Rigor 5-Step Workflow

1. **Deep Multi-Angle Analysis** (before planning): Read `docs/working/overview.md`, `docs/working/phase1.md`, **all** upstream/downstream sibling docs (`phase0.md`, `phase2.md`, `phase3.md`, `phase4.md`), and full call paths/tests touching the target code. Explicitly inspect: numerical stability, `DifferentiableKnapsackProjection` forward/backward analytical gradients (`w_raw`, `costs`, `budget`, `limits`), bounded constraints `[0, param_max]` / `budget_max`, 18D perception slicing vs 20D Ant tweak vectors, `18↔20` checkpoint compatibility, `WinEvaluator` / warmup gating edge cases, determinism/seeding, and performance impacts.
2. **Plan & Wait for Approval**: Output the standard Implementation Plan **plus** an **Alternatives Considered & Risks** section, with **(Recommended)** options clearly marked. Do not edit files until explicitly approved (ask user in CLI/editor mode; pause for parent worker auto-approval inside `/swarm-brl`).
3. **Implement with Defensive Coverage**: Apply only approved changes and add focused unit/regression tests covering happy paths and discovered edge/failure cases.
4. **Independent Self-Review & Verification Pass**: Spawn a read-only `research` subagent via `invoke_subagent` (or critically review the full `git diff`) to check for missed edge cases, contract drift, scope creep, and broken invariants. Run Phase 1 verification commands **and** affected downstream tests (plus full `.venv\Scripts\pytest.exe` if standalone and shared contracts changed).
5. **Update Living Docs & Summarize**: Update `docs/working/phase1.md` (defer shared hotspots inside `/swarm-brl`), documenting verified edge cases and residual risks, with clickable `file://` links.

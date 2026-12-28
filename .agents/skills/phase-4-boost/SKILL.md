---
name: phase-4-boost
description: High-rigor deep analysis, planning, implementation, and independent review for Phase 4 (Training Runners, Arena Co-Training & HPO).
---

# `/phase-4-boost <task>` — High-Rigor Phase 4 Workflow

Same scope, parallel-safety guardrails, and approval gate as `/phase-4` (`experiments/__init__.py`, `experiments/train_*.py`, `experiments/backfill_jsonl_ts.py`, `experiments/hpo/`, `experiments/optimize_hyperparams.py`, `tests/test_end_to_end.py`, `tests/test_humanoid_dog_e2e.py`, `tests/test_hpo.py`), plus deep multi-angle analysis and independent review.

- **Living Docs**: `docs/working/overview.md`, `docs/working/phase4.md`
- **Fast Verification (Windows PowerShell 5.1)**:
  ```powershell
  .\.venv\Scripts\pytest.exe tests\test_end_to_end.py tests\test_humanoid_dog_e2e.py tests\test_hpo.py
  ```

## Parallel-Safety Guardrails
- Windows PowerShell 5.1 with `.venv\Scripts\python.exe` / `.venv\Scripts\pytest.exe` (no bash `&&`/`||`).
- **Single-Integrator Rule**: Inside `/swarm-brl`, update only `docs/working/phase4.md`; defer shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, `requirements.txt`, `config/default_config.yaml`, `config/__init__.py`).
- Avoid concurrent full-suite `pytest` runs; format/lint only modified files; keep `docs/working/` strictly as current architectural truth.

## High-Rigor 5-Step Workflow

1. **Deep Multi-Angle Analysis** (before planning): Read `docs/working/overview.md`, `docs/working/phase4.md`, **all** upstream/downstream sibling docs (`phase0.md`, `phase1.md`, `phase2.md`, `phase3.md`, `phase5.md`), and full call paths/tests touching the target code. Explicitly inspect: `resolve_ant_brl_config` usage, Arena Master→Disciple pairing & warmup tracking, Windows atomic file replacement & checkpoint compatibility (`load_compatible_*`), CLI flag parity across Ant/Dog/Humanoid runners, Ant-only HPO assumptions & Windows hardware detection, JSONL log schemas, determinism/seeding, and runtime/memory performance.
2. **Plan & Wait for Approval**: Output the standard Implementation Plan **plus** an **Alternatives Considered & Risks** section, with **(Recommended)** options clearly marked. Do not edit files until explicitly approved (ask user in CLI/editor mode; pause for parent worker auto-approval inside `/swarm-brl`).
3. **Implement with Defensive Coverage**: Apply only approved changes and add focused unit/regression tests covering happy paths and discovered edge/failure cases.
4. **Independent Self-Review & Verification Pass**: Spawn a read-only `research` subagent via `invoke_subagent` (or critically review the full `git diff`) to check for missed edge cases, contract drift, scope creep, and broken invariants. Run Phase 4 verification commands **and** affected downstream tests (plus full `.venv\Scripts\pytest.exe` if standalone and shared contracts changed).
5. **Update Living Docs & Summarize**: Update `docs/working/phase4.md` (defer shared hotspots inside `/swarm-brl`), documenting verified edge cases and residual risks, with clickable `file://` links.

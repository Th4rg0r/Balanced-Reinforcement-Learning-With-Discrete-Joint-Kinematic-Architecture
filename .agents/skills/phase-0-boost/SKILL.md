---
name: phase-0-boost
description: High-rigor deep analysis, planning, implementation, and independent review for Phase 0 (Configuration, Packaging & Foundation).
---

# `/phase-0-boost <task>` — High-Rigor Phase 0 Workflow

Same scope, parallel-safety guardrails, and approval gate as `/phase-0` (`config/`, `pyproject.toml`, `requirements.txt`, `README.md`, `LICENSE`, `task.md`, `needle.md`, `instructions.md`, `paper/`), plus deep cross-phase analysis and independent review.

- **Living Docs**: `docs/working/overview.md`, `docs/working/phase0.md`
- **Fast Verification (Windows PowerShell 5.1)**:
  ```powershell
  .\.venv\Scripts\python.exe -c "import warnings; from config import SystemConfig, load_config, config_to_dict, resolve_ant_brl_config; warnings.simplefilter('error'); d=config_to_dict(SystemConfig()); y=config_to_dict(load_config('config/default_config.yaml')); diffs=[(s,k,d[s][k],y[s][k]) for s in d for k in d[s] if d[s][k]!=y[s][k]]; assert not diffs, diffs; r=resolve_ant_brl_config(load_config('config/default_config.yaml')); assert r.brl.num_params==20 and r.la_mcts.context_dim==18; print('Phase 0 config check OK')"
  .\.venv\Scripts\pytest.exe tests/test_ant_wrapper.py -k "alias" -v; .\.venv\Scripts\pytest.exe tests/test_hpo.py -v
  ```

## Parallel-Safety Guardrails
- Windows PowerShell 5.1 with `.venv\Scripts\python.exe` / `.venv\Scripts\pytest.exe` (no bash `&&`/`||`).
- **Single-Integrator Rule**: Inside `/swarm-brl`, never edit shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, `requirements.txt`, `config/default_config.yaml`, `config/__init__.py`)—defer edits under **Deferred Shared-Hotspot Updates**.
- Avoid concurrent full-suite `pytest` runs; format/lint only modified files; keep `docs/working/` strictly as current architectural truth.

## High-Rigor 5-Step Workflow

1. **Deep Multi-Angle Analysis** (before planning): Read `docs/working/overview.md`, `docs/working/phase0.md`, **all** downstream sibling docs (`phase1.md`, `phase2.md`, `phase3.md`, `phase4.md`, `phase5.md`), and all call sites/tests touching the target keys or packaging metadata. Explicitly inspect: dataclass↔YAML parity, `resolve_ant_brl_config` (`18→20` vs `context_dim=18`), `_filter_known()` silent warnings, backward compatibility with saved checkpoints (`config_to_dict`/`config_from_dict`), deprecated aliases, determinism/seeding defaults, and `requirements.txt`↔`pyproject.toml` alignment.
2. **Plan & Wait for Approval**: Output the standard Implementation Plan **plus** an **Alternatives Considered & Risks** section, with **(Recommended)** options clearly marked. Do not edit files until explicitly approved (ask user in CLI/editor mode; pause for parent worker auto-approval inside `/swarm-brl`).
3. **Implement with Defensive Coverage**: Apply only approved changes and add focused unit/regression tests for happy paths and discovered edge/compatibility cases.
4. **Independent Self-Review & Verification Pass**: Spawn a read-only `research` subagent via `invoke_subagent` (or critically review the full `git diff`) to check for missed edge cases, contract drift, scope creep, and broken invariants. Run Phase 0 checks **and** affected downstream tests (plus full `.venv\Scripts\pytest.exe` if standalone and shared contracts changed).
5. **Update Living Docs & Summarize**: Update `docs/working/phase0.md` (and `overview.md`/`phase-overview.md` if standalone; defer inside `/swarm-brl`), documenting verified edge cases and residual risks, with clickable `file://` links.

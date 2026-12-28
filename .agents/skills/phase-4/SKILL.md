---
name: phase-4
description: Plan and implement changes in Phase 4 (Training Runners, Arena Co-Training & HPO: experiments/train_*.py, experiments/hpo/, optimize_hyperparams.py, backfill_jsonl_ts.py, e2e/hpo tests).
---

# `/phase-4 <task>` — Training Runners, Arena Co-Training & HPO

- **Phase**: Phase 4
- **Owned Paths**: `experiments/__init__.py`, `experiments/train_ant_brl.py`, `experiments/train_dog_brl.py`, `experiments/train_humanoid_brl.py`, `experiments/backfill_jsonl_ts.py`, `experiments/hpo/`, `experiments/optimize_hyperparams.py`, `tests/test_end_to_end.py`, `tests/test_humanoid_dog_e2e.py`, `tests/test_hpo.py`
- **Living Docs**: `docs/working/overview.md`, `docs/working/phase4.md`
- **Fast Verification (Windows PowerShell 5.1)**:
  ```powershell
  .\.venv\Scripts\pytest.exe tests\test_end_to_end.py tests\test_humanoid_dog_e2e.py tests\test_hpo.py
  ```
  (Faster subsets: `.\.venv\Scripts\pytest.exe tests\test_hpo.py -k "not smoke"` ; `.\.venv\Scripts\pytest.exe tests\test_end_to_end.py -k "arena_mode"`)

## Parallel-Safety Guardrails
- **Shell & Env**: Windows PowerShell 5.1 with `.venv\Scripts\python.exe` and `.venv\Scripts\pytest.exe`. Do not assume bash `&&`/`||`.
- **Single-Integrator Rule**: Parallel workers may update `docs/working/phase4.md`, but must **never** edit shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, `requirements.txt`, `config/default_config.yaml`, `config/__init__.py`).
- **Test Serialization**: Run only Phase 4 targeted `pytest` files inside swarm workers; defer full-suite runs to the coordinator.
- **Living Docs Only**: Keep `docs/working/` strictly as current architectural truth. Format/lint only modified files.

## Mandatory 6-Step Workflow

1. **Read Current Architecture**: Read `docs/working/overview.md` and `docs/working/phase4.md`. Check dependencies and read affected sibling `docs/working/phaseY.md` files (upstream: Phases 0, 1, 2, 3; downstream: Phase 5).
2. **Plan & Wait for Approval (Mandatory Planning Mode)**:
   - Do **not** edit project files or run modifying commands yet.
   - Output a structured **Implementation Plan** covering: scope, sibling `phaseY.md` files read (and why), exact files/CLI flags/checkpoint contracts to change, verification commands, doc updates, and open decisions with **(Recommended)** options clearly marked.
   - Stop and wait for explicit approval before implementing (ask the user to reply in CLI/editor mode; pause for parent worker auto-approval inside `/swarm-brl`).
3. **Implement Approved Changes**: Apply only approved changes strictly within scope, obeying all invariants in `docs/working/overview.md` (`resolve_ant_brl_config` for Ant, Arena mode precedence, Windows atomic checkpoint replace patterns, Ant-only HPO assumptions).
4. **Verify**: Run the Phase 4 verification command(s) above (plus full suite if standalone and shared contracts changed).
5. **Update Living Docs**: Update `docs/working/phase4.md` (defer `overview.md` / `phase-overview.md` inside `/swarm-brl`). Update `overview.md` whenever cross-phase contracts, invariants, or dependencies change when standalone.
6. **Summarize**: Concise summary with clickable `file://` links, verification results, updated living docs, and any manual follow-ups.

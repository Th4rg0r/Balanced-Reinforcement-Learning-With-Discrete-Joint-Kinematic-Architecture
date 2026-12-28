---
name: phase-0
description: Plan and implement changes in Phase 0 (Configuration, Packaging & Foundation: config/, pyproject.toml, requirements.txt, root docs).
---

# `/phase-0 <task>` — Configuration, Packaging & Foundation

- **Phase**: Phase 0
- **Owned Paths**: `config/`, `pyproject.toml`, `requirements.txt`, `README.md`, `LICENSE`, `task.md`, `needle.md`, `instructions.md`, `paper/`
- **Living Docs**: `docs/working/overview.md`, `docs/working/phase0.md`
- **Fast Verification (Windows PowerShell 5.1)**:
  ```powershell
  .\.venv\Scripts\python.exe -c "import warnings; from config import SystemConfig, load_config, config_to_dict, resolve_ant_brl_config; warnings.simplefilter('error'); d=config_to_dict(SystemConfig()); y=config_to_dict(load_config('config/default_config.yaml')); diffs=[(s,k,d[s][k],y[s][k]) for s in d for k in d[s] if d[s][k]!=y[s][k]]; assert not diffs, diffs; r=resolve_ant_brl_config(load_config('config/default_config.yaml')); assert r.brl.num_params==20 and r.la_mcts.context_dim==18; print('Phase 0 config check OK')"
  .\.venv\Scripts\pytest.exe tests/test_ant_wrapper.py -k "alias" -v; .\.venv\Scripts\pytest.exe tests/test_hpo.py -v
  ```

## Parallel-Safety Guardrails
- **Shell & Env**: Windows PowerShell 5.1 with `.venv\Scripts\python.exe` and `.venv\Scripts\pytest.exe`. Do not assume bash `&&`/`||`.
- **Shared Hotspots**: `pyproject.toml`, `requirements.txt`, `config/default_config.yaml`, `config/__init__.py`, `docs/working/overview.md`, and `docs/working/phase-overview.md` are shared hotspots. Inside `/swarm-brl`, do **not** edit shared hotspots directly—report required updates under **Deferred Shared-Hotspot Updates**.
- **Test Serialization**: Avoid concurrent full-suite `pytest` runs or conflicting editable installs inside swarm workers; run only targeted fast checks.
- **Living Docs Only**: Keep `docs/working/` as current architectural truth. Format/lint only modified files.

## Mandatory 6-Step Workflow

1. **Read Current Architecture**: Read `docs/working/overview.md` and `docs/working/phase0.md`. Check the dependency map in `overview.md` and read any affected sibling `docs/working/phaseY.md` files (Phases 1, 2, 4, 5 import `config/` directly) before planning.
2. **Plan & Wait for Approval (Mandatory Planning Mode)**:
   - Do **not** edit project files or run modifying commands yet.
   - Output a structured **Implementation Plan** covering: scope, sibling `phaseY.md` files read (and why), exact files/contracts/config keys to change, verification commands, doc updates, and any open decisions with **(Recommended)** options clearly marked.
   - Stop and wait for explicit approval before implementing (in CLI/editor mode, ask the user to reply to approve; inside `/swarm-brl`, pause for the parent swarm worker's auto-approval review).
3. **Implement Approved Changes**: Apply only approved changes strictly within scope, obeying all invariants in `docs/working/overview.md` (especially `brl.num_params` vs `la_mcts.context_dim` decoupling via `resolve_ant_brl_config`, dataclass↔YAML parity, and `_filter_known()` compatibility).
4. **Verify**: Run the Phase 0 verification commands above (plus full `.venv\Scripts\pytest.exe` if standalone and shared config contracts changed).
5. **Update Living Docs**: Update `docs/working/phase0.md` (and affected sibling `phaseY.md` if standalone; defer shared hotspots if running inside `/swarm-brl`). Update `docs/working/overview.md` (and `phase-overview.md` if scope changed) whenever cross-phase contracts, invariants, or dependencies change.
6. **Summarize**: Provide a concise summary with clickable `file://` links, verification results, updated living docs, and any manual follow-ups.

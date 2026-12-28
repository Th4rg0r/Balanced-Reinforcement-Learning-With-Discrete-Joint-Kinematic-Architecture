---
name: phase-6-boost
description: High-rigor multi-angle run observation, statistical evaluation, change-impact attribution, and independent review updating docs/working/phase6.md (strictly read-only on outputs/ and videos/ by default).
---

# `/phase-6-boost <task>` — High-Rigor Phase 6 Workflow

Same scope, read-only guardrails, and approval gate as `/phase-6` (`docs/working/phase6.md`, reading `outputs/`, `videos/`, `config/`, and git history), plus deep multi-angle statistical analysis, confounder auditing, and independent review.

- **Living Docs**: `docs/working/overview.md`, `docs/working/phase6.md`
- **Fast Verification (Windows PowerShell 5.1, read-only)**:
  ```powershell
  .\.venv\Scripts\python.exe -c "import json, pathlib; pjs=sorted(pathlib.Path('outputs').glob('*/checkpoints/seed_*/progress.json')); print(f'Found {len(pjs)} progress.json files'); [print(p.parent.parent.parent.name, p.parent.name, 'ep=', d.get('completed_episodes'), 'steps=', d.get('total_env_steps'), 'best=', round(d['best_composite_score'],1) if isinstance(d.get('best_composite_score'),(int,float)) else None) for p in pjs for d in [json.loads(p.read_text(encoding='utf-8'))]]"
  ```

## Parallel-Safety Guardrails
- Windows PowerShell 5.1 with `.venv\Scripts\python.exe` (no bash `&&`/`||`).
- **Strictly Read-Only on Run Artifacts**: Never modify, move, or delete anything in `outputs/` or `videos/`, and never disturb active training runs. Only invoke `experiments/plot_progress.py` if explicitly requested by the user.
- **Single-Integrator Rule**: Inside `/swarm-brl`, update only `docs/working/phase6.md`; defer shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`).
- Prefer JSON/JSONL/log/video-metadata reads over `torch.load(..., weights_only=False)`.

## High-Rigor 5-Step Workflow

1. **Deep Multi-Angle Analysis** (before planning): Read `docs/working/overview.md`, `docs/working/phase6.md`, and the `docs/working/phaseY.md` files for any subsystems changed between compared runs. Inspect:
   - **Cross-seed distribution**: min / Q1 / median / mean / Q3 / max and outlier seeds.
   - **Aligned comparisons**: matched `total_env_steps` AND matched `completed_episodes` windows (plus early-learning slope / sample efficiency).
   - **Config & code diff audit**: compare `git log` / `git diff` and (where safely available) checkpoint configs so reward-mode or hyperparameter shifts are never misattributed.
   - **Eval scenario breakdown**: per-scenario scores (`standard_ant`, `spider_longleg`, `hexapod_6leg`, `tripod_3leg`, `heavy_ice`, `harsh_random`, etc.) parsed from `seed_*.log` and `videos/<run>/*/*/*.json`.
   - **BRL / Arena dynamics**: `ema_win_rate`, `r_ref`, `budget`, `is_warmup` transition point, Arena Master→Disciple roles, and crash/restart events in `watch_and_restart*.log`.
   - **Compute efficiency**: `ep_duration` wall-clock time and env-steps/sec.
2. **Plan & Wait for Approval**: Output the standard Observation & Evaluation Plan **plus** a **Confounders, Hypotheses & Risks** section, with **(Recommended)** options clearly marked. Do not edit files until explicitly approved.
3. **Execute Read-Only Evaluation**: Run reproducible Python read-only analysis snippets (via `.venv\Scripts\python.exe`), capture exact numbers, and explicitly test alternative explanations for observed regressions or gains.
4. **Independent Review Pass**: Spawn a read-only `research` subagent via `invoke_subagent` (or critically double-check raw numbers vs. narrative claims) to verify arithmetic, step/episode alignment, missed confounders, and whether any verdict (`Improved` / `Neutral` / `Regressed` / `Inconclusive`) overclaims from small sample sizes or active/partial runs.
5. **Update Living Doc & Summarize**: Append findings to `docs/working/phase6.md` (run inventory, metric snapshot, detailed change-impact entry, anomalies, takeaways, and residual uncertainty), with clickable `file://` links.

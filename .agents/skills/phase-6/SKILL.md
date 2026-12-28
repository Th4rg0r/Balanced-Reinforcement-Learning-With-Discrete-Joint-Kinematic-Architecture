---
name: phase-6
description: Observe and evaluate current or past training runs, measure how code/config changes affected performance, and update docs/working/phase6.md (strictly read-only on outputs/ and videos/ by default).
---

# `/phase-6 <task>` — Run Observation, Evaluation & Change-Impact Tracking

- **Phase**: Phase 6
- **Owned Paths**: `docs/working/phase6.md` (read-only consumer of `outputs/`, `videos/`, `config/`, and `git log` / `git diff`)
- **Living Docs**: `docs/working/overview.md`, `docs/working/phase6.md`
- **Fast Verification (Windows PowerShell 5.1, read-only)**:
  ```powershell
  .\.venv\Scripts\python.exe -c "import json, pathlib; pjs=sorted(pathlib.Path('outputs').glob('*/checkpoints/seed_*/progress.json')); print(f'Found {len(pjs)} progress.json files'); [print(p.parent.parent.parent.name, p.parent.name, 'ep=', d.get('completed_episodes'), 'steps=', d.get('total_env_steps'), 'best=', round(d['best_composite_score'],1) if isinstance(d.get('best_composite_score'),(int,float)) else None) for p in pjs for d in [json.loads(p.read_text(encoding='utf-8'))]]"
  ```

## Parallel-Safety Guardrails
- **Shell & Env**: Windows PowerShell 5.1 with `.venv\Scripts\python.exe` (do not assume bash `&&`/`||`).
- **Strictly Read-Only on Run Artifacts**: Never modify, move, or delete files in `outputs/` or `videos/`, and never interrupt or interfere with active training runs. Only invoke `experiments/plot_progress.py` when explicitly requested by the user.
- **Shared Hotspots**: `docs/working/overview.md` and `docs/working/phase-overview.md` are shared hotspots. Inside `/swarm-brl`, do **not** edit shared hotspots directly—report required updates under **Deferred Shared-Hotspot Updates**.
- **Living Docs Only**: Keep `docs/working/phase6.md` concise, structured, and grounded in exact numbers from disk (no guessed values). Record timestamp/date and comparison basis for every claim.
- **Safe Checkpoint Inspection**: `torch.load(..., weights_only=False)` should only be used against trusted local checkpoints when config inspection is genuinely needed; prefer JSON/JSONL/log files first.

## Mandatory 6-Step Workflow

1. **Read Current State**: Read `docs/working/overview.md` and `docs/working/phase6.md`. If evaluating the impact of a change in another phase, also read that phase's `docs/working/phaseY.md` (and relevant `git log` / `git show` / config diffs).
2. **Plan & Wait for Approval (Mandatory Planning Mode)**:
   - Do **not** edit `docs/working/phase6.md` or run any modifying commands yet.
   - Output a concise **Observation & Evaluation Plan** specifying: target run(s) / seed(s), comparison basis (matched env steps vs. matched episodes vs. latest snapshot), artifacts to inspect (`progress.json`, `*_progress.jsonl`, `seed_*.log`, `videos/*/*/*/*.json`, git commits), sections of `docs/working/phase6.md` to update, and any open questions with **(Recommended)** options clearly marked.
   - Stop and wait for explicit approval before updating `docs/working/phase6.md` (in CLI/editor mode, ask the user to reply to approve; inside `/swarm-brl`, pause for the parent swarm worker's auto-approval review).
3. **Observe & Evaluate (Read-Only)**:
   - Inspect `outputs/<run>/checkpoints/seed_*/progress.json`, `outputs/<run>/logs/seed_*_progress.jsonl`, `outputs/<run>/logs/seed_*.log` (eval scenario lines), optional `watch_and_restart*.log`, and `videos/<run>/seed_*/*/*.json`.
   - Compute rolling metrics (return, `agent_return`, `total_distance`, `x_velocity`, `steps`, `loss_total`, `ema_win_rate`, `r_ref`, `budget`, `ep_duration`) and cross-seed summaries (min / median / mean / max).
   - When comparing runs before/after a change, align metrics at **matched episodes or matched `total_env_steps`** whenever possible, rather than comparing raw final snapshots of unequal run lengths.
4. **Sanity-Check Confounders**:
   - Explicitly flag mismatched run lengths, `pure_raw_reward_mode` vs. shaped rewards, Arena vs. non-Arena mode, seed counts, resumed vs. fresh runs, warmup vs. post-warmup BRL phase, and active/still-updating runs.
   - Distinguish **confirmed** deltas from **inconclusive** early trends.
5. **Update Living Doc (`docs/working/phase6.md`)**:
   - Update **Active & Past Run Inventory**, **Latest Metric Snapshots**, **Change-Impact Log (Before vs. After)**, **Anomalies, Regressions & Open Investigations**, and **Key Takeaways & Next Experiments**.
   - Do not overwrite prior Change-Impact entries—append new entries with date, baseline vs. treatment run, and verdict (`Improved` / `Neutral` / `Regressed` / `Inconclusive`).
6. **Summarize**: Provide a concise summary with clickable `file://` links, key numeric deltas, caveats/confounders, and recommended follow-up checks.

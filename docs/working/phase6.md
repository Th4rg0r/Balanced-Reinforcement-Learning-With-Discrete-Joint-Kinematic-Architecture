# Phase 6 — Run Observation, Evaluation & Change-Impact Log

> **Status**: Living run-observation and evaluation log (read-only consumer of `outputs/` and `videos/`).  
> **Skills**: `/phase-6` (standard observation & update) · `/phase-6-boost` (deep statistical & confounder-audited evaluation).  
> **Note**: `outputs/` and `videos/` are gitignored; this document stores durable, distilled observations and before/after comparisons across runs.

---

## 1. Scope, Artifact Locations & Schemas

- **Owned Living Doc**: `docs/working/phase6.md`
- **Read-Only Data Sources**:
  - `outputs/<run_id>/checkpoints/seed_<N>/progress.json` — per-seed snapshot (`seed`, `completed_episodes`, `target_episodes`, `total_env_steps`, `is_resumed`, `resume_count`, `best_composite_score`, `last_ema_win_rate`, `last_r_ref`, `last_arena_role`, `last_arena_partner_seed`, `last_arena_phase`, `last_arena_round`, `updated_at`).
  - `outputs/<run_id>/logs/seed_<N>_progress.jsonl` — per-episode metrics (`ts`, `seed`, `episode`, `role`, `partner_seed`, `arena_phase`, `arena_round`, `num_legs`, `spawn_yaw`, `steps`, `total_env_steps`, `return`, `agent_return`, `total_distance`, `x_velocity`, `ema_win_rate`, `win`, `is_warmup`, `warmup_rolling_vel`, `r_ref`, `budget`, `loss_total`, `ep_duration`).
  - `outputs/<run_id>/logs/seed_<N>.log` — console log including periodic evaluation blocks (`Eval @ Ep <N> (<steps> steps)] Score: ...` and per-scenario lines).
  - `outputs/<run_id>/watch_and_restart*.log` — optional auto-restart logs when present.
  - `videos/<run_id>/seed_<N>/<ckpt_key>/<scenario>_ep_<E>_step_<S>_<TS>.{mp4,json}` — rendered validation videos and companion JSON metadata.
- **Safety Rule**: Never modify, move, or delete files under `outputs/` or `videos/`, and never interrupt active training runs. Only run `experiments/plot_progress.py` when explicitly requested.

---

## 2. Active & Past Run Inventory

*Baseline read-only scan recorded: **2026-12-26**.*

| Run ID | Status | Mode | Seeds | Episodes (min–max) | Env Steps (min–max) | Time Range (JSONL `ts`) | Best Score (med / max) | Videos (`.json`) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `26_12_20` | **Active** (updating) | Arena, fresh | 42–47 (6) | 271–272 | 202,381 – 234,374 | `2026-12-26 20:01` → `2026-12-28 14:36` | 1050.4 / 1143.7 | 120 | Post-`c0a6a20` run; **velocity accelerating** (`xv_med +0.1000 → +0.1241`, `max +0.3363`); 100% warmup (`1,630/1,630`, `budget=[110.0]`); 4/6 seeds now have `r_ref > 0`; `668/668` disciple mirrors; 0 non-finite, 0 log warnings/errors |
| `26_12_09` | Stopped / Past | Arena, fresh | 42–47 (6) | 119–120 | 38,716 – 68,138 | `2026-12-26 08:22` → `19:50` | 1004.3 / 1042.0 | 48 | Pre-`c0a6a20` run (stopped at `19:56:34`); all 6 seeds completed `Eval @ Ep 100` |
| `25_12_12` | Stopped / Past | Arena, resumed (6/6) | 42–47 (6) | 147–148 | 76,630 – 112,348 | `2026-12-25 12:20` → `2026-12-26 08:20` | 1007.0 / 1043.8 | 48 | Has `watch_and_restart.log` / `.err.log` |
| `20_12_10` | Stopped / Past | Arena, resumed (6/6) | 42–47 (6) | 794 | 649,426 – 683,839 | `2026-12-20 09:29` → `2026-12-25 12:07` | 1596.4 / 1670.9 | 360 | Strongest balanced survival + return + `r_ref` |
| `10_12_10` | Stopped / Past | Arena, resumed (6/6) | 42–47 (6) | 4,391–4,392 | 1,918,122 – 2,130,582 | `2026-12-10 08:39` → `2026-12-20 08:52` | 1513.0 / 1737.5 | 1,380 | Highest velocity & max score, but low tail survival & collapsed `r_ref`/`wr` |
| `10_12_10_original` | Stopped / Past | Arena, fresh | 42–47 (6) | 360–361 | 294,293 – 321,477 | `2026-12-10 08:39` → `2026-12-11 17:49` | 1071.3 / 1176.7 | 0 | Earlier snapshot of `10_12_10` before resume/changes |
| `10_12_12_bckp` | Backup / Empty | — | — | — | — | — | — | — | Contains only `1/` subdirectory; no top-level `checkpoints/` or `logs/` |
| `bckp` | Backup / Empty | — | — | — | — | — | — | — | Contains only `1/` subdirectory; no top-level `checkpoints/` or `logs/` |

---

## 3. Latest Metric Snapshots (Tail-20 Mean Across Seeds)

*Note: Raw final snapshots span very different episode/step counts; do **not** treat unequal-length rows as apples-to-apples comparisons without step/episode alignment.*

| Run ID | Eps | Env Steps (max) | Tail-20 Return | Tail-20 Dist (m) | Tail-20 `x_velocity` (m/s) | Tail-20 `ep_steps` | Tail-20 `loss_total` | `last_ema_wr` (min / med / max) | `last_r_ref` (min / med / max) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `26_12_20` *(active, ep 271–272)* | 271–272 | 234,374 | 937.4 *(act)* | 5.88 *(act)* | 0.172 *(act)* | 890.2 *(act)* | 3.83 *(act)* | 0.364 / 0.385 / 0.580 | -0.04 / 46.4 / 125.4 |
| `26_12_09` *(stopped)* | 119–120 | 68,138 | 902.1 | 0.60 | 0.025 | 922.2 | 5.59 | 0.021 / 0.074 / 0.114 | -0.6 / -0.2 / -0.0 |
| `25_12_12` | 147–148 | 112,348 | 952.4 | 2.35 | 0.059 | 937.4 | 3.12 | 0.004 / 0.041 / 0.083 | 4.5 / 14.2 / 149.4 |
| `20_12_10` | 794 | 683,839 | 1370.2 | 29.97 | 0.749 | 819.5 | 2.91 | 0.364 / 0.493 / 0.525 | 1579.1 / 1670.6 / 1731.3 |
| `10_12_10` | 4,391–4,392 | 2,130,582 | 520.5 | 14.59 | 1.059 | 283.9 | 3.89 | 0.000 / 0.008 / 0.028 | 0.0 / 0.0 / 0.0 |
| `10_12_10_original` | 360–361 | 321,477 | 896.2 | 7.24 | 0.202 | 840.3 | 3.67 | 0.336 / 0.467 / 0.512 | 123.5 / 288.0 / 762.8 |

### Per-Seed Breakdown (`26_12_20` — Active Run Snapshot, `2026-12-28 13:36 UTC`)

| Seed | Episodes | Env Steps | `best_composite_score` | `last_ema_wr` | `last_r_ref` | `updated_at` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 42 | 272 | 234,374 | `1030.7` | 0.3710 | 0.00 | `2026-12-28T13:36:24Z` |
| 43 | 272 | 219,256 | `1014.4` | 0.5803 | 125.37 | `2026-12-28T13:36:59Z` |
| 44 | 271 | 220,117 | `1070.1` | 0.3766 | 44.83 | `2026-12-28T13:36:11Z` |
| 45 | 271 | 202,381 | `1024.2` | 0.3640 | -0.04 | `2026-12-28T13:36:11Z` |
| 46 | 272 | 210,678 | `1143.7` | 0.3940 | 47.90 | `2026-12-28T13:36:59Z` |
| 47 | 272 | 219,245 | `1116.3` | 0.4893 | 89.64 | `2026-12-28T13:36:24Z` |

*(Prior `26_12_20` snapshot at ep 233 superseded; `env_steps` at ep 271–272 span `202,381–234,374`. All-rows tail-20: ret `898.8`, dist `6.31`, xv mean `0.203` / med `0.150`, steps `847.3`, loss `3.87`.)*

*(Prior active-run snapshot for `26_12_09` at ep 99–100 superseded; final stopped state: ep 119–120, `38,716–68,138` env steps, `best_composite_score` med `1004.3` / max `1042.0`.)*

---

## 4. Change-Impact Log (Before vs. After)

Append new entries here after each experiment or code/config change (never overwrite prior entries).

### Template
```markdown
### YYYY-MM-DD — <Short description of change / commit / config diff>
- **Baseline**: `<run_id>` (commit/config ref)
- **Treatment**: `<run_id>` (commit/config ref)
- **Comparison Basis**: Matched at <env steps / episodes> across seeds <...>
- **Delta Table**:
  | Metric | Baseline | Treatment | Delta |
  | :--- | :--- | :--- | :--- |
  | `best_composite_score` (med) | ... | ... | ... |
  | `x_velocity` (tail mean) | ... | ... | ... |
  | `ep_steps` (survival) | ... | ... | ... |
  | `ema_win_rate` | ... | ... | ... |
  | `loss_total` | ... | ... | ... |
- **Verdict**: `Improved` | `Neutral` | `Regressed` | `Inconclusive`
- **Caveats / Confounders**: ...
```

*(No matched-step change-impact comparison recorded yet. Use `/phase-6 compare <baseline> vs <treatment>` or `/phase-6-boost` to add the first entry.)*

### 2026-12-26 — Active Run `26_12_09` Peak-Trend Check (ep 1–82, `/phase-6-boost`)
- **Target Run**: `26_12_09` (active, Arena, fresh, seeds 42–47, ep 1–82, 100% warmup `82/82` eps/seed, `13,230–34,438` env steps/seed, `last_ema_win_rate`: `0.0075–0.0221`).
- **Comparison Basis**: Within-run peak trends across `actor`-only unique episodes (`n=393`; excludes `99` exact-mirror `role == "disciple"` rows in ep 50–82).
- **Summary Table (`role == "actor"` deduplicated)**:
  | Metric / Slice | Early / H1 | Late / H2 | Trend (Spearman) | Verdict |
  | :--- | :--- | :--- | :--- | :--- |
  | `steps` (pooled `actor`, `n=393`) | ep 1–10 P90 `179.1`, max `403` | ep 71–82 P90 `1000.0`, max `1000` | $\rho = +0.374$ ($p = 1.6\times 10^{-14}$) | **Upward (to 1000-step cap)** |
  | `steps` (10-ep window mean-of-seed-max, all 6 seeds) | ep 1–10 `233.2` | ep 61–80 `1000.0` | $\rho = +0.994$ ($p = 5.3\times 10^{-7}$) | **Upward (saturated)** |
  | `x_velocity` raw peaks (10-ep mean-of-seed-max) | ep 1–10 `1.147` | ep 71–80 `0.477` | $\rho = -0.905$ ($p = 0.002$) | **Downward (confounded by short lunges)** |
  | `x_velocity` (`actor`, `steps >= 400`, `n=71`) | — | — | `xv` $\rho = -0.080$ ($p = 0.509$); `|xv|` $\rho = -0.269$ ($p = 0.023$) | **Flat near 0 m/s** |
  | `x_velocity` (`actor`, `steps == 1000`, `n=34`) | ep 46–60 `|xv|` med `0.0658` (`n=8`) | ep 71–82 `|xv|` med `0.0272` (`n=12`) | `xv` $\rho = +0.025$ ($p = 0.887$); `|xv|` $\rho = -0.197$ ($p = 0.263$) | **Neutral / Stabilizing** |
- **Verdict**: **Split (`steps`: clearly up to cap; `x_velocity`: Neutral/Flat once survival-conditioned; overall locomotion: `Inconclusive` during warmup)**.
- **Caveats / Confounders**:
  - **Arena `disciple` double-counting**: All `99` `role == "disciple"` rows (ep 50–82) are exact trajectory mirrors of another seed's `actor` episode (`steps`, `x_velocity`, `total_distance`, `return`, `ep_duration`). Pooling all rows inflates H2 from `147`→`246` and `steps == 1000` from `34`→`58`.
  - **Short-episode velocity spikes**: Top raw `x_velocity` (`+2.472 m/s`, seed 45 ep 38) lasted only `43` steps; `steps <= 50` had `xv_p90 = +1.172` vs `+0.144` for `steps > 400`.
  - **Seed / env-step skew**: `seed_42` (`30,811`) and `seed_47` (`34,438`) carry ~2.3–2.6× `seed_45`'s env steps (`13,230`) and supply `36/58` (62%) of pooled 1000-step rows.
  - **Same early pattern as prior runs (ep 1–82)**: `25_12_12` (`xv_p90` `+0.637 → +0.257`) and `20_12_10` (`+0.560 → +0.421`) also dropped in raw `x_velocity` P90 while `steps` P90 jumped to `1000`.
  - **Eval logs (ep 50 only)**: `seed_42–47` `Eval @ Ep 50` composite scores `516.22–899.76` (all marked `NEW BEST`; `24` video JSON files in `videos/26_12_09`).
- **Cross-Run `|x_velocity|` Check (`role == "actor"` deduplicated, matched windows)**:
  | Slice | `26_12_09` *(active)* | `25_12_12` | `20_12_10` | `10_12_10_original` |
  | :--- | :--- | :--- | :--- | :--- |
  | `ep 1–82` all (`\|xv\|` med / mean / P90) | `0.211 / 0.325 / 0.752` (`n=393`) | `0.169 / 0.279 / 0.692` (`n=457`) | `0.211 / 0.305 / 0.670` (`n=246`) | `0.080 / 0.146 / 0.306` (`n=246`) |
  | `10k–25k` env steps all (`\|xv\|` med / mean / P90) | `0.112 / 0.177 / 0.463` (`n=74`) | `0.091 / 0.146 / 0.272` (`n=114`) | `0.105 / 0.169 / 0.370` (`n=88`) | `0.075 / 0.084 / 0.159` (`n=54`) |
  | `10k–25k` steps, `steps >= 400` (`\|xv\|` med / mean / P90) | `0.063 / 0.082 / 0.179` (`n=40`) | `0.077 / 0.088 / 0.175` (`n=58`) | `0.077 / 0.076 / 0.159` (`n=48`) | `0.061 / 0.069 / 0.136` (`n=47`) |
  | `ep 1–82`, `steps == 1000` (`\|xv\|` med / P90) | `0.044 / 0.132` (`n=34`) | `0.055 / 0.130` (`n=75`) | `0.082 / 0.168` (`n=25`) | `0.067 / 0.124` (`n=168`) |
  | Signed `x_vel` med (`10k–25k`, `steps >= 400`) | `-0.032` | `+0.038` | `-0.007` | `+0.061` |
  - **Takeaway**: `26_12_09` is **not behind** on `|x_velocity|` at matched episodes or env steps. Even `20_12_10` dipped to `|xv|` med `0.025` (mean `0.036`) in `ep 83–148` (`steps >= 400`) before reaching `0.749 m/s` by ep 794. Watch signed `x_velocity` (slightly negative `-0.032` on long survival episodes) once warmup ends.

### 2026-12-26 — Active Run `26_12_09` Ep 99–100 Progress Check vs. Baselines
- **Target Run**: `26_12_09` (active, Arena, fresh, seeds 42–47, ep 99–100, `21,194–50,769` env steps/seed, 100% warmup, `152/152` `role == "disciple"` rows confirmed exact mirrors of partner `actor` rows).
- **Baselines**: `25_12_12`, `20_12_10`, `10_12_10_original` (all `role == "actor"` deduplicated).
- **Comparison Basis**: Within-run progression (`ep 1–25` → `ep 76–105`) plus matched windows (`ep 80–100` and `20k–50k` env steps).
- **Internal Progression (`26_12_09`, `role == "actor"`)**:
  | Slice | `n` | `steps` (med / mean) | `return` (med / mean) | `x_vel` (med) | `\|x_vel\|` (med / p90) | `loss_total` (med) |
  | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
  | `ep 1–25` | 150 | `80.0 / 115.0` | `40.5 / 61.8` | `+0.008` | `0.312 / 0.967` | `8.94` |
  | `ep 26–50` | 147 | `126.0 / 242.5` | `79.7 / 180.5` | `+0.022` | `0.214 / 0.685` | `7.35` |
  | `ep 51–75` | 75 | `222.0 / 413.2` | `178.0 / 339.5` | `+0.001` | `0.145 / 0.540` | `6.79` |
  | `ep 76–105` | 74 | `1000.0 / 691.8` | `785.8 / 612.0` | `+0.001` | `0.107 / 0.414` | `6.31` |
- **Eval Progression (`26_12_09`, `Eval @ Ep 50` → `Eval @ Ep 100`)**:
  - `seed_42`: `784.47` → `995.50` (`Std-Ant +998.1`, `OOD +992.9`)
  - `seed_43`: `899.76` → `1030.02` (`Std-Ant +1011.1`, `OOD +1049.0`)
  - `seed_44`: `516.22` → `1041.98` (`Std-Ant +1035.7`, `OOD +1048.3`)
  - `seed_47`: `875.74` → `1013.04` (`Std-Ant +1000.7`, `OOD +1025.3`)
  - `seed_45`, `seed_46`: at ep 99 (pending `Eval @ Ep 100`).
- **Cross-Run Matched Windows (`role == "actor"` deduplicated)**:
  | Window | `26_12_09` *(active)* | `25_12_12` | `20_12_10` | `10_12_10_original` |
  | :--- | :--- | :--- | :--- | :--- |
  | `ep 80–100` all (`steps` med / `ret` med / `dist` med / `\|xv\|` med / `loss` med) | `1000 / 822.3 / 0.29 / 0.069 / 6.26` (`n=62`) | `1000 / 928.4 / 1.27 / 0.060 / 4.77` (`n=63`) | `1000 / 855.8 / -0.78 / 0.055 / 5.72` (`n=63`) | `1000 / 1016.8 / 4.18 / 0.084 / 3.18` (`n=63`) |
  | `20k–50k` steps all (`steps` med / `ret` med / `dist` med / `\|xv\|` med / `loss` med) | `1000 / 874.9 / 0.07 / 0.060 / 6.19` (`n=69`) | `1000 / 958.6 / 1.40 / 0.059 / 4.79` (`n=150`) | `1000 / 922.2 / -0.26 / 0.032 / 5.49` (`n=99`) | `1000 / 1013.9 / 3.28 / 0.066 / 4.39` (`n=94`) |
  | `20k–50k` steps, `ep_steps == 1000` (`xv` med / `\|xv\|` med / `p90`) | `-0.006 / 0.043 / 0.135` (`n=49`) | `+0.035 / 0.049 / 0.112` (`n=107`) | `-0.008 / 0.029 / 0.099` (`n=87`) | `+0.066 / 0.066 / 0.112` (`n=89`) |
- **Verdict**: **Improved on survival, return, eval score & loss; Neutral / Inconclusive on forward locomotion** (still 100% warmup; tracking slightly ahead of `20_12_10` on `dist` and `|xv|` at matched `20k–50k` steps, though behind `25_12_12` and `10_12_10_original` on `loss_total` and signed forward `x_velocity`).
- **Caveats / Confounders**:
  - Still 100% warmup (`99/99`–`100/100` eps/seed); BRL `r_ref` remains `-0.8` to `-0.0`, though `last_ema_wr` rose from `0.015–0.045` (ep 67–68) to `0.083–0.132` on seeds 42–44 (`0.003–0.007` on seeds 45–47).
  - **Includes commit `2e18a52`** (`tweak torque control`, committed at `12:59:52` after run start; user confirmed changes were already in the workspace when `26_12_09` launched).
  - `seed_45` (`21,194` steps) and `seed_46` (`31,399` steps) still trail `seed_47` (`50,769` steps) and `seed_42` (`45,254` steps) and have not yet hit `Eval @ Ep 100`.

### 2026-12-26 — Active Run `26_12_09` Ep 113–114 Velocity & Peak Check (`/phase-6-boost`)
- **Target Run**: `26_12_09` (active, Arena, fresh, seeds 42–47, ep `113–114`, `32,716–62,138` env steps/seed, still 100% warmup with `budget=110.0`, `total=680`, `actor=487`, `disciple=193` with `193/193` exact mirrors, `48` video JSONs in `videos/26_12_09`).
- **Baselines**: `25_12_12`, `20_12_10`, `10_12_10_original`, `10_12_10` (all `role == "actor"` deduplicated).
- **Comparison Basis**: Within-run `steps == 1000` curve (`ep 26–50` → `ep 100–114`), matched `ep 100–114` and `30k–62k` env-step windows (`steps == 1000`), and prior-run breakout milestones (`steps >= 400`).
- **Within-Run `steps == 1000` Velocity Curve (`26_12_09`, `role == "actor"`)**:
  | Episode Bucket | `n` | `x_vel` med | `x_vel` p90 | `x_vel` max | `\|x_vel\|` med | `dist` med |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `ep 26–50` | 10 | `-0.038` | `+0.029` | `+0.090` | `0.052` | `-1.91 m` |
  | `ep 51–75` | 16 | `-0.031` | `+0.035` | `+0.145` | `0.044` | `-1.56 m` |
  | `ep 76–99` | 42 | `-0.006` | `+0.064` | `+0.162` | `0.045` | `-0.30 m` |
  | `ep 100–114` | 36 | **`+0.017`** | **`+0.086`** | `+0.143` | `0.049` | **`+0.85 m`** |
- **`warmup_rolling_vel` (med)**: flipped `-0.0091` (`ep 76–99`) → `+0.0038` (`ep 100–115`, max `+0.0222`). Throughput steady at `~5.28 steps/s` (`~185s` per 1000-step episode).
- **Eval @ Ep 100 (all 6 seeds complete)**:
  - `seed_42`: `995.50` (`45,254` steps) · `seed_43`: `1030.02` (`36,268` steps) · `seed_44`: `1041.98` (`32,606` steps) · `seed_45`: `937.11` (`22,194` steps, up from `671.58`) · `seed_46`: `953.77` (`32,399` steps, up from `821.97`) · `seed_47`: `1013.04` (`50,769` steps).
- **Cross-Run Matched Windows (`steps == 1000`, `role == "actor"`)**:
  | Window | Run | `n` | `x_vel` med / p90 / max | `\|x_vel\|` med | `dist` med | `loss` med |
  | :--- | :--- | ---: | :--- | ---: | ---: | ---: |
  | `ep 100–114` | `26_12_09` *(active)* | 36 | `+0.017 / +0.086 / +0.143` | `0.049` | `+0.85 m` | `5.55` |
  | `ep 100–114` | `25_12_12` | 39 | `+0.035 / +0.111 / +0.185` | `0.044` | `+1.77 m` | `3.24` |
  | `ep 100–114` | `20_12_10` | 44 | `+0.005 / +0.034 / +0.100` | `0.020` | `+0.24 m` | `5.00` |
  | `ep 100–114` | `10_12_10_original` / `10_12_10` | 42 | `+0.099 / +0.193 / +0.317` | `0.099` | `+4.94 m` | `3.23` |
  | `30k–62k` steps | `26_12_09` *(active)* | 58 | `+0.009 / +0.092 / +0.162` | `0.048` | `+0.47 m` | `5.72` |
  | `30k–62k` steps | `25_12_12` | 113 | `+0.030 / +0.092 / +0.185` | `0.041` | `+1.48 m` | `3.76` |
  | `30k–62k` steps | `20_12_10` | 96 | `-0.000 / +0.044 / +0.170` | `0.022` | `-0.01 m` | `4.88` |
  | `30k–62k` steps | `10_12_10_original` / `10_12_10` | 95 | `+0.068 / +0.124 / +0.225` | `0.068` | `+3.41 m` | `3.92` |
- **Prior-Run Breakout Milestones (`role == "actor"`, `steps >= 400`)**:
  - `>=0.5 m/s`: `10_12_10_original` at ep `255` (`210,324` steps); `20_12_10` at ep `436` (`341,892` steps).
  - `>=1.0 m/s`: `20_12_10` at ep `751` (`643,523` steps); `10_12_10` at ep `1,270` (`1,018,146` steps).
- **Verdict**: **No velocity breakout yet (`Inconclusive` / early warmup); small positive signed-velocity turn (`-0.006 → +0.017 m/s` on `steps == 1000`) and tracking ahead of `20_12_10` at matched windows.**
- **Caveats / Confounders**:
  - All 6 seeds remain `is_warmup=True` (`budget=110.0`, `r_ref` `-0.63` to `-0.01`).
  - `loss_total` median (`5.55–5.72`) remains higher than `25_12_12` (`3.24–3.76`) and `10_12_10_original` (`3.23–3.92`) at matched windows.
  - Recent higher raw velocities (`seed_45 ep 104`: `+0.362 m/s` over `201` steps; `ep 109`: `+0.254 m/s` over `29` steps) are short falls; best sustained (`steps == 1000`) recent episodes are `seed_44 ep 111` (`+0.143 m/s`, `+7.16 m`) and `seed_43 ep 100` (`+0.123 m/s`, `+6.14 m`).
  - `seed_45` (`32,716` steps, last-10 `steps_med=235`) still lags `seed_42`/`47` (`59,228–62,138` steps).

### 2026-12-26 — Commit `c0a6a20` Early Anomaly Check (`26_12_20`, ep 1–14)
- **Baseline**: `26_12_09` (pre-`c0a6a20`, `support_min=-45, support_max=150`), plus `25_12_12`, `20_12_10`, `10_12_10_original`.
- **Treatment**: `26_12_20` (active, post-`c0a6a20` `fix mathematical unsound implementations`: `support_min=-15, support_max=35` with `num_bins=241`, plus `la_mcts/{agent,backbone,gmm_heads,rep_trainer,sampled_mcts}.py` fixes).
- **Comparison Basis**: Matched `ep 1–14` and `total_env_steps <= 2,000` (`role == "actor"`, 100% warmup, seeds 42–47).
- **Matched `ep 1–14` Table (`role == "actor"`)**:
  | Run ID | `n` | `steps` (med / mean) | `return` (med / mean) | `dist` (med) | `\|x_vel\|` (med) | `loss_total` (med / max) | `loss` `ep 1–5 → 11–14` (med) | `steps/s` |
  | :--- | ---: | :--- | :--- | ---: | ---: | :--- | :--- | ---: |
  | `26_12_20` *(active)* | 80 | `77.5 / 102` | `30.3 / 52.7` | `-0.08 m` | `0.283` | `10.00 / 14.3` | `10.73 → 9.53` (`-1.20`) | `5.08` |
  | `26_12_09` | 84 | `67.0 / 94` | `32.7 / 42.6` | `+0.04 m` | `0.347` | `9.76 / 15.0` | `11.21 → 8.94` (`-2.27`) | `5.20` |
  | `25_12_12` | 84 | `82.5 / 114` | `44.4 / 64.3` | `+0.23 m` | `0.331` | `9.31 / 16.1` | `10.50 → 8.59` (`-1.91`) | `5.35` |
  | `20_12_10` | 45 | `59.0 / 141` | `29.7 / 68.8` | `-0.00 m` | `0.235` | `9.07 / 14.8` | `10.63 → 7.87` (`-2.76`) | `5.02` |
  | `10_12_10_original` | 84 | `93.5 / 245` | `18.7 / 173` | `+0.01 m` | `0.198` | `9.60 / 13.7` | `10.71 → 8.22` (`-2.49`) | `8.11` |
- **Verdict**: `Inconclusive` (**no bugs/instabilities detected**; 0 non-finite values, 0 log warnings/errors, normal survival/return/velocity/throughput).
- **Caveats / Confounders**:
  - Very short window (`13–14` eps, `775–1,950` steps/seed, `8,152` total, 100% warmup, pre-`Eval @ Ep 50`).
  - `loss_total` at `ep 11–14` (`9.53`) is slightly higher and decayed more slowly (`-1.20` vs `-1.91` to `-2.76`), consistent with **scale/resolution change** from narrowing categorical critic support `[-45, 150] → [-15, 35]` at fixed `num_bins=241` plus `rep_trainer`/`gmm_heads` loss updates. Re-check at ep `50–100`.

### 2026-12-27 — Commit `c0a6a20` Evaluation (`26_12_20`, ep 1–93, `/phase-6-boost`)
- **Baseline**: `26_12_09` (pre-`c0a6a20`, `support_min=-45, support_max=150`), plus `25_12_12`, `20_12_10`, and `10_12_10_original`.
- **Treatment**: `26_12_20` (active, post-`c0a6a20`: `support_min=-15, support_max=35` with `num_bins=241`, plus `la_mcts/{agent,backbone,gmm_heads,rep_trainer,sampled_mcts}.py` fixes; ep `92–93`, `30,941–68,315` env steps/seed, 100% warmup `554/554`, `130/130` `disciple` rows exact mirrors, `0` non-finite values, `0` log warnings/errors, active throughput `5.29 steps/s`).
- **Comparison Basis**: Episode-aligned (`ep 50–92` per-seed means, `Eval @ Ep 50`, Ep 50 video JSONs) AND step-aligned (`10k–30k`, `30k–67k` env steps), strictly filtered to `role == "actor"`.
- **Key Metrics Table**:
  | Metric / Slice | `26_12_20` *(active)* | `26_12_09` | `25_12_12` | `20_12_10` | `10_12_10_original` |
  | :--- | ---: | ---: | ---: | ---: | ---: |
  | `Eval @ Ep 50` med (min–max) | **`+1022.5`** (`220.4–1054.5`) | `+803.2` (`516.2–899.8`) | `+759.0` (`696.2–946.3`) | `+618.5` (`-165.3–802.6`) | *(no ep 50 eval)* |
  | First 1k-step cap (`actor` med ep / steps) | **`35.5` / `6,144`** | `59.5` / `12,376` | `54.5` / `8,536` | `69.5` / `13,848` | `26.0` / `6,576` |
  | `ep 50–92` `steps` med of seed means (unweighted `1k%`) | **`841.7` (`67.5%`)** | `464.5` (`32.4%`) | `416.8` (`33.3%`) | `497.4` (`32.8%`) | `997.3` (`97.7%`) |
  | `10k–30k` steps `mean_steps` / `mean_ret` | **`736.1` / `667.4`** | `549.4` / `458.3` | `528.0` / `451.2` | `600.2` / `505.8` | `904.8` / `899.8` |
  | `30k–67k` steps `mean_steps` (`1k%`, pooled) | `864.5` (`80.8%`, `n=73`) | `951.1` (`92.7%`, `n=82`) | `922.3` (`85.6%`, `n=146`) | `982.4` (`97.4%`, `n=114`) | `993.9` (`99.1%`, `n=113`) |
  | `30k–67k` `steps==1000` `xv_med` / `\|xv\|_med` / `loss_med` | `+0.011 / 0.025 / 6.15` | `+0.012 / 0.046 / 5.62` | `+0.029 / 0.040 / 3.66` | `+0.001 / 0.022 / 4.80` | `+0.070 / 0.070 / 3.79` |
- **Ep 50 Video Scenario Breakdown (`rollout.return` med, `n=6` seeds each, all `steps_med=1000`)**:
  | Scenario | `26_12_20` | `26_12_09` | `25_12_12` | `20_12_10` |
  | :--- | ---: | ---: | ---: | ---: |
  | `standard_ant` | **`913.7`** (`xv +0.065`) | `606.1` (`-0.035`) | `674.2` (`+0.003`) | `676.1` (`-0.022`) |
  | `spider_longleg` | **`901.7`** (`xv +0.051`) | `548.3` (`+0.036`) | `788.9` (`+0.063`) | `748.5` (`+0.045`) |
  | `hexapod_6leg` | **`742.1`** (`xv +0.052`) | `368.3` (`+0.001`) | `604.3` (`+0.024`) | `472.2` (`-0.018`) |
  | `harsh_random` | **`751.9`** (`xv -0.011`) | `716.0` (`+0.005`) | `716.9` (`+0.031`) | `653.6` (`-0.010`) |
- **Verdict**: **`Improved` (episode-indexed vs recent baselines `26_12_09`, `25_12_12`, `20_12_10`) on early survival onset, `Eval @ Ep 50` score, and Ep 50 scenario `return` transfer; `Neutral / Inconclusive` on forward locomotion (`x_velocity`)**.
- **Caveats / Confounders (independently reviewed)**:
  - **Ep 50 step-budget mismatch (~2.2×)**: `26_12_20` had med `16,517` env steps at Ep 50 (`3,590–33,969`) vs `7,526` (`26_12_09`), `7,414` (`25_12_12`), and `7,340` (`20_12_10`). Notably, `26_12_20` `seed_46` still scored **`+1054.5`** at just `7,466` steps (beating every `26_12_09` seed).
  - **Step-matched `30k–67k` reversal**: On `30k–67k` env steps, `26_12_20` `mean_steps` (`864.5`, `1k%=80.8%`) currently trails `26_12_09` (`951.1`), `25_12_12` (`922.3`), and `20_12_10` (`982.4`), so the episode-indexed lead partly reflects earlier 1k-cap entry / compounding steps.
  - **`seed_45` outlier (now recovering)**: Scored `+220.4` at Ep 50 (`3,590` steps, `Std-Ant +21.6`) — lower than low-step peers in `26_12_09` (`+671.6`) and `25_12_12` (`+779.3`) — but recovered to `steps_med=1000.0`, `ret_med=967.2` in its last 10 `actor` episodes (`ep 83–92`).
  - **Historical baseline `10_12_10_original` still leads** on `ep 50–92` survival (`997.3`, `97.7%`) and `x_velocity` (`+0.072`).
  - **Ep 50 video `x_velocity` caveat**: Lead is on `return`, not `x_velocity` (`26_12_20` trails `25_12_12` on `spider_longleg` `+0.051` vs `+0.063`, and is `-0.011` on `harsh_random`).
  - **Multi-file `c0a6a20` bundle & `loss_total`**: Slightly higher `loss_total` (`6.15` vs `5.62` in `26_12_09`) is *consistent with* narrowing `support_min/max` `[-45,150] → [-15,35]` (`num_bins=241`), but cannot be uniquely attributed because `c0a6a20` changed 8 files.
  - **`25_12_12` role-count asymmetry**: `ep 50–92` contains `254 actor / 126 disciple` rows (`42–43/seed`) vs `129 / 129` (`21–22/seed`) in the other 4 runs.
  - **Throughput scope**: `5.29 steps/s` is active `sum(steps)/sum(ep_duration)` (wall-clock is lower due to Arena sync / eval / video overhead).

### 2026-12-27 — Active Run `26_12_20` Progress Check (`ep 104` / `Eval @ Ep 100`)
- **Baseline**: `26_12_09` (stopped, pre-`c0a6a20`), plus `25_12_12`, `20_12_10`, and `10_12_10_original`.
- **Treatment**: `26_12_20` (active, post-`c0a6a20`, seeds 42–47, `ep 104`, `42,941–79,315` env steps/seed, 100% warmup `624/624`, `165/165` `disciple` rows exact mirrors, `0` non-finite values, `0` log warning/error/NaN lines, `5.24 steps/s` active, `48` video JSONs).
- **Comparison Basis**: Episode-aligned (`Eval @ Ep 100`, `Ep 100` video JSONs, `ep 90–104` `role == "actor"`) AND step-aligned (`30k–79k`, `50k–79k` env steps, `role == "actor"`).
- **`Eval @ Ep 100` (all 6 seeds, med `+1007.38`, range `987.84–1016.17`)**:
  - `seed_42`: `1012.01` (`75,315` steps) · `seed_43`: `987.84` (`55,699` steps) · `seed_44`: `1016.17` (`61,228` steps) · `seed_45`: **`1004.69`** (`38,941` steps, NEW BEST, up from `220.35`) · `seed_46`: `1004.98` (`50,660` steps) · `seed_47`: **`1009.78`** (`57,702` steps, NEW BEST, up from `939.60`).
- **Within-Run Progression (`26_12_20`, `role == "actor"`)**:
  - `ep 1–25` → `ep 100–104`: `1k%` `4.7% → 100.0%` (`15/15`), `ret_med` `43.9 → 998.2`, `loss_med` `9.48 → 5.58`, `warmup_rolling_vel` med `-0.0034` (`ep 26–50`) → `+0.0165` (`ep 100–104`).
  - `steps == 1000` `x_vel` med: `-0.0213` (`ep 26–50`, `n=42`) → `+0.0112` (`ep 51–75`, `n=42`) → `+0.0056` (`ep 76–99`, `n=64`) → **`+0.0225`** (`ep 100–104`, `n=15`, `dist_med +1.12 m`).
- **Cross-Run `50k–79k` Steps (`role == "actor"`, all)**:
  | Run ID | `n` | `1k%` | `ret` med | `dist` med | `xv` med | `\|xv\|` med | `loss` med |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `26_12_20` *(active)* | 38 | **100.0%** | `983.0` | `+0.57 m` | `+0.0114` | `0.0298` | `5.59` |
  | `26_12_09` | 21 | 100.0% | `1003.4` | `+0.62 m` | `+0.0124` | `0.0309` | `5.24` |
  | `25_12_12` | 95 | 86.3% | `997.2` | `+1.28 m` | `+0.0300` | `0.0434` | `3.34` |
  | `20_12_10` | 87 | 98.9% | `989.5` | `+0.41 m` | `+0.0083` | `0.0236` | `4.30` |
  | `10_12_10_original` | 88 | 96.6% | `1029.6` | `+4.32 m` | `+0.0874` | `0.0874` | `3.26` |
- **`Ep 100` Video Scenario Breakdown (`return` med / `xv` med, `n=6` seeds each, all `steps_med = 1000`)**:
  | Scenario | `26_12_20` | `26_12_09` | `25_12_12` | `20_12_10` |
  | :--- | ---: | ---: | ---: | ---: |
  | `standard_ant` | `979.4` (`-0.002`) | `909.3` (`+0.011`) | **`991.4`** (`+0.017`) | `894.4` (`-0.024`) |
  | `spider_longleg` | `1010.9` (`+0.021`) | `972.3` (`+0.027`) | **`1025.3`** (`+0.060`) | `978.4` (`+0.022`) |
  | `hexapod_6leg` | `977.3` (`+0.019`) | `909.2` (`-0.002`) | **`989.5`** (`+0.051`) | `836.2` (`-0.012`) |
  | `harsh_random` | **`1007.8`** (`+0.036`) | `834.6` (`+0.021`) | `863.8` (`-0.018`) | `931.0` (`+0.034`) |
- **Verdict**: **`Improved` (healthy, tighter cross-seed convergence, strong `harsh_random` & survival lock vs `26_12_09` and `20_12_10`); `Inconclusive / Early Warmup` on forward locomotion breakout (`x_velocity`)**.
- **Caveats / Confounders**:
  - Still 100% warmup (`budget=110.0`, `last_ema_wr` `0.0024–0.0174`, `last_r_ref` `-0.51` to `0.00`). Prior runs did not break out past `0.5 m/s` until `ep 255` (`10_12_10_original`) and `ep 436` (`20_12_10`).
  - `26_12_20` had more cumulative env steps at `Eval @ Ep 100` (`38,941–75,315`) than `26_12_09` (`22,194–50,769`); at matched `50k–79k` steps both are 100% at the 1000-step cap with nearly identical `xv_med` (`+0.0114` vs `+0.0124`).
  - `loss_total` (`5.59`) remains higher than `25_12_12` (`3.34`) and `10_12_10_original` (`3.26`), consistent with `c0a6a20`'s narrowed critic support `[-15, 35]`.

### 2026-12-27 — Active Run `26_12_20` Parking-Position Check (`ep 106–107`, `/phase-6-boost`)
- **Target Run**: `26_12_20` (active, post-`c0a6a20`, seeds 42–47, ep `106–107`, `45,941–81,427` env steps/seed, 100% warmup `467/467` `actor` rows, `173` `disciple` mirror rows excluded).
- **Baselines**: `20_12_10` (reached `xv_med +0.7630` by ep `701–794`), `26_12_09` (stopped, pre-`c0a6a20`), plus `25_12_12` and `10_12_10_original`.
- **Comparison Basis**: Within-run `steps == 1000` velocity/variance/`(return - steps)` progression (`role == "actor"`), plus matched `40k–81k` and `60k–81k` env-step windows.
- **Within-Run `26_12_20` Progression (`steps == 1000`, `role == "actor"`)**:
  | Episode Bucket | `1k` `n` | `xv` med | `xv` std | `xv` p90 | `\|xv\|` med | `return - steps` med | `loss_total` med |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `ep 1–25` | 7 | `-0.0601` | `0.0777` | `+0.0708` | `0.0626` | `-130.7` | `9.48` |
  | `ep 26–50` | 42 | `-0.0213` | `0.0674` | `+0.0653` | `0.0474` | `-72.5` | `8.25` |
  | `ep 51–75` | 42 | `+0.0112` | `0.0509` | `+0.0683` | `0.0350` | `-53.8` | `7.18` |
  | `ep 76–90` | 38 | `+0.0074` | `0.0352` | `+0.0502` | `0.0245` | `-21.0` | `6.42` |
  | `ep 91–100` | 29 | `-0.0004` | `0.0291` | `+0.0453` | `0.0152` | `-20.3` | `5.93` |
  | `ep 101–107` | 18 | **`+0.0186`** | `0.0320` | **`+0.0543`** | `0.0247` | **`-0.0`** | **`5.56`** |
  - Spearman (`n=176`, `steps == 1000`): vs episode `xv = +0.215`, `|xv| = -0.354`, `(return - steps) = +0.513`; late (`ep >= 60`, `n=112`): `xv = +0.080`, `|xv| = -0.116`, `(return - steps) = +0.238`.
- **Cross-Run Matched Env-Step Windows (`steps == 1000`, `role == "actor"`)**:
  | Window | Run ID | `1k` `n` | `xv` med | `xv` std | `xv` p90 | `return - steps` | `>= 0.05` | `>= 0.09` |
  | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `40k–81k` | `26_12_20` *(active)* | 70 | **`+0.0098`** | `0.0339` | `+0.0522` | `-17.0` | `15.7%` | `0.0%` |
  | `40k–81k` | `20_12_10` | 125 | `+0.0073` | `0.0371` | `+0.0519` | `-14.3` | `11.2%` | `3.2%` |
  | `40k–81k` | `26_12_09` | 46 | `+0.0141` | `0.0567` | `+0.0833` | `-6.1` | `28.3%` | `6.5%` |
  | `60k–81k` | `26_12_20` *(active)* | 17 | **`+0.0203`** | `0.0311` | **`+0.0570`** | `-12.5` | — | — |
  | `60k–81k` | `20_12_10` | 64 | `+0.0108` | `0.0378` | `+0.0532` | `-9.2` | — | — |
- **Verdict**: **`Inconclusive` (no permanent parking lock-in evidenced yet; closely mirrors `20_12_10`'s standing/stabilization plateau before its `120k–160k` step breakout)**.
- **Caveats / Confounders & Watchpoints**:
  - In `20_12_10`, `>= 0.09 m/s` was only `3.2%` (`4/125`) in `40k–81k` and `5.3%` (`6/114`) in `81k–120k`, before jumping to `33.3%` (`36/108`) in `120k–160k`.
  - Early warning signs to monitor in `26_12_20`: `0/77` `ep >= 80` `1k` episodes have crossed `min_win_velocity = 0.09 m/s` yet (max `+0.0813`), and `seed_44` (`std 0.0184`, `0/10 > 0.05`) / `seed_45` (`std 0.0136`, `0/10 > 0.05`) are tightly clustered near zero (while `seed_42` `+0.0363` and `seed_43` `+0.0455` are leaning forward).
  - Config diffs vs `20_12_10` (`git diff 8998297..HEAD -- config/default_config.yaml`): `support_min/max` `[-45,150] → [-15,35]`, added `lambda_torque_floor: 0.25` / `torque_mu_floor: -0.4` (`2e18a52`), `warmup_episodes: 600 → 300`, `min_win_velocity: 0.15 → 0.09`, `arena_start_episode: 50`.
  - Re-check trigger: **`120k–160k` env steps** (red flags: `xv_med < +0.02 m/s` and `>= 0.09 m/s < 5%` past `150k` steps, or `xv std < 0.025` across `4+` seeds).

### 2026-12-27 — Active Run `26_12_20` Velocity & Peak Check (`ep 134`)
- **Target Run**: `26_12_20` (active, post-`c0a6a20`, seeds 42–47, `ep 134`, `71,984–106,860` env steps/seed, `804/804` 100% warmup, `actor=549`, `disciple=255` with `255/255` exact mirrors, `0` non-finite values, `0` log warning/error/NaN/Inf lines, `5.08 steps/s` active throughput, `48` video JSONs, `12` eval lines through `Eval @ Ep 100`).
- **Baselines**: `20_12_10`, `25_12_12`, `10_12_10_original` (all `role == "actor"` deduplicated; `26_12_09` has `0` rows in `70k–107k` env steps).
- **Comparison Basis**: Within-run `steps == 1000` episode buckets (`ep 1–134`), per-seed last-10 `actor` spread, and matched `70k–107k` env-step window (`steps == 1000`).
- **Within-Run `26_12_20` Progression (`steps == 1000`, `role == "actor"`)**:
  | Episode Bucket | `n` | `ret` med | `xv` med | `xv` mean | `xv` p90 | `xv` max | `\|xv\|` med | `>= 0.09` | `loss_total` med |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `ep 1–25` | 7 | `869.3` | `-0.0601` | `-0.0205` | `+0.0421` | `+0.1139` | `0.0626` | `14.3%` | `8.21` |
  | `ep 26–50` | 42 | `927.5` | `-0.0213` | `-0.0147` | `+0.0515` | `+0.1771` | `0.0474` | `4.8%` | `7.19` |
  | `ep 51–75` | 42 | `946.2` | `+0.0112` | `+0.0087` | `+0.0545` | `+0.1394` | `0.0350` | `4.8%` | `7.00` |
  | `ep 76–90` | 38 | `979.0` | `+0.0074` | `+0.0035` | `+0.0500` | `+0.0599` | `0.0245` | `0.0%` | `6.30` |
  | `ep 91–105` | 44 | `984.9` | `+0.0112` | `+0.0120` | `+0.0522` | `+0.0813` | `0.0221` | `0.0%` | `5.67` |
  | `ep 106–120` | 41 | `994.4` | `+0.0133` | `+0.0159` | `+0.0561` | `+0.1126` | `0.0216` | `2.4%` | `5.33` |
  | `ep 121–134` | 40 | `990.4` | `+0.0089` | `+0.0117` | `+0.0455` | `+0.0588` | **`0.0151`** | **`0.0%`** | **`4.99`** |
- **Cross-Run Matched `70k–107k` Env Steps (`actor`, `steps == 1000`)**:
  | Run ID | `n` | `ret` med | `xv` med | `xv` mean | `xv` p90 | `xv` max | `\|xv\|` med | `>= 0.05` | `>= 0.09` | `loss_total` med |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `26_12_20` *(active)* | 56 | `988.7` | `+0.0150` | `+0.0179` | `+0.0522` | `+0.0864` | `0.0250` | `14.3%` | **`0.0%`** | `5.07` |
  | `20_12_10` | 111 | `996.5` | `+0.0124` | `+0.0173` | `+0.0613` | `+0.1428` | `0.0248` | `18.9%` | `3.6%` | `3.87` |
  | `25_12_12` | 49 | `1019.3` | `+0.0409` | `+0.0495` | `+0.1266` | `+0.1856` | `0.0409` | `38.8%` | `22.4%` | `2.85` |
  | `10_12_10_original` | 105 | `1029.3` | `+0.0957` | `+0.1017` | `+0.1888` | `+0.3167` | `0.0957` | `73.3%` | `52.4%` | `3.30` |
- **Verdict**: **`Neutral / Inconclusive` on forward locomotion breakout; healthy on survival (`93.3%` 1k-cap in `ep 105–134`) and `loss_total` (`8.21 → 4.99`).** Closely mirrors `20_12_10` at matched `70k–107k` env steps (`xv_med +0.0150` vs `+0.0124`), with no velocity breakout yet.
- **Caveats / Confounders & Watchpoints**:
  - **Raw peaks confounded by short episodes**: In `ep 105–134`, `6/90` `actor` episodes ended `< 1000` steps; the top raw velocities (`seed_42 ep 107`: `+0.5309 m/s`, `112` steps; `seed_46 ep 130`: `+0.3665 m/s`, `43` steps; `seed_42 ep 111`: `+0.1710 m/s`, `493` steps; `seed_42 ep 133`: `+0.1663 m/s`, `183` steps) are short lunges/falls. Best sustained (`steps == 1000`) episodes in `ep 105–134` are `seed_43 ep 113` (`+0.1126 m/s`, `+5.63 m`, `ret=1060.8`) and `ep 120` (`+0.0864 m/s`, `+4.32 m`, `ret=1066.7`).
  - **Narrowing `|x_velocity|` spread**: `|xv|` med contracted `0.0350 → 0.0151` (`ep 51–75` → `ep 121–134`), with `seed_44` (last-10 `xv_med +0.0048`, `|xv| 0.0118`, `0/10 >= 0.05`) and `seed_45` (`xv_med +0.0076`, `|xv| 0.0082`) tightly parked near zero. `seed_47` leads slightly (`last-10 xv_med +0.0347`, `ret_med 1019.6`).
  - **Warmup & BRL status**: Still 100% warmup (`last_ema_wr` `0.0005–0.0208`, `last_r_ref` `-0.28` to `0.0`; `warmup_rolling_vel` med `+0.0104`, max `+0.0363` across `ep 105–134`). Re-check as seeds enter `120k–160k` env steps (`seed_42` is at `106,860`).

### 2026-12-28 — Active Run `26_12_20` Locomotion Breakout Check (`ep 135–233`, `/phase-6-boost`)
- **Target Run**: `26_12_20` (active, post-`c0a6a20`, seeds 42–47, `ep 233`, `167,506–200,808` env steps/seed, `1,398/1,398` 100% warmup, `budget=[110.0]`, `actor=846`, `disciple=552` with `552/552` exact mirrors, `0` non-finite values, `0` log warning/error/NaN/Inf lines, `5.05 steps/s` active throughput, `96` video JSONs, `24` eval lines through `Eval @ Ep 200`).
- **Baselines**: `20_12_10` (`budget=[110.0]`) and `10_12_10_original` (`budget=[90.0]`), all strictly filtered to `role == "actor"`.
- **Comparison Basis**: Within-run `steps == 1000` episode buckets (`ep 101–134` → `ep 211–233`), `Eval @ Ep 200` + exact-episode video JSONs, and matched `120k–160k` / `160k–201k` env-step windows (`role == "actor"`, `steps == 1000`).
- **Within-Run `26_12_20` Progression (`role == "actor"`, `steps == 1000`)**:
  | Episode Bucket | `1k%` | `ret` med | `xv` med | `xv` mean | `xv` p90 | `xv` max | `>= 0.05` | `>= 0.09` | `>= 0.15` | `loss_total` med |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `ep 101–134` *(prior check)* | `94.1%` | `993.2` | `+0.0119` | `+0.0150` | `+0.0525` | `+0.1126` | `13.5%` | `1.0%` | `0.0%` | `5.19` |
  | `ep 135–160` | `97.4%` | `1003.6` | `+0.0228` | `+0.0207` | `+0.0756` | `+0.1049` | `19.7%` | `3.9%` | `0.0%` | `4.44` |
  | `ep 161–185` | `96.0%` | `1007.1` | `+0.0352` | `+0.0404` | `+0.0979` | `+0.1610` | `43.1%` | `11.1%` | `1.4%` | `3.77` |
  | `ep 186–210` | `92.0%` | `1012.3` | `+0.0614` | `+0.0688` | `+0.1447` | `+0.2038` | `56.5%` | `33.3%` | `8.7%` | `3.71` |
  | **`ep 211–233`** *(review snapshot)* | **`82.6%`** | — | **`+0.1000`** | — | — | — | — | **`54.4%`** | — | **`3.70`** |
- **Cross-Run Matched Env-Step Windows (`role == "actor"`, `steps == 1000`)**:
  | Window | Run ID | `n_1k / n_actor` (`1k%`) | `xv` med | `xv` mean | `p90` | `>= 0.09` | `>= 0.15` | `loss_total` med |
  | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `120k–160k` | `26_12_20` *(active)* | `115/123` (`93.5%`) | `+0.0533` | `+0.0552` | `+0.1221` | `23.5%` | `5.2%` | `3.74` |
  | `120k–160k` | `20_12_10` | `108/134` (`80.6%`) | `+0.0522` | `+0.0612` | `+0.1664` | `33.3%` | `15.7%` | `2.78` |
  | `120k–160k` | `10_12_10_original` | `112/132` (`84.8%`) | `+0.1390` | `+0.1412` | `+0.2350` | `70.5%` | `43.8%` | `3.56` |
  | `160k–201k` | `26_12_20` *(active, reviewed)* | `67/81` (`82.7%`) | `+0.0919` | `+0.1005` | `+0.2081` *(pre +2)* | `50.7%` | `22.7%` *(pre +2)* | `3.74` |
  | `160k–201k` | `20_12_10` | `114/146` (`78.1%`) | `+0.0918` | `+0.0926` | `+0.2065` | `51.8%` | `22.8%` | `3.16` |
  | `160k–201k` | `10_12_10_original` | `113/133` (`85.0%`) | `+0.1723` | `+0.1665` | `+0.2669` | `82.3%` | `58.4%` | `3.79` |
- **`Eval @ Ep 200` & Exact-Episode Video Scenarios (`n=6` seeds each, all `steps=1000`)**:
  - `Eval @ Ep 200`: `26_12_20` med **`1022.3`** / mean `1001.8` (`Std-Ant` med `1017.4`, `OOD` med `990.0`, steps med `154,623`) vs `20_12_10` med `1014.2` / mean **`1039.8`** (`Std-Ant` med `1004.6`, `OOD` med **`1023.7`**, steps med `134,913`).
  - Video JSONs (`Ep 200`, `xv_med` / `ret_med`):
    - `standard_ant`: `26_12_20` **`+0.0781 / 1022.3`** vs `20_12_10` `+0.0021 / 964.9`
    - `hexapod_6leg`: `26_12_20` **`+0.1110 / 1004.9`** vs `20_12_10` `+0.0524 / 987.1`
    - `spider_longleg`: `26_12_20` `+0.0543 / 1016.4` vs `20_12_10` **`+0.0984 / 1070.0`**
    - `harsh_random`: `26_12_20` `-0.0158 / 883.4` vs `20_12_10` **`-0.0109 / 979.4`**
- **Verdict**:
  - **Within-run vs `ep 134`**: **`Improved`** (clear sustained locomotion breakout across all 6 seeds; `xv_med +0.0119 → +0.1000`, `>= 0.09 m/s: 1.0% → 54.4%`, `last_ema_win_rate: 0.0005–0.0208 → 0.3201–0.4295`).
  - **Vs `20_12_10` (`160k–201k` env steps)**: **`Neutral / Too Early to Call`** (`xv_med` tied `+0.0919` vs `+0.0918`; `1k%` `82.7%` vs `78.1%` and `xv_mean` `+0.1005` vs `+0.0926` lean slightly ahead, while `>= 0.09` is `50.7%` vs `51.8%` and `loss_total` is `3.74` vs `3.16`).
  - **Vs `10_12_10_original` (`160k–201k` env steps)**: **`Behind`** on `x_velocity` (`+0.0919` vs `+0.1723`), confounded by `budget` (`110.0` vs `90.0`).
- **Caveats / Confounders (independently reviewed by `research` subagent)**:
  - **Active-run drift**: Between initial query (`1,396` rows, `xv_med +0.0959`) and independent review (`1,398` rows, `xv_med +0.0919`), +2 rows closed the small `xv_med` gap over `20_12_10`.
  - **Seed-coverage imbalance in `160k–201k`**: `26_12_20` has `n_actor=81` vs `146` (`20_12_10`) and `133` (`10_12_10_original`); specifically `seed_42=22` (only seed past `187k`), `seed_43=14`, `seed_44=16`, **`seed_45=4`** (`161.8k–166.5k`), `seed_46=10` (`160.6k–175.0k`), `seed_47=15`.
  - **Step-budget mismatch at `Ep 200`**: `26_12_20` had **`+19.7k` (+14.6%)** more env steps at `Eval @ Ep 200` (`154,623` vs `134,913`), yet trailed `20_12_10` on mean score (`1001.8` vs `1039.8`) and `OOD` median (`990.0` vs `1023.7`).
  - **`budget` mismatch vs `10_12_10_original`**: `budget=[90.0]` vs `[110.0]` in both `26_12_20` and `20_12_10`.
  - **Role-ratio history**: Overall `26_12_20` is `846:552` (`actor:disciple`) due to solo pre-ep-50 episodes, whereas `20_12_10` (`2402:2402`) and `10_12_10_original` (`1130:1130`) are 1:1 throughout; inside `160k–201k`, `26_12_20` is balanced `81:80`.
  - **Non-1k peak spike**: `seed_43` had `max=+1.1836 m/s` on a short episode in `ep 211–233`; its sustained `steps == 1000` max is `+0.1311 m/s`. Best sustained (`steps == 1000`) episode overall is `seed_46 ep 212` (`+0.2521 m/s`, `+12.61 m`, `ret=1121.4`).
  - **Still 100% warmup**: All 6 seeds remain `is_warmup=True` with `r_ref` in `[-0.06, 0.00]`; re-check once warmup exits and `seed_45` / `seed_46` complete `160k–201k`.

### 2026-12-28 — Active Run `26_12_20` Ep 234–272 Velocity, `Eval @ Ep 250` & Warmup-Exit Check
- **Target Run**: `26_12_20` (active, post-`c0a6a20`, seeds 42–47, ep `271–272`, `202,381–234,374` env steps/seed, **still 100% warmup** `1,630/1,630` with `budget=[110.0]` and `brl.warmup_episodes=300`; `actor=962`, `disciple=668` with `668/668` exact mirrors, `0` non-finite values, `0` log warning/error/NaN/Inf lines, `5.030 steps/s` active throughput, `120` video JSONs through `ep_00250`).
- **Baselines**: `20_12_10` (`budget=[110.0]`, exited warmup at ep `601`) and `10_12_10_original` (`budget=[90.0]`, never exited warmup).
- **Comparison Basis**: Within-run `role == "actor"` episode buckets (`ep 211–233` → `ep 251–280`), `Eval @ Ep 250` + exact-episode video JSONs (`n=6` seeds), matched `160k–201k` (now balanced) and `200k–235k` env-step windows, plus historical `20_12_10` event-time around warmup exit (`d = episode - 601`).
- **Within-Run `26_12_20` Progression (`role == "actor"`, `steps == 1000`)**:
  | Episode Bucket | `1k / n_act` (`1k%`) | `ret` med | `xv` med | `xv` mean | `p90` | `max` | `>= 0.09` | `>= 0.15` | `loss_total` med |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `ep 211–233` *(prior)* | `57/69` (`82.6%`) | `1027.0` | `+0.1000` | `+0.1068` | `+0.2173` | `+0.2521` | `54.4%` | `24.6%` | `3.70` |
  | `ep 234–250` | `42/51` (`82.4%`) | `1025.3` | `+0.0858` | `+0.1050` | `+0.2194` | `+0.2929` | `45.2%` | `23.8%` | `3.83` |
  | **`ep 251–280`** | `50/65` (`76.9%`) | **`1045.3`** | **`+0.1241`** | **`+0.1405`** | **`+0.2872`** | **`+0.3363`** | **`64.0%`** | **`42.0%`** | `3.81` |
  - Best sustained (`steps == 1000`) episodes in `ep >= 234`: `seed_44 ep 258` (`+0.3363 m/s`, `+16.82 m`, `ret=1167.9`), `seed_47 ep 268` (`+0.3305 m/s`, `+16.53 m`, `ret=1232.8`), `seed_47 ep 258` (`+0.3004 m/s`, `+15.02 m`, `ret=1185.9`).
- **Cross-Run Matched Env-Step Windows (`role == "actor"`, `steps == 1000`)**:
  | Window | Run ID | `1k / n_act` (`1k%`) | `xv` med | `xv` mean | `p90` | `>= 0.09` | `>= 0.15` | `loss` med |
  | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `160k–201k` | `26_12_20` *(active, balanced)* | `114/137` (`83.2%`) | **`+0.0945`** | **`+0.1034`** | `+0.2110` | `51.8%` | **`23.7%`** | `3.77` |
  | `160k–201k` | `20_12_10` | `114/146` (`78.1%`) | `+0.0918` | `+0.0926` | `+0.2065` | `51.8%` | `22.8%` | `3.16` |
  | `160k–201k` | `10_12_10_original` | `113/133` (`85.0%`) | `+0.1723` | `+0.1665` | `+0.2669` | `82.3%` | `58.4%` | `3.79` |
  | `200k–235k` | `26_12_20` *(active, partial s45/46)* | `48/64` (`75.0%`) | **`+0.1277`** | **`+0.1420`** | **`+0.2835`** | `58.3%` | **`43.8%`** | `3.81` |
  | `200k–235k` | `20_12_10` | `102/113` (`90.3%`) | `+0.1031` | `+0.1052` | `+0.1984` | `58.8%` | `26.5%` | `3.51` |
  | `200k–235k` | `10_12_10_original` | `93/118` (`78.8%`) | `+0.1679` | `+0.1733` | `+0.3016` | `82.8%` | `58.1%` | `3.95` |
- **`Eval @ Ep 250` & Exact-Episode Video Scenarios (`n=6` seeds each, all `steps_med=1000`)**:
  - `26_12_20` `Eval @ Ep 250`: `s42: 1006.92`, `s43: 979.62`, `s44: 1070.10` *(NEW BEST)*, `s45: 1024.25` *(NEW BEST)*, `s46: 1143.74` *(NEW BEST)*, `s47: 1116.32` *(NEW BEST)*.
  - Video JSONs (`Ep 250`, `ret_med` / `xv_med`):
    - `standard_ant`: `26_12_20` **`1081.5 / +0.1275`** vs `20_12_10` `997.2 / +0.0610`
    - `spider_longleg`: `26_12_20` **`1161.7 / +0.2376`** vs `20_12_10` `981.2 / +0.0166`
    - `hexapod_6leg`: `26_12_20` **`1017.5 / +0.0784`** vs `20_12_10` `950.2 / +0.0681`
    - `harsh_random`: `26_12_20` **`975.4 / +0.0373`** vs `20_12_10` `954.1 / +0.0033`
- **Warmup-Exit Status & Historical Reference (`20_12_10`)**:
  - `26_12_20` has **NOT exited warmup yet** (`brl.warmup_episodes=300`, all 6 seeds `is_warmup=True`, `budget=[110.0]`). What changed recently is **`r_ref > 0` onset on 4/6 seeds**: `seed_46` ep `257` (`198,291` steps, last `47.90`), `seed_44` ep `260` (`211,359`, last `44.83`), `seed_43` ep `265` (`213,551`, last `125.37`), `seed_47` ep `265` (`214,165`, last `89.64`). `seed_42` (`0.00`) and `seed_45` (`-0.04`) are still at zero.
  - Historical `20_12_10` warmup exit (`episode=601`, all 6 seeds, `role == "actor"`):
    - `d=[-20,-1]`: `1k%=90.0%`, `stp_m=964.4`, `ret_med=1495.5`, `xv_1k_med=+0.6086`, `wr=0.719`, `bud=110.0`
    - `d=[0,+19]`: `1k%=84.4%`, `stp_m=924.9`, `ret_med=1401.0`, `xv_1k_med=+0.5228` *(dip)*, `wr=0.457`, `bud=364.8`
    - `d=[+20,+49]`: `1k%=76.7%`, `stp_m=899.7`, `ret_med=1480.7`, `xv_1k_med=+0.5960` *(recovered)*, `wr=0.461`, `bud=695.7`
- **Verdict**: **`Improved`** on forward velocity (`ep 211–233 → ep 251–280`: `xv_med +0.1000 → +0.1241`, `>= 0.15 m/s: 24.6% → 42.0%`), **`Eval @ Ep 250`** (swept all 4 video scenarios vs `20_12_10`), and **`200k–235k` matched-step velocity** vs `20_12_10` (`+0.1277` vs `+0.1031`). **`Inconclusive` on `26_12_20` warmup-exit effect** because warmup has not ended yet (`ep 300` threshold).
- **Caveats / Confounders**:
  - `200k–235k` seed balance in `26_12_20` is skewed (`seed_45=1`, `seed_46=7`, `seed_42=20`); re-check once all 6 seeds pass `235k`.
  - Mild survival trade-off (`1k%` slipped `82.6% → 76.9%` in `ep 251–280` as speed rose; `20_12_10` stayed at `90.3%` in `200k–235k`).
  - `26_12_20` will exit warmup at `ep 301` — much earlier/slower than `20_12_10` (`ep 601`, `~0.61 m/s`). Monitor `ep 301–350` closely.
  - `10_12_10_original` still leads at `200k–235k` (`+0.1679`), confounded by `budget=[90.0]` vs `[110.0]`.

---

## 5. Anomalies, Regressions & Open Investigations

- **`10_12_10` survival & BRL reference collapse at high steps**: Despite reaching the highest tail velocity (`1.059 m/s`) and highest single-seed best score (`1737.5`), tail-20 survival dropped to `283.9` steps (vs `840.3` in `10_12_10_original` and `819.5` in `20_12_10`), `last_ema_wr` collapsed to `0.000–0.028`, and `last_r_ref` is `0.0` across all 6 seeds. Worth inspecting with `/phase-6-boost` (check episode logs around the drop and any config/reward shift during resume).
- **`25_12_12` high survival, very low locomotion**: Tail-20 survival is `937.4` steps with high return (`952.4`), yet `x_velocity` is only `0.059 m/s` (`dist=2.35 m`) and `last_ema_wr` is `0.004–0.083`. Consistent with standing/low-movement policy in early-mid episodes (147–148 eps) or altered reward/exploration settings.
- **Always filter `role == "actor"` for Arena statistical tests** (added 2026-12-26): `role == "disciple"` rows are exact mirrors of partner `actor` trajectories and will double-count H2/late-episode statistics if pooled.
- **`26_12_20` post-`c0a6a20` status (active, ep 271–272)**: Healthy (`0` non-finite values, `0` log warnings/errors/NaN/Inf lines, `5.030 steps/s` active, `668/668` disciple mirrors). **Velocity accelerating**: `steps == 1000` `xv_med` rose `+0.1000 → +0.1241` (`>= 0.15 m/s`: `24.6% → 42.0%`, `max +0.3363`), and `26_12_20` swept all 4 `Ep 250` video scenarios vs `20_12_10` (e.g. `spider_longleg` `+0.2376 / 1161.7` vs `+0.0166 / 981.2`). **Still 100% warmup** (`1,630/1,630`, `budget=[110.0]`, `brl.warmup_episodes=300`), though 4/6 seeds (`43, 44, 46, 47`) just turned `r_ref > 0` (`44.8–125.4`). Re-check after `ep 301` when warmup exits (`seed_45`/`seed_46` also underrepresented in `200k–235k`).
- **`26_12_09` early progress & seed variance (stopped at ep 119–120)**: Through ep 99–100 (still 100% warmup), `26_12_09` reached the 1000-step median cap (`tail-20` `steps` `362.1 → 745.3`, `return` `289.5 → 666.5`, `loss_total` `6.91 → 6.17`), and the 4 seeds that completed `Eval @ Ep 100` jumped to `995.5–1042.0` (`Std-Ant` and `OOD` both near ~1000–1049). Forward locomotion remains near `0 m/s` (`tail-20` `dist=-0.24 m`, `xv=+0.015 m/s`), matching the typical early-warmup standing plateau seen in `20_12_10` (see §4 entry). Env-step skew persists (`seed_45`: `21,194` vs `seed_47`: `50,769`). Note: includes commit `2e18a52` (`tweak torque control`, already in workspace at launch before commit at `12:59:52`).

---

## 6. Key Takeaways & Next Experiments

- **`20_12_10` is the strongest balanced baseline so far**: At 794 episodes (~650k–684k steps), all 6 seeds maintained high survival (`819.5` steps), strong locomotion (`29.97 m`, `0.749 m/s`), low loss (`2.91`), high `r_ref` (`1579–1731`), and healthy BRL equilibrium (`ema_win_rate` median `0.493`, close to target `0.50`).
- **Next recommended checks**:
  1. Run `/phase-6-boost compare 10_12_10_original vs 20_12_10 vs 10_12_10 at matched steps (300k, 650k)` to separate step-budget effects from code/config changes.
  2. Re-snapshot `26_12_09` once all seeds pass ~150–300 episodes to compare cleanly against `25_12_12` and `10_12_10_original`.

---

## 7. Standard Read-Only Observation Commands (Windows PowerShell 5.1)

```powershell
# Quick status snapshot across all runs in outputs/
.\.venv\Scripts\python.exe -c "import json, pathlib; pjs=sorted(pathlib.Path('outputs').glob('*/checkpoints/seed_*/progress.json')); print(f'Found {len(pjs)} progress.json files'); [print(p.parent.parent.parent.name, p.parent.name, 'ep=', d.get('completed_episodes'), 'steps=', d.get('total_env_steps'), 'best=', round(d['best_composite_score'],1) if isinstance(d.get('best_composite_score'),(int,float)) else None, 'wr=', round(d['last_ema_win_rate'],3) if isinstance(d.get('last_ema_win_rate'),(int,float)) else None) for p in pjs for d in [json.loads(p.read_text(encoding='utf-8'))]]"
```

---

## 8. Cross-Phase Dependencies & Gotchas

- **Upstream (read-only)**:
  - **Phase 0 (`config/`)**: Config schema & `resolve_ant_brl_config` semantics (e.g., `pure_raw_reward_mode`, `brl.num_params`).
  - **Phase 4 (`experiments/train_*.py`)**: Output schema for `progress.json`, `seed_*_progress.jsonl`, and `seed_*.log`.
  - **Phase 5 (`experiments/plot_progress.py`, `experiments/video_recorder.py`, `spider_viewer.py`)**: Plot/stats JSON outputs and `videos/<run>/*/*/*.json` metadata.
- **Gotchas**:
  - Always check `is_warmup`, `pure_raw_reward_mode`, and `total_env_steps` before comparing returns across runs.
  - `outputs/` and `videos/` are gitignored; do not assume past runs exist on other machines.
  - If inspecting `.pt` checkpoints for embedded `config`, `torch.load(..., weights_only=False)` should only be used on trusted local files.

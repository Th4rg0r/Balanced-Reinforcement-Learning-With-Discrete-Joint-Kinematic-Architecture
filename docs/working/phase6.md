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
| `29_12_14` | **Active** (updating) | Arena, fresh | 42–47 (6) | 358–359 | 273,466 – 288,518 | `2026-12-29 13:55` → `2026-12-31 20:25` | 992.6–1049.1 med / 1095.9 | 144+ | Post-`3194b4c` run (symmetric leg friction `1.0 0.5 0.5`, `random_spawn_yaw: true`, `support [-6,28]`, `warmup=400`, `min_win_vel=0.15`); 100% warmup, **slow upward `xv` trend confirmed** (`ep 200–359` $\rho=+0.252$, $p=2.38\times 10^{-8}$; `275k–300k` med `+0.0242`; new sustained peak `s42 ep 347`: `+0.1656 m/s`); all 6 seeds $\rho>0$ (`s45`/`s44`/`s43` $p<0.002$) |
| `26_12_20` | Stopped / Past | Arena, fresh | 42–47 (6) | 408–409 | 326,907 – 352,839 | `2026-12-26 20:01` → `2026-12-29 13:44` | 1188.6 / 1351.0 | 192 | Post-`c0a6a20` run (stopped at `13:44`); `wr` `0.466/0.619/0.636`, `r_ref` `1101.5/1113.3/1208.6`; `Eval @ Ep 400` med `1160.0` / max `1351.0` |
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
| `29_12_14` *(active, ep 159–160)* | 159–160 | 92,498 | 940.5 *(act)* | 0.41 *(act)* | 0.011 *(act)* | 977.5 *(act)* | 5.83 *(act)* | 0.000 / 0.005 / 0.030 | -0.6 / -0.1 / -0.0 |
| `26_12_20` *(stopped, ep 408–409)* | 408–409 | 352,839 | 1087.8 | 13.47 | 0.306 | 895.5 | 3.85 | 0.466 / 0.619 / 0.636 | 1101.5 / 1113.3 / 1208.6 |
| `26_12_09` *(stopped)* | 119–120 | 68,138 | 902.1 | 0.60 | 0.025 | 922.2 | 5.59 | 0.021 / 0.074 / 0.114 | -0.6 / -0.2 / -0.0 |
| `25_12_12` | 147–148 | 112,348 | 952.4 | 2.35 | 0.059 | 937.4 | 3.12 | 0.004 / 0.041 / 0.083 | 4.5 / 14.2 / 149.4 |
| `20_12_10` | 794 | 683,839 | 1370.2 | 29.97 | 0.749 | 819.5 | 2.91 | 0.364 / 0.493 / 0.525 | 1579.1 / 1670.6 / 1731.3 |
| `10_12_10` | 4,391–4,392 | 2,130,582 | 520.5 | 14.59 | 1.059 | 283.9 | 3.89 | 0.000 / 0.008 / 0.028 | 0.0 / 0.0 / 0.0 |
| `10_12_10_original` | 360–361 | 321,477 | 896.2 | 7.24 | 0.202 | 840.3 | 3.67 | 0.336 / 0.467 / 0.512 | 123.5 / 288.0 / 762.8 |

### Per-Seed Breakdown (`26_12_20` — Active Run Snapshot, `2026-12-29 12:22`)

| Seed | Episodes | Env Steps | `best_composite_score` | `last_ema_wr` | `last_r_ref` | Latest **actor** `budget` (ep) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 42 | 401 | 345,146 | `1129.7` | 0.6655 | 1101.88 | `2344.94` (ep 401) |
| 43 | 400 | 334,610 | `1247.6` | 0.6270 | 1073.11 | `367.45` (ep 400) |
| 44 | 400 | 333,506 | `1117.2` | 0.4201 | 1107.33 | `662.33` (ep 399) |
| 45 | 400 | 319,416 | `1082.9` | 0.6183 | 1084.25 | `835.19` (ep 399) |
| 46 | 400 | 319,474 | `1351.0` | 0.4931 | 1132.71 | `525.02` (ep 400) |
| 47 | 401 | 341,141 | `1331.0` | 0.5576 | 1192.70 | `1889.44` (ep 400) |

*(Prior `26_12_20` snapshots at ep 233, ep 271–272, ep 284–285, ep 299–300, ep 311–312, and ep 368–369 superseded. Note: always read `budget` from `role == "actor"` rows, as `role == "disciple"` rows mirror the partner actor's budget.)*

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

### 2026-12-28 — Active Run `26_12_20` Recent Progress Check (`ep 272–285`, `/phase-6-boost`)
- **Target Run**: `26_12_20` (active, post-`c0a6a20`, seeds 42–47, ep `284–285`, `215,908–244,807` env steps/seed, **still 100% warmup** `1,706/1,706` with `budget=[110.0]` and `brl.warmup_episodes=300`; `actor=1,000`, `disciple=706` with `706/706` exact mirrors, `0` non-finite values, `0` log warning/error/NaN/Inf lines, `5.027 steps/s` active actor / `5.001` all, `120` video JSONs through `ep_00250`, `30` eval lines through `Eval @ Ep 250`).
- **Baselines**: `20_12_10` (`budget=[110.0]`, `role == "actor"`) and `10_12_10_original` (`budget=[90.0]`, `role == "actor"`).
- **Comparison Basis**: Within-run `role == "actor"` (`steps == 1000`) comparing `ep 251–271` vs `ep 272–284` (and `ep 272–285` drift), per-seed breakdown, and matched `200k–235k` / `200k–244k` env-step windows.
- **Within-Run `26_12_20` Progression (`role == "actor"`, `steps == 1000`)**:
  | Episode Bucket | `1k / n_act` (`1k%`) | `ret` med | `xv` min / Q1 | `xv` med | `xv` mean | `p90` / `max` | `>= 0.09` | `>= 0.15` | `>= 0.20` | `loss` med |
  | :--- | ---: | ---: | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
  | `ep 251–271` | `50/63` (`79.4%`) | `1045.3` | `-0.0547 / +0.0591` | **`+0.1241`** | **`+0.1405`** | **`+0.2872 / +0.3363`** | **`64.0%`** | `42.0%` | **`26.0%`** | **`3.81`** |
  | `ep 272–284` | `28/39` (`71.8%`) | **`1052.9`** | **`+0.0341 / +0.0747`** | `+0.1017` | `+0.1290` | `+0.2079 / +0.3146` | `57.1%` | **`42.9%`** | `10.7%` | `3.91` |
  | `ep 272–285` *(+s42 drift)* | `29/40` (`72.5%`) | `1046.4` | `+0.0341 / +0.0734` | `+0.0934` | `+0.1262` | `+0.2052 / +0.3146` | `55.2%` | `41.4%` | `10.3%` | `3.91` |
  - **Per-seed `xv_1k_med` (`ep 251–271 → ep 272+`, 3 up / 3 down)**: `s43: +0.1314 → +0.1999 (+0.0685)`, `s46: +0.1072 → +0.1888 (+0.0816, ep 277 +0.3146 m/s)`, `s45: +0.0624 → +0.0852 (+0.0227, 7/7 1k%)` vs `s42: +0.1129 → +0.0461 (-0.0668)`, `s44: +0.1527 → +0.1309 (-0.0218)`, `s47: +0.2788 → +0.1843 (-0.0945)`.
  - **`r_ref` & `ema_win_rate` bifurcation**: `s43` (`r_ref: 125.4 → 271.3`, `wr: 0.580 → 0.618`) and `s47` (`r_ref: 89.6 → 207.3`, `wr: 0.489 → 0.563`) surged; `s46` flat (`47.9`), `s44` dipped (`44.8 → 38.1`, `wr: 0.377 → 0.312`), `s42` (`0.00`, `wr: 0.371 → 0.262`) and `s45` (`-0.04`, `wr: 0.364 → 0.357`) remain near zero.
- **Cross-Run Matched Env-Step Windows (`role == "actor"`, `steps == 1000`)**:
  | Window | Run ID | `1k / n_act` (`1k%`) | `ret` med | `xv` med | `xv` mean | `p90` | `>= 0.09` | `>= 0.15` | `>= 0.20` | `loss` med |
  | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `200k–235k` | `26_12_20` *(active)* | `72/96` (`75.0%`) | `1045.8` | **`+0.1302`** | **`+0.1418`** | **`+0.2782`** | **`61.1%`** | **`45.8%`** | **`20.8%`** | `3.86` |
  | `200k–235k` | `20_12_10` | `102/113` (`90.3%`) | `1058.8` | `+0.1031` | `+0.1052` | `+0.1984` | `58.8%` | `26.5%` | `9.8%` | **`3.51`** |
  | `200k–235k` | `10_12_10_original` | `93/118` (`78.8%`) | `1059.3` | `+0.1679` | `+0.1733` | `+0.3016` | `82.8%` | `58.1%` | `32.3%` | `3.95` |
  | `200k–244k` | `26_12_20` *(active)* | `76/101` (`75.2%`) | `1044.3` | **`+0.1241`** | **`+0.1372`** | **`+0.2766`** | `57.9%` | **`43.4%`** | **`19.7%`** | `3.86` |
  | `200k–244k` | `20_12_10` | `128/142` (`90.1%`) | `1063.1` | `+0.1072` | `+0.1114` | `+0.2096` | **`60.2%`** | `29.7%` | `14.8%` | **`3.51`** |
  | `200k–244k` | `10_12_10_original` | `117/151` (`77.5%`) | `1054.1` | `+0.1609` | `+0.1699` | `+0.2906` | `83.8%` | `58.1%` | `30.8%` | `3.95` |
- **Verdict**:
  - **Within-run vs `ep 251–271`**: **`Neutral / Mixed`** (no new velocity breakout; `xv_med` dipped `+0.1241 → +0.1017` [`+0.0934` w/ `ep 285`], `>= 0.20` dropped `26.0% → 10.7%`, and `1k%` slipped `79.4% → 71.8%`; positives are higher `min`/`Q1`, `s43`/`s47` `r_ref` surge, and `s46 ep 277` `+0.3146 m/s`).
  - **Vs `20_12_10` (`200k–235k` / `200k–244k`)**: **`Ahead on speed, Behind on survival & loss`** (`xv_med`, `>= 0.15`, `p90` remain clearly ahead; `1k%` is `~75%` vs `~90%` and `loss_med` is `3.86` vs `3.51`).
  - **Vs `10_12_10_original`**: **`Behind on speed`**, confounded by `budget=[90.0]` vs `[110.0]`.
- **Caveats / Confounders (independently verified by `research` subagent)**:
  - **Small window (`ep 272–284`)**: only `39` actor rows (`28` at `1k` steps), no new eval/video checkpoint until `Eval @ Ep 300`.
  - **Seed imbalance in `26_12_20` env-step windows**: `200k–244k` has `{42:26, 43:17, 44:19, 45:8, 46:13, 47:18}` (`s42` >3× `s45`, only `s42` past `231k`); baselines are evenly balanced (`18–23` in `200k–235k`, `23–28` in `200k–244k`).
  - **Concentrated `r_ref` surge**: driven by just 2 seeds (`s43`, `s47`).
  - **Warmup & short-episode spikes**: all checked rows are `is_warmup=True` (`ep 301` exit is imminent); all-actor `xv_med` (`+0.1559`) is inflated by `11/40` short episodes (`s42 ep 283`: `+0.5378 m/s`, `113` steps).
  - **Active-run drift**: `s42` (`actor`, `xv=+0.0461`) and `s45` (`disciple` mirror) finished `ep 285` at `2026-12-28T15:27:04Z` during review (`200k–244k` unaffected since `244,807 > 244,000`).

### 2026-12-28 — Active Run `26_12_20` Progress Check (`ep 285–300`, `Eval @ Ep 300` Partial)
- **Target Run**: `26_12_20` (active, post-`c0a6a20`, seeds 42–47, ep `299–300`, `227,695–259,043` env steps/seed, **still 100% warmup** `1,796/1,796` with `budget=[110.0]` and `brl.warmup_episodes=300`; `actor=1,045`, `disciple=751` with `751/751` exact mirrors, `0` non-finite values, `0` log warning/error/NaN/Inf lines, `5.023 steps/s` active actor / `4.998` all, `122` video JSONs, `32` eval lines).
- **Baselines**: `20_12_10` (`budget=[110.0]`, `role == "actor"`) and `10_12_10_original` (`budget=[90.0]`, `role == "actor"`).
- **Comparison Basis**: Within-run `role == "actor"` (`steps == 1000`) comparing `ep 285+` vs `ep 272–284` and `ep 251–271`, matched `200k–250k` / `225k–259k` env-step windows, plus `Eval @ Ep 300` (`s42`/`s43` completed) and step-unmatched `ep 251–300` context.
- **Within-Run `26_12_20` Progression (`role == "actor"`, `steps == 1000`)**:
  | Episode Bucket | `1k / n_act` (`1k%`) | `ret` med | `xv` min / Q1 | `xv` med | `xv` mean | `p90` / `max` | `>= 0.09` | `>= 0.15` | `>= 0.20` | `loss` med |
  | :--- | ---: | ---: | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
  | `ep 251–271` | `50/63` (`79.4%`) | `1045.3` | `-0.0547 / +0.0591` | **`+0.1241`** | **`+0.1405`** | **`+0.2872`** / `+0.3363` | `64.0%` | `42.0%` | **`26.0%`** | **`3.81`** |
  | `ep 272–284` | `28/39` (`71.8%`) | **`1052.9`** | **`+0.0341 / +0.0747`** | `+0.1017` | `+0.1290` | `+0.2079` / `+0.3146` | `57.1%` | **`42.9%`** | `10.7%` | `3.91` |
  | `ep 285+` | `40/46` (**`87.0%`**) | `1052.8` | `+0.0154 / +0.0601` | `+0.1125` | `+0.1177` | `+0.1807` / **`+0.3935`** | **`65.0%`** | `30.0%` | `10.0%` | `3.93` |
  - **Best sustained (`steps == 1000`, `ep >= 272`)**: `seed_43 ep 290` (**`+0.3935 m/s`**, `+19.67 m`, `ret=1267.0`), `seed_46 ep 277` (`+0.3146 m/s`, `+15.73 m`, `ret=1200.9`), `seed_43 ep 286` (`+0.2781 m/s`, `+13.91 m`, `ret=1163.1`).
  - **Per-seed `xv_1k_med` (`ep 251–271 → ep 272–284 → ep 285+`)**: `s42: +0.1129 → +0.0515 → +0.0432`, `s43: +0.1314 → +0.1999 → +0.1771`, `s44: +0.1527 → +0.1309 → +0.1060`, `s45: +0.0624 → +0.0852 → +0.0905`, `s46: +0.1072 → +0.1888 → +0.1508`, `s47: +0.2788 → +0.1843 → +0.0989`.
  - **`r_ref` & `ema_win_rate` progression (since `ep 284–285`)**: median `ema_win_rate` rose `0.399 → 0.528` (`s42: 0.2618 → 0.4125`, `s44: 0.3120 → 0.5268`, `s46: 0.4412 → 0.5301`, `s47: 0.5630 → 0.6653`, `s45: 0.3569 → 0.3807`, `s43: 0.6178 → 0.5397`); median `r_ref` rose `43.0 → 72.8` (`s43: 271.3 → 398.5`, `s47: 207.3 → 387.9`, `s46: 47.9 → 89.1`, `s44: 38.1 → 56.4`; `s42: 0.00`, `s45: -0.04`).
- **`Eval @ Ep 300` (partial 2/6 seeds completed)**:
  - `26_12_20` `seed_42`: **`+1044.34`** (`Std-Ant +997.1`, `OOD +1091.5`, **NEW BEST**, `259,043` steps) vs `20_12_10` `+1126.28` (`231,005` steps).
  - `26_12_20` `seed_43`: **`+1118.06`** (`Std-Ant +1221.1`, `OOD +1015.0`, **NEW BEST**, `243,258` steps) vs `20_12_10` `+1052.29` (`224,713` steps).
  - Video JSONs (`ep_00300`): only `2` rendered so far in `26_12_20` (`standard_ant`: `ret=1156.3, xv=+0.2731`; `spider_longleg`: `ret=1008.6, xv=+0.0665`) vs `24/24` in `20_12_10` (`standard_ant` med `1056.6/+0.1077`, `spider_longleg` med `1111.5/+0.1492`, `hexapod_6leg` med `1032.2/+0.0812`, `harsh_random` med `979.4/+0.0088`).
- **Cross-Run Matched Env-Step Windows (`role == "actor"`, `steps == 1000`)**:
  | Window | Run ID | `1k / n_act` (`1k%`) | `ret` med | `xv` med | `xv` mean | `p90` | `>= 0.09` | `>= 0.15` | `>= 0.20` | `loss` med |
  | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `200k–250k` | `26_12_20` *(active)* | `111/142` (`78.2%`) | `1049.1` | `+0.1150` | **`+0.1330`** | **`+0.2728`** | `61.3%` | **`39.6%`** | `17.1%` | `3.87` |
  | `200k–250k` | `20_12_10` | `144/161` (**`89.4%`**) | **`1067.4`** | **`+0.1160`** | `+0.1208` | `+0.2318` | **`63.2%`** | `34.7%` | **`18.8%`** | **`3.51`** |
  | `200k–250k` | `10_12_10_original` | `134/173` (`77.5%`) | `1054.0` | `+0.1607` | `+0.1694` | `+0.2907` | `84.3%` | `57.5%` | `31.3%` | `3.94` |
  | `225k–259k` | `26_12_20` *(active, skew)* | `49/60` (`81.7%`) | `1045.2` | `+0.1007` | `+0.1164` | `+0.2148` | `55.1%` | `30.6%` | `14.3%` | `3.91` |
  | `225k–259k` | `20_12_10` | `96/108` (**`88.9%`**) | **`1088.3`** | **`+0.1395`** | **`+0.1485`** | **`+0.2710`** | **`72.9%`** | **`45.8%`** | **`32.3%`** | **`3.52`** |
  | `225k–259k` | `10_12_10_original` | `90/120` (`75.0%`) | `1047.3` | `+0.1594` | `+0.1646` | `+0.2659` | `85.6%` | `60.0%` | `28.9%` | `3.90` |
  - *Context (step-unmatched `ep 251–300`)*: `26_12_20` `xv_med +0.1145` (`1k% 79.7%`, `>=0.15: 38.1%`) vs `20_12_10` `+0.1021` (`1k% 83.3%`, `>=0.15: 23.2%`).
- **Verdict**:
  - **Within-run progress**: **`Modest Improvement / Consolidating`** (survival rebounded `71.8% → 87.0%`, `r_ref` and `ema_win_rate` jumped across most seeds, `s42`/`s43` hit `Eval @ Ep 300` **NEW BEST**, and `s43 ep 290` set a new sustained speed peak `+0.3935 m/s`; however, median speed is consolidating around `~0.11 m/s` rather than breaking out further).
  - **Vs `20_12_10` (env-step aligned)**: **`Neutral on 200k–250k speed, Behind on 225k–259k speed & survival/loss`** (`200k–250k` `xv_med` tied `+0.1150` vs `+0.1160`; `225k–259k` trails `+0.1007` vs `+0.1395` with heavy `s42` skew).
  - **Vs `10_12_10_original`**: **`Behind on speed`**, confounded by `budget=[90.0]` vs `[110.0]`.
- **Caveats / Confounders**:
  - **Seed imbalance in `225k–259k`**: `26_12_20` has `{42:19, 43:11, 44:12, 45:3, 46:4, 47:11}` — dominated by `s42`, currently the slowest seed (`+0.0432 m/s` in `ep 285+`).
  - **Step-budget mismatch at `Eval @ Ep 300`**: `26_12_20` `s42`/`s43` have `+28.0k` / `+18.5k` more env steps than `20_12_10` `s42`/`s43` at Ep 300.
  - **Partial `Eval @ Ep 300`**: 4/6 seeds (`s44–s47`) are at ep 299 and pending eval/videos.
  - **Imminent warmup exit (`ep 301`)**: All 6 seeds are still `is_warmup=True` (`budget=[110.0]`); expect transient turbulence as `Balancer`/`Tweaker` engage after `ep 300`.

### 2026-12-28 — Active Run `26_12_20` Warmup-Exit & Full `Eval @ Ep 300` Check (`ep 301–312`)
- **Target Run**: `26_12_20` (active, post-`c0a6a20`, seeds 42–47, ep `311–312`, `239,168–269,470` env steps/seed, `1,870` JSONL rows, `actor=1,082`, `disciple=788` with `788/788` exact mirrors, `0` non-finite values, `0` log warning/error/NaN/Inf lines, `5.015 steps/s` active actor / `4.990` all, `144` video JSONs, `36` eval lines). **All 6 seeds have now exited warmup** (`is_warmup=False` on `41` rows: `s42`/`s47` at `ep 301`, `s43` at `ep 304`, `s44` at `ep 307`, `s45`/`s46` at `ep 311`).
- **Baselines**: `20_12_10` (`budget=[110.0]`, exited warmup at `ep 601`) and `10_12_10_original` (`budget=[90.0]`), strictly filtered to `role == "actor"`.
- **Comparison Basis**: Within-run `ep 285–300` (pre-exit) vs `ep 301+` (post-exit), full `Eval @ Ep 300` + companion video JSONs (`n=6` seeds), matched `200k–269k` / `225k–269k` / `240k–269k` env-step windows, and event-time around warmup exit (`d = ep - exit_ep`).
- **Within-Run `26_12_20` Progression (`role == "actor"`, `steps == 1000`)**:
  | Episode Bucket | `1k / n_act` (`1k%`) | `ret` med | `xv` med | `xv` mean | `p90` / `max` | `>= 0.09` | `>= 0.15` | `>= 0.20` | `loss` med | `r_ref` med |
  | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
  | `ep 251–271` | `50/63` (`79.4%`) | `1045.3` | `+0.1241` | `+0.1405` | `+0.2872 / +0.3363` | `64.0%` | `42.0%` | `26.0%` | `3.81` | `0.0` |
  | `ep 272–284` | `28/39` (`71.8%`) | `1052.9` | `+0.1017` | `+0.1290` | `+0.2079 / +0.3146` | `57.1%` | `42.9%` | `10.7%` | `3.91` | `47.9` |
  | `ep 285–300` | `42/48` (`87.5%`) | `1053.3` | `+0.1125` | `+0.1174` | `+0.1784 / +0.3935` | **`66.7%`** | `28.6%` | `9.5%` | `3.94` | `47.9` |
  | **`ep 301+`** | `32/35` (**`91.4%`**) | **`1076.9`** | **`+0.1350`** | **`+0.1671`** | **`+0.3636 / +0.4627`** | `65.6%` | **`43.8%`** | **`34.4%`** | `3.92` | **`1031.3`** |
  - **Best sustained (`steps == 1000`, `ep >= 285`)**: `s47 ep 308` (**`+0.4627 m/s`**, `+23.14 m`, `ret=1365.3`, `bud=158.1`), `s43 ep 301` (`+0.4079 m/s`, `+20.40 m`, `ret=1294.8`, `warm=True`), `s43 ep 303` (`+0.4071 m/s`), `s43 ep 290` (`+0.3935 m/s`), `s43 ep 310` (`+0.3698 m/s`, `bud=250.6`).
  - **Per-seed `xv_1k_med` (`ep 285–300 → ep 301+`, 5/6 up)**: `s42: +0.0432 → +0.0710`, `s43: +0.1771 → +0.3258`, `s45: +0.0905 → +0.0961`, `s46: +0.1412 → +0.1666`, `s47: +0.1018 → +0.1738` (only `s44` dipped `+0.1060 → +0.0818`).
  - **Post-exit BRL state**: `last_r_ref` jumped to `1031.3–1085.8` (med `1057.4`), `last_ema_wr` `0.387–0.642` (med `0.460`), and `budget` began rising (`s42`/`s47`: `184.5`, `s43`/`s46`: `139.0`, `s44`/`s45`: `110.0`).
- **Full `Eval @ Ep 300` & Video Scenarios (`n=6` seeds each, all `steps_med=1000`)**:
  - `26_12_20` scores: `s42: 1044.34`, `s43: 1118.06`, `s44: 1027.35`, `s45: 999.36`, `s46: 958.45`, `s47: 1109.46` (med **`1035.8`**, mean **`1042.8`**) vs `20_12_10` `[1126.28, 1052.29, 1018.79, 1033.37, 1076.91, 1098.34]` (med **`1064.6`**, mean **`1067.7`**).
  - Video JSONs (`ep_00300`, `ret_med / xv_med`):
    - `standard_ant`: `26_12_20` `1028.4 / +0.1201` vs `20_12_10` `1056.6 / +0.1077` *(faster, slightly lower ret)*
    - `hexapod_6leg`: `26_12_20` **`1044.1 / +0.1594`** vs `20_12_10` `1032.2 / +0.0812`
    - `spider_longleg`: `26_12_20` `1020.4 / +0.0837` vs `20_12_10` **`1111.5 / +0.1492`**
    - `harsh_random`: `26_12_20` `949.4 / +0.0503` vs `20_12_10` **`979.4`** / `+0.0088` *(faster, slightly lower ret)*
- **Cross-Run Matched Env-Step Windows (`role == "actor"`, `steps == 1000`)**:
  | Window | Run ID | `1k / n_act` (`1k%`) | `ret` med | `xv` med | `xv` mean | `p90` / `max` | `>= 0.09` | `>= 0.15` | `>= 0.20` | `loss` med |
  | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
  | `200k–269k` | `26_12_20` *(active)* | `150/184` (`81.5%`) | `1053.3` | `+0.1188` | **`+0.1381`** | **`+0.2786 / +0.4627`** | `62.0%` | `39.3%` | `20.0%` | `3.88` |
  | `200k–269k` | `20_12_10` | `200/219` (**`91.3%`**) | **`1080.4`** | `+0.1263` | `+0.1340` | `+0.2561 / +0.3556` | `67.5%` | `40.5%` | `24.5%` | **`3.49`** |
  | `200k–269k` | `10_12_10_orig` | `182/235` (`77.4%`) | `1054.0` | **`+0.1684`** | **`+0.1707`** | `+0.2888 / +0.3995` | **`84.6%`** | **`59.9%`** | **`33.0%`** | `3.91` |
  | `240k–269k` | `26_12_20` *(active, skew)* | `42/46` (`91.3%`) | `1060.1` | `+0.1181` | `+0.1418` | **`+0.3050 / +0.4627`** | `59.5%` | `35.7%` | `23.8%` | `3.88` |
  | `240k–269k` | `20_12_10` | `85/91` (**`93.4%`**) | **`1124.4`** | `+0.1762` | `+0.1707` | `+0.2754 / +0.3556` | `77.6%` | `58.8%` | **`43.5%`** | **`3.46`** |
  | `240k–269k` | `10_12_10_orig` | `74/98` (`75.5%`) | `1051.6` | **`+0.1796`** | **`+0.1725`** | `+0.2473 / +0.3364` | **`87.8%`** | **`63.5%`** | `36.5%` | `3.88` |
- **Verdict**:
  - **Within-run (warmup exit transition `ep 285–300 → ep 301+`)**: **`Improved`** (`1k% 87.5% → 91.4%`, `xv_med +0.1125 → +0.1350`, `>=0.20: 9.5% → 34.4%`, `p90 +0.1784 → +0.3636`, new peak `+0.4627 m/s`, `5/6` seeds up, no immediate post-exit crash; still early post-exit).
  - **Vs `20_12_10` (env-step aligned)**: **`Neutral on 200k–269k mean/peak speed, Behind on median/survival/loss & Eval @ Ep 300`** (`200k–269k` `xv_mean +0.1381` vs `+0.1340`, `max +0.4627` vs `+0.3556`, but `xv_med +0.1188` vs `+0.1263`, `1k% 81.5%` vs `91.3%`, `loss 3.88` vs `3.49`; `Eval @ Ep 300` med `1035.8` vs `1064.6`).
  - **Vs `10_12_10_original`**: **`Behind on speed`**, confounded by `budget=[90.0]` vs `[110.0]`.
- **Caveats / Confounders**:
  - **Very early post-warmup (`d=[0,+12]`, `41` non-warmup rows)**: `budget` has only started ramping (`110 → 184.5` vs `20_12_10`'s `110 → 310` in its first 12 post-exit episodes); re-check once seeds pass `ep 350` (`budget > 300`).
  - **Seed imbalance in `240k–269k`**: `26_12_20` has `{42:17, 43:9, 44:9, 45:0, 46:2, 47:9}` — missing `s45` and dominated by slowest seed `s42`.
  - **Early vs late warmup exit**: `26_12_20` exited warmup at `ep 301–311` (`~0.11 m/s`, `r_ref` jumping straight to `1057`) vs `20_12_10` at `ep 601` (`~0.61 m/s`).

### 2026-12-29 — Active Run `26_12_20` Post-Warmup Velocity Breakout & `Eval @ Ep 350` (`ep 312–369`, `/phase-6-boost`)
- **Target Run**: `26_12_20` (active, post-`c0a6a20`, seeds 42–47, ep `368–369`, `291,985–317,621` env steps/seed, `2,212` JSONL rows: `1,253` actor, `959` disciple with `959/959` exact mirrors, `0` non-finite fields, `0` log warning/error/NaN/traceback/crash lines, `4.92 steps/s` mean per-seed active throughput [`29.52 steps/s` aggregate], `168` video JSONs through `ep_00350`).
- **Baselines**: `20_12_10` (`budget=[110.0]` through ep 600, exited warmup ep `601`) and `10_12_10_original` (`budget=[90.0]`), strictly filtered to `role == "actor"`.
- **Within-Run `26_12_20` Progression (`role == "actor"`, `steps == 1000`)**:
  | Episode Bucket | `1k / n_act` (`1k%`) | `ret` med | `xv` med | `xv` mean | `p90` / `max` | `>= 0.20` | `>= 0.30` | `>= 0.40` | `>= 0.50` |
  | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
  | `ep 281–300` | `51/60` (`85.0%`) | `1052.9` | `+0.1137` | `+0.1197` | `+0.1831 / +0.3935` | `9.8%` | `2.0%` | `0.0%` | `0.0%` |
  | `ep 301–315` | `40/45` (`88.9%`) | `1082.2` | `+0.1350` | `+0.1605` | `+0.3138 / +0.4627` | `30.0%` | `12.5%` | `7.5%` | `0.0%` |
  | `ep 316–330` | `39/45` (`86.7%`) | `1079.1` | `+0.1262` | `+0.1612` | `+0.3339 / +0.3833` | `33.3%` | `17.9%` | `0.0%` | `0.0%` |
  | `ep 331–345` | `44/45` (**`97.8%`**) | **`1140.5`** | `+0.2203` | `+0.2140` | `+0.3661 / +0.4846` | `54.5%` | `18.2%` | `4.5%` | `0.0%` |
  | **`ep 346–360`** | `34/45` (`75.6%`) | `1132.1` | **`+0.2506`** | **`+0.2422`** | **`+0.4126 / +0.5466`** | **`61.8%`** | **`38.2%`** | **`11.8%`** | **`2.9%`** |
  | `ep 361–380` *(partial)* | `20/26` (`76.9%`) | `1099.6` | `+0.1969` | `+0.2070` | `+0.3756 / +0.4557` | `50.0%` | `25.0%` | `10.0%` | `0.0%` |
- **First Sustained (`role == "actor"`, `steps == 1000`) Velocity Milestones**:
  - `>= 0.40 m/s`: `26_12_20` at **`s43 ep 301` (`244,258` steps, `+0.4079 m/s`, `11` total hits)** vs `20_12_10` at `s42 ep 371` (`298,564` steps) → **~54k steps / 70 eps earlier**.
  - `>= 0.50 m/s`: `26_12_20` at **`s47 ep 352` (`295,391` steps, `+0.5466 m/s`, `27.33 m`, `ret=1452.14`)** vs `20_12_10` at `s46 ep 494` (`380,729` steps) → **~85k steps / 142 eps earlier**.
  - `10_12_10_original`: `0` hits for `>= 0.40` or `>= 0.50 m/s`.
- **Step-Aligned `280k–320k` Env Steps (`role == "actor"`, `steps == 1000`)**:
  | Run ID | `1k / n_act` (`1k%`) | `xv` med | `xv` mean | `p90` / `max` | `>= 0.30` | `>= 0.40` | `>= 0.50` | `ret` med | Balanced seed mean / med |
  | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
  | **`26_12_20`** | `72/88` (`81.8%`) | **`+0.2189`** | **`+0.2249`** | **`+0.4125 / +0.5466`** | **`33.3%`** | **`11.1%`** | **`1.4%`** | `1115.2` | **`0.2296` / `0.2281`** |
  | `20_12_10` | `111/128` (**`86.7%`**) | `+0.2121` | `+0.2180` | `+0.3437 / +0.4558` | `24.3%` | `2.7%` | `0.0%` | **`1155.2`** | `0.2178` / `0.2089` |
  | `10_12_10_orig` | `84/108` (`77.8%`) | `+0.1610` | `+0.1624` | `+0.2539 / +0.3314` | `3.6%` | `0.0%` | `0.0%` | `1051.5` | `0.1602` / `0.1614` |
- **`Eval @ Ep 350` & `ep_00350` Video Scenarios (`n=6` seeds each, all `steps_med = 1000`)**:
  - `26_12_20` Score: med `1118.0`, mean **`1144.5`**, max **`1331.0`** (`Std-Ant` med **`1243.3`**, `OOD` med `1022.4`; median `291,920` steps) — `4/6` seeds hit `NEW BEST` (`s42 +1129.65`, `s45 +1030.53`, `s46 +1224.17`, `s47 +1331.05`).
  - `20_12_10` Score: med **`1119.2`**, mean `1125.3`, max `1180.1` (`Std-Ant` med `1157.6`, `OOD` med **`1119.8`**; median `273,552` steps).
  - Video JSONs (`ep_00350`, `xv_med / ret_med`):
    - `harsh_random`: `26_12_20` **`+0.0683`** (`919.2`) vs `20_12_10` `+0.0296` (**`1003.7`**)
    - `hexapod_6leg`: `26_12_20` **`+0.1423`** (`992.6`) vs `20_12_10` `+0.0823` (**`1034.2`**)
    - `spider_longleg`: `26_12_20` **`+0.1336`** (`1030.5`) vs `20_12_10` `+0.1254` (**`1092.5`**)
    - `standard_ant`: `26_12_20` `+0.1226` (`1032.5`) vs `20_12_10` **`+0.1927`** (**`1140.4`**)
- **Verdict**:
  - **Within-run & vs `10_12_10_original` (speed)**: **`Improved`** (sustained post-warmup velocity breakout peaking at `+0.5466 m/s`; `+0.058 to +0.069 m/s` ahead of `10_12_10_original` in `280k–320k`).
  - **Vs `20_12_10`**: **`Inconclusive` (early tail-velocity edge, mixed/lagging return & OOD eval)** — earlier `>=0.40/0.50 m/s` hits and higher `280k–320k` `p90`/`max` and balanced seed means, plus higher video `xv_med` on 3/4 scenarios, but trails on `280k–320k` `1k%` (`81.8%` vs `86.7%`), `ret_med` (`1115.2` vs `1155.2`), `Eval @ Ep 350` OOD median (`1022.4` vs `1119.8`), and all 4 `ep_00350` video `return` medians.
- **Caveats / Confounders (independently verified by `research` subagent)**:
  - **Early warmup exit vs `c0a6a20` confound**: `26_12_20` already exited warmup (`ep 301–311`, `budget` ramping up to `782.11`) while `20_12_10` stayed `100%` warmup (`budget=110.0`) through `ep 600`.
  - **Actor `budget` attribution**: On latest `role == "actor"` rows, **`seed_43`** (ep 368) has the lowest budget (`184.80`, lowest `last_ema_wr=0.4083`), **not** `seed_45` (`552.34` at ep 367; `seed_45`'s ep 368 `disciple` row mirrors `seed_43`).
  - **`Eval @ Ep 350` step-budget mismatch**: `26_12_20` has **`+18,368` (`+6.7%`) more median env steps** at Ep 350 (`291,920` vs `273,552`).
  - **Incomplete `280k–320k` window**: `26_12_20` has `n=88` (`n1k=72`, with `s45=7`, `s46=6`) vs `20_12_10`'s `n=128` (`n1k=111`).
  - **Short-episode peak inflation**: Raw top velocities (`+1.16` to `+1.71 m/s`) are `24–63` step falls/lunges; only `steps == 1000` reflects sustained locomotion.

### 2026-12-29 — Active Run `26_12_20` Ep 369–401 & `Eval @ Ep 400` Check
- **Target Run**: `26_12_20` (active, post-`c0a6a20`, seeds 42–47, ep `400–401`, `319,416–345,146` env steps/seed, `2,402` JSONL rows: `1,348` actor, `1,054` disciple with `1,054/1,054` exact mirrors, `0` non-finite fields, `0` log warning/error/NaN/traceback/crash lines, `5.003 steps/s` pooled & mean per-seed active actor throughput [`30.02 steps/s` aggregate], `184` video JSONs).
- **Baselines**: `20_12_10` (`budget=[110.0]` through ep 600, exited warmup ep `601`) and `10_12_10_original` (`budget=[90.0]`), strictly filtered to `role == "actor"`.
- **Within-Run `26_12_20` Progression (`role == "actor"`, `steps == 1000`)**:
  | Episode Bucket | `1k / n_act` (`1k%`) | `ret` med | `xv` med | `xv` mean | `p90` / `max` | `>= 0.20` | `>= 0.30` | `>= 0.40` | `>= 0.50` | `loss` med |
  | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
  | `ep 346–360` | `34/45` (`75.6%`) | `1132.1` | `+0.2506` | `+0.2422` | `+0.4126 / +0.5466` | `61.8%` | `38.2%` | `11.8%` | `2.9%` | `3.80` |
  | `ep 361–375` | `36/45` (`80.0%`) | `1121.9` | `+0.2170` | `+0.2245` | `+0.4014 / +0.4557` | `52.8%` | `36.1%` | `11.1%` | `0.0%` | `3.88` |
  | `ep 376–390` | `33/45` (`73.3%`) | `1173.8` | `+0.2539` | `+0.2562` | **`+0.4372`** / `+0.5386` | `57.6%` | `39.4%` | `15.2%` | **`3.0%`** | `3.82` |
  | **`ep 391–401`** | `24/31` (`77.4%`) | **`1213.8`** | **`+0.3198`** | **`+0.2963`** | `+0.4151 / +0.4513` | **`83.3%`** | **`58.3%`** | **`20.8%`** | `0.0%` | `3.89` |
  - **Per-seed `xv_1k_med` (`ep 346–369 → ep 370–401`, 5/6 up)**: `s42: +0.2186 → +0.3062`, `s43: +0.2137 → +0.2142`, `s44: +0.1923 → +0.3351`, `s45: +0.1156 → +0.1456`, `s46: +0.3110 → +0.3463`, `s47: +0.3539 → +0.3237` (still highest max `+0.5386` at `ep 390`).
  - **Milestones (`role == "actor"`, `steps == 1000`)**: `>= 0.40 m/s`: `23` hits in `26_12_20` (first `s43 ep 301`, `244,258` steps) vs `20_12_10` first at `s42 ep 371` (`298,564` steps). `>= 0.50 m/s`: `2` hits in `26_12_20` (`s47 ep 352` `+0.5466`, `s47 ep 390` `+0.5386`) vs `20_12_10` first at `s46 ep 494` (`380,729` steps). `>= 0.60 m/s`: `0` hits in `26_12_20` so far (`20_12_10` first at `s44 ep 511`, `416,003` steps).
  - **Actor `budget` recovery**: `s43` rose from `184.80` (ep 368) to `367.45` (ep 400); `s42` reached `2344.94` (ep 401) and `s47` reached `1889.44` (ep 400).
- **Step-Aligned Env-Step Windows (`role == "actor"`, `steps == 1000`)**:
  | Window | Run ID | `1k / n_act` (`1k%`) | `xv` med | `xv` mean | `p90` / `max` | `>= 0.30` | `>= 0.40` | `>= 0.50` | `ret` med | `loss` med | Balanced seed mean / med |
  | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
  | `280k–320k` *(balanced)* | **`26_12_20`** | `112/140` (`80.0%`) | **`+0.2279`** | **`+0.2325`** | **`+0.4087 / +0.5466`** | **`36.6%`** | **`10.7%`** | **`0.9%`** | `1133.0` | `3.86` | **`0.2375 / 0.2317`** |
  | `280k–320k` | `20_12_10` | `111/128` (**`86.7%`**) | `+0.2121` | `+0.2180` | `+0.3437 / +0.4558` | `24.3%` | `2.7%` | `0.0%` | **`1155.2`** | **`3.18`** | `0.2178 / 0.2103` |
  | `280k–320k` | `10_12_10_orig` | `84/108` (`77.8%`) | `+0.1610` | `+0.1624` | `+0.2539 / +0.3314` | `3.6%` | `0.0%` | `0.0%` | `1051.5` | `3.73` | `0.1602 / 0.1705` |
  | `315k–345k` *(partial s45/46)* | **`26_12_20`** | `46/58` (`79.3%`) | **`+0.3055`** | **`+0.2897`** | **`+0.4324 / +0.5386`** | **`52.2%`** | **`21.7%`** | **`2.2%`** | **`1193.8`** | `3.86` | **`0.2958 / 0.3067`** |
  | `315k–345k` | `20_12_10` | `83/99` (**`83.8%`**) | `+0.2749` | `+0.2556` | `+0.3710 / +0.4703` | `41.0%` | `4.8%` | `0.0%` | `1184.7` | **`3.14`** | `0.2575 / 0.2919` |
- **`Eval @ Ep 400` & `ep_00400` Video Scenarios**:
  - `26_12_20` Score (`n=6`): med **`1160.0`**, mean **`1179.5`**, max **`1351.0`** (`Std-Ant` med `1195.2`, `OOD` med **`1158.8`**; median `334,058` steps) — `4/6` seeds hit `NEW BEST` (`s43 +1247.60`, `s44 +1117.17`, `s45 +1082.88`, `s46 +1351.05`).
  - `20_12_10` Score (`n=6`): med `1112.5`, mean `1118.3`, max `1222.5` (`Std-Ant` med **`1197.1`**, `OOD` med `1056.9`; median `319,333` steps).
  - Video JSONs (`ep_00400`, `ret_med / xv_med`; `26_12_20` **partial `n=4`** `s42,43,44,47` vs `20_12_10` `n=6`, all `steps_med = 1000`):
    - `harsh_random`: `26_12_20` **`1089.5 / +0.2036`** vs `20_12_10` `1033.3 / +0.0575`
    - `hexapod_6leg`: `26_12_20` **`1145.6 / +0.2995`** vs `20_12_10` `1082.8 / +0.1989`
    - `spider_longleg`: `26_12_20` **`1141.3 / +0.2247`** vs `20_12_10` `1068.6 / +0.1226`
    - `standard_ant`: `26_12_20` `1218.6 / +0.2752` vs `20_12_10` **`1224.4 / +0.3095`**
- **Verdict**: **`Improved`** (strong within-run gain since `ep 369`, cleared `>=0.30 m/s` median in `ep 391–401` and `315k–345k`, hit `4/6` NEW BESTs at `Eval @ Ep 400`, and reversed the `Ep 350` OOD deficit to lead `20_12_10` by **`+101.9` OOD median**). Vs `20_12_10` at matched steps, `26_12_20` now leads on both velocity and `315k–345k` return median while still trailing slightly on `1k%` survival and `loss_total`.
- **Caveats / Confounders**:
  - **Early warmup exit vs `c0a6a20` confound**: `26_12_20` exited warmup at `ep 301–311` (`budget` ramping up to `2344.94`) while `20_12_10` remained `100%` warmup (`budget=110.0`) through `ep 600`.
  - **`Eval @ Ep 400` step-budget mismatch**: `26_12_20` has **`+14,725` (`+4.6%`) more median env steps** at Ep 400 (`334,058` vs `319,333`).
  - **Incomplete `315k–345k` & `ep_00400` videos**: `315k–345k` has `s45=3`, `s46=2` actor rows (vs `15–18`/seed in `20_12_10`); `ep_00400` videos are `4/6` seeds (`s45`, `s46` still rendering).
  - **`loss_total` offset**: `3.85–3.89` vs `3.14–3.18` in `20_12_10`, consistent with `c0a6a20`'s narrowed critic support `[-15, 35]`.

### 2026-12-29 — Per-Leg Symmetry Audit (`26_12_20` ep 400 vs `20_12_10` ep 750, `/phase-6-boost`)
- **Target Runs**: `26_12_20` (`latest_checkpoint.pt`, `ep=400`, `319k–345k` steps, seeds 42–47) vs `20_12_10` (`latest_checkpoint.pt`, `ep=750`, `614k–647k` steps, seeds 42–47).
- **Method**: Read-only headless CPU rollouts (`standard_ant`, `max_steps=120`, `deterministic=True`, `n=6` seeds each), independently audited by a `research` subagent (verified `act_names`, `qpos_adrs`, `qvel_adrs`, `action[:nu]` indexing, and all share arithmetic — 0 errors).
- **Cross-Seed Summary (`standard_ant`, nominal share = `25.0%` per leg)**:
  | Run (`ckpt_ep`, `steps`) | Metric | `max_share%` (min / med / mean / max) | `cv` med | `dom_leg` (s42–47) | Mean Leg Share `[L0, L1, L2, L3]` | Mean Raw `[L0, L1, L2, L3]` |
  | :--- | :--- | :--- | ---: | :--- | :--- | :--- |
  | **`26_12_20`** (`400`, `319k–345k`) | `action_abs` / `force_abs` | `40.4 / 54.5 / 53.9 / 68.7` | `0.820` | `[1,0,0,0,0,0]` (`6/6` Left) | `[45.9, 29.5, 14.0, 10.7]%` | `[0.1043, 0.0686, 0.0299, 0.0227]` |
  |  | `power_abs` | `53.2 / 58.2 / 62.5 / 75.2` | `0.886` | `[1,0,0,0,0,0]` | `[53.4, 29.7, 8.6, 8.4]%` | `[0.3344, 0.2532, 0.0481, 0.0401]` |
  |  | `qvel_abs` | `31.9 / 39.6 / 39.5 / 49.3` | `0.424` | `[1,0,0,1,0,0]` | `[34.1, 28.8, 20.4, 16.7]%` | `[1.5771, 1.3133, 0.9219, 0.7589]` |
  |  | `qpos_std` | `28.1 / 30.2 / 30.2 / 32.6` | `0.146` | `[1,2,3,1,1,3]` | `[23.5, 26.8, 25.4, 24.4]%` | `[0.2055, 0.2332, 0.2223, 0.2111]` |
  | **`20_12_10`** (`750`, `614k–647k`) | `action_abs` / `force_abs` | `72.8 / 82.8 / 81.8 / 87.1` | `1.335` | `[0,0,0,0,0,0]` (`6/6` L0) | `[81.8, 7.5, 5.6, 5.1]%` | `[0.1077, 0.0099, 0.0073, 0.0067]` |
  |  | `power_abs` | `86.4 / 94.0 / 92.6 / 96.2` | `1.593` | `[0,0,0,0,0,0]` | `[92.6, 3.3, 2.3, 1.8]%` | `[0.4293, 0.0159, 0.0108, 0.0081]` |
  |  | `qvel_abs` | `47.1 / 53.5 / 54.1 / 60.8` | `0.667` | `[0,0,0,0,0,0]` | `[54.1, 16.8, 15.1, 14.0]%` | `[1.6258, 0.5015, 0.4535, 0.4159]` |
  |  | `qpos_std` | `27.8 / 30.0 / 29.7 / 31.3` | `0.166` | `[1,1,1,3,0,3]` | `[25.8, 26.7, 21.5, 25.9]%` | `[0.1879, 0.1961, 0.1587, 0.1906]` |
  - Rollout speed/return: `26_12_20` `xv` med `+0.0984` (`0.0575–0.1536`), `ret` med `122.0`; `20_12_10` `xv` med `+0.9097` (`0.4684–1.0343`), `ret` med `222.4`.
- **Root Cause & Code Audit**:
  - **Real asymmetry (NOT a video camera illusion):** Confirmed in `action_abs`, `power_abs`, and `qvel_abs` across all `12/12` seeds.
  - **No leg-0 indexing bug** in `ant_morph_env/wrapper.py`, `la_mcts/gmm_heads.py`, or `la_mcts/sampled_mcts.py`.
  - **Built-in physical friction asymmetry (`ant_morph_env/xml_gen.py:152`):** `foot_friction = "1.9 0.1 0.1" if is_left else "0.9 0.1 0.1"` gives left legs (`L0`, `L1`) **2.11× higher sliding friction** than right legs (`L2`, `L3`), directly matching **12/12 seeds** being left-leg dominated (`L0` or `L1`).
  - **How the collapse happened:** Mean raw `|action|` on `L0` is nearly identical in both runs (`0.1043` vs `0.1077`), while in `20_12_10` legs `L1–L3` collapsed to `<1%` torque (`0.0067–0.0099`).
- **Verdict**: **`Confirmed Real Asymmetry` (less collapsed in `26_12_20` at ep 400 than `20_12_10` at ep 750, but trending toward the same single-left-leg dominance)**.
- **Caveats / Confounders**:
  - **Short horizon (`max_steps=120`)** amplifies the spawn/drop transient in `qpos_std` (ankles start at `0` while joint range is `[30°, 70°]`, creating a `~0.16–0.22 rad` variance floor across all legs that masks inactivity).
  - **`force_abs == action_abs` identically**: MuJoCo `data.actuator_force` excludes `gear=150` (cancels out in relative shares on `standard_ant`, but raw `power_abs` is understated by `150×`).
  - **Maturity & mode mismatch**: `26_12_20` (`ep=400`) vs `20_12_10` (`ep=750`), and `deterministic=True` only. Note: the 2.11× friction asymmetry explains *left* (`L0`/`L1`) dominance, not why `L0` specifically beat `L1` on `11/12` seeds.

### 2026-12-30 — Active Run `29_12_14` Early Check (`ep 159–160`, partial restore)
- *(Note: header/top table lines from the uncommitted 2026-12-30 snapshot were not fully captured before restore; key preserved eval/video summary below.)*
- **Eval Summary (`Eval @ Ep 50 / 100 / 150`, median score / median steps)**:
  - `Ep 50`: `29_12_14` `650.0` (`7,514`) vs `20_12_10` `618.5` (`7,340`), `26_12_09` `803.2` (`7,526`), `25_12_12` `759.0` (`7,413`), `26_12_20` `1022.5` (`16,517`).
  - `Ep 100`: `29_12_14` `961.0` (`29,049`, max `1095.9`) vs `20_12_10` `977.6` (`36,445`), `26_12_09` `1004.3` (`34,437`), `25_12_12` `1007.0` (`39,153`), `26_12_20` `1007.4` (`56,700`).
  - `Ep 150`: `29_12_14` **`980.3`** (`75,502`; Std `1002.5`, OOD `977.6`) vs `26_12_20` `992.9` (`106,091`), `20_12_10` `1000.5` (`86,014`).
- **`Ep 150` Video Scenarios (`return` med / `xv` med, `n=6` seeds)**:
  - `spider_longleg`: `29_12_14` **`1021.0 / +0.112`** vs `26_12_20` `1028.8 / +0.056`, `20_12_10` `1052.4 / +0.066` *(Ep 100 was also `+0.104` vs `+0.021` / `+0.022`)*.
  - `standard_ant`: `29_12_14` `966.0 / +0.013` vs `26_12_20` `1014.2 / +0.029`, `20_12_10` `1012.9 / +0.026`.
  - `hexapod_6leg`: `29_12_14` `912.2 / -0.018` vs `26_12_20` `1005.4 / +0.034`, `20_12_10` `992.9 / +0.019`.
  - `harsh_random`: `29_12_14` `779.8 / -0.006` vs `26_12_20` `952.4 / -0.007`, `20_12_10` `998.6 / +0.011`.
- **Verdict**: **`Inconclusive` (healthy, on track; slower early survival onset than `26_12_20`, but locked `100.0%` 1k-cap by `65k–92.5k` steps with stronger `xv1k_p90` / `>=0.09%` upper tail and 2× faster `spider_longleg` Ep 150 transfer)**.
- **Caveats / Confounders**:
  - **`random_spawn_yaw: true`** (`spawn_yaw` `0.0–6.3 rad`): Random heading during training depresses signed `+x` velocity medians (`xv1k_med`) and `warmup_rolling_vel` relative to fixed-yaw baselines (`26_12_20`, `20_12_10`).
  - **Multi-change `3194b4c` bundle**: Symmetric leg friction removal, narrower critic support `[-6, 28]` (consistent with `loss_total` `5.85` vs `5.07`), higher exploration (`min_policy_std_target_end: 0.135`), more frequent updates (`train_every_steps: 30`), `warmup_episodes: 400`, and harder `min_win_velocity: 0.15` are all bundled together.
  - **Early warmup stage**: All 6 seeds remain `is_warmup=True` with `budget=110.0`. Re-check at `160k–220k` env steps (typical breakout window) and `Eval @ Ep 200`.

### 2026-12-31 — Active Run `29_12_14` Velocity Breakout Check (`ep 161–293`, `/phase-6-boost`)
- **Baseline**: `26_12_20` (stopped, pre-`3194b4c`), `20_12_10`, and `10_12_10_original` (all `role == "actor"` deduplicated).
- **Treatment**: `29_12_14` (active, post-`3194b4c`: symmetric foot friction `"1.0 0.5 0.5"`, `random_spawn_yaw: true`, `support [-6, 28]`, `min_policy_std_target_end: 0.135`, `tau_act_train: 0.35/0.08`, `control_cond_prob_threshold: 0.05`, `train_every_steps: 30`, `min_win_velocity: 0.15`, `warmup_episodes: 400`, `E_p[torque_mu]` floor). Seeds `42–47`, ep `292–293`, `209,537–222,125` env steps/seed, `1,754/1,754` 100% warmup, `1,024` actor / `730` disciple (`730/730` exact mirrors), `0` non-finite values, `0` log warning/error/NaN/traceback/crash hits, `4.946 steps/s` active throughput.
- **Comparison Basis**: Matched env-step windows (`120k–160k`, `160k–200k`, `200k–223k`), `Eval @ Ep 150 / 200 / 250`, and canonical fixed-yaw video JSONs (`n=6` seeds).
- **Matched Env-Step Windows (`role == "actor"`, `steps == 1000`, all runs 100% warmup)**:
  | Window | Run ID | `1k / actor` (`1k%`) | `ret` med | `xv` med / mean | `xv` p90 / max | `>= 0.09` | `>= 0.15` | `loss_total` med |
  | :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: |
  | `120k–160k` | **`29_12_14`** *(active)* | `117/124` (`94.4%`) | `972.9` | `-0.0018 / +0.0032` | `+0.0573 / +0.1357` | `2.6%` | `0.0%` | `4.20` |
  | `120k–160k` | `26_12_20` | `115/123` (`93.5%`) | `1011.8` | `+0.0533 / +0.0552` | `+0.1221 / +0.2521` | `23.5%` | `5.2%` | `3.74` |
  | `120k–160k` | `20_12_10` | `108/134` (`80.6%`) | `1021.7` | `+0.0522 / +0.0612` | `+0.1664 / +0.2352` | `33.3%` | `15.7%` | `2.78` |
  | `160k–200k` | **`29_12_14`** *(active)* | `119/121` (`98.3%`) | `979.3` | `+0.0023 / +0.0002` | `+0.0376 / +0.0894` | `0.0%` | `0.0%` | `3.88` |
  | `160k–200k` | `26_12_20` | `111/133` (`83.5%`) | `1027.0` | `+0.0919 / +0.1023` | `+0.2118 / +0.2929` | `51.4%` | `22.5%` | `3.77` |
  | `160k–200k` | `20_12_10` | `112/144` (`77.8%`) | `1029.2` | `+0.0906 / +0.0911` | `+0.2040 / +0.3372` | `50.9%` | `22.3%` | `3.15` |
  | `200k–223k` | **`29_12_14`** *(active)* | **`50/50` (`100.0%`)** | `990.2` | `+0.0076 / +0.0132` | `+0.0792 / +0.1548` | `4.0%` | `2.0%` | `3.70` |
  | `200k–223k` | `26_12_20` | `63/81` (`77.8%`) | `1055.2` | `+0.1294 / +0.1404` | `+0.2778 / +0.3363` | `63.5%` | `42.9%` | `3.81` |
  | `200k–223k` | `20_12_10` | `65/72` (`90.3%`) | `1052.9` | `+0.0964 / +0.1030` | `+0.1993 / +0.2571` | `55.4%` | `26.2%` | **`3.49`** |
  | `200k–223k` | `10_12_10_original` | `64/77` (`83.1%`) | `1068.8` | **`+0.1671 / +0.1780`** | **`+0.3126 / +0.3995`** | **`82.8%`** | **`56.2%`** | `3.97` |
- **Within-Run Late Tick (`ep 241–265 → ep 266–295`, `steps == 1000`, `role == "actor"`)**:
  - `ep 241–265` (`n=73`): `xv med=-0.0034`, `>=0.05: 4.1% (3)`, `>=0.09: 0.0%`.
  - `ep 266–295` (`n=82`): `xv med=+0.0104`, `>=0.05: 15.9% (13)`, `>=0.09: 2.4% (2)`, `>=0.15: 1.2% (1)` (`s46 ep 285`: `+0.1548 m/s`). Concentrated in 3/6 seeds: `s42` (`4`), `s45` (`5`), `s46` (`4`); `s43`/`s44`/`s47` have `0`.
- **`Eval @ Ep 200 / 250` & Canonical Fixed-Yaw Videos (`n=6` seeds each, `steps_med = 1000`)**:
  - `Eval @ Ep 200`: `29_12_14` med `999.9` (`125,081` steps; `Std 1000.2`, `OOD 1015.7`) vs `20_12_10` `1014.2` (`134,913`) and `26_12_20` `1022.3` (`154,623`).
  - `Eval @ Ep 250`: `29_12_14` med `1018.4` (`174,453` steps; `Std 1008.9`, `OOD 1027.9`) vs `20_12_10` `1035.7` (`177,870`) and `26_12_20` `1047.2` (`199,870`).
  - `Ep 250` video scenarios (`ret_med / xv_med`):
    - `standard_ant`: `29_12_14` `994.4 / +0.015` vs `26_12_20` **`1081.5 / +0.127`** vs `20_12_10` `997.2 / +0.061`
    - `spider_longleg`: `29_12_14` `1082.5 / +0.112` vs `26_12_20` **`1161.7 / +0.238`** vs `20_12_10` `981.2 / +0.017`
    - `hexapod_6leg`: `29_12_14` `986.9 / +0.012` vs `26_12_20` **`1017.5 / +0.078`** vs `20_12_10` `950.2 / +0.068`
    - `harsh_random`: `29_12_14` `975.0 / +0.005` vs `26_12_20` `975.4 / +0.037` vs `20_12_10` `954.1 / +0.003`
- **`spawn_yaw` Confounder Check (`29_12_14`, `actor`, `steps == 1000`, `ep >= 150`, `n=421`)**:
  - `corr(xv, cos(yaw)) = +0.1046`, `corr(xv, sin(yaw)) = -0.1233`, `max |total_distance - xv * 50| = 0.0000`.
  - Even when spawned facing `+x` (`cos(yaw) > 0.7`, `n=113`), `xv_med = +0.0076` (`|xv| = 0.0200`). Combined with fixed-yaw `Ep 250` videos, `random_spawn_yaw: true` does **not** explain the near-zero velocity as a measurement artifact.
- **Verdict**: **`Regressed / Delayed` on `x_velocity` vs `26_12_20`, `20_12_10`, and `10_12_10_original` (no broad velocity breakout yet, only an incipient 3/6-seed tick in `ep 266–295`); healthy and strong on `1k` survival (`100.0%` in `200k–223k`).** `loss_total` (`3.70`) beats `26_12_20` (`3.81`) and `10_12_10_original` (`3.97`) but trails `20_12_10` (`3.49`).
- **Caveats / Confounders (independently reviewed by `research` subagent)**:
  - **Multi-change `3194b4c` bundle**: Cannot isolate a single cause without ablation. Main candidates: symmetric foot friction (`"1.0 0.5 0.5"` vs `"1.9 0.1 0.1" / "0.9 0.1 0.1"`, also raising tangential/torsional friction `0.1 → 0.5`), `random_spawn_yaw: true`, `E_p[torque_mu]` floor in `rep_trainer.py`, `min_policy_std_target_end: 0.09 → 0.135`, `support [-15,35] → [-6,28]`, `control_cond_prob_threshold: 0.02 → 0.05`, `train_every_steps: 40 → 30`, `tau_act_train: 0.32/0.06 → 0.35/0.08`.
  - **Survival vs velocity trade-off**: Standing still avoids tipping over, inflating `1k%` survival relative to moving baselines.
  - **Still 100% warmup**: Re-check if `s42`/`s45`/`s46` cross `>= 0.09–0.15 m/s` through `260k–300k` steps and approaching `warmup_episodes: 400`.

### 2026-12-31 — Active Run `29_12_14` Velocity Creep & Peak Check (`ep 294–345`)
- **Baseline**: `26_12_20` (stopped, pre-`3194b4c`), `20_12_10`, and `10_12_10_original` (all `role == "actor"` deduplicated).
- **Treatment**: `29_12_14` (active, post-`3194b4c`), seeds `42–47`, ep `344–345`, `260,706–273,923` env steps/seed, `2,068/2,068` 100% warmup, `1,181` actor / `887` disciple (`887/887` exact mirrors verified), `0` non-finite values, `0` log warning/error/NaN/Inf/Traceback hits, TS `2026-12-29 13:55:39 → 2026-12-31 17:06:09`, `last_ema_wr` `0.000–0.0209`, `last_r_ref` `-0.014` to `-0.001`.
- **Comparison Basis**: Within-run episode buckets (`ep 241–265` → `ep 331–346`), per-seed last-20 `actor` episodes, matched `200k–223k` / `223k–250k` / `250k–275k` env-step windows (`role == "actor"`, `steps == 1000`), `Eval @ Ep 300`, and `ep_00300` canonical fixed-yaw video JSONs (`n=6` seeds).
- **Within-Run Progression (`29_12_14`, `actor`, `steps == 1000`)**:
  | Episode Bucket | `1k / actor` (`1k%`) | `xv` med / mean | `xv` p90 / max | `>= 0.05` | `>= 0.09` | `>= 0.15` | `ret` med | `loss` med |
  | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
  | `ep 241–265` | `73/75` (`97.3%`) | `-0.0034 / -0.0027` | `+0.0343 / +0.0894` | `4.1%` (3) | `0.0%` (0) | `0.0%` (0) | `980.0` | `3.92` |
  | `ep 266–295` | `90/90` (`100.0%`) | `+0.0122 / +0.0146` | `+0.0600 / +0.1548` | `15.6%` (14) | `2.2%` (2) | `1.1%` (1) | `982.6` | `3.76` |
  | `ep 296–315` | `59/60` (`98.3%`) | `+0.0109 / +0.0085` | `+0.0512 / +0.0978` | `11.9%` (7) | `3.4%` (2) | `0.0%` (0) | `989.7` | `3.61` |
  | `ep 316–330` | `45/45` (`100.0%`) | `+0.0178 / +0.0274` | `+0.0777 / +0.1579` | `22.2%` (10) | `6.7%` (3) | `2.2%` (1) | `993.1` | `3.67` |
  | `ep 331–346` | `41/44` (`93.2%`) | **`+0.0213 / +0.0319`** | `+0.0758 / +0.1428` | **`36.6%` (15)** | **`9.8%` (4)** | `0.0%` (0) | **`1002.3`** | **`3.58`** |
  - All top 10 raw velocity peaks for `ep >= 250` are **sustained 1000-step episodes** (no short-lunge artifacts); top 3: `s45 ep 327` (`+0.1579 m/s`, `+7.89 m`, `ret=1080.7`), `s46 ep 285` (`+0.1548 m/s`, `+7.74 m`), `s42 ep 331` (`+0.1428 m/s`, `+7.14 m`).
  - Last-20 `actor` seed spread: `s45` leads (`xv` med `+0.0519`, p90 `+0.1209`, max `+0.1579`, `>=0.05: 50%`, `>=0.09: 25%`), `s42` rising (`+0.0269`, max `+0.1428`), `s44` (`+0.0200`) and `s46` (`+0.0186`) mild creep, `s47` (`+0.0043`, max `+0.0978`), `s43` still parked (`+0.0018`, max `+0.0611`).
- **Matched `250k–275k` Env Steps (`role == "actor"`, `steps == 1000`)**:
  | Run ID | `1k / actor` (`1k%`) | `xv` med / mean | `xv` p90 / max | `>= 0.09` | `>= 0.15` | `ret` med | `loss` med |
  | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
  | **`29_12_14`** *(active)* | `54/57` (`94.7%`) | **`+0.0187 / +0.0288`** | `+0.0746 / +0.1428` | `7.4%` | `0.0%` | `1001.0` | `3.54` |
  | `26_12_20` | `73/81` (`90.1%`) | `+0.1458 / +0.1642` | `+0.3267 / +0.4627` | `65.8%` | `47.9%` | `1082.8` | `3.90` |
  | `20_12_10` | `75/77` (`97.4%`) | `+0.1731 / +0.1627` | `+0.2731 / +0.3556` | `74.7%` | `54.7%` | `1124.3` | `3.42` |
  | `10_12_10_original` | `69/84` (`82.1%`) | `+0.1768 / +0.1689` | `+0.2383 / +0.3364` | `85.5%` | `63.8%` | `1052.7` | `3.86` |
- **`Eval @ Ep 300` & Fixed-Yaw Videos (`n=6` seeds)**:
  - Eval scores: `992.6–1034.8` (median `1005.9`).
  - Video `ep_00300` (`xv_med / xv_max`): `standard_ant` `+0.0359 / +0.1421` (vs `26_12_20` `+0.1201 / +0.2731`), `hexapod_6leg` `+0.0372 / +0.0985` (`+0.1594 / +0.3478`), `spider_longleg` `+0.0590 / +0.0883` (`+0.0837 / +0.2223`), `harsh_random` `-0.0119 / +0.0809` (`+0.0503 / +0.2137`).
- **Verdict**: **`Delayed / Regressed vs Baselines` on `x_velocity` (~8×–9.5× lower median at `250k–275k` steps), with `Modest Within-Run Upward Creep` (not a full stall; sustained peaks up to `+0.1579 m/s`, led by `s45`/`s42`, healthy `1k%` and `loss_total` `3.54`)**.
- **Caveats / Confounders**:
  - `random_spawn_yaw: true` still does **not** explain the slow velocity as a measurement artifact (`ep >= 266`, `steps == 1000`, `cos(yaw) > 0.7`, `n=54`: `xv` med `+0.0171`, max `+0.0795`).
  - All `2,068` rows remain `is_warmup=True` (`warmup_episodes: 400`, `min_win_velocity: 0.15`); multi-change `3194b4c` bundle prevents single-factor attribution without ablation. Re-check around `ep 400` (warmup exit).

### 2026-12-31 — Active Run `29_12_14` Forward-Velocity Trend Check (`ep 346–359`)
- **Target Run**: `29_12_14` (active, post-`3194b4c`), seeds `42–47`, ep `358–359`, `273,466–288,518` env steps/seed, `2,150` total rows (`1,222` `actor` / `928` `disciple` excluded), `1,222/1,222` 100% warmup, latest JSONL TS `2026-12-31 20:25:18`.
- **Comparison Basis**: Within-run env-step buckets (`100k–300k`), episode buckets (`ep 1–359`), and Spearman correlation tests (`role == "actor"`, sustained `steps == 1000`).
- **Spearman Trend Summary (`actor`, `steps == 1000`)**:
  | Window | `n` | `xv` vs `episode` | `xv` vs `env_steps` | `\|xv\|` vs `env_steps` |
  | :--- | ---: | :--- | :--- | :--- |
  | All (`ep 1–359`) | 768 | $\rho = +0.148$ ($p = 3.65\times 10^{-5}$) | $\rho = +0.142$ ($p = 7.15\times 10^{-5}$) | $\rho = -0.129$ ($p = 3.14\times 10^{-4}$) |
  | Post-lock (`ep 100–359`) | 740 | $\rho = +0.164$ ($p = 6.30\times 10^{-6}$) | $\rho = +0.158$ ($p = 1.36\times 10^{-5}$) | $\rho = -0.083$ ($p = 0.023$) |
  | **Recent (`ep 200–359`)** | **463** | **$\rho = +0.252$ ($p = 2.38\times 10^{-8}$)** | **$\rho = +0.234$ ($p = 2.23\times 10^{-7}$)** | **$\rho = +0.114$ ($p = 0.014$)** |
  | Late (`ep 250–359`) | 319 | $\rho = +0.225$ ($p = 3.79\times 10^{-5}$) | $\rho = +0.197$ ($p = 3.45\times 10^{-4}$) | $\rho = +0.143$ ($p = 0.010$) |
  | Very late (`ep 300–359`) | 171 | $\rho = +0.148$ ($p = 0.052$) | $\rho = +0.104$ ($p = 0.176$) | $\rho = +0.100$ ($p = 0.191$) |
- **Env-Step Buckets (`actor`, `steps == 1000`)**:
  | Env Steps | `1k / actor` (`1k%`) | `xv` med / mean | `xv` p90 / max | `>= 0.05` | `>= 0.10` | `>= 0.15` | `ret` med |
  | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
  | `100k–150k` | `148/154` (`96.1%`) | `+0.0013 / +0.0027` | `+0.0553 / +0.1249` | `12.8%` | `1.4%` | `0.0%` | `973.7` |
  | `150k–200k` | `148/151` (`98.0%`) | `+0.0015 / +0.0001` | `+0.0400 / +0.1357` | `8.1%` | `0.7%` | `0.0%` | `978.9` |
  | `200k–225k` | `74/75` (`98.7%`) | `+0.0112 / +0.0137` | `+0.0712 / +0.1548` | `16.2%` | `1.4%` | `1.4%` | `985.3` |
  | `225k–250k` | `75/75` (`100.0%`) | `+0.0159 / +0.0182` | `+0.0726 / +0.1579` | `16.0%` | `4.0%` | `1.3%` | `993.1` |
  | `250k–275k` | `73/77` (`94.8%`) | `+0.0198 / +0.0291` | `+0.0750 /` **`+0.1656`** | **`32.9%`** | **`8.2%`** | `1.4%` | `1000.7` |
  | `275k–300k` *(partial)* | `19/21` (`90.5%`) | **`+0.0242`** `/ +0.0193` | `+0.0715 / +0.0831` | `31.6%` | `0.0%` | `0.0%` | `1000.4` |
- **Peaks & Per-Seed Consistency (`actor`, `steps == 1000`)**:
  - Top 5 raw `x_velocity` peaks (`ep >= 250`) are all sustained `1000`-step episodes; new peak **`s42 ep 347` (`+0.1656 m/s`, `+8.28 m`, `ret=1090.1`)**, ahead of `s45 ep 327` (`+0.1579 m/s`) and `s46 ep 285` (`+0.1548 m/s`).
  - All 6 seeds have positive Spearman $\rho$ for `ep >= 200`: `s45` (`+0.384`, $p=0.00028$; `ep 346+` med `+0.0707`), `s44` (`+0.369`, $p=0.00053$), `s43` (`+0.334`, $p=0.0018$; flipped `-0.0091 → +0.0327` med in `ep 346+`), `s42` (`+0.217`, $p=0.056$), `s46` (`+0.209`, $p=0.068$), `s47` (`+0.096`, $p=0.40$).
- **Verdict**: **`Improved (within-run, small magnitude)` — statistically significant, broad 6/6-seed upward creep in median, `>= 0.05 m/s` rate, and sustained peaks, though still no broad `>= 0.10–0.15 m/s` breakout.**
- **Caveats / Confounders**:
  - Still `100%` warmup (`warmup_episodes: 400`, `min_win_velocity: 0.15`); `ep 346–365` (`n=37`) and `275k–300k` (`n=19`) are small partial windows. Re-check at `ep 400` warmup exit.

---

## 5. Anomalies, Regressions & Open Investigations

- **`10_12_10` survival & BRL reference collapse at high steps**: Despite reaching the highest tail velocity (`1.059 m/s`) and highest single-seed best score (`1737.5`), tail-20 survival dropped to `283.9` steps (vs `840.3` in `10_12_10_original` and `819.5` in `20_12_10`), `last_ema_wr` collapsed to `0.000–0.028`, and `last_r_ref` is `0.0` across all 6 seeds. Worth inspecting with `/phase-6-boost` (check episode logs around the drop and any config/reward shift during resume).
- **`25_12_12` high survival, very low locomotion**: Tail-20 survival is `937.4` steps with high return (`952.4`), yet `x_velocity` is only `0.059 m/s` (`dist=2.35 m`) and `last_ema_wr` is `0.004–0.083`. Consistent with standing/low-movement policy in early-mid episodes (147–148 eps) or altered reward/exploration settings.
- **Always filter `role == "actor"` for Arena statistical tests** (added 2026-12-26): `role == "disciple"` rows are exact mirrors of partner `actor` trajectories and will double-count H2/late-episode statistics if pooled.
- **Single-left-leg dominance is REAL, not a video artifact (added 2026-12-29, `/phase-6-boost`)**: Across `12/12` seeds (`26_12_20` `ep=400` and `20_12_10` `ep=750`), **left legs (`L0`/`L1`)** dominate `action_abs`, `power_abs`, and `qvel_abs` (`26_12_20`: `act_max` med `54.5%`, `pwr_max` med `58.2%`, `5/6` L0 + `1/6` L1; `20_12_10`: `act_max` med `82.8%`, `pwr_max` med `94.0%`, `6/6` L0). No leg-0 code/index bug was found; `ant_morph_env/xml_gen.py:152` hardcodes **2.11× higher sliding friction on left feet** (`1.9` vs `0.9`), which directly aligns with `12/12` left-leg dominance. Re-test `26_12_20` after `ep 600+` or run an ablation with symmetric foot friction if balanced quadruped gaits are desired.
- **`29_12_14` post-`3194b4c` status (active, ep 358–359, updated 2026-12-31)**: Healthy (`0` non-finite values, `0` log warnings/errors, `4.946–4.955 steps/s` active). Locked `100.0%` 1k-cap by `65k–92.5k` steps. Slow, statistically significant upward `xv` creep confirmed across all 6 seeds (`ep 200–359` $\rho=+0.252$, $p=2.38\times 10^{-8}$; `275k–300k` med `+0.0242`; new sustained peak `s42 ep 347` `+0.1656 m/s`). Watch `ep 400` warmup exit with `min_win_velocity: 0.15` and `random_spawn_yaw: true`.
- **`26_12_20` post-`c0a6a20` final status (stopped at ep 408–409, `2026-12-29 13:44`)**: Healthy through stop (`326,907–352,839` steps, `best_composite_score` med `1188.6` / max `1351.0`, `wr` `0.466/0.619/0.636`, `r_ref` `1101.5/1113.3/1208.6`).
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

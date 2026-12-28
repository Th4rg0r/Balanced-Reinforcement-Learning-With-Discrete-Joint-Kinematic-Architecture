# Phase 4 — Training Runners, Arena Co-Training & HPO

## 1. Scope & Owned Files / Packages

Phase 4 owns end-to-end training orchestration across Ant-v5, Unitree Go1 Quadruped Dog, and Humanoid-v5, multi-seed Arena co-training schedules, checkpoint/resume persistence, JSONL log utilities, and the 5-stage multi-fidelity Optuna/CMA-ES hyperparameter optimization (HPO) pipeline.

| File | Lines | Responsibility |
| :--- | ---: | :--- |
| [experiments/__init__.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/__init__.py) | 1 | Package docstring for `experiments`. |
| [experiments/train_ant_brl.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/train_ant_brl.py) | 2,272 | Ant-v5 training runner (single-seed, `ProcessPoolExecutor` parallel, and Arena co-training), deterministic eval suite, atomic checkpointing with Windows retry, progress JSON/JSONL logging, and legacy velocity-curriculum migration. |
| [experiments/train_dog_brl.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/train_dog_brl.py) | 1,999 | Unitree Go1 quadruped training runner (single-seed, parallel, Arena), checkpointing/resume, and Dog eval/logging integration. |
| [experiments/train_humanoid_brl.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/train_humanoid_brl.py) | 2,000 | Humanoid-v5 training runner (single-seed, parallel, Arena), checkpointing/resume, and Humanoid eval/logging integration. |
| [experiments/backfill_jsonl_ts.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/backfill_jsonl_ts.py) | 201 | CLI utility to backfill `"ts"` timestamps into existing `*_progress.jsonl` files from accompanying `.log` files. |
| [experiments/optimize_hyperparams.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/optimize_hyperparams.py) | 1,661 | 5-stage Optuna + CMA-ES multi-fidelity HPO driver producing `config/optimal_config.yaml`, `hpo_report.md`, and `hpo_summary.json`. |
| [experiments/hpo/__init__.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/hpo/__init__.py) | 49 | Re-exports HPO search space, importance, worker, and monitor APIs. |
| [experiments/hpo/search_space.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/hpo/search_space.py) | 760 | Tiered hyperparameter specs (`HYPERPARAM_SPECS`: 40 params across Tiers A/B/C), config mapping, static param/FLOP/VRAM estimator, bound narrowing, and Optuna sampling helper. |
| [experiments/hpo/importance.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/hpo/importance.py) | 196 | PED-ANOVA + fANOVA + prior-tier importance blending (with Spearman rank-corr fallback for `< 8` completed trials) and Stage 2/3 parameter partitioning. |
| [experiments/hpo/trial_worker.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/hpo/trial_worker.py) | 311 | Single-trial multi-seed evaluator wrapping `train_ant_brl.run_single_seed` with static/dynamic VRAM, param, and slowdown guards plus ASHA pruning callback. |
| [experiments/hpo/progress_monitor.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/hpo/progress_monitor.py) | 405 | Thread-safe `HPOProgressMonitor`, `BaselineStats`, ASCII progress bar, stage dashboards, and final head-to-head comparison table. |
| [tests/test_end_to_end.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/tests/test_end_to_end.py) | 436 | Ant E2E tests: SimSiam loss convergence, 3-seed pipeline + checkpoint round-trip, resume/extend/skip, step milestones, parallel logging, EMA target networks (Phase 2), and 4-seed Arena schedule/co-training. |
| [tests/test_humanoid_dog_e2e.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/tests/test_humanoid_dog_e2e.py) | 140 | CPU smoke + resume tests for `train_humanoid_brl.run_single_seed` and `train_dog_brl.run_single_seed`. |
| [tests/test_hpo.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/tests/test_hpo.py) | 431 | HPO unit/integration tests: search space + static estimator, importance blending/partitioning, monitor formatting, 5-stage `--smoke` + `--resume`, stage parsing/autodetect, baseline calibration/stale trial cleanup, and `--start-stage 4`. |

## 2. Core Types, Interfaces & Contracts

### Training Runners (`train_ant_brl.py`, `train_dog_brl.py`, `train_humanoid_brl.py`)
All three runners share a parallel public surface:
- `run_single_seed(seed, cfg, episodes, max_steps, eval_interval, device="cpu", seed_idx=0, total_seeds=1, verbose=True, eval_callback=None, max_gpu_mem_gb=0.0, checkpoint_dir=None, checkpoint_interval=0, resume=False, step_milestones=None, log_file=None, progress_jsonl_file=None, parallel_mode=False) -> Dict[str, Any]`
  - Returns dict with keys: `seed`, `episodes`, `benchmarks`, `final_ema_win_rate`, `param_count`, `peak_gpu_mem_mb`, `total_env_steps`, `total_wall_sec`, `sec_per_step`, `pruned`, `mem_exceeded`, `best_composite_score`, `best_checkpoint_path`, `final_checkpoint_path`, `periodic_checkpoint_paths`, `milestone_checkpoint_paths`, `completed_episodes`, `target_episodes`, `is_resumed`, `resume_count` (plus `skipped=True` if already at target).
- `generate_arena_phase_schedule(seeds: List[int]) -> List[List[Tuple[int, Optional[int]]]]`
  - Complete 1-factorization round-robin schedule over `seeds`. Every ordered `(actor_seed, disciple_seed)` pair with `actor_seed != disciple_seed` appears exactly once per phase (`N*(N-1)` directed pairings; for `N=4`, explicit Round 1 `[(s0, s2), (s1, s3)]`, Round 2 reversed, 6 rounds total). Odd `N >= 3` inserts `None` so the unpaired seed runs solo in both orientations.
- `run_arena_training(seeds, cfg, episodes, max_steps, eval_interval, device="cpu", verbose=True, checkpoint_dir=None, checkpoint_interval=0, resume=False, step_milestones=None, log_dir=None, arena_episodes_per_match=1) -> List[Dict[str, Any]]`
  - Runs all seeds in-process in round-robin `(actor, disciple)` pairs by passing `disciple_orchestrator` and `disciple_episode_idx` to `actor_st["orchestrator"].run_episode(...)`. Returns per-seed dicts with `"arena_mode": True`.
- `compute_composite_benchmark_score(bench_results, objective_mode="mixed") -> float`
  - `objective_mode`: `"mixed"` (`0.5 * std + 0.5 * mean(OOD)`), `"standard"`, or `"ood"`.
  - Standard keys: Ant (`"Standard-Ant-v5"`, `"Standard-Ant-v4"`, `"Standard-Ant"`), Dog (`"Standard-Go1"`), Humanoid (`"Standard-Humanoid-v5"`).
- `evaluate_benchmark_suite(agent, env, max_steps=200, verbose=True, log_fn=None)` (Ant only; Dog and Humanoid import `evaluate_dog_benchmark_suite` / `evaluate_humanoid_benchmark_suite` from their Phase 3 wrapper modules).
  - Ant suite evaluates **2** morphologies deterministically: `Standard-Ant-v5`/`v4` (4 legs, zero tweak) and `Hexapod-Ant` (6 legs, tweak `[300, 0, ..., 0, 400]`), saving/restoring agent context, action mask, limb kinematics, and `_joint_ranges_rad` in a `finally` block.
- Checkpoint I/O:
  - `save_training_checkpoint(...) -> Path`: saves `.pt` payload via `.pt.tmp` + rename containing `seed`, `episode`, `total_env_steps`, `config` (`config_to_dict`), `agent_state_dict`, `tweaker_state_dict`, `tweaker_optimizer_state_dict`, `balancer_state_dict`, `balancer_actor_optimizer_state_dict`, `balancer_critic_optimizer_state_dict`, `balancer_meta`, `win_evaluator`, `warmup_state`, `benchmark_metrics`, `composite_score` (and `vel_curriculum` on Ant only).
  - `load_training_checkpoint(path, device="cpu") -> (agent, tweaker, balancer, cfg, payload)`: loads with `weights_only=False`.
  - `save_progress_metadata(path, metadata)` / `load_progress_metadata(path)`: atomic JSON persistence for `progress.json`.
- CLI `main(argv=None) -> Dict[str, Any]` flags shared by all three runners:
  - `--config`, `--seeds`, `--episodes`, `--max-steps`, `--n-sim`, `--device`, `--parallel-seeds`, `--output-dir`, `--checkpoint-interval`, `--no-save-checkpoints`, `--resume`, `--step-milestones` (default `"1000000,3000000,10000000"`), `--log-dir`, `--arena-mode` / `--no-arena-mode`, `--arena-episodes-per-match`.
  - Default `--output-dir`: `"outputs"` (Ant), `"outputs/dog_validation"` (Dog), `"outputs/humanoid_validation"` (Humanoid).
- Ant-only helpers: `_atomic_replace_with_retry(src, dst, max_attempts=12, initial_delay=0.05)` for Windows `PermissionError` file locks.
- Dog/Humanoid-only helpers: `_build_dog_env_and_cfg` / `_build_humanoid_env_and_cfg` (dynamically sets `la_mcts.obs_dim` from `env.observation_space.shape[0]`), `_find_resume_checkpoint`, `_restore_seed_state_from_payload`.

### JSONL Backfill (`experiments/backfill_jsonl_ts.py`)
- `EPISODE_LOG_RE`: regex matching `[YYYY-MM-DD HH:MM:SS] [(Arena <...> | )?Seed <...> | Ep <N>/<M>`.
- `parse_episode_timestamps(log_path) -> (queues, latest)`: FIFO per-episode timestamp deque (handles resumed/repeated episodes in order) + latest fallback.
- `find_accompanying_log(jsonl_path) -> Optional[Path]`, `backfill_jsonl_file(jsonl_path, log_path, out_path, overwrite_ts=False) -> (total, updated, missing)`, `resolve_logs_dir(input_dir) -> Path`.
- CLI flags: `--input-dir` / `-i`, `--output-dir` / `-o`, `--overwrite-ts`.

### HPO Package (`experiments/hpo/` & `experiments/optimize_hyperparams.py`)
- `HyperparamSpec` (frozen dataclass): `name`, `section` (`"la_mcts"`, `"brl"`, `"coupled"`), `field`, `tier` (`"A"`/`"B"`/`"C"`), `kind` (`"float"`/`"int"`/`"categorical"`), `default`, `low`, `high`, `choices`, `log`, `cost_sensitive`, `description`.
- `PRIOR_TIER_WEIGHTS`: `{"A": 1.00, "B": 0.55, "C": 0.20}`.
- `HYPERPARAM_SPECS`: **40** parameters (9 Tier A, 15 Tier B, 16 Tier C).
- `ImportanceResult`: `name`, `tier`, `prior_weight`, `ped_anova_score`, `fanova_score`, `empirical_score` (`0.60*ped + 0.40*fanova`), `blended_score`, `promoted_or_active`.
- `FidelityStage` (frozen dataclass): `name`, `episodes`, `max_steps`, `eval_interval`, `seeds`, `budget_fraction`.
- `TrialEvalResult`: `raw_score_mean`, `raw_score_std`, `standard_ant_mean`, `ood_suite_mean`, `penalized_objective`, `cost_penalty`, `sec_per_step`, `total_wall_sec`, `total_env_steps`, `param_count`, `peak_gpu_mem_mb`, `ema_win_rate`, `feasible`, `pruned`, `infeasibility_reason`.
- `BaselineStats` & `HPOProgressMonitor`: thread-safe logging (`set_baseline`, `start_stage`, `record_trial_heartbeat`, `record_trial_result`, `print_stage_dashboard`, `print_final_head_to_head`).
- HPO CLI `optimize_hyperparams.main(argv=None)`: `--base-config`, `--output-config`, `--output-dir`, `--budget-hours`, `--device`, `--workers`, `--max-gpu-mem-gb`, `--cost-penalty-lambda`, `--objective` (`mixed`/`standard`/`ood`), `--final-seeds`, `--final-episodes` (default `3000`; `0` auto-scales from `--final-hours`), `--final-max-steps` (default `1000`), `--final-hours`, `--resume`, `--start-stage` / `--from-stage` (`auto`, `0`..`4`, or aliases), `--skip-completed`, `--smoke`, `--debug` / `--verbose-trials`, `--quiet`.

## 3. Current Architecture & Data Flow

### Training Runner Dispatch (`main`)
1. Load YAML via `config.load_config`, apply CLI overrides (`--n-sim`, `--seeds`, `--episodes`, `--max-steps`, `--device`, `--parallel-seeds`, `--checkpoint-interval`, `--arena-mode`, `--arena-episodes-per-match`), fall back to `cpu` if CUDA unavailable.
2. Execution mode dispatch:
   - **Arena Mode** (`arena_mode and num_seeds >= 2`): single process runs `run_arena_training`, cycling through `generate_arena_phase_schedule(seeds)` so pairs share trajectories via `orchestrator.run_episode(..., disciple_orchestrator=..., disciple_episode_idx=...)`.
   - **Sequential Mode** (`parallel_seeds <= 1 or num_seeds <= 1`): calls `run_single_seed` per seed.
   - **Parallel Mode** (else): spawns `ProcessPoolExecutor(max_workers=min(parallel_seeds, num_seeds))` invoking `_parallel_seed_worker` (pins `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)`).
3. Artifacts written per run under `--output-dir`:
   - `checkpoints/seed_<N>/`: `best_model.pt`, `final_model.pt`, `latest_checkpoint.pt`, optional `checkpoint_ep_<EEEE>.pt`, optional `checkpoint_step_<label>.pt`, `progress.json`.
   - Top-level copies: `best_overall_model.pt` and `final_model.pt` (from the seed with highest `best_composite_score`).
   - `logs/seed_<N>.log` and `logs/seed_<N>_progress.jsonl`.
   - `benchmark_summary.json` and `training_status.json`.

### Step & Phase Scaling Inside Runners
- If `max_steps != nominal_max_steps`, scales `brl.initial_r_ref`, `brl.benchmark_r_ref`, and `brl.tau_s` by `step_scale = max_steps / nominal_max_steps` (with floors 10 / 50 / 10).
- If `episodes < cfg.brl.total_episodes`, scales `warmup_episodes`, `brl_episodes`, and `total_episodes` proportionally (`warmup >= 2`, `brl >= warmup + 1`).
- `train_every = la_mcts.train_every_steps` if `> 0` else `max(1, max_steps // 2)`.

### 5-Stage HPO Pipeline (`optimize_hyperparams.py`)
```mermaid
flowchart LR
    S0["Stage 0: Baseline Calibration<br/>(40ep x 100st x 2s, 2%)"] --> S1["Stage 1: Broad Screening<br/>Sobol QMC -> TPE + Hyperband<br/>(40ep x 100st x 1s, 25%)"]
    S1 --> IMP["Importance Analysis<br/>Prior + 0.6*PED-ANOVA + 0.4*fANOVA<br/>+ Bound Narrowing (0.60)"]
    IMP --> S2["Stage 2: Focused BO<br/>Multivariate TPE + Hyperband<br/>(100ep x 150st x 2s, 30%)"]
    S2 --> S3A["Stage 3a: CMA-ES Core<br/>Top continuous/int (70% of S3)<br/>(300ep x 250st x 2s)"]
    S3A --> S3B["Stage 3b: Minor Params<br/>TPE refinement (30% of S3)<br/>(300ep x 250st x 2s)"]
    S3B --> S4["Stage 4: Holdout Selection<br/>LCB (mean - 0.5*std)<br/>(300ep x 250st x 3s, 13%)"]
    S4 --> OUT["optimal_config.yaml<br/>hpo_report.md<br/>hpo_summary.json"]
```
- Persistence: Optuna `JournalStorage` (`JournalFileBackend` + `JournalFileOpenLock`) at `<output-dir>/optuna_journal.log`, `baseline_calibration.json`, and intermediate `optimal_config.partial.yaml`.
- Feasibility & cost penalty (`trial_worker.py`): static pre-check rejects configs exceeding `max_params=25_000_000` or `max_gpu_mem_gb`; runtime blends `0.6 * measured_ratio + 0.4 * static_rel_cost_factor` and penalizes `cost_penalty_lambda * max(1.0, baseline_seed_std) * (log2(eff_slowdown) + 0.25 * max(0, (params - 2M) / 5M))`. Infeasible if `eff_slowdown > 3.5` or OOM/non-finite.
- Winner selection: `LCB = penalized_objective - 0.5 * raw_score_std`, tie-broken by lower `sec_per_step` then lower `param_count`.

## 4. Configuration & Asset Dependencies

- Default YAML configs referenced by runners and tests:
  - `config/default_config.yaml` (default for all three runners and HPO)
  - `config/humanoid_optimal_config.yaml` (used in `tests/test_humanoid_dog_e2e.py`)
  - `config/dog_optimal_config.yaml` (used in `tests/test_humanoid_dog_e2e.py`)
  - `config/optimal_config.yaml` (default output path of `optimize_hyperparams.py` when not `--smoke`)
- Config dataclasses consumed: `SystemConfig`, `RunConfig`, `LAMCTSConfig`, `BRLConfig`, `AntMorphConfig` / `DogMorphConfig` / `HumanoidMorphConfig`, plus `config_to_dict`, `config_from_dict`, `load_config`, `save_config`, and `resolve_ant_brl_config` (Ant runner only).
- `run.arena_mode` and `run.arena_episodes_per_match` are read via `getattr(..., True)` / `getattr(..., 1)` fallbacks.
- `run.gpu_mem_fraction` caps CUDA allocator fraction (`min(0.95, frac)`) inside `run_single_seed`.

## 5. Cross-Phase Dependencies

### Upstream (Phase 4 imports from)
- **Phase 0 (`config`)**: `SystemConfig`, `RunConfig`, `LAMCTSConfig`, `BRLConfig`, `load_config`, `save_config`, `config_to_dict`, `config_from_dict`, `resolve_ant_brl_config`.
- **Phase 1 (`brl_core`)**: `DDPGBalancer`, `StochasticTweakerActorCritic`, `BRLTrainingOrchestrator`.
- **Phase 2 (`la_mcts`)**: `LatentActionMCTSAgent` (and in `tests/test_end_to_end.py`: `SelfAttentionBackbone`, `MultiPeakGMMActorHead`, `SupportCriticHead`, `ModelRepresentationTrainer`, `EpisodeTrajectory`).
- **Phase 3 (`*_morph_env`)**:
  - `ant_morph_env.wrapper.MorphologicalAntBRLWrapper`
  - `dog_morph_env.wrapper.MorphologicalDogBRLWrapper`, `evaluate_dog_benchmark_suite`
  - `humanoid_morph_env.wrapper.MorphologicalHumanoidBRLWrapper`, `evaluate_humanoid_benchmark_suite`

### Downstream (consumed by Phase 5 & external users)
- Saved `.pt` checkpoints (`best_overall_model.pt`, `final_model.pt`, `latest_checkpoint.pt`, `checkpoint_step_*.pt`) and `load_training_checkpoint` APIs.
- `logs/seed_<N>.log`, `logs/seed_<N>_progress.jsonl`, `training_status.json`, and `benchmark_summary.json` consumed by plotting/chart tools and `backfill_jsonl_ts.py`.

## 6. Invariants, Edge Cases & Gotchas

- **Ant vs. Dog/Humanoid checkpoint parity gap**:
  - `train_ant_brl.py` uses `_atomic_replace_with_retry` (12 retries for Windows `PermissionError`), calls `resolve_ant_brl_config`, uses `tweaker.load_compatible_state_dict`, `balancer.load_compatible_state_dict`, and `balancer.load_compatible_meta`, restores `vel_curriculum` (with migration from legacy velocity checkpoints via `balancer_meta.recent_returns`), and calls `env.set_total_env_steps(...)` after evals/resume.
  - `train_dog_brl.py` and `train_humanoid_brl.py` use raw `tmp_path.replace(...)` (vulnerable to transient Windows AV/reader locks), direct `load_state_dict` (no shape-compatibility fallback), and omit `vel_curriculum` and `env.set_total_env_steps(...)`.
- **JSONL schema drift**: Ant writes `is_warmup` and `warmup_rolling_vel` (and `num_legs`, `spawn_yaw` in Arena mode); Dog and Humanoid omit these fields.
- **`backfill_jsonl_ts.py` regex limitation**: `EPISODE_LOG_RE` matches `[Seed ...]` and `[Arena ... | Seed ...]` lines, so it does **not** match Dog/Humanoid log prefixes (`[Dog Seed ...]`, `[Hum Seed ...]`, `[Dog Arena ...]`, `[Hum Arena ...]`).
- **Arena resume & uneven completion**: In `run_arena_training`, if an actor already reached `episodes` while its paired disciple still needs episodes, the actor runs an extra episode purely to drive the disciple's `disciple_summary` without incrementing the actor's `completed_episodes`.
- **Arena mode precedence**: When `arena_mode` is enabled and `num_seeds >= 2`, `--parallel-seeds` is bypassed (all seeds run sequentially inside one process so Actor and Disciple share in-memory trajectories).
- **HPO is Ant-only**: `experiments/hpo/trial_worker.py` and `experiments/optimize_hyperparams.py` hardcode `experiments.train_ant_brl` and `cfg.ant_morph`; there is no Dog/Humanoid HPO mode.
- **HPO stale 5-creature runtime estimate**: `compute_final_run_protocol` estimates eval overhead as `5.0 / 10.0 * max_steps` (5 creatures), even though Ant's `evaluate_benchmark_suite` currently evaluates only 2 creatures (`Standard-Ant-v5`/`v4` and `Hexapod-Ant`).
- **HPO Windows RAM detection**: `detect_hardware_and_workers()` reads `/proc/meminfo`, which does not exist on Windows, so it always falls back to `ram_gb = 16.0`.
- **HPO Optuna categorical distribution constraint**: `sample_trial_params()` intentionally ignores `narrowed_bounds` for `categorical` parameters so distributions stay identical across trials in a study.
- **HPO pruning & Stage 0/3**: `trial_worker.py` only invokes `pruning_callback` on `s_idx == 0` (the first seed). `optimize_hyperparams.py` uses `CmaEsSampler` in Stage 3a only when `s3a_trials >= 6 and not args.smoke`; otherwise it uses multivariate `TPESampler`.
- **HPO minor naming/text quirks**: `format_Config_header` has a capital `C`, and its generated YAML header contains `"Top Wichtigste Params"`.
- **Test placement cross-boundary**: `tests/test_end_to_end.py::test_agent_ema_target_networks` directly tests Phase 2 (`LatentActionMCTSAgent` EMA target networks and `EpisodeTrajectory` TD bootstrap).

## 7. Verification Commands

Windows PowerShell 5.1 commands (use `;` instead of bash `&&`/`||`):

```powershell
# All Phase 4 tests
.venv\Scripts\pytest.exe tests\test_end_to_end.py tests\test_humanoid_dog_e2e.py tests\test_hpo.py

# Individual Phase 4 suites
.venv\Scripts\pytest.exe tests\test_end_to_end.py
.venv\Scripts\pytest.exe tests\test_humanoid_dog_e2e.py
.venv\Scripts\pytest.exe tests\test_hpo.py

# Fast targeted checks
.venv\Scripts\pytest.exe tests\test_hpo.py -k "not smoke"
.venv\Scripts\pytest.exe tests\test_end_to_end.py -k "arena_mode"
```

## 8. Current Limitations / Manual Steps

- Heavy code duplication across `train_ant_brl.py`, `train_dog_brl.py`, and `train_humanoid_brl.py` (`generate_arena_phase_schedule`, `_parallel_seed_worker`, progress/checkpoint helpers, Arena loop, and `main` CLI boilerplate).
- No Windows file-lock retry or `load_compatible_*` checkpoint migration in Dog and Humanoid runners.
- `optimize_hyperparams.py` only optimizes Ant-v5 (`cfg.ant_morph`) and lacks multi-environment support, accurate Windows RAM detection, and updated eval-suite creature count in its runtime estimator.
- `backfill_jsonl_ts.py` does not recognize Dog/Humanoid log line prefixes.
- `compute_final_run_protocol` hardcodes `warmup_episodes=50` and `brl_episodes=2500` when `final_episodes == 3000`.
- Full multi-seed GPU training runs (`3,000` episodes × `1,000` steps × `10` seeds) and full 24h HPO sweeps require manual execution on a CUDA-capable host.

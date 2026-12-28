# Repository Overview — Balanced Reinforcement Learning & LA-MCTS

> **Status**: Consolidated living architecture truth (Stages 1–3 complete). For a quick command lookup, see [phase-overview.md](./phase-overview.md).

## 1. System Purpose

`Balanced-Reinforcement-Learning-GMCTS` (`rl_ant`) combines:
1. **Balanced Reinforcement Learning (BRL)**: A 3-agent cybernetic curriculum (`Agent`–`Tweaker`–`Balancer`) with a differentiable bounded knapsack budget projection and 18D perception distortion filter.
2. **Latent-Action MCTS (LA-MCTS) & Universal Limb-Geometry Control**: Decoupled whole-body backbone (`SelfAttentionBackbone`) and shared limb transformer (`MorphologicalLimbHead`) enabling single-morphology training with zero-shot transfer across 3-, 4-, and 6-legged topologies, paired with multi-step latent dynamics (SimSiam consistency) and symlog categorical critics.
3. **Morphological MuJoCo Environments**: Procedural 3–6 leg Ant/Spider wrapper (`ant_morph_env`), Unitree Go1 quadruped wrapper (`dog_morph_env`), and Humanoid-v5 wrapper (`humanoid_morph_env`), all exposing a shared 27D per-limb kinematics contract.
4. **Arena Co-Training & HPO**: Multi-seed Master→Disciple Arena training runners (Ant/Dog/Humanoid) and Ant-only Optuna/CMA-ES tiered hyperparameter optimization (`experiments/hpo/`).
5. **Visualization & Analytics**: Offscreen video recording/rendering, matplotlib progress plots, live chart HTTP server (`serve_charts.py`), and live checkpoint-watching web MP4 viewer (`spider_viewer.py`, HTTP 206 byte-range streaming on port 8081).

## 2. Stack & Runtime

- **Language**: Python `>=3.11` (`.venv\Scripts\python.exe`, Python 3.11.9)
- **Frameworks**: PyTorch 2.6.0 (CUDA 12.4 optional), NumPy 2.4.6, Gymnasium[mujoco] 1.4.0, MuJoCo 4.0.0, SciPy 1.17.1, PyYAML 6.0.3, Optuna 5.0.0, CMA-ES 0.13.1
- **Visualization** (in `requirements.txt`, omitted from `pyproject.toml`): `imageio`, `imageio-ffmpeg`, `matplotlib`, `pillow`, `glfw`
- **Testing**: pytest 9.2.0 (`.venv\Scripts\pytest.exe`, `testpaths = ["tests"]`, `pythonpath = ["."]`)
- **Host Shell**: Windows PowerShell 5.1 (use `;` instead of bash `&&`/`||`)

## 3. Hard Global Invariants

- **Raw Benchmark Rewards (Ant / Humanoid)**: `pure_raw_reward_mode` exists only in `MorphologicalAntBRLWrapper` (Humanoid always returns raw `Humanoid-v5` reward; Dog always uses its shaped reward). When `pure_raw_reward_mode: true`, Ant still subtracts `upside_down_penalty > 0` on training-mode terminations if configured.
- **20D BRL vs 18D Actor Perception Contract**: `config/default_config.yaml` sets `brl.num_params: 18` and `ant_morph.variable_leg_positions: true`. Ant callers **must** run `resolve_ant_brl_config(cfg)` (promotes `brl.num_params` 18→20 for leg-mount shifts `w[18..19]` while keeping `la_mcts.context_dim=18`). `PerceptionDistortionFilter.reset_episode()` slices `t_in[:18]`, silently hiding leg-mount shifts from the Actor.
- **Morphological Zero-Shot Invariance**: All 3 wrappers expose a 27D `get_limb_kinematics()` tensor (`(num_legs, 27)` Ant, `(4, 27)` Dog, `(5, 27)` Humanoid). In Ant, `_get_canonical_obs()` copies only `min(n_legs, 4)` legs into the fixed 27D/105D vector; legs 5–6 are only visible via `limb_kinematics`.
- **Non-Mirrored Limb-Local Joint Convention (Ant)**: All legs use hip axis `(0, 0, +1)` (`+` = limb-local LEFT) and outward-orthogonal ankle axis `(-dy, dx, 0)` with range `[30°, 70°]` (`+` = DOWN `-z`). `w_9`/`w_4` scale `actuator_gear[:, 0]` only (`gainprm` stays nominal).
- **Humanoid Floor Friction Scaling**: Scales `geom_friction[:, 0]` across *all* geoms (incl. floor) because MuJoCo combines friction as `max(geom1, geom2)`.
- **Differentiable Bounded Knapsack**: `Balancer` budgets/costs and `Tweaker` proposals are projected through `DifferentiableKnapsackProjection` respecting `[0, param_max]` and `budget_max`. (`tweaker.py` detaches `w_proj_mean` in its `proj_discrepancy` MSE loss.)
- **Latent State & Dynamics Contracts**: `z_t`, `z_cum`, and dynamics predictions `z_next` are strictly row-wise `min_max_normalize`d to `[0, 1]^d`. Dynamics transition `cur_rep -> next_rep` (`z_state`) only; cumulative EMA (`z_cum_state`) is computed on demand. `Point A` latent noise perturbs only the Actor root (`z_actor_root`); Critic always evaluates clean `z_cum_root`. `use_joint_ready` activates only when `cfg.joint_ready_mode and (cfg.obs_dim in (27, 105)) and cfg.max_action_dim >= 8`.
- **Arena Mode Precedence**: When `arena_mode` is true and `num_seeds >= 2`, `--parallel-seeds` is bypassed in favor of in-process round-robin Master→Disciple pairing.
- **Canonical vs Harsh Video Scenarios**: Canonical validation scenarios return 12-dim `tweak` arrays; `--scenario harsh` returns 18-dim `tweak` arrays with `tweak[12:18]=0.0` (strictly zero perception distortion).
- **Config Compatibility**: `_filter_known()` silently drops unknown YAML keys with `warnings.warn(...)`. Checkpoint configs round-trip via `config_to_dict()` / `config_from_dict()`.

## 4. High-Level Architecture

```mermaid
flowchart TB
    P0["Phase 0: Config & Packaging (config/, pyproject.toml)"]
    P1["Phase 1: BRL Core (brl_core/)"]
    P2["Phase 2: LA-MCTS & Limb Heads (la_mcts/)"]
    P3["Phase 3: Morph Envs (ant/dog/humanoid_morph_env/)"]
    P4["Phase 4: Training Runners & HPO (experiments/train_*, hpo/)"]
    P5["Phase 5: Visualization & Web Viewers (video, plots, viewers)"]
    P6["Phase 6: Run Observation & Eval (docs/working/phase6.md)"]

    P0 --> P1
    P0 --> P2
    P0 --> P4
    P0 --> P5
    P1 --> P2
    P1 --> P3
    P1 --> P4
    P2 --> P4
    P2 --> P5
    P3 --> P4
    P3 --> P5
    P4 --> P5
    P4 -. read-only .-> P6
    P5 -. read-only .-> P6
```

> Note: Phase 3 (`*_morph_env/`) has no direct `from config import ...` imports; its config dataclasses (`AntMorphConfig`, `DogMorphConfig`, `HumanoidMorphConfig`) live in Phase 0 and are passed down by Phase 4 / Phase 5.

## 5. Phase Index & Dependency Map

| Phase | Doc | Owned Paths | Responsibility | Read Also |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0** | [phase0.md](./phase0.md) | `config/`, `pyproject.toml`, `requirements.txt`, `README.md`, `LICENSE`, `task.md`, `needle.md`, `instructions.md`, `paper/` | Configuration dataclasses, YAML defaults, `resolve_ant_brl_config`, packaging metadata, and research docs | — |
| **Phase 1** | [phase1.md](./phase1.md) | `brl_core/`, `tests/test_knapsack.py`, `tests/test_perception_brl.py` | 3-agent BRL curriculum (`Balancer`, `Tweaker`, `Knapsack`, `PerceptionDistortionFilter`, `BRLTrainingOrchestrator`, `interfaces`) | Phase 0 |
| **Phase 2** | [phase2.md](./phase2.md) | `la_mcts/`, `tests/test_la_mcts.py`, `tests/test_morphological_limb_head.py` | Limb-aware backbone, `MorphologicalLimbHead`, GMM/servo heads, categorical critic, SimSiam dynamics, Sampled MCTS, agent & replay | Phase 0, Phase 1 |
| **Phase 3** | [phase3.md](./phase3.md) | `ant_morph_env/`, `dog_morph_env/`, `humanoid_morph_env/`, `tests/test_ant_wrapper.py`, `tests/test_dog_wrapper.py`, `tests/test_humanoid_wrapper.py` | Procedural 3–6 leg Ant XML generator + wrapper, Unitree Go1 wrapper + XML asset, Humanoid-v5 wrapper, shared 27D kinematics | Phase 0, Phase 1 |
| **Phase 4** | [phase4.md](./phase4.md) | `experiments/__init__.py`, `experiments/train_*.py`, `experiments/backfill_jsonl_ts.py`, `experiments/hpo/`, `experiments/optimize_hyperparams.py`, `tests/test_end_to_end.py`, `tests/test_humanoid_dog_e2e.py`, `tests/test_hpo.py` | Multi-seed Arena training runners (Ant/Dog/Humanoid), JSONL utilities, and Ant-only Optuna/CMA-ES HPO pipeline | Phase 0, Phase 1, Phase 2, Phase 3 |
| **Phase 5** | [phase5.md](./phase5.md) | `experiments/video_recorder.py`, `experiments/render_*.py`, `experiments/plot_progress.py`, `serve_charts.py`, `spider_viewer.py`, `tests/test_video_rendering.py`, `tests/test_plot_progress.py`, `tests/test_spider_viewer.py` | Offscreen video recording & rendering, training progress plots, live chart HTTP server, and live checkpoint-watching web MP4 viewer (`spider_viewer.py`) | Phase 0, Phase 2, Phase 3, Phase 4 |
| **Phase 6** | [phase6.md](./phase6.md) | `docs/working/phase6.md` (read-only consumer of `outputs/`, `videos/`, `config/`, git history) | Living run-observation log, active/past run inventory, metric snapshots, and before/after change-impact tracking | Phase 0, Phase 4, Phase 5 |

## 6. Shared Hotspots (Serialize During Parallel Runs)

- `docs/working/overview.md`
- `docs/working/phase-overview.md`
- `pyproject.toml`
- `requirements.txt`
- `config/default_config.yaml`
- `config/__init__.py`

## 7. Known Cross-Phase Drift & Notable Gaps (Baseline Snapshot)

- **Missing YAML configs**: `config/humanoid_optimal_config.yaml` (referenced by `requirements.txt` & `tests/test_humanoid_dog_e2e.py`) and `config/dog_optimal_config.yaml` (referenced by `tests/test_humanoid_dog_e2e.py`) do not exist in `config/`.
- **Known test drift**:
  - `tests/test_perception_brl.py::test_orchestrator_warmup_velocity_rolling_window_gate` expects `warmup_target_velocity == 1.5`, while `SystemConfig()` / `config/default_config.yaml` set `0.0`.
  - `tests/test_la_mcts.py::test_needle_point_d_critic_warmup_and_config_defaults` expects `critic_horizon_steps == 40`, while `config/default_config.yaml` sets `80`.
  - `tests/test_video_rendering.py` has a duplicate `test_sequential_seed_rendering_no_black_screen` and a stale `spec["num_legs"] == 4` assertion for `ant` in `test_harsh_scenario_full_perception`.
- **Stale docs / metadata**: `config/DEFAULT_CONFIG_GUIDE.md` lags behind `config/default_config.yaml`; `pyproject.toml` points `readme` to `task.md` (German spec) instead of `README.md`.
- **Stray / unignored artifacts**: `p.patch` is untracked/not in `.gitignore`; `config/.f.swp`, `config/bckp/`, `bckps/`, `needle.md` are ignored.
- **Security / robustness notes**: `serve_charts.py` `/image/<name>` lacks filename path-traversal validation; only `train_ant_brl.py` uses `_atomic_replace_with_retry` and `load_compatible_*` checkpoint loaders.

## 8. Build & Verification Commands (Windows PowerShell 5.1)

- **Python / Pytest**: `.venv\Scripts\python.exe` and `.venv\Scripts\pytest.exe`
- **Full test suite** (run sequentially by coordinator): `.venv\Scripts\pytest.exe`
- **Phase 0 config check**:
  ```powershell
  .\.venv\Scripts\python.exe -c "import warnings; from config import SystemConfig, load_config, config_to_dict, resolve_ant_brl_config; warnings.simplefilter('error'); d=config_to_dict(SystemConfig()); y=config_to_dict(load_config('config/default_config.yaml')); diffs=[(s,k,d[s][k],y[s][k]) for s in d for k in d[s] if d[s][k]!=y[s][k]]; assert not diffs, diffs; r=resolve_ant_brl_config(load_config('config/default_config.yaml')); assert r.brl.num_params==20 and r.la_mcts.context_dim==18; print('Phase 0 config check OK')"
  ```
- **Phase 1**: `.venv\Scripts\pytest.exe tests/test_knapsack.py tests/test_perception_brl.py -v --tb=short` (fast: `tests/test_knapsack.py`)
- **Phase 2**: `.venv\Scripts\pytest.exe tests/test_la_mcts.py tests/test_morphological_limb_head.py -q`
- **Phase 3**: `.venv\Scripts\pytest.exe tests/test_ant_wrapper.py tests/test_dog_wrapper.py tests/test_humanoid_wrapper.py`
- **Phase 4**: `.venv\Scripts\pytest.exe tests\test_end_to_end.py tests\test_humanoid_dog_e2e.py tests\test_hpo.py` (fast: `tests\test_hpo.py -k "not smoke"`)
- **Phase 5**: `.venv\Scripts\pytest.exe tests/test_video_rendering.py tests/test_plot_progress.py tests/test_spider_viewer.py` (fast: `-k "not real_ant_checkpoint_render_smoke"`)
- **Phase 6** (read-only run snapshot): `.venv\Scripts\python.exe -c "import json, pathlib; pjs=sorted(pathlib.Path('outputs').glob('*/checkpoints/seed_*/progress.json')); print(f'Found {len(pjs)} progress.json files')"`

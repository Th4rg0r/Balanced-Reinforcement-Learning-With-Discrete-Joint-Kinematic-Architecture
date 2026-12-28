# Phase 0 — Configuration, Packaging & Foundation

## 1. Scope & Owned Files / Packages

Phase 0 owns the central configuration schema and YAML loader, Python packaging metadata, dependency manifests, repository ignore rules, top-level documentation, and research manuscript sources.

| Path | Role | Notes |
| :--- | :--- | :--- |
| `config/__init__.py` | Active code | Central dataclasses (`LAMCTSConfig`, `BRLConfig`, `AntMorphConfig`, `HumanoidMorphConfig`, `DogMorphConfig`, `RunConfig`, `SystemConfig`), dict/YAML serialization, alias normalization, and `resolve_ant_brl_config()`. |
| `config/default_config.yaml` | Active asset | Canonical default configuration matching every dataclass default in `config/__init__.py` (except deprecated `ant_morph.action_smoothness_log_shape`). |
| `config/DEFAULT_CONFIG_GUIDE.md` | Documentation | Parameter reference guide (currently drifted from current `config/__init__.py` / `config/default_config.yaml`; see Section 8). |
| `pyproject.toml` | Packaging / test config | `rl_ant` v0.1.0, `setuptools` backend, `requires-python >=3.11`, package discovery, `package-data`, and `[tool.pytest.ini_options]`. |
| `requirements.txt` | Dependency pin manifest | Exact pinned `.venv` versions tested on Python 3.11.9 (Windows), CUDA 12.4 PyTorch index, plus video/plot/viewer libraries not listed in `pyproject.toml`. |
| `.gitignore` | VCS rules | Ignores `.venv`, `.pytest_cache`, `__pycache__/`, `*.py[cod]`, `*.egg-info/`, `outputs/`, `**/*.swp`, `videos/`, `bckps/`, `needle.md`, `venv`, `bckp`. |
| `README.md` | Project overview | Accessible architectural overview (BRL, limb networks, servo control, latent lookahead, Arena mode), quickstart commands, BibTeX citation, and ongoing proof-of-concept metrics. |
| `LICENSE` | Legal | Apache License Version 2.0 (January 2004). |
| `task.md` | Spec / research doc | German-language architectural specification and implementation plan (referenced as `readme = "task.md"` in `pyproject.toml`). |
| `needle.md` | Research notes | Notes on sparse reward / hard-exploration problem (gitignored via `.gitignore`). |
| `instructions.md` | Workflow spec | Portable bootstrap instructions for the multi-agent phase & swarm documentation workflow. |
| `paper/main.tex` | Manuscript | Working preprint LaTeX source (242 lines; BRL & `MorphologicalLimbHead`). |
| `paper/references.bib` | Bibliography | BibTeX references for `paper/main.tex` (169 lines). |

### Stray / Ignored / Backup Artifacts Observed
- `config/.f.swp` (12,288 bytes): Vim swap file; ignored by `.gitignore` (`**/*.swp`).
- `config/bckp/` (`default_config.yaml`, `optimal_config.yaml`): Old YAML backups; ignored by `.gitignore` (`bckp`).
- `bckps/` (root): Backup directory; ignored by `.gitignore` (`bckps/`).
- `p.patch` (3,919 bytes, root): Stray git diff patching `la_mcts/agent.py` and `la_mcts/gmm_heads.py` (`joints_per_limb`); **not** covered by `.gitignore`.
- `rl_ant.egg-info/` (root): Editable/build metadata; ignored by `.gitignore` (`*.egg-info/`).

---

## 2. Core Types, Interfaces & Contracts

All configuration types and helper functions live in `config/__init__.py` (345 lines):

### Dataclasses
- **`LAMCTSConfig`** (81 fields):
  - Backbone & representation: `obs_dim=27`, `max_action_dim=8`, `k_tok=8`, `d_model=384`, `n_heads=6`, `l_enc=3`, `latent_dim=384`, `context_dim=18`, `history_len=6`, `latent_ema_decay=0.25`.
  - Limb / servo / joint-ready control: `joint_ready_mode=True`, `joint_ready_require_all_ankles=True`, `num_angle_peaks=3`, `num_torque_peaks=6`, `num_peaks=6`, `angle_tolerance_deg=5.0`, `servo_kp_deg=15.0`, `servo_kd=0.02`, `max_limb_action_steps=18`, `action_prob_drop_threshold=0.10`, `marginal_control_mode=True`, `control_cond_prob_threshold=0.02`, `mcts_step_horizon=4`, `critic_horizon_steps=80`.
  - Value critic & dynamics: `log_std_bounds=(-2.0, -0.15)`, `use_categorical_critic=True`, `support_min=-45`, `support_max=150`, `num_bins=241`, `gamma=0.99`, `td_steps=5`, `target_tau=0.005`, `l_dyn=3`, `proj_dim=512`, `pred_dim=384`, `unroll_steps=5`.
  - Loss weights: `lambda_rep=2.0`, `beta_mse=1.0`, `lambda_v=1.0`, `lambda_r=1.0`, `lambda_p=1.0`, `lambda_ent=0.015`, `c_reg=1e-4`, plus peak entropy/separation schedules (`lambda_peak_ent`, `lambda_peak_ent_end`, `peak_entropy_floor_ratio`, `lambda_peak_sep`, `lambda_peak_sep_end`, `min_peak_separation`).
  - MCTS & exploration annealing: `n_sim=64`, `n_sim_eval=128`, `k_act=24`, `c_1=1.35`, `c_2=19652.0`, `root_tau_beta=0.95`, `inner_tau_beta=0.75`, `root_dirichlet_alpha=0.30`, `root_exploration_fraction=0.08 -> 0.02`, `tau_act_train=0.32 -> 0.06`, `tau_act_eval=0.05`, `adaptive_exploration=True`, `min_policy_std_target=0.17 -> 0.09`, `exploration_boost_max=1.25`, `latent_noise_std=0.02 -> 0.0`, `mode_hold_steps=2`, `mode_commitment_prob=0.20`, `critic_warmup_steps=3000`.
  - Optimization & replay: `lr=0.0001`, `batch_size=128`, `buffer_capacity=100000`, `reanalyze_ratio=0.25`, `train_every_steps=40`, `reanalyze_every=2`, `reanalyze_states=8`.
- **`BRLConfig`** (31 fields):
  - Knapsack & parameter bounds: `num_params=18`, `param_max=1000.0`, `budget_max=4600.0`, `cost_min=0.1`, `cost_max=10.0`.
  - Equilibrium & win evaluation: `target_win_rate=0.50`, `ema_beta_w=0.05`, `tau_s=500.0`, `initial_r_ref=0.0`, `benchmark_r_ref=6169.54`, `min_win_velocity=0.15`, `r_ref_target_mult=1.02`, `window_k_w=20`.
  - Balancer (DDPG/TD3) & Tweaker (PPO): `alpha_eq=10.0`, `alpha_inst=2.0`, `alpha_prog=5.0`, `sigma_zpd=0.15`, `lambda_entropy=0.5`, `balancer_lr=1e-4`, `balancer_tau=0.005`, `balancer_noise_std=0.05 -> 0.01`, `tweaker_lr=3e-4`, `beta_score=1.0`, `eta_viol=2.0`, `beta_ent=0.01 -> 0.002`.
  - Curriculum & warmup: `warmup_episodes=600`, `warmup_target_velocity=0.0`, `warmup_vel_window=20`, `warmup_target_survival_steps=900.0`, `brl_episodes=10000`, `total_episodes=10000`, `warmup_limit=45.0`, `warmup_budget=110.0`.
- **`AntMorphConfig`** (33 fields + alias property `pure_raw_reward`):
  - Environment: `env_id="Ant-v5"`, `use_contact_forces=False`, `max_episode_steps=1000`, `xml_rebuild_threshold=1.0`, `healthy_z_range=(0.2, 1.0)`, `max_action_capacity=12`, `default_num_legs=4`.
  - Reward / smoothing curriculum: `pure_raw_reward_mode=True`, `pure_velocity_reward_mode=False`, `action_ema_alpha=1.0`, `action_smoothness_coef=0.0`, `forward_reward_weight=3.5`, `ctrl_cost_weight=0.5`, `torque_return_ref=1000.0`, `exploration_return_ref=2500.0`, `forward_return_ref=5000.0`, `upside_down_time_limit=0.25`, `upside_down_penalty=0.0`.
  - Deprecated field kept for backward compatibility: `action_smoothness_log_shape=10.0`.
  - Procedural leg randomization & BRL mount shifts: `random_leg_count=False`, `train_num_legs_min=3`, `train_num_legs_max=5`, `random_leg_angles=False`, `leg_sector_margin=0.08`, `random_spawn_yaw=False`, `variable_leg_positions=True`, `leg_pos_max_shift_x_deg=2.0`, `leg_pos_max_shift_y_deg=2.0`.
  - Backward-compatible property: `pure_raw_reward` (getter/setter mapped to `pure_raw_reward_mode`).
- **`HumanoidMorphConfig`** (5 fields): `env_id="Humanoid-v5"`, `include_cfrc_ext=True`, `max_episode_steps=1000`, `healthy_z_range=(1.0, 2.0)`, `max_action_capacity=17`.
- **`DogMorphConfig`** (4 fields): `env_id="UnitreeGo1-v0"`, `max_episode_steps=1000`, `healthy_z_range=(0.18, 0.60)`, `max_action_capacity=12`.
- **`RunConfig`** (11 fields): `seeds=6`, `seed_offset=42`, `episodes=0`, `max_steps=0`, `device="cuda"`, `eval_interval=50`, `checkpoint_interval=500`, `parallel_seeds=3`, `gpu_mem_fraction=0.0`, `arena_mode=True`, `arena_episodes_per_match=1`.
- **`SystemConfig`**: Aggregates all 6 sub-configs (`la_mcts`, `brl`, `ant_morph`, `humanoid_morph`, `dog_morph`, `run`).

### Public Functions
- `_filter_known(cls, raw, section) -> Dict[str, Any]` (internal helper): Drops unknown keys with `warnings.warn(...)` instead of raising.
- `config_from_dict(raw: Dict[str, Any]) -> SystemConfig`: Filters unknown keys per section, converts list fields to tuples (`log_std_bounds`, `healthy_z_range`), and normalizes aliases in `ant_morph` (`pure_raw_reward` → `pure_raw_reward_mode`, `pure_velocity_mode` → `pure_velocity_reward_mode`).
- `config_to_dict(cfg: SystemConfig) -> Dict[str, Any]`: Converts `SystemConfig` to YAML-serializable nested dicts (tuples → lists, numpy scalars → Python scalars via `.item()`).
- `load_config(path: str | Path = "config/default_config.yaml") -> SystemConfig`: Loads YAML with `yaml.safe_load`, raises `FileNotFoundError` if missing, delegates to `config_from_dict`.
- `save_config(cfg, path, header_comment=None) -> Path`: Creates parent directories, dumps YAML via `yaml.safe_dump(..., sort_keys=False, default_flow_style=None)`, optionally prepends `#` header comment lines.
- `resolve_ant_brl_config(cfg: SystemConfig) -> SystemConfig`: Immutable update via `dataclasses.replace` — when `ant_morph.variable_leg_positions` is `True` and `brl.num_params == 18`, promotes `brl.num_params` to `20`; when `False` and `brl.num_params == 20`, reverts to `18`; **keeps `la_mcts.context_dim=18` unchanged**.

---

## 3. Current Architecture & Data Flow

```mermaid
flowchart LR
    YAML["YAML file (e.g. config/default_config.yaml)"] -->|"load_config()"| Dict["yaml.safe_load() dict"]
    Dict -->|"config_from_dict() + _filter_known() + aliases"| Sys["SystemConfig dataclass tree"]
    Sys -->|"resolve_ant_brl_config() (Ant only)"| AntSys["SystemConfig (brl.num_params: 18↔20)"]
    Sys -->|"config_to_dict() / save_config()"| Out["Checkpoints & HPO output YAMLs"]
```

- **Packaging (`pyproject.toml`)**: Discovers `config*`, `la_mcts*`, `brl_core*`, `ant_morph_env*`, `dog_morph_env*`, `humanoid_morph_env*`, and `experiments*`. Ships `dog_morph_env/assets/*.xml` and `config/*.yaml` as package data.
- **Test discovery (`pyproject.toml`)**: `[tool.pytest.ini_options]` sets `testpaths = ["tests"]` and `pythonpath = ["."]`.

---

## 4. Configuration & Asset Dependencies

- **Runtime defaults**: `config/default_config.yaml` is the sole active YAML checked into `config/`. Programmatic verification confirms **zero value drift** between `config/default_config.yaml` and `config/__init__.py` dataclass defaults; the only key present in dataclass but omitted from YAML is the deprecated `ant_morph.action_smoothness_log_shape`.
- **Missing referenced YAML configs**:
  - `config/humanoid_optimal_config.yaml` is referenced by `requirements.txt:12` and `tests/test_humanoid_dog_e2e.py:16`, but **does not exist** in `config/`.
  - `config/dog_optimal_config.yaml` is referenced by `tests/test_humanoid_dog_e2e.py:80`, but **does not exist** in `config/`.
- **Dependency split between `pyproject.toml` and `requirements.txt`**:
  - `pyproject.toml` declares core + HPO + pytest deps with lower bounds (`torch>=2.2.0`, `numpy>=1.26.0`, `gymnasium[mujoco]>=1.0.0`, `mujoco>=3.1.0`, `pyyaml>=6.0`, `pytest>=8.0.0`, `optuna>=4.0.0`, `cmaes>=0.10.0`, `scipy>=1.11.0`).
  - `requirements.txt` pins exact versions (`torch==2.6.0` via `https://download.pytorch.org/whl/cu124`, `numpy==2.4.6`, `gymnasium[mujoco]==1.4.0`, `mujoco==4.0.0`, `PyYAML==6.0.3`, `scipy==1.17.1`, `optuna==5.0.0`, `cmaes==0.13.1`, `pytest==9.2.0`) **and** adds 5 visualization/viewer packages absent from `pyproject.toml`: `imageio==2.38.1`, `imageio-ffmpeg==0.8.1`, `matplotlib==3.11.2`, `pillow==13.0.0`, `glfw==2.11.0`.
- **Package data**: `pyproject.toml` includes `dog_morph_env = ["assets/*.xml"]` and `config = ["*.yaml"]`.

---

## 5. Cross-Phase Dependencies

- **Upstream**: None (foundation layer).
- **Downstream consumers (verified imports)**:
  - **Phase 1 (`brl_core/`)**: `balancer.py` (`BRLConfig`), `tweaker.py` (`BRLConfig`), `orchestrator.py` (`SystemConfig`).
  - **Phase 2 (`la_mcts/`)**: `agent.py` (`LAMCTSConfig`).
  - **Phase 3 (`*_morph_env/`)**: No direct `from config import ...` statements found in `ant_morph_env/`, `dog_morph_env/`, or `humanoid_morph_env/` (their config dataclasses live here and are consumed by Phase 4 runners/wrappers indirectly).
  - **Phase 4 (`experiments/`)**:
    - `train_ant_brl.py` (`SystemConfig`, `config_from_dict`, `config_to_dict`, `load_config`, `resolve_ant_brl_config`)
    - `train_dog_brl.py` (`SystemConfig`, `config_from_dict`, `config_to_dict`, `load_config`)
    - `train_humanoid_brl.py` (`SystemConfig`, `config_from_dict`, `config_to_dict`, `load_config`)
    - `optimize_hyperparams.py` (`RunConfig`, `SystemConfig`, `load_config`, `save_config`)
    - `hpo/search_space.py` (`BRLConfig`, `LAMCTSConfig`, `SystemConfig`)
    - `hpo/trial_worker.py` (`SystemConfig`)
  - **Phase 5 (`experiments/video_recorder.py`)**: `video_recorder.py` (`SystemConfig`).
  - **Tests**: `test_ant_wrapper.py`, `test_end_to_end.py`, `test_hpo.py`, `test_humanoid_dog_e2e.py`, `test_la_mcts.py`, `test_morphological_limb_head.py`, `test_perception_brl.py`, `test_video_rendering.py`.

---

## 6. Invariants, Edge Cases & Gotchas

- **`brl.num_params` vs. `la_mcts.context_dim` decoupling for Ant**: `config/default_config.yaml` ships with `brl.num_params: 18` **and** `ant_morph.variable_leg_positions: true`. Callers for Ant **must** run `resolve_ant_brl_config(cfg)` so `Tweaker`/`Balancer` operate on 20 parameters while `Actor` `context_dim` stays at `18`. Only `experiments/train_ant_brl.py` calls `resolve_ant_brl_config`.
- **Silent key dropping**: `_filter_known()` emits `warnings.warn(...)` and drops unknown YAML keys rather than raising `TypeError`/`ValueError`. Typos in user YAML configs can silently revert to dataclass defaults.
- **Tuple coercion on load, list coercion on save**: `log_std_bounds` and `healthy_z_range` are tuples in dataclasses and serialized as YAML lists via `config_to_dict()`; `config_from_dict()` converts them back to tuples.
- **Alias normalization in `ant_morph`**: `pure_raw_reward` → `pure_raw_reward_mode` and `pure_velocity_mode` → `pure_velocity_reward_mode` (explicitly popped and applied with `setdefault`, so explicit canonical key wins if both are supplied).
- **Minimal validation in loader**: `load_config()` checks file existence only; it does not validate semantic constraints (e.g., `d_model % n_heads == 0`, `support_min < support_max`, `train_num_legs_min <= train_num_legs_max`, or `healthy_z_range` ordering).
- **Checkpoint compatibility**: `train_ant_brl.py`, `train_dog_brl.py`, and `train_humanoid_brl.py` embed `config_to_dict(cfg)` inside checkpoints and reconstruct via `config_from_dict(...)`; keeping backward-compatible fields (`action_smoothness_log_shape`) and aliases avoids breaking old checkpoints.
- **`RunConfig` zero-sentinels**: `episodes=0`, `max_steps=0`, `eval_interval=0`, `checkpoint_interval=0`, and `gpu_mem_fraction=0.0` mean "derive automatically" / "no cap" in `train_ant_brl.py`.
- **`pyproject.toml` readme mismatch**: `readme = "task.md"` points to the German-language architecture spec rather than `README.md`.

---

## 7. Verification Commands

Run in **Windows PowerShell 5.1** from the repo root (use `;` instead of bash `&&`/`||`):

```powershell
# Verify dataclass defaults match config/default_config.yaml and no unknown keys exist
.\.venv\Scripts\python.exe -c "import warnings, yaml; from config import SystemConfig, load_config, config_to_dict, resolve_ant_brl_config; warnings.simplefilter('error'); d=config_to_dict(SystemConfig()); y=config_to_dict(load_config('config/default_config.yaml')); diffs=[(s,k,d[s][k],y[s][k]) for s in d for k in d[s] if d[s][k]!=y[s][k]]; assert not diffs, diffs; r=resolve_ant_brl_config(load_config('config/default_config.yaml')); assert r.brl.num_params==20 and r.la_mcts.context_dim==18; print('Phase 0 config check OK')"

# Run tests that directly exercise config loading / alias normalization / YAML round-trip
.\.venv\Scripts\pytest.exe tests/test_ant_wrapper.py -k "alias" -v; .\.venv\Scripts\pytest.exe tests/test_hpo.py -v
```

---

## 8. Current Limitations / Manual Steps

1. **Missing optimal YAML configs**: `config/humanoid_optimal_config.yaml` (referenced by `requirements.txt` and `tests/test_humanoid_dog_e2e.py`) and `config/dog_optimal_config.yaml` (referenced by `tests/test_humanoid_dog_e2e.py`) do not exist in `config/`.
2. **Stale `config/DEFAULT_CONFIG_GUIDE.md`**: Documents older defaults (`d_model: 256` vs `384`, `n_heads: 4` vs `6`, `l_enc: 2` vs `3`, `latent_dim: 256` vs `384`, `num_peaks: 4` vs `6`, `n_sim: 32` vs `64`, `k_act: 8` vs `24`, `support_min: -150` vs `-45`, `num_bins: 301` vs `241`, `seeds: 10` vs `6`, `warmup_limit: 30.0` vs `45.0`, `action_ema_alpha: 0.35` vs `1.0`, `variable_leg_positions: false` vs `true`) and omits `dog_morph`, `humanoid_morph`, `joint_ready_*`, `servo_*`, `marginal_control_mode`, `mcts_step_horizon`, `critic_horizon_steps`, `pure_raw_reward_mode`, `random_leg_*`, and `arena_mode` sections/keys.
3. **Unignored stray root patch**: `p.patch` is in the repository root and is not listed in `.gitignore` (unlike `*.swp`, `bckp`, `bckps/`).
4. **Incomplete `pyproject.toml` dependencies**: Visualization/viewer libraries (`imageio`, `imageio-ffmpeg`, `matplotlib`, `pillow`, `glfw`) are only in `requirements.txt`, not as optional extras or dependencies in `pyproject.toml`.
5. **No schema validation**: Semantic cross-field checks (e.g., `d_model % n_heads == 0`, valid ranges) are not enforced in `config/__init__.py`.
6. **Hardware/platform note in `requirements.txt`**: CUDA 12.4 extra-index URL is hardcoded; CPU-only installs require manually deleting `--extra-index-url` and passing `--device cpu`.

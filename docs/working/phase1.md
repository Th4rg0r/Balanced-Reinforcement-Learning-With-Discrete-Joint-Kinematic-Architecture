# Phase 1 — Balanced Reinforcement Learning (BRL) Core

> **Status**: Deep architecture scan complete (read-only on app code & tests). Only `docs/working/phase1.md` was updated.

## 1. Scope & Owned Files / Packages

| File | Role |
| :--- | :--- |
| [\_\_init\_\_.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/brl_core/__init__.py) | Public package exports (`__all__`, 11 symbols) |
| [interfaces.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/brl_core/interfaces.py) | `AbstractBRLSolverAgent` ABC and `WinEvaluator` duel evaluator |
| [knapsack_proj.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/brl_core/knapsack_proj.py) | `DifferentiableKnapsackProjection` (`autograd.Function`) & `KnapsackProjectionLayer` (`nn.Module`) |
| [tweaker.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/brl_core/tweaker.py) | `TweakerTransition` dataclass & `StochasticTweakerActorCritic` (Beta-policy PPO) |
| [balancer.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/brl_core/balancer.py) | `BalancerReplayBuffer`, `BalancerActorNet`, `TwinQCriticNet`, `DDPGBalancer` (TD3/DDPG meta-controller) |
| [orchestrator.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/brl_core/orchestrator.py) | `BRLTrainingOrchestrator` (Warmup / BRL / Consolidation + Arena Mode) |
| [perception.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/brl_core/perception.py) | `ModalitySliceSpec`, `PerceptionDistortionFilter`, and 3D limb angle/Euler helpers |
| [test_knapsack.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/tests/test_knapsack.py) | Verification Gate 2: 100 random `gradcheck`s + primal feasibility on `P=12` |
| [test_perception_brl.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/tests/test_perception_brl.py) | 17 unit/integration tests for perception, 18D knapsack, balancer replay, orchestrator warmup/calibration, and Ant/Dog/Humanoid/LA-MCTS integration |

> Note: `brl_core/__init__.py` does **not** re-export `compute_torso_leg_angle_diff`, `compute_leg_world_euler_norm`, `compute_segment_angles_norm`, `BalancerActorNet`, or `TwinQCriticNet`; callers import those directly from their submodules.

## 2. Core Types, Interfaces & Contracts

### 2.1 `brl_core/interfaces.py`
- **`AbstractBRLSolverAgent(ABC)`**:
  - `select_action(obs: np.ndarray, deterministic: bool = False) -> np.ndarray`: returns action in `[-1, 1]^N`.
  - `observe_transition(obs, action, reward, next_obs, terminated, truncated, info) -> None`.
  - `train_step() -> Dict[str, float]`.
  - `get_diagnostics() -> Dict[str, float]`.
  - **Contract drift**: `BRLTrainingOrchestrator.run_episode()` invokes `select_action(obs, deterministic=False, limb_kinematics=last_info.get("limb_kinematics"))` and optionally probes `set_exploration_progress`, `set_episode_context`, `reanalyze_batch`, and `last_executed_joint_command` via `hasattr`/`getattr`.
- **`WinEvaluator`**:
  - Constructor defaults: `initial_r_ref=1000.0`, `benchmark_r_ref=6169.54`, `tau_s=500.0`, `beta_w=0.05`, `adaptive_ref_rate=0.02`, `min_floor_ref=None` (resolves to `-max(2500.0, abs(initial_r_ref) * 2.5)`), `min_win_velocity=0.0`, `r_ref_target_mult=1.02` (clamped `>= 0.5`).
  - `evaluate_episode(episode_return, terminated_unhealthy, forward_velocity=0.0, adapt_reference=True) -> Tuple[int, float, float]`:
    - `win_indicator` `W_e` $\in \{0, 1\}$: `(not terminated_unhealthy) and (episode_return >= r_ref) and (forward_velocity >= min_win_velocity)`.
    - `dominance_score` `S_e`: $\sigma(\text{clip}((R_e - R_{\text{ref}}) / \max(\tau_s, 10^{-6}), -30, 30))$, multiplied by `0.5` if `terminated_unhealthy`.
    - `ema_win_rate` $\bar{W}_e$: initialized to `0.50`, EMA updated with `beta_w`.
    - Adaptive `r_ref`: raises toward `min(benchmark_r_ref, max(r_ref, episode_return * r_ref_target_mult))` when `W_e == 1` and `ema_win_rate > 0.52`; relaxes toward `min(initial_r_ref, max(min_floor_ref, target_floor))` (`0.90 * R_e` if negative, else `1.05 * R_e`) when `W_e == 0` and `ema_win_rate < 0.35`.

### 2.2 `brl_core/knapsack_proj.py`
- **`DifferentiableKnapsackProjection(torch.autograd.Function)`**:
  - Solves $\min_w \frac{1}{2}\|w - w_{\text{raw}}\|_2^2$ s.t. $0 \le w_i \le L_i$ and $\sum_i c_i w_i \le B$.
  - Shapes: `w_raw` `(P,)` or `(B, P)` (1D is unsqueezed/squeezed transparently); `costs` `(P,)` or `(B, P)`; `budget` `()`, `(B,)`, or `(B, 1)`; `limits` optional `(P,)` or `(B, P)`.
  - `forward()`: box-clamps to `[0, L]` (or `[0, inf)`), runs **25 iterations** of vectorized bisection on $\lambda \ge 0$ to identify active set $I_{\text{act}} = \{i : 0 < w_i < L_i\}$, then computes exact closed-form KKT multiplier:
    $$\lambda^* = \max\!\left(0,\; \frac{\sum_{i \in I_{\text{act}}} c_i w_{\text{raw},i} + \sum_{i : w_i \ge L_i} c_i L_i - B}{\sum_{i \in I_{\text{act}}} c_i^2 + \varepsilon}\right)$$
    Falls back to `lam_bisect` if `active_c2 <= eps`. Non-exceeding rows return `w_box`.
  - `backward()`: analytical implicit differentiation w.r.t. `w_raw`, `costs`, `budget`, and `limits` (gated by `ctx.needs_input_grad`). For budget-exceeding rows:
    $$(J^\top g)_i = a_i g_i - a_i c_i \frac{\sum_k a_k c_k g_k}{\sum_k a_k c_k^2 + \varepsilon}$$
    where $a_i = \mathbf{1}[0 < w_{\text{out},i} < L_i]$. Non-exceeding rows pass gradients straight through inside the box `(0 <= w_raw <= L)`.
- **`KnapsackProjectionLayer(nn.Module)`**: pre-clamps `w_raw` to `[0, limits]` (or `[0, inf)`) before calling `DifferentiableKnapsackProjection.apply`.

### 2.3 `brl_core/tweaker.py`
- **`TweakerTransition` (dataclass)**: `state, u_raw, w_raw, w_proj, limits, budget, costs, reward, log_prob, value`.
- **`StochasticTweakerActorCritic(nn.Module)`**:
  - `state_dim = 3 * P + 5`: `[limits / param_max (P), budget / budget_max (1), costs / cost_max (P), param_sensitivity (P), mean_x_vel / 5.0, termination_rate, energy_cost / 100.0, ema_win_rate]`.
  - `actor_backbone`: 2-layer MLP (`hidden_dim=256`, `LayerNorm`, `SiLU`) -> `alpha_head`, `beta_head` with `F.softplus(...) + 1.05` -> `Independent(Beta(alpha, beta), 1)`.
  - `critic_net`: separate 2-layer MLP (`hidden_dim=256`, `LayerNorm`, `SiLU`) -> scalar `V(s)`.
  - `sample_tweak(state, limits, budget, costs, deterministic=False) -> (w_proj, w_raw, u_raw, log_prob, value)`: clamps `u_t` to `[1e-4, 1 - 1e-4]`, sets `w_raw = L * u_t`, projects via `DifferentiableKnapsackProjection.apply`.
  - `compute_reward(win_indicator, dominance_score, w_raw, costs, budget, entropy=0.0)`:
    $$r_e^{\text{twk}} = (1 - 2 W_e) - \beta_{\text{score}} S_e - \eta_{\text{viol}} \max\!\left(0, \frac{\sum w_{\text{raw},i} c_i - B}{B + 10^{-6}}\right) + \beta_{\text{ent}}(p) \cdot H$$
  - `get_current_beta_ent(exploration_progress=None)`: linear anneal from `cfg.beta_ent` to `cfg.beta_ent_end`.
  - `update(ppo_epochs=4, clip_eps=0.2, exploration_progress=None)`: PPO clipped objective (`advantages = rewards - old_values`, standardized only if `numel() > 1`), `0.5 * MSE(V, r)`, `0.1 * MSE(w_raw_mean / param_max, w_proj_mean.detach() / param_max)`, `-beta_ent * entropy`, Adam + grad clip `max_norm=2.0`, clears `self.memory`.
  - `load_compatible_state_dict(saved_sd, saved_opt_sd=None)`: remaps input state columns, head rows, and Adam moment buffers across changed `num_params` (e.g., `18 <-> 20`).

### 2.4 `brl_core/balancer.py`
- **`BalancerReplayBuffer(capacity=5000, num_params=18, window_k_w=20)`**:
  - Rolling deques: `transitions` (`maxlen=capacity`), `recent_returns` (`maxlen=window_k_w`), `recent_tweaks` & `recent_failures` (`maxlen=max(window_k_w, 50)`).
  - `get_return_stats() -> (mean_r, std_r, trend_r)`: normalized by `/6000.0` (mean, std) and `/1000.0` (linear OLS trend slope).
  - `get_failure_correlations() -> np.ndarray (P,)`: empirical Pearson correlation $\rho_{\text{fail}} \in [-1, 1]^P$ between `w_i` and failure; aligns by slicing `[-min(len_tweaks, len_failures):]`, returns zeros if `n < 3` or `std(failures) < 1e-8`.
- **`BalancerActorNet`**: 3-layer MLP (`hidden_dim=256`, `LayerNorm`, `ReLU`, `Sigmoid` output).
- **`TwinQCriticNet`**: twin Q-networks `q1`, `q2` taking `cat([state, action], -1)` (`hidden_dim=256`, `LayerNorm`, `ReLU`).
- **`DDPGBalancer(nn.Module)`**:
  - `state_dim = 4 * P + 6` across 5 groups:
    1. `[ema_win_rate, last_win, dominance_score]` (3)
    2. `[mean_r - 0.25 * std_r, trend_r]` (2)
    3. `last_tweak / param_max` (`P`)
    4. `rho_fail` (`P`)
    5. `[last_limits / param_max, last_budget / budget_max, last_costs / cost_max]` (`2P + 1`)
  - `action_dim = 2 * P + 1`: `[a_L (P), a_B (1), a_C (P)]` in `[0, 1]` mapped linearly to `[0, param_max]`, `[0, budget_max]`, `[cost_min, cost_max]`.
  - Optimizer LRs: actor `balancer_lr`, critic `2.0 * balancer_lr`.
  - `select_constraints(state, warmup=False, deterministic=False, exploration_progress=0.0, ema_win_rate=None)`:
    - Warmup: constant `warmup_limit`, `warmup_budget`, `costs=1.0`.
    - Non-deterministic BRL: annealed Gaussian noise (`balancer_noise_std -> balancer_noise_std_end`), clipped to `[0.01, 0.99]`; progress-based cap `min(budget_max, 250.0 + prog * max(0, budget_max - 250.0))` tightened by a win-rate ceiling `max(warmup_budget, budget_max * (0.15 + 0.85 * (eff_win / target_win_rate)^1.5))` whenever `eff_win < target_win_rate` (**D2**); 3-zone smooth win-rate controller (**A + B + C**): active step-down easing (up to `15%/ep`, floored at `0.25 * warmup_budget`) when `eff_win < max(0.05, target_win_rate - 0.10)`, hold (`<= last_budget`) in `[struggle_thresh, target_win_rate)`, and smooth slew-limited step-up `max(100.0, 0.15 * last_budget) * (0.20 + 1.80 * win_excess)` when `eff_win >= target_win_rate`.
  - `compute_reward(ema_win_rate, dominance_score, w_e, costs_e)`:
    $$r_e^{\text{bal}} = -\alpha_{\text{eq}}(\bar{W}_e - \rho^*)^2 - \alpha_{\text{inst}}(S_e - \rho^*)^2 + \alpha_{\text{prog}} \exp\!\left(-\frac{(\bar{W}_e - \rho^*)^2}{2\sigma_{\text{zpd}}^2}\right)\left(\text{mean}(w_e / \text{param\_max}) + \lambda_H \frac{H(p_{\text{spend}})}{\ln P}\right)$$
  - `update(batch_size=32, gamma=0.95)`: skips if `< 4` transitions; TD3 twin-Q min target; actor updates every 2 steps (or every step while buffer `< 16`) with **cybernetic auxiliary loss** `cyber_weight * cyber_reg` (`cyber_weight` annealed linearly from `2.5` down to `0.35` over replay buffer sizes `32 -> 532`, **F1**) pulling `a_L, a_B` toward `clamp(0.4 + 1.5 * (ema_w - target_win_rate), 0.02, 0.95)` and `a_C` toward `clamp(0.2 + 0.6 * relu(rho_fail), 0.05, 0.95)`; soft target update with `balancer_tau`.
  - `load_compatible_state_dict(...)` & `load_compatible_meta(bm)`: resize `num_params` (`18 <-> 20`), pad new action bias logits to `warmup_limit`/`cost=1.0`, remap Adam states, and realign `recent_tweaks`/`recent_failures`.

### 2.5 `brl_core/orchestrator.py`
- **`BRLTrainingOrchestrator(env, agent, tweaker, balancer, config=None)`**:
  - `get_warmup_rolling_velocity() -> float`: mean of last `warmup_vel_window` effective velocities (`x_vel * min(1, steps / step_limit)`).
  - `_is_in_warmup(episode_idx, step_limit) -> bool`: dual-condition gate (sticky off once `_warmup_calibrated = True`).
  - `run_episode(episode_idx, max_steps=None, train_agent_every=10, step_callback=None, disciple_orchestrator=None, disciple_episode_idx=None) -> Dict[str, Any]`.
  - Accumulates `ep_return` from `info.get("raw_env_reward", reward)` (used for `WinEvaluator`, warmup calibration, and curriculum) and `agent_ep_return` from `reward`.

### 2.6 `brl_core/perception.py`
- Geometry helpers: `compute_torso_leg_angle_diff(torso_xmat, leg_xmat)`, `compute_leg_world_euler_norm(leg_xmat)`, `compute_segment_angles_norm(vec_3d)` (all normalized to `[-1, 1]`; pitch in `[-0.5, 0.5]`).
- **`ModalitySliceSpec`**:
  - `create_ant_spec(use_contact_forces=False)`: 27D (`imu=11, joint=16, contact=0`) or 105D (`contact=27..104`).
  - `create_dog_spec()`: 48D (`imu=0..11, joint=12..35, contact=36..47`).
  - `create_humanoid_spec(obs_dim=348)`: `imu=0..21, joint=22..179, contact=180..obs_dim-1`.
  - Properties: `qpos_slice`, `qvel_slice`, `imu_slice`, `cfrc_slice`.
- **`PerceptionDistortionFilter(spec=None, slice_spec=None, obs_dim=None, max_latency_steps=4)`**:
  - Reads tweak indices `12..17` (pads `<18`, slices `[:18]`):
    - `w[12]` (`u_morph`): leg-length scale bias/jitter, physical context `w[0..11]` distortion, limb anchor pos `0:3`, segment lengths `11:13`, tip height `19`.
    - `w[13]` (`u_joint`): joint encoder bias/scale/noise, limb pointing/yaw/pitch cols (`3,5,7,9` / `4,6,8,10`), pos xy (`13:15`), joint angles (`15:19`), joint vels (`20:22`), Jacobian (`23:27`).
    - `w[14]` (`u_imu`): IMU bias/scale/noise.
    - `w[15]` (`u_contact`): contact scale, dead-zone (`0.08 * u`), noise (obs contact slice & limb col `22`).
    - `w[16]` (`u_quant`): uniform quantization step `0.15 * u^2`.
    - `w[17]` (`u_lat`): latency (`1` step if `< 0.60`, `2` if `>= 0.60`) & per-element dropout (`0.35 * u`).
  - Clips emitted observations to `[-100, 100]`.
  - Telemetry: `perception_correctness = 0.30 * leg_length_exactness + 0.50 * obs_exactness + 0.20 * limb_kinematics_exactness`, where `obs_exactness = 1/(1 + obs_rmse)` and `limb_kinematics_exactness = 1/(1 + 10*limb_pos_rmse + 5*limb_pointing_rmse)`.

## 3. Current Architecture & Data Flow

```mermaid
flowchart LR
    B["DDPGBalancer<br/>state: 4P+6, act: 2P+1"] -->|"L_e, B_e, C_e"| T["StochasticTweakerActorCritic<br/>state: 3P+5, Beta(u)"]
    T -->|"w_raw = L_e * u"| K["DifferentiableKnapsackProjection<br/>KKT bisection + implicit grad"]
    K -->|"w_proj in [0, L_e], C·w <= B"| E["Env Wrapper E(w_proj)<br/>+ PerceptionDistortionFilter"]
    E -->|"obs_tilde, perceived_tweak, limb_kin"| A["Agent (AbstractBRLSolverAgent)<br/>(+ optional Disciple)"]
    A -->|"action in [-1, 1]^N"| E
    E -->|"raw_env_reward, brl_metrics, perc_metrics"| W["WinEvaluator<br/>W_e, S_e, ema_win_rate, r_ref"]
    W -->|"r_twk, PPO update"| T
    W -->|"r_bal, TD3/DDPG + cyber_reg"| B
```

### Orchestrator State Machine
1. **Warmup** (`_is_in_warmup == True`): requires `episode_idx > warmup_episodes` **AND** either rolling `warmup_vel_window` effective velocity `>= warmup_target_velocity` (when `> 0`) or rolling `min(20, max(1, warmup_episodes))` mean survival steps `>= min(step_limit, warmup_target_survival_steps)` (or `step_limit` if `<= 0`). Balancer emits constant `(warmup_limit, warmup_budget, 1.0)`.
2. **Calibration Transition** (once, permanently setting `_warmup_calibrated = True`): resets `ema_win_rate = 0.50` and sets `r_ref = clip(median(last_20_warmup_returns), min_floor_ref, benchmark_r_ref)`.
3. **BRL Phase** (`episode_idx <= brl_episodes`): stochastic Balancer (with noise + progressive budget cap/rate-limit) & stochastic Tweaker; both update every episode (`tweaker.update(ppo_epochs=2)`, `balancer.update(batch_size=16)`).
4. **Consolidation Phase** (`episode_idx > brl_episodes`): deterministic Balancer & Tweaker; Reanalyze runs every episode (vs every `reanalyze_every` episodes in earlier phases).
5. **Arena Mode** (`disciple_orchestrator is not None`): Active Actor steps `self.env` and trains on-policy; Disciple observes identical transitions 1-on-1, trains off-policy, runs Reanalyze, and updates its own `WinEvaluator`/stats/curriculum (but does **not** update its own Tweaker/Balancer).

## 4. Configuration & Asset Dependencies

- **`brl_core/tweaker.py`** & **`brl_core/balancer.py`**: depend on `config.BRLConfig` (`num_params`, `param_max`, `budget_max`, `cost_min`, `cost_max`, `target_win_rate`, `window_k_w`, `alpha_eq`, `alpha_inst`, `alpha_prog`, `sigma_zpd`, `lambda_entropy`, `balancer_lr`, `balancer_tau`, `balancer_noise_std`, `balancer_noise_std_end`, `tweaker_lr`, `beta_score`, `eta_viol`, `beta_ent`, `beta_ent_end`, `warmup_limit`, `warmup_budget`).
- **`brl_core/orchestrator.py`**: depends on `config.SystemConfig` (`brl.*`, `ant_morph.max_episode_steps`, `la_mcts.max_action_dim`, `la_mcts.reanalyze_every`, `la_mcts.reanalyze_states`).
- **`brl_core/interfaces.py`**, **`brl_core/knapsack_proj.py`**, **`brl_core/perception.py`**: zero repo imports (stdlib + NumPy/PyTorch only).
- **No MuJoCo XML or binary asset dependencies** inside `brl_core/`.

## 5. Cross-Phase Dependencies

- **Upstream (runtime)**:
  - Phase 0 (`config`): `BRLConfig`, `SystemConfig`.
- **Downstream (runtime)**:
  - Phase 2 (`la_mcts`): `la_mcts/agent.py` imports `AbstractBRLSolverAgent` from `brl_core.interfaces`.
  - Phase 3 (`ant_morph_env`, `dog_morph_env`, `humanoid_morph_env`): all three `wrapper.py` modules import `WinEvaluator` from `brl_core.interfaces` and symbols from `brl_core.perception`.
  - Phase 4 (`experiments`): `train_ant_brl.py`, `train_dog_brl.py`, `train_humanoid_brl.py` import `DDPGBalancer`, `BRLTrainingOrchestrator`, and `StochasticTweakerActorCritic`.
- **Cross-phase test imports** (not runtime coupling):
  - `tests/test_perception_brl.py` imports Phase 0 (`config`), Phase 2 (`la_mcts.agent`, `la_mcts.backbone`), and Phase 3 (`ant_morph_env.wrapper`, `dog_morph_env.wrapper`, `humanoid_morph_env.wrapper`).
  - `tests/test_la_mcts.py` imports `DDPGBalancer`, `StochasticTweakerActorCritic`; `tests/test_morphological_limb_head.py` imports `compute_torso_leg_angle_diff`; `tests/test_ant_wrapper.py` imports `WinEvaluator`.

## 6. Invariants, Edge Cases & Gotchas

1. **Missing `Optional` import in `brl_core/interfaces.py`**: line 48 annotates `min_floor_ref: Optional[float] = None` without importing `Optional` from `typing`. Works at runtime only due to `from __future__ import annotations`; breaks `typing.get_type_hints()`.
2. **`AbstractBRLSolverAgent.select_action` signature mismatch**: ABC defines `(obs, deterministic=False)`, while `BRLTrainingOrchestrator.run_episode()` calls `(obs, deterministic=False, limb_kinematics=...)`. Strict subclasses that omit `limb_kinematics` raise `TypeError`.
3. **20D Ant tweak vector truncation in `PerceptionDistortionFilter`**: `reset_episode()` slices `t_in[:18]`, silently ignoring `w[18], w[19]` (Ant leg mount shifts x/y when `variable_leg_positions=true`). Perception remains 18D-only; `orchestrator.py` still logs `leg_shift_x_tweak` and `leg_shift_y_tweak` in `summary`.
4. **Detached Knapsack projection in Tweaker PPO loss**: `tweaker.py` computes `proj_discrepancy = F.mse_loss(w_raw_mean / param_max, w_proj_mean.detach() / param_max)`, so gradients flow through `w_raw_mean` rather than backpropagating through `DifferentiableKnapsackProjection.backward`.
5. **Single-episode Tweaker updates**: `BRLTrainingOrchestrator` records 1 transition per `tweaker.update()`, so `advantages.numel() == 1` and advantage normalization is skipped (raw `reward - old_value` is used).
6. **Disciple warmup velocity gap**: in Arena Mode (`orchestrator.py`), `disciple_orchestrator` appends `_warmup_returns` and `_warmup_survival_steps` (capped at 20), but does **not** append `_warmup_velocities`. If `warmup_target_velocity > 0`, a disciple would never exit warmup via the velocity gate on its own.
7. **`WinEvaluator` vs `BRLConfig` default drift**: `WinEvaluator` defaults to `initial_r_ref=1000.0`, `min_win_velocity=0.0`, while `BRLConfig` defaults to `initial_r_ref=0.0`, `min_win_velocity=0.15`.
8. **Knapsack float32 kink sensitivity**: `DifferentiableKnapsackProjection.backward()` uses exact `w_out >= limits` and `w_out > 0.0` masks; `eps` is `1e-12` (float64) vs `1e-7`/`1e-6` (float32). `test_knapsack.py` explicitly avoids kinks `(0, 1e-2)` in float64.
9. **Known failing test (config drift)**: `tests/test_perception_brl.py::test_orchestrator_warmup_velocity_rolling_window_gate` asserts `warmup_target_velocity == 1.5` on both `SystemConfig()` and `config/default_config.yaml`, but both currently set `warmup_target_velocity = 0.0`.
10. **Balancer `cyber_reg` hard-coded prior (annealed)**: `DDPGBalancer.update()` adds `cyber_weight * cyber_reg` (`cyber_weight` decays linearly from `2.5` at `<=32` transitions to `0.35` at `>=532` transitions) pulling limits/budget toward `clamp(0.4 + 1.5 * (ema_w - target_win_rate), 0.02, 0.95)` and costs toward `clamp(0.2 + 0.6 * relu(rho_fail), 0.05, 0.95)`.

## 7. Verification Commands

Run in **Windows PowerShell 5.1** from repo root:

```powershell
# Phase 1 pure knapsack gradcheck (fast, ~1s)
.venv\Scripts\pytest.exe tests/test_knapsack.py -v

# Phase 1 full test suite (includes cross-phase integration tests)
.venv\Scripts\pytest.exe tests/test_knapsack.py tests/test_perception_brl.py -v --tb=short
```

- **Last verified run** (read-only scan): `.venv\Scripts\pytest.exe tests/test_knapsack.py tests/test_perception_brl.py -v --tb=short` → **17 passed, 1 failed in 19.81s** (`test_orchestrator_warmup_velocity_rolling_window_gate` failed at line 604: `default_cfg.brl.warmup_target_velocity` is `0.0`, test expects `1.5`).

## 8. Current Limitations / Manual Steps

- **Config/test drift**: Decide whether `warmup_target_velocity` should be `0.0` (update test assertion) or `1.5` (update `BRLConfig` + `default_config.yaml`).
- **Interface cleanup**: Add `from typing import Optional` in `brl_core/interfaces.py` and consider adding `limb_kinematics: Optional[np.ndarray] = None` to `AbstractBRLSolverAgent.select_action`.
- **Arena disciple velocity tracking**: If `warmup_target_velocity > 0` is re-enabled with Arena Mode, append effective velocity to `disciple_orchestrator._warmup_velocities` in `orchestrator.py`.
- **Knapsack backward test coverage**: `test_knapsack.py` currently runs `gradcheck` only on `w_raw` (`P=12`) and `test_perception_brl.py` on `w_raw` (`P=18`); analytical gradients for `costs`, `budget`, and `limits` are implemented in `DifferentiableKnapsackProjection.backward()` but not exercised by `gradcheck` in Phase 1 tests.

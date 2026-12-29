# Phase 2: LA-MCTS & Universal Limb-Geometry Networks

## 1. Scope & Owned Files / Packages

Phase 2 owns the Framework 1 Latent-Action MCTS (LA-MCTS) engine, representation learning, universal morphological limb-geometry actor head, categorical support critic, Sampled Continuous PUCT search, trajectory replay buffer, and checkpoint migration logic.

### Source Package: `la_mcts/`
- [`la_mcts/__init__.py`](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/la_mcts/__init__.py) (34 lines): Package exports (16 symbols in `__all__`).
- [`la_mcts/backbone.py`](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/la_mcts/backbone.py) (429 lines): `encode_limb_kinematics`, `min_max_normalize`, `combine_cumulative_rep`, `SubStateTokenizer`, `PreLNMHSABlock`, `SelfAttentionBackbone`.
- [`la_mcts/gmm_heads.py`](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/la_mcts/gmm_heads.py) (2873 lines): `JointReadyDistributionParams`, `WholeBodyControlParams`, `TanhMixtureSameFamily`, `PeakPositionalEncoding`, `MorphologicalLimbHead`, `MultiPeakGMMActorHead`, `symlog_transform`, `symexp_inverse`, `SupportCriticHead`.
- [`la_mcts/rep_trainer.py`](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/la_mcts/rep_trainer.py) (660 lines): `SimSiamConsistencyHead`, `FiLMResidualBlock`, `ModelRepresentationTrainer`.
- [`la_mcts/sampled_mcts.py`](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/la_mcts/sampled_mcts.py) (654 lines): `MCTSNode`, `MinMaxStats`, `SampledContinuousMCTS`.
- [`la_mcts/agent.py`](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/la_mcts/agent.py) (2161 lines): `EpisodeTrajectory`, `build_step_history`, `TrajectoryReplayBuffer`, `LatentActionMCTSAgent`.

### Owned Tests
- [`tests/test_la_mcts.py`](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/tests/test_la_mcts.py) (962 lines): Gate 1 backbone/GMM/MCTS tests, latency, Dirichlet noise, cumulative EMA, exploration annealing, Needle Points A–D, deterministic eval, peak-mean separation, balancer slew gating (cross-phase), and multi-step control-set mapper / 40-step horizon critic.
- [`tests/test_morphological_limb_head.py`](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/tests/test_morphological_limb_head.py) (1192 lines): Harmonic 27D->43D encoding, torso-leg angle diff, single-limb/inter-limb attention, Ant/Dog/Humanoid wrapper integration, 6-head joint-ready mode, PD servo/degree mapping, prob-drop MCTS skipping, Hexapod limb-token backbone awareness, eval-to-Disciple shape safety, whole-body marginal/conditional densities, and sequential 1-pass ankle gating.

## 2. Core Types, Interfaces & Contracts

### Representation (`la_mcts/backbone.py`)
- **`LIMB_GEOM_DIM: int = 43`**
- **`encode_limb_kinematics(kinematics: Tensor) -> Tensor`**: Maps `(..., 27)` (or legacy `5D/8D/11D/19D/20D`, zero-padded) to `(..., 43)`:
  - `[0:3]`: 3D anchor `(x, y, z)`
  - `[3:27]`: 8 angles encoded as `[a, cos(rad), sin(rad)]` (`rad3 = pi * a3` for `d_in >= 19`, legacy `2*pi * a3` for `d_in <= 11`)
  - `[27:43]`: 16D physical/dynamic tail (`limb_kinematics[..., 11:27]`)
- **`min_max_normalize(x, eps=1e-6)`**: Smooth differentiable normalization `sigmoid(LayerNorm(x))` mapping activations strictly into `(0, 1)^d` (eliminates `argmin`/`argmax` gradient discontinuities and outlier compression).
- **`combine_cumulative_rep(cur_rep, prev_cum_rep, alpha=0.4, assume_nonzero=False)`**: On-demand convex EMA blend `(1 - alpha) * cur_rep + alpha * prev_cum_rep`; skips zero `prev_cum_rep` rows per batch item unless `assume_nonzero=True`.
- **`SubStateTokenizer(obs_dim=27, k_tok=8, d_model=256, context_dim=18, history_len=8, max_action_dim=8)`**:
  - `forward(obs, context=None, history=None) -> (B, K_tok [+1/2], d_model)`
  - `encode_limb_tokens(bsz, limb_kinematics) -> (limb_toks (B, N_limbs, d_model), limb_pad_mask (B, N_limbs))`
- **`SelfAttentionBackbone(obs_dim=27, k_tok=8, d_model=256, n_heads=4, l_enc=3, latent_dim=256, context_dim=18, history_len=8, max_action_dim=8)`**:
  - `forward(obs, context=None, history=None, token_mask=None, limb_kinematics=None) -> z_t in [0, 1]^(B, latent_dim)` (squeezes batch dim if `obs.dim() == 1`).
  - `compute_prev_cumulative(context, history, alpha=0.4, hist_limb_kinematics=None) -> Optional[Tensor]` (`@torch.no_grad()`): rebuilds cumulative state across shifted sub-histories without mutating episode state.

### Actor & Critic Heads (`la_mcts/gmm_heads.py`)
- **`JointReadyDistributionParams`**: `angle_logits (..., L, M_a)`, `angle_mu/std (..., L, M_a, J)`, `torque_logits (..., L, M_t)`, `torque_mu/std (..., L, M_t, J)`, `stop_logits (..., L, J)`.
- **`WholeBodyControlParams`**: `peak_logits (B, M)`, `angle_mu/std (B, M, L, J)`, `torque_mu/std (B, M, L, J)`, `stop_logits (B, L, J)`, `per_limb_logits (B, M, L)`.
- **`TanhMixtureSameFamily(logits, mu, std, eps=1e-6)`**: Bijective tanh-squashed GMM over `[-1, 1]^N` with `sample`, `rsample_mode`, and Jacobian-corrected masked `log_prob`.
- **`MorphologicalLimbHead(latent_dim=256, num_peaks=5, max_joints_per_limb=4, hidden_dim=128, log_std_bounds=(-3.0, 2.0), n_heads=4, n_enc_layers=1, n_dec_layers=1, num_angle_peaks=2, num_torque_peaks=None)`**:
  - Shared Pre-LN `TransformerEncoder` (`[global, context_limbs]`) and `TransformerDecoder` (`(peak x limb)` queries). `dropout=0.0`, `activation="gelu"`, `dim_feedforward=2*hidden_dim`, `enable_nested_tensor=False`.
  - `forward_single_limb(...)`, `forward_all_limbs(...)`, `forward_all_limbs_joint_ready(...) -> JointReadyDistributionParams`, `forward_whole_body_controls(...) -> WholeBodyControlParams`.
  - `angle_norm_to_target_rad(angle_norm, joint_ranges_rad) -> (raw_target_rad, reachable_target_rad)`: bijective `mid_rad + angle_norm * half_range_rad` clamped to `[r_min, r_max]`.
  - `compute_motor_torques(angle_norm, torque_pos, stop_flags, current_angles_rad, joint_ranges_rad, hinge_ready_mask=None, current_qvels_rad=None, servo_kp_rad=radians(15), servo_kd=0.02)`: smooth PD servo `clamp((target - cur - kd*qvel)/kp, -1, 1) * torque_pos * (1 - stop_flags)`.
- **`MultiPeakGMMActorHead`**: Operates in three mutually exclusive modes (priority order):
  1. **Whole-body marginal control mode** (`joint_ready_mode and marginal_control_mode and use_morphological_limbs`): couples all ankles under shared whole-body peaks `M`; provides `get_whole_body_control_params`, `evaluate_per_ankle_marginal_and_conditional_log_probs`, `sequential_gate_ankle_controls`, `sample_actions_marginal_control`, `_compute_log_prob_and_entropy_marginal_control`.
  2. **Per-limb 6-head joint-ready mode** (`joint_ready_mode and use_morphological_limbs`): independent 2-peak angle `[-1, 1]`, 4-peak positive torque `(0, 1)`, and Bernoulli stop `{0, 1}` per limb; provides `get_joint_ready_distribution_params`, `evaluate_joint_command_log_probs`, `sample_actions_joint_ready`, `_compute_log_prob_and_entropy_joint_ready`.
  3. **Legacy mode**: `TanhMixtureSameFamily` over signed `[-1, 1]^action_dim` torques (either morphological limb head or direct linear `mu_net`/`log_std_net`).
  - Always exposes `set_active_joint_ready_context(...)`, `select_composition(...)`, `get_limb_action(...)`, `sample_actions(...)`, `log_prob(...)`, `log_prob_pre_tanh(...)`, `compute_log_prob_pre_tanh_and_entropy(...)`, `entropy_proxy(...)`.
- **`symlog_transform(x, eps=1e-3)` / `symexp_inverse(y, eps=1e-3)`**: Invertible `sign(x)*(sqrt(|x|+1)-1+eps*|x|)`.
- **`SupportCriticHead(latent_dim=256, use_categorical=True, support_min=-300, support_max=300, num_bins=601)`**: Single `nn.Linear` producing two-hot categorical logits over `symlog` support or scalar linear value.

### Dynamics & Loss (`la_mcts/rep_trainer.py`)
- **`SimSiamConsistencyHead(latent_dim=256, proj_dim=512, pred_dim=256, beta_mse=1.0)`**: 2-layer LN+SiLU projector & bottleneck predictor; `forward_per_sample(z_hat, z_true, target_projector=None) -> (1 - cos_sim) + beta_mse * MSE`.
- **`ModelRepresentationTrainer(latent_dim=256, action_dim=8, num_blocks=3, proj_dim=512, pred_dim=256, beta_mse=1.0, latent_ema_decay=0.4, mcts_step_horizon=6, critic_horizon_steps=40)`**:
  - `control_dim = 3 * action_dim`. `_align_control_input` accepts `(B, L, J, 3)` whole-body control sets, flat `(B, 3*N)`, or legacy `(B, N)` torques (lifted to `[a, |a|, |a|<1e-6]`).
  - `done_head`: predicts termination probability logit `d_psi(z_t, a_t)` (final bias initialized to `-4.0`).
  - `forward(z_t, a_t) -> (z_next in (0, 1)^d, r_hat in R^(B, 1))` using identity-centered FiLM residual blocks (`gamma = 1 + gamma_raw`).
  - `forward_with_done(z_t, a_t) -> (z_next, r_hat, done_prob)` for termination-masked MCTS backups and offline Q-evaluation.
  - `compute_unrolled_loss(...) -> (total_loss, metrics_dict)` supports optional `hist_limb_kinematics_0`, `step_valid_mask`, `done_seq`, and `lambda_done=0.5`.

### Search (`la_mcts/sampled_mcts.py`)
- **`MCTSNode`**: `__slots__` node holding `z_state` (cur_rep), `z_cum_state` (cum_rep), `sampled_actions`, `prior_weights`, `sampled_peaks`, `chosen_peak`, `sampled_joint_commands[_np]`, `sampled_controls`, `chosen_joint_command`, `visit_counts`, `virtual_counts`, `q_values`, `rewards`, `dones`, `children`, `total_visits`, `v_value`.
- **`SampledContinuousMCTS`**: `stage_discount = (H_V - delta) / H_V` if `critic_horizon_steps > 0` else `gamma ** delta`. Uses termination-masked backups `r + (1 - d_hat) * stage_discount * G` and clamps stochastic action temperature at `1e-2` (preserving `tau_act_train_end: 0.06` annealing). Exposes `search(...) -> (chosen_action, policy_weights, root_samples, root_value, root_node)` and `search_batch(...)`.

### Agent & Replay (`la_mcts/agent.py`)
- **`EpisodeTrajectory`**: Stores per-step `obs`, `actions`, `rewards`, `mcts_values`, `mcts_policy_samples`, `mcts_policy_weights`, `mcts_joint_commands`, `context`, `action_mask`, `limb_kinematics`, `limb_kinematics_seq`, `executed_controls`, `terminated`, `truncated`.
- **`TrajectoryReplayBuffer`**: FIFO deque bounded by `capacity_steps`; strided unrolls (`stride = mcts_step_horizon`).
  - `sample_unroll_batch(batch_size, device, return_joint_commands=False, return_controls=False)` returns 11-tuple (base), 12-tuple (`+jcmd`), or 14-tuple (`+jcmd, ctrl, valid_mask`).
- **`LatentActionMCTSAgent(AbstractBRLSolverAgent)`**: Implements `set_episode_context`, `select_action`, `get_limb_movement`, `observe_transition`, `reanalyze_batch`, `train_step`, `get_diagnostics`, `state_dict`, `load_state_dict`, plus exploration annealing getters/setters (`set_exploration_progress`, `get_current_*`, `get_critic_warmup_scale`).

## 3. Current Architecture & Data Flow

```mermaid
flowchart TD
    Obs["obs (D_s) + context (w_e/1000) + history (H*(D_s+N)) + limb_kinematics (L, 27)"] --> Tok["SubStateTokenizer (LIMB_GEOM_DIM=43)"]
    Tok --> BB["SelfAttentionBackbone (Pre-LN MHSA x l_enc)"]
    BB --> Zt["z_t (cur_rep) in [0,1]^d"]
    Zt --> EMA["combine_cumulative_rep (on-demand EMA)"]
    EMA --> Zcum["z_cum (actor/critic readout)"]
    Zcum --> Actor["MultiPeakGMMActorHead (Whole-Body / 6-Head / Legacy)"]
    Zcum --> Critic["SupportCriticHead (601-bin symlog two-hot)"]
    Zt --> Dyn["ModelRepresentationTrainer (FiLM dynamics: cur_rep -> next_rep)"]
    Actor --> MCTS["SampledContinuousMCTS (Virtual-Loss PUCT)"]
    Critic --> MCTS
    Dyn --> MCTS
    MCTS --> Gate["PD Servo + Stop/Arrival/Prob-Drop Gating"]
    Gate --> Env["Motor Torques [-1, 1]^N"]
    Env --> RB["TrajectoryReplayBuffer (EpisodeTrajectory)"]
    RB --> Train["train_step: K-step strided unroll + SimSiam + Target EMA + Q-adv offline reweighting"]
    Train --> BB
    Train --> Actor
    Train --> Critic
    Train --> Dyn
```

### Runtime Action Selection (`select_action`)
1. Commit pending `(obs, act)` from previous step into `episode_history_deque`.
2. Encode `z_root = backbone(obs, context, history, limb_kinematics)` and blend running `z_cum_root`.
3. **Confidence / Arrival Gating** (when `joint_ready_mode` is active):
   - *Marginal mode*: Check ankle arrival (`|cur - targ| <= tol`, crossing, or `max_limb_action_steps` timeout). If all active ankles are on STOP, resample all. Otherwise probe mode center of committed (if `p >= thresh * max_p`) or MAP peak through `sequential_gate_ankle_controls`; skip MCTS if no ankle is triggered.
   - *6-head non-marginal mode*: Check hinge arrival/crossing/timeout and per-limb angle/torque log-prob drop (`action_prob_drop_threshold`). Triggered limbs wake waiting STOP limbs together.
4. When `need_mcts=True`, apply Point A latent noise (`z_actor_root` for actor only; critic sees clean `z_cum_root`), Point B peak commitment, adaptive std-ratio boost, and Point D critic-warmup Q-advantage scaling; run `mcts.search(...)`.
5. When `need_mcts=False`, skip MCTS and tile the ongoing motor torques and `exec_jcmd` across candidate rows.
6. Emit smooth PD-servoed torques bounded by `torque_mag` (0.0 when `stop_flag == 1`), masked by `current_action_mask`.

### Training Loop (`train_step`)
1. Sample strided K-step unroll windows (`stride = mcts_step_horizon`) from `TrajectoryReplayBuffer`.
2. Recompute fresh TD targets via `_compute_target_td_values` using Polyak-EMA `target_backbone` and `target_critic_head` (deduplicated across shared trajectory steps).
   - For `critic_horizon_steps > 0`: undiscounted sum over next `H_V` steps (zero after fall; tail-bootstrapped only when `truncated and not terminated`).
3. Unroll `k=1..K` in `ModelRepresentationTrainer.compute_unrolled_loss` with MuZero `0.5` gradient scaling on `z_hat`:
   - `loss_rep`: SimSiam cosine + stop-grad MSE against `target_backbone` & `target_projector`.
   - `loss_r`: Smooth L1 against stage rewards, masked by `unroll_valid_mask`.
   - `loss_v`: Two-hot CE (or MSE) on `cum_flat`.
   - **Off-policy Q-advantage reweighting**: detects skipped-MCTS / offline "disciple" steps (`cand_spread <= 1e-6`), samples `K_act - 1` own candidates, evaluates all candidates symmetrically on the model basis `r_pred + (1 - done_pred) * stage_disc * v_next_pred`, centers by `q_cand.mean()` (avoiding a redundant `v_base` critic pass), and reweights via `softmax(q_advantage_weight * adv_norm)`.
   - `loss_p`: Pre-tanh weighted negative log-likelihood divided by `active_dims` (masked by `step_valid_mask` when provided, as is `loss_v` via `compute_loss_per_sample`).
   - `loss_done`: Masked BCE-with-logits loss on `done_head` against `done_seq` (weighted by `lambda_done=0.5`).
   - Regularizers: `loss_peak_ent` (floor ratio `peak_entropy_floor_ratio`), `loss_peak_sep` (per-joint pairwise `|tanh(mu_i) - tanh(mu_j)|` masked over active DOFs so one wide-separation leg cannot mask collapsed legs; in `marginal_control_mode`, enforced separately on `angle_mu` and `torque_mu` via consumed `_last_marginal_reg`), `loss_torque_floor` (optional annealed soft lower bound on per-joint **probability-weighted** expected torque mean `E_p[torque_mu]` via `_last_marginal_reg["peak_probs"]` above `torque_mu_floor=-0.4`, scaled by `0.25 * (1 - exploration_progress)` in `agent.py`, with `max_peak` fallback if `peak_probs` is absent — prevents collapsed limbs from hiding behind a low-probability dummy peak), `loss_ent` (per-joint soft Gaussian std floor on both `angle_std` and `torque_std` in `marginal_control_mode`, plus `std_ceil` penalty), L2 `c_reg` on dynamics + backbone.
4. Clip gradient norm to `5.0`, step `AdamW`, Polyak-update targets (`target_tau`).

### Reanalyze (`reanalyze_batch`)
- Samples random `(traj, step)` pairs, encodes `z_root` and `prev_cum_root` under `torch.inference_mode()`, runs `mcts.search` with `n_sim = max(16, cfg.n_sim // 2)`, and updates `mcts_policy_samples`, `mcts_policy_weights`, `mcts_values`, and `mcts_joint_commands` in place.

## 4. Configuration & Asset Dependencies

Phase 2 consumes `LAMCTSConfig` (from [`config`](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/config)) with the following key fields referenced across `la_mcts/`:
- **Architecture**: `obs_dim`, `max_action_dim`, `context_dim`, `history_len`, `k_tok`, `d_model`, `n_heads`, `l_enc`, `latent_dim`, `l_dyn`, `proj_dim`, `pred_dim`, `beta_mse`, `latent_ema_decay` (`0.4`).
- **Actor / Control Modes**: `num_peaks`, `num_angle_peaks` (`2`), `num_torque_peaks` (`4`), `log_std_bounds`, `joint_ready_mode` (`True`), `marginal_control_mode` (`True`), `control_cond_prob_threshold` (`0.10` default / `0.02` in `default_config.yaml`), `servo_kp_deg` (`15.0`), `servo_kd` (`0.02`), `angle_tolerance_deg` (`5.0`), `max_limb_action_steps` (`0` default / `18` in yaml), `joint_ready_require_all_ankles` (`True`), `action_prob_drop_threshold` (`0.10`).
- **Critic / Horizon**: `use_categorical_critic`, `support_min`, `support_max`, `num_bins`, `gamma`, `td_steps`, `unroll_steps`, `mcts_step_horizon` (`6` default / `4` in yaml), `critic_horizon_steps` (`40`).
- **Search / Exploration**: `n_sim`, `n_sim_eval`, `k_act`, `c_1`, `c_2`, `root_tau_beta`, `inner_tau_beta`, `tau_act_train[_end]`, `tau_act_eval`, `root_dirichlet_alpha`, `root_exploration_fraction[_end]`, `adaptive_exploration`, `exploration_boost_max`, `min_policy_std_target[_end]`, `latent_noise_std[_end]`, `mode_hold_steps`, `mode_commitment_prob`.
- **Training / Loss**: `lr`, `batch_size`, `buffer_capacity`, `target_tau` (`0.01`), `critic_warmup_steps`, `lambda_v`, `lambda_p`, `lambda_r`, `lambda_rep`, `lambda_ent`, `lambda_peak_ent[_end]`, `peak_entropy_floor_ratio`, `lambda_peak_sep[_end]`, `min_peak_separation`, `c_reg`.

## 5. Cross-Phase Dependencies

### Upstream Dependencies
- **`brl_core.interfaces.AbstractBRLSolverAgent`**: Base class implemented by `LatentActionMCTSAgent`.
- **`config.LAMCTSConfig`**: Configuration dataclass injected into `LatentActionMCTSAgent`.
- **Environment wrappers** (tested via `tests/test_morphological_limb_head.py`): `ant_morph_env`, `dog_morph_env`, `humanoid_morph_env` supply 27D `limb_kinematics` and optional `joint_ranges_rad` / `executed_joint_command` in `info`.
- **`brl_core.perception.compute_torso_leg_angle_diff`**: Tested in `tests/test_morphological_limb_head.py`.

### Downstream Consumers
- **Phase 3 / Phase 4 Training & Curriculum Loops** (e.g., BRL Master/Disciple orchestration, evaluation scripts): Instantiate `LatentActionMCTSAgent`, call `set_episode_context`, `select_action`, `observe_transition`, `set_exploration_progress`, `train_step`, `reanalyze_batch`, `state_dict`/`load_state_dict`, and `get_diagnostics`.
- **Note on `tests/test_la_mcts.py`**: Directly tests `brl_core.balancer.DDPGBalancer`, `brl_core.tweaker.StochasticTweakerActorCritic`, and `config/default_config.yaml` defaults alongside LA-MCTS.

## 6. Invariants, Edge Cases & Gotchas

- **Strict `[0, 1]^d` latent bounds**: `SelfAttentionBackbone.forward`, `combine_cumulative_rep`, and `ModelRepresentationTrainer.forward` all end with `min_max_normalize`. Every row's min is `0.0` and max is `~1.0`.
- **Cur-rep vs. Cum-rep separation**: `ModelRepresentationTrainer` dynamics ALWAYS transition `cur_rep -> next_rep` (`z_state`); cumulative EMA representations (`z_cum_state`) are computed on demand for Actor/Critic readouts only.
- **Point A Critic purity**: `z_actor_root` perturbs only Actor candidate generation at the MCTS root; Critic always reads clean `z_cum_root`.
- **Joint-ready activation gate**: In `LatentActionMCTSAgent.__init__`, `use_joint_ready` is only enabled when `cfg.joint_ready_mode and (cfg.obs_dim in (27, 105)) and cfg.max_action_dim >= 8`. Other `obs_dim` values (e.g. `43`, `376`) silently fall back to legacy signed-torque mode even if `joint_ready_mode=True`.
- **Mixed candidate counts (`deterministic` vs `k_act`)**: Deterministic MCTS returns `num_torque_peaks` (in joint-ready) or `num_peaks` (in marginal/legacy) candidates instead of `k_act`. Both `observe_transition` and `TrajectoryReplayBuffer.sample_unroll_batch` realign via modulo tiling to prevent batch stacking crashes (especially after eval -> Disciple handoff).
- **Backward-compatible checkpoint loading**: `LatentActionMCTSAgent.load_state_dict` zero-pads narrower `tokenizer.limb_proj.0.weight`, `limb_head.kin_proj.0.weight`, `rep_trainer.action_emb.0.weight`, and matching AdamW moment buffers; copies `context_pos_embedding` to `history_pos_embedding` if missing; and initializes target nets from online nets if absent.
- **`hinge_ready_mask` is unused in `compute_motor_torques`**: Accepted in the signature for compatibility, but ready hinges intentionally hold posture against gravity via proportional servo unless `stop_flags == 1`.
- **Exact naming typo**: `SelfAttentionBackbone.attn_pool_Scorer` uses a capital `S`. Keep in mind when inspecting state dicts or checkpoints.
- **`__all__` omission**: `JointReadyDistributionParams` is imported in `la_mcts/__init__.py` but missing from `__all__`.
- **Actor linear-layer invariant**: `MultiPeakGMMActorHead` always instantiates `logits_net`, `mu_net`, `log_std_net` as direct `nn.Linear` children even when `use_morphological_limbs=True` (enforced by `test_gate1_gmm_actor_head_1000_points`).

## 7. Verification Commands

Run from repository root in Windows PowerShell 5.1:

```powershell
.venv\Scripts\pytest.exe tests/test_la_mcts.py tests/test_morphological_limb_head.py -q
```
*Observed baseline (scan time): 43 passed, 1 failed (`34.94s`). Failure: `test_needle_point_d_critic_warmup_and_config_defaults` asserts `sys_cfg.la_mcts.critic_horizon_steps == 40`, whereas `config/default_config.yaml` currently loads `critic_horizon_steps=80`.*

Individual test files:
```powershell
.venv\Scripts\pytest.exe tests/test_la_mcts.py -q
.venv\Scripts\pytest.exe tests/test_morphological_limb_head.py -q
```

## 8. Current Limitations / Manual Steps

- **`compute_prev_cumulative` omits `hist_limb_kinematics` at `get_limb_movement` / `select_action` fallback**: `rep_trainer.py` (`compute_unrolled_loss`) and `agent.py` (`reanalyze_batch`) now pass `hist_limb_kinematics` via `build_step_hist_limb_kinematics`; `select_action` uses `_running_prev_cum` during rollouts.
- **`search_batch` diverges from `search`**: `SampledContinuousMCTS.search_batch` does not apply cumulative EMA (`z_cum_state`), joint-ready control context, `limb_kinematics`, Q-advantage final policy weights, or virtual-loss leaf batching.
- **CPU latency bound**: On CPU, `test_gate1_rep_trainer_and_sampled_mcts_latency` relaxes the latency threshold from `< 100 ms` (CUDA) to `< 2500 ms`.
- **Cross-phase tests inside Phase 2 test files**: `tests/test_la_mcts.py` includes assertions on `config/default_config.yaml`, `brl_core.balancer`, and `brl_core.tweaker`; `tests/test_morphological_limb_head.py` imports `ant_morph_env`, `dog_morph_env`, `humanoid_morph_env`, and `brl_core.perception`.
- **Config-test drift**: `config/default_config.yaml` currently sets `critic_horizon_steps=80` (also `d_model=384`, `n_heads=6`, `latent_dim=384`, `history_len=6`, `latent_ema_decay=0.25`), causing `test_needle_point_d_critic_warmup_and_config_defaults` (which asserts `critic_horizon_steps == 40`) to fail.
- **No `joint_ranges_rad` persisted per trajectory**: `reanalyze_batch` passes the agent's current `self._joint_ranges_rad` rather than per-trajectory stored joint ranges.

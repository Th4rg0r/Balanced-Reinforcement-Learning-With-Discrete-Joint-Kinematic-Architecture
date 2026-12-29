# Phase 3 — Morphological MuJoCo Environments & XML Generators

## 1. Scope & Owned Files / Packages

Phase 3 owns the three morphological MuJoCo environment packages, the Unitree Go1 MJCF asset, and their unit tests:

| Path | Lines | Responsibility |
| :--- | ---: | :--- |
| `ant_morph_env/__init__.py` | 9 | Exports `ProceduralAntXMLGenerator`, `MorphologicalAntBRLWrapper` |
| `ant_morph_env/xml_gen.py` | 212 | Procedural MJCF XML generator for 3-, 4-, 5-, and 6-legged Ant/Spider creatures with optional custom leg angles and 3D mounting shifts |
| `ant_morph_env/wrapper.py` | 1,291 | `MorphologicalAntBRLWrapper(gym.Wrapper)` wrapping `Ant-v5` (or `Ant-v4`): 18D/20D BRL tweaks, dynamic XML rebuilds, runtime physics, 27D/105D canonical obs, 27D limb kinematics & Jacobians, reward curriculum modes, OU wind, sensor noise, morphology randomization |
| `dog_morph_env/__init__.py` | 11 | Exports `MorphologicalDogBRLWrapper`, `evaluate_dog_benchmark_suite` |
| `dog_morph_env/wrapper.py` | 770 | Self-contained `MorphologicalDogBRLWrapper(gym.Env)` for 12-DoF Unitree Go1 + 5-scenario OOD benchmark suite |
| `dog_morph_env/assets/unitree_go1.xml` | 103 | Unitree Go1 MJCF asset (radian angles, PGS solver, `timestep=0.002`, 4 legs × 3 joints, `ctrlrange="-25 25"`, `gear=1`) |
| `humanoid_morph_env/__init__.py` | 11 | Exports `MorphologicalHumanoidBRLWrapper`, `evaluate_humanoid_benchmark_suite` |
| `humanoid_morph_env/wrapper.py` | 655 | `MorphologicalHumanoidBRLWrapper(gym.Wrapper)` wrapping `Humanoid-v5` (or `Humanoid-v4`) + 5-scenario OOD benchmark suite |
| `tests/test_ant_wrapper.py` | 1,235 | 12 unit tests covering extreme morphologies, hexapod geometry, linear actuator weakening, reward curriculum/blending, pure-velocity & pure-raw modes, random leg count/angles/yaw, upside-down termination, 19D/27D kinematics & Jacobians, non-mirrored servo conventions, variable leg position shifts |
| `tests/test_dog_wrapper.py` | 110 | 5 unit tests covering init/spaces, step/rewards, tripod mode, tweak perturbations, benchmark suite |
| `tests/test_humanoid_wrapper.py` | 86 | 4 unit tests covering init/spaces, step/rewards, tweak perturbations, benchmark suite |

## 2. Core Types, Interfaces & Contracts

### 2.1 `ant_morph_env/xml_gen.py` — `ProceduralAntXMLGenerator`

- `__init__(self, base_leg_unit: float = 0.2) -> None`
- `compute_leg_scales(w_1=0.0, w_2=0.0, w_3=0.0) -> Tuple[float, float, float, float]`
  - Clips `w_1..w_3` to `[0, 1000]`, normalizes by `1000.0`:
    - `s_front = 1.0 + 1.2 * w1_n` (`[1.0, 2.2]`)
    - `s_back  = 1.0 - 0.65 * w2_n` (`[0.35, 1.0]`)
    - `s_left  = 1.0 + 0.45 * w3_n` (`[1.0, 1.45]`)
    - `s_right = 1.0 - 0.45 * w3_n` (`[0.55, 1.0]`)
- `generate_xml(tweak_vector=None, num_legs=4, leg_angles=None, leg_pos_shifts_deg=None) -> str`
  - Pads `tweak_vector` to length 12 if shorter.
  - Canonical leg table (`all_leg_specs`, `s_mid = 0.5 * (s_front + s_back)`):
    - Leg 1 FL `(+x, +y)`, Leg 2 BL `(-x, +y)`, Leg 3 BR `(-x, -y)`, Leg 4 FR `(+x, -y)`, Leg 5 ML `(0, +1.25y)`, Leg 6 MR `(0, -1.25y)`.
  - `num_legs == 3` uses legs 1–3; `num_legs == 4` (default) uses 1–4; `num_legs == 6` uses 1–6; `num_legs == 5` or explicit `leg_angles` generates evenly spaced (or custom) radial angles `theta` with `dx = sqrt(2) cos(theta)`, `dy = sqrt(2) sin(theta)`, `ax = -sin(theta)`, `ay = cos(theta)`.
  - Combined per-leg scale is clamped to `>= 0.22`.
  - `torso_z = min(1.35, max(0.75, 0.75 * max_scale))`.
  - Optional 3D mount shift `(shift_x_deg [up/down], shift_y_deg [left/right])` encoded as Hamilton product quaternion `q = q_z(dy_rad) * q_elev(theta0, dx_rad)` on `<body name="leg_{id}">`.
  - Non-mirrored limb-local joint convention across all legs:
    - Hip hinge: `axis="0 0 1"`, `range="-30 30"` (`+` always turns limb to its own LEFT, top-down CCW).
    - Ankle hinge: outward-orthogonal `axis=(-dy, dx, 0)`, `range="30 70"` (`+` always flexes foot DOWN `-z`).
    - Both joints: `armature="1" damping="1"`.
    - Both motors: `ctrllimited="true" ctrlrange="-1.0 1.0" gear="150"`.
  - Symmetric default foot friction matching official Gymnasium Ant-v5: `"1.0 0.5 0.5"` on all legs (fixed 2026-12-29 from asymmetric `"1.9 0.1 0.1"` left vs `"0.9 0.1 0.1"` right).
  - Includes a `32×32` `<hfield name="terrain" size="12 12 0.18 0.1"/>` at `pos="0 0 -0.001"`.

### 2.2 `ant_morph_env/wrapper.py` — `MorphologicalAntBRLWrapper`

- Constant: `STANDARD_ANT_ANKLE_LENGTH: float = 0.4 * math.sqrt(2.0)` (~`0.5656854` m).
- Spaces:
  - `observation_space`: `Box(-inf, inf, (27,), float32)` (or `(105,)` if `use_contact_forces=True`).
  - `action_space`: `Box(-1, 1, (max_action_capacity,), float32)` if `fixed_action_space=True` (default `12`), else `Box(-1, 1, (mj_model.nu,), float32)`.
- `tweak_dim`: `20` when `variable_leg_positions=True`, else `18`.
- **Canonical Observation Layout (`_get_canonical_obs`)**:
  - `0..4`: `qpos[2:7]` (torso z + quaternion)
  - `5..12`: leg joint angles (slots `0..2*min(n_legs, 4) - 1`, zero-padded if `n_legs == 3`)
  - `13..18`: `qvel[0:6]` (torso linear + angular velocity)
  - `19..26`: leg joint velocities (same slot convention)
  - Optional `27..104` (`use_contact_forces=True`): `cfrc_ext` clipped to `[-1, 1]`, torso (6) + up to 4 legs × 3 bodies × 6 (72).
- **BRL Tweak Vector Mapping (`w` in `[0, 1000]`)**:

  | Index | Symbol | Effect | Mechanism |
  | :--- | :--- | :--- | :--- |
  | `0` | `w_1` | Front leg length `1.0 + 1.2 * w1_n` | XML rebuild |
  | `1` | `w_2` | Back leg length `1.0 - 0.65 * w2_n` | XML rebuild |
  | `2` | `w_3` | Left/right leg length (`+0.45` / `-0.45`) | XML rebuild |
  | `3` | `w_4` | Leg 4 deactivation/amputation: `gear[6:8] *= max(0, 1 - w4_n)`; masks `mask[6:8]=0` when `num_legs==4` and `w[3]>=990` | XML trigger + runtime |
  | `4` | `w_5` | Torso mass & inertia `× (1.0 + 3.5 * w5_n)` | Runtime |
  | `5` | `w_6` | Sliding friction `max(0.05, nom * exp(-3.1 * w6_n))` | Runtime |
  | `6` | `w_7` | Torsional (`0.1 + 2.4 w7_n²`) & rolling (`0.1 + 1.4 w7_n²`) friction | Runtime |
  | `7` | `w_8` | Joint damping `0.1 + 4.9 w8_n^1.5` (`dof_damping[6:]`) & stiffness `2.0 w8_n^1.5` (`jnt_stiffness[1:]`) | Runtime |
  | `8` | `w_9` | Global actuator weakening: `actuator_gear[:, 0] *= (1.0 - 0.60 * w9_n)` (linear; `gainprm` untouched) | Runtime |
  | `9` | `w_10` | Proprioceptive Gaussian noise `sigma = 0.25 * w10_n * max(|obs|, 1.0)`, clipped `[-100, 100]` | Post-obs |
  | `10` | `w_11` | OU wind force on torso (`max_force = 35 * w11_n`, `theta=0.15`, `sigma=0.4`, z-gust `×0.25`, norm ≤ 1) | Pre-step `xfrc_applied` |
  | `11` | `w_12` | Terrain heightfield `h_max = 0.18 * w12_n` m (wave pattern, flat spawn mask for `r < 0.15`) | Runtime `hfield_data` |
  | `12..17` | `w_13..18` | Perception distortion parameters (`PerceptionDistortionFilter`; Actor context stays 18D) | Filter |
  | `18` | `w_19` | Max leg mount elevation shift `±leg_pos_max_shift_x_deg * (w[18]/1000)` (only if `variable_leg_positions=True`) | XML rebuild |
  | `19` | `w_20` | Max leg mount azimuth shift `±leg_pos_max_shift_y_deg * (w[19]/1000)` (only if `variable_leg_positions=True`) | XML rebuild |

- **Reward Modes in `step()`** (evaluated in this priority order):
  1. `eval_mode=True`: returns unmodified `raw_env_reward`, `blend_alpha=1.0`, `eff_forward_weight=1.0`, `eff_ctrl_weight=0.5`, fixed `action_ema_alpha`.
  2. `pure_velocity_reward_mode=True`: `pure_vel_reward = forward_reward_weight * step_x_vel` (zeroed if `pure_vel_min_threshold > 0` and `|step_x_vel| <= threshold`), blended linearly with `raw_env_reward` over `[pure_vel_start_return_ref, pure_vel_end_return_ref]` (default `1000..3000`).
  3. `pure_raw_reward_mode=True` (alias `pure_raw_reward`): returns `raw_env_reward` from episode 1 (`blend_alpha=1.0`, `pure_vel_raw_blend=1.0`, `eff_forward_weight=1.0`, `eff_ctrl_weight=0.5`).
  4. Default shaped curriculum mode:
     `raw_env_reward + forward_bonus + ctrl_refund - (1 - blend_alpha) * smooth_penalty - healthy_penalty - stationary_penalty`
     where `blend_alpha = clip(current_return / torque_return_ref, 0, 1)`, `eff_forward_weight` and `eff_ctrl_weight` blend linearly toward `(1.0, 0.5)` over `0..forward_return_ref` (5000), and `healthy_penalty`/`stationary_penalty` gate on rolling `smooth_x_vel / min_healthy_vel`.
  - In **all** training modes (`not eval_mode`), `upside_down_time_limit > 0` terminates when `torso_up_z < 0` persists `>= limit`, and `upside_down_penalty > 0` is subtracted whenever `terminated` is `True`.
- **Key Info Keys**: `morphology_mask`, `tweak_vector`, `perceived_tweak_vector` (always 18D), `perceived_leg_scales`, `perception_metrics`, `limb_kinematics`, `true_limb_kinematics`, `perceived_limb_kinematics`, `joint_ranges_rad` (`(num_legs, 2, 2)`), `num_legs`, `leg_angles`, `leg_pos_shifts_deg`, `spawn_yaw`, `raw_env_reward`, `custom_reward`, `agent_reward`, `brl_metrics`.

### 2.3 Shared 27D Limb Kinematics Contract (`get_limb_kinematics()`)

All three wrappers return `float32` array of shape `(num_limbs, 27)` (`num_legs` in Ant, `4` in Dog `["fr", "fl", "rr", "rl"]`, `5` in Humanoid `["waist", "right_leg", "left_leg", "right_arm", "left_arm"]`):

| Cols | Fields | Notes |
| :--- | :--- | :--- |
| `0..2` | `anchor_fwd, anchor_right, anchor_up` | Torso-relative 3D hip anchor (`+x` fwd, `-y` right, `+z` up) |
| `3..4` | `limb_torso_yaw, limb_torso_pitch` | Upper segment orientation in torso frame (`[-1, 1]`) |
| `5..6` | `ankle_torso_yaw, ankle_torso_pitch` | Lower/ankle segment orientation in torso frame |
| `7..8` | `limb_world_yaw, limb_world_pitch` | Upper segment orientation in world frame |
| `9..10` | `ankle_world_yaw, ankle_world_pitch` | Lower/ankle segment orientation in world frame |
| `11..12` | `limb_length, ankle_length` | Segment lengths in meters |
| `13..14` | `world_pos_fwd, world_pos_right` | Unit horizontal direction from torso center in world frame |
| `15..16` | `cmd_hip_norm, cmd_ankle_norm` | Command-normalized angles in `[-1, 1]` (Ant only; `0.0` in Dog/Humanoid) |
| `17..18` | `range_hip_norm, range_ankle_norm` | Range-normalized angles in `[-1, 1]` (Ant only; `0.0` in Dog/Humanoid) |
| `19` | `tip_height_norm` | `(tip_z - min_tip_z) / STANDARD_ANT_ANKLE_LENGTH` (`>= 0`, lowest tip is `0.0`) |
| `20..21` | `qvel_hip_norm, qvel_ankle_norm` | `tanh(qvel / 10.0)` |
| `22` | `foot_contact` | `1.0` if ground/floor contact active, else `0.0` |
| `23..24` | `hip_jac_fwd, hip_jac_right` | `(xaxis_hip × (tip - anchor_hip)) / L_std`, projected to `(+X, -Y)`, clipped `[-2.5, 2.5]` |
| `25..26` | `ankle_jac_fwd, ankle_jac_up` | `(xaxis_ankle × (tip - anchor_ankle)) / L_std`, projected to `(+X, +Z)`, clipped `[-2.5, 2.5]` |

### 2.4 `dog_morph_env/wrapper.py` — `MorphologicalDogBRLWrapper` & `evaluate_dog_benchmark_suite`

- Self-contained `gym.Env` (loads `dog_morph_env/assets/unitree_go1.xml` by default).
- Defaults: `max_episode_steps=1000`, `frame_skip=10` (`dt = 10 × 0.002 = 0.02 s`), `healthy_z_range=(0.18, 0.60)`, `max_action_capacity=12`, `camera_name="track"`, `metadata={"render_modes": ["rgb_array", "human"]}`.
- `action_space`: `Box(-1, 1, (12,), float32)` mapped to `ctrl = effective_action * 25.0` Nm (`FR, FL, RR, RL` × `[hip, thigh, calf]`).
- `observation_space`: `Box(-inf, inf, (48,), float32)` = `[torso_z(1), roll/pitch(2), proj_grav(3), linvel(3), angvel(3), joint_pos(12), joint_vel(12), foot_forces(12)]`.
- Standing pose: root `[0, 0, 0.38, 1, 0, 0, 0]`, each leg `[hip=0.0, thigh=0.8, calf=-1.6]` + `U(-0.05, 0.05)`.
- Reward: `1.5 * vx + (1.0 if healthy else 0.0) - 0.005 * ||a||² - 0.1 * |vy| - 0.5 * (roll² + pitch²)`.
- Healthy check: `z in [0.18, 0.60]`, `|roll| < 1.0`, `|pitch| < 1.0`.
- 18D `_current_tweak` (indices `0..11` physical): `0` torso mass (`+80%`), `1` leg mass (`+50%`), `2` F/R asym (`±30%`), `3` L/R asym (`±30%`), `4` damping (`1..3x`), `5` friction (`1.0..0.25`, floor `0.15`), `6` gravity (`1.0..1.3x`), `7` torque (`1.0..0.5`, floor `0.4`), `8` lateral wind (`0..15 N`), `9` headwind (`0..12 N`), `10` sensor noise, `11` tripod disable (`disabled_leg` arg or `w[11] > 750` masks FR `0:3`).
- `render()` uses lazy `mujoco.Renderer(self.model, 480, 480)` when `render_mode == "rgb_array"`.
- `evaluate_dog_benchmark_suite(agent, env, max_steps=500, verbose=True, log_fn=None)` runs 5 deterministic scenarios: `Standard-Go1`, `Tripod-Dog`, `Heavy-Payload-Dog`, `Ice-Surface-Dog`, `Windy-Gale-Dog`, restoring saved agent context in `finally`.

### 2.5 `humanoid_morph_env/wrapper.py` — `MorphologicalHumanoidBRLWrapper` & `evaluate_humanoid_benchmark_suite`

- Wraps `Humanoid-v5` (or `Humanoid-v4`) with `include_cfrc_ext=True`, `healthy_z_range=(1.0, 2.0)`, `max_action_capacity=17`.
- `observation_space`: `Box(-inf, inf, (348,), float32)` (`270` if `include_cfrc_ext=False`).
- `action_space`: `Box(-1, 1, (17,), float32)`, rescaled linearly to inner `[-0.4, 0.4]` actuator range (`_act_center + norm_action * _act_half_range`).
- 18D `current_tweak` (indices `0..11` physical): `0` torso mass (`1.0..1.8x`), `1` arm mass (`1.0..1.5x`), `2` leg mass (`1.0..1.6x`), `3` L/R asym (`±35%`), `4` damping (`1.0..2.5x`), `5` friction across **all** geoms incl. floor (`1.0..0.2x`), `6` gravity (`-9.81` to `-12.31 m/s²`), `7` actuator gear (`1.0..0.6x`), `8` unused, `9` OU wind (`theta=0.15`, `sigma=25.0 * w9_n` on pelvis), `10` sensor noise.
- Returns unmodified underlying `Humanoid-v5` reward.
- `evaluate_humanoid_benchmark_suite(agent, env, max_steps=500, verbose=True, log_fn=None)` runs 5 deterministic scenarios: `Standard-Humanoid-v5`, `Heavy-Torso-Humanoid`, `Ice-Floor-Humanoid`, `Weak-Knee-Humanoid`, `Windy-Humanoid`, restoring saved agent context in `finally`.

## 3. Current Architecture & Data Flow

```mermaid
flowchart LR
    Tweak["tweak_vector (18D/20D)\n+ morphology opts"] --> Ant["MorphologicalAntBRLWrapper"]
    Ant -->|"w[0..3], num_legs,\nleg_angles, shifts"| XMLGen["ProceduralAntXMLGenerator"]
    XMLGen -->|"MJCF string"| MJ_Ant["MuJoCo MjModel / MjData"]
    Ant -->|"w[4..11] + mj_setConst"| MJ_Ant

    Tweak --> Dog["MorphologicalDogBRLWrapper"]
    XML_Go1["unitree_go1.xml"] --> Dog
    Dog --> MJ_Dog["MuJoCo MjModel / MjData"]

    Tweak --> Hum["MorphologicalHumanoidBRLWrapper"]
    Hum --> MJ_Hum["Gymnasium Humanoid-v5"]

    MJ_Ant & MJ_Dog & MJ_Hum --> Obs["Canonical Obs + Gaussian Noise"]
    Obs --> Perc["PerceptionDistortionFilter\n(Phase 1)"]
    MJ_Ant & MJ_Dog & MJ_Hum --> Kin["get_limb_kinematics() -> (N, 27)"]
    Kin --> Perc
    Perc --> Out["(obs_distorted, reward, term, trunc, info)"]
```

- **Ant XML Rebuild Cycle**: On `reset()`, if `max(|w[:4] - last_xml_tweak[:4]|) > xml_rebuild_threshold`, or `num_legs` / `leg_angles` / `leg_pos_shifts_deg` changed, `_rebuild_xml_model()` compiles a fresh `MjModel`/`MjData`, updates `unwrapped.mujoco_renderer` non-destructively (avoiding `v.close()` which would terminate GLFW globally), adjusts `_healthy_z_range`, and updates inner wrapper `observation_space` references so Gymnasium's `PassiveEnvChecker` stays consistent.
- **Per-Step Distortion**: All three wrappers apply Gaussian noise (`_add_sensor_noise`), then run `PerceptionDistortionFilter.distort_observation()` and `distort_limb_kinematics()`. Both `true_limb_kinematics` and `perceived_limb_kinematics` (aliased as `limb_kinematics`) are exposed in `info`.
- **Action Smoothing (Ant only)**: In `step()`, actions are masked, optionally EMA-smoothed (`eff_ema_alpha` interpolates from `action_ema_alpha` to `1.0` over `0..torque_return_ref`), and `total_env_steps` is incremented.

## 4. Configuration & Asset Dependencies

- **Assets**:
  - `dog_morph_env/assets/unitree_go1.xml` (loaded via `Path(__file__).parent / "assets" / "unitree_go1.xml"` when `xml_path=None`).
  - Ant MJCF is generated in memory by `ProceduralAntXMLGenerator`; no on-disk XML files.
  - Humanoid MJCF comes from Gymnasium's bundled `Humanoid-v5` (`gymnasium[mujoco]`).
- **Config Objects**: None of the three wrapper modules import `config/` directly; hyperparameters are passed as explicit constructor kwargs by Phase 4 runners (e.g., `pure_raw_reward_mode`, `pure_velocity_reward_mode`, `variable_leg_positions`, `random_leg_count`, `action_ema_alpha`).
- **Runtime Dependencies**: `gymnasium`, `mujoco`, `numpy`, plus `brl_core` (`WinEvaluator`, `ModalitySliceSpec`, `PerceptionDistortionFilter`, `compute_segment_angles_norm`).

## 5. Cross-Phase Dependencies

### Upstream (Imported by Phase 3)
- **Phase 1 (`brl_core`)**:
  - `brl_core.interfaces.WinEvaluator` (used in Ant `step()`; imported but unused in Dog and Humanoid)
  - `brl_core.perception.ModalitySliceSpec` (`create_ant_spec`, `create_dog_spec`, `create_humanoid_spec`)
  - `brl_core.perception.PerceptionDistortionFilter`
  - `brl_core.perception.compute_segment_angles_norm` (also imports unused `compute_leg_world_euler_norm`, `compute_torso_leg_angle_diff` in all three wrappers)

### Downstream (Verified Importers of Phase 3)
- **Phase 4 (Training Runners)**: `experiments/train_ant_brl.py` (`ant_morph_env`), `experiments/train_dog_brl.py` (`dog_morph_env`), `experiments/train_humanoid_brl.py` (`humanoid_morph_env`).
- **Phase 5 (Visualization)**: `experiments/video_recorder.py` (imports from all three packages: `ant_morph_env`, `dog_morph_env`, `humanoid_morph_env`).
- **Cross-Phase Tests**: `tests/test_perception_brl.py` (Phase 1), `tests/test_morphological_limb_head.py` (Phase 2), `tests/test_video_rendering.py` (Phase 5).

## 6. Invariants, Edge Cases & Gotchas

1. **Non-mirrored Limb-Local Convention (Ant)**: All legs use hip axis `(0, 0, +1)` (`+` = limb-local LEFT) and outward-orthogonal ankle axis `(-dy, dx, 0)` with range `[30°, 70°]` (`+` = DOWN `-z`). Do not negate right-side joint axes/ranges.
2. **Actor Context Always 18D (Ant)**: Even when `variable_leg_positions=True` (`tweak_dim=20`), `perceived_tweak_vector` stays `18D` (perception filter receives `current_tweak[:18]`).
3. **5-/6-Legged Observation Truncation (Ant)**: `_get_canonical_obs()` copies only `min(n_legs, 4)` legs into the fixed `27D`/`105D` observation vector. Legs 5 and 6 are only visible via `limb_kinematics` `(n_legs, 27)`.
4. **Linear Actuator Weakening (Ant)**: `w_9` and `w_4` modify `actuator_gear[:, 0]` only (`actuator_gainprm` stays nominal) so torque scales linearly rather than quadratically.
5. **Humanoid Floor Friction Masking**: MuJoCo computes contact friction as `max(geom1, geom2)`. `MorphologicalHumanoidBRLWrapper._apply_tweak_physics` scales `geom_friction[:, 0]` across **all** geoms (including the floor) so ice perturbations actually take effect.
6. **Humanoid Action Rescaling**: `Humanoid-v5` actuators have `ctrlrange = [-0.4, 0.4]`; the wrapper linearly rescales agent actions from `[-1, 1]` to `[-0.4, 0.4]` before stepping.
7. **Dog Unused Noise Field & Missing `mj_setConst`**: `dog_morph_env/wrapper.py` computes `self._sensor_noise_std` in `apply_tweak_vector()` but `_add_sensor_noise()` ignores it and uses `sigma_obs = 0.25 * (tweak[10] / 1000.0) * max(|obs|, 1.0)`. Also, `apply_tweak_vector()` does not call `mujoco.mj_setConst(self.model, self.data)` after mutating `body_mass` (unlike Ant and Humanoid).
8. **Dog Reset Tweak Default**: `MorphologicalDogBRLWrapper.reset()` defaults to `np.zeros(12)` when `options` omits `tweak_vector` (Ant and Humanoid retain `current_tweak`).
9. **Dog & Humanoid Missing Joint Ranges / Zeroed Cmd Slots**: In `get_limb_kinematics()`, columns `15..18` (`cmd_*_norm`, `range_*_norm`) are hardcoded to `0.0` in Dog and Humanoid, and neither wrapper populates `info["joint_ranges_rad"]` (even though both benchmark suites check for it via `info.get("joint_ranges_rad")`).
10. **Ant `upside_down_penalty` Scope**: Subtracted on **any** `terminated` episode during training (`not eval_mode`), not just upside-down terminations — including in `pure_raw_reward_mode=True` if `upside_down_penalty > 0`.
11. **Non-Finite Guard (Ant)**: Under extreme combined disturbances, non-finite obs/rewards are sanitized via `np.nan_to_num`, reward is set to `-10.0`, and `terminated=True`.
12. **GLFW Renderer Preservation (Ant)**: `_rebuild_xml_model()` updates `mujoco_renderer` viewers in-place without calling `v.close()`, because `v.close()` would terminate GLFW globally.
13. **XML Angle Units**: `ant_morph_env/xml_gen.py` uses `<compiler angle="degree">`, while `dog_morph_env/assets/unitree_go1.xml` uses `<compiler angle="radian">`.
14. **Unused Imports**: `compute_leg_world_euler_norm` and `compute_torso_leg_angle_diff` are imported in all three wrappers without being called; `WinEvaluator` is imported unused in Dog and Humanoid wrappers.

## 7. Verification Commands

Run in Windows PowerShell 5.1 (use `;` instead of bash `&&`/`||`):

```powershell
# All Phase 3 wrapper tests
.venv\Scripts\pytest.exe tests/test_ant_wrapper.py tests/test_dog_wrapper.py tests/test_humanoid_wrapper.py

# Individual suites
.venv\Scripts\pytest.exe tests/test_ant_wrapper.py
.venv\Scripts\pytest.exe tests/test_dog_wrapper.py
.venv\Scripts\pytest.exe tests/test_humanoid_wrapper.py
```

## 8. Current Limitations / Manual Steps

- **Dog & Humanoid Lack `pure_raw_reward_mode` Flag**: Humanoid always returns the underlying `Humanoid-v5` reward; Dog always uses its hardcoded shaped reward (`forward + healthy - ctrl - lateral - orientation`).
- **Dog `unitree_go1.xml` Is Static**: Unlike Ant, Dog does not procedurally resize limb geometry or add terrain heightfields; tripod mode only masks actuator commands (`_action_mask[0:3] = 0.0`).
- **Humanoid `render()` / `close()` Not Overridden**: `MorphologicalHumanoidBRLWrapper` relies on the wrapped Gymnasium `Humanoid-v5` env's `render()` and `close()`.
- **Docstring Drift**: `MorphologicalHumanoidBRLWrapper` and `MorphologicalDogBRLWrapper` docstrings still reference `12D` tweak vectors, while runtime arrays are `18D` (matching `PerceptionDistortionFilter`).
- **Dog Unused `_sensor_noise_std` & Missing `mj_setConst`**: Worth aligning with Ant/Humanoid in a future cleanup pass.

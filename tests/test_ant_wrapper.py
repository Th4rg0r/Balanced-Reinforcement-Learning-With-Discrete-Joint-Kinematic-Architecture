"""Verification Gate 3: MuJoCo Physics & Morphology Wrapper Tests (ant_morph_env/)."""

from __future__ import annotations

import numpy as np
import pytest

from ant_morph_env.wrapper import MorphologicalAntBRLWrapper


def test_gate3_50_extreme_episodes_and_morphologies() -> None:
    """Simulates 50 episodes under maximum boundary tweaks (w_i = 1000 individually & combined)
    and across 3-, 4-, and 6-legged creature variants.
    """
    rng = np.random.default_rng(2026)
    wrapper = MorphologicalAntBRLWrapper(
        max_action_capacity=12,
        fixed_action_space=True,
        default_num_legs=4,
    )
    assert "Ant-v5" in wrapper.env_id
    assert wrapper.observation_space.shape == (27,)

    num_episodes = 50
    steps_per_episode = 25

    for ep in range(num_episodes):
        tweak = np.zeros(12, dtype=np.float64)
        num_legs = 4

        if ep < 12:
            # Individual extreme tweak w_i = 1000
            tweak[ep] = 1000.0
        elif ep == 12:
            # All parameters simultaneously at maximum w = 1000
            tweak[:] = 1000.0
        elif ep == 13:
            # 3-legged creature variant
            num_legs = 3
            tweak[0] = 600.0
            tweak[3] = 1000.0
        elif ep == 14:
            # 6-legged Hexapod creature variant
            num_legs = 6
            tweak[0] = 400.0
            tweak[4] = 500.0
            tweak[11] = 800.0
        else:
            # Random extreme combinations across 3-, 4-, and 6-legged variants
            num_legs = int(rng.choice([3, 4, 6]))
            active_dims = rng.choice(12, size=4, replace=False)
            tweak[active_dims] = 1000.0
            tweak += rng.uniform(0.0, 500.0, size=12)
            tweak = np.clip(tweak, 0.0, 1000.0)

        obs, info = wrapper.reset(
            seed=100 + ep,
            options={"tweak_vector": tweak, "num_legs": num_legs},
        )
        assert np.all(np.isfinite(obs))
        assert obs.shape == (27,), f"Expected canonical obs shape (27,), got {obs.shape}"
        morph_mask = info["morphology_mask"]
        assert morph_mask.shape == (12,)

        # Verify action dimension masking for 3-, 4-, and 6-legged variants
        if num_legs == 3:
            assert np.all(morph_mask[:6] == 1.0)
            assert np.all(morph_mask[6:] == 0.0)
        elif num_legs == 4:
            assert np.all(morph_mask[:6] == 1.0)
            if tweak[3] >= 990.0:
                assert np.all(morph_mask[6:8] == 0.0)
            else:
                assert np.all(morph_mask[6:8] == 1.0)
            assert np.all(morph_mask[8:] == 0.0)
        elif num_legs == 6:
            assert np.all(morph_mask[:12] == 1.0)

        # Verify inertia matrices and masses are strictly positive and finite after mj_setConst
        assert np.all(np.isfinite(wrapper.mj_model.body_mass))
        assert np.all(wrapper.mj_model.body_mass[1:] > 0.0)
        assert np.all(np.isfinite(wrapper.mj_model.body_inertia))

        for _ in range(steps_per_episode):
            rand_action = rng.uniform(-1.0, 1.0, size=(12,)).astype(np.float32)
            obs, reward, terminated, truncated, step_info = wrapper.step(rand_action)
            assert np.all(np.isfinite(obs)), f"Non-finite obs in episode {ep}"
            assert np.isfinite(reward), f"Non-finite reward in episode {ep}"
            assert "brl_metrics" in step_info
            if terminated or truncated:
                break

    wrapper.close()


def test_standing_reward_is_unpenalized_and_win_evaluator() -> None:
    """Verifies the full env reward is returned (no stagnation penalty) and WinEvaluator still rejects zero-velocity wins."""
    from brl_core.interfaces import WinEvaluator

    wrapper = MorphologicalAntBRLWrapper(max_action_capacity=12, fixed_action_space=True)
    obs, info = wrapper.reset(seed=42)

    # Issue zero action (ant stands still)
    zero_action = np.zeros(12, dtype=np.float32)
    obs, reward, term, trunc, step_info = wrapper.step(zero_action)
    wrapper.close()

    # Raw env reward keeps the healthy bonus (~+1.0), while initial training reward (alpha=0) is custom_reward
    assert np.isfinite(reward)
    assert step_info["raw_env_reward"] > 0.5, (
        f"Expected unpenalized raw_env_reward (healthy bonus kept), got {step_info['raw_env_reward']}"
    )
    assert reward == pytest.approx(step_info["custom_reward"], abs=1e-6)

    # Verify WinEvaluator: premature unhealthy termination MUST be evaluated as LOSS (0) even with high return
    we = WinEvaluator(initial_r_ref=500.0)
    win_ind, dom, ema = we.evaluate_episode(
        episode_return=900.0,
        terminated_unhealthy=True,
        forward_velocity=0.01,
    )
    assert win_ind == 0, "Unhealthy termination must evaluate to LOSS (win_indicator = 0)"
    assert dom <= 0.5, f"Dominance score for unhealthy termination should be dampened, got {dom}"

    # Verify WinEvaluator: healthy survival WITH return >= r_ref MUST be WIN (1) without velocity gate
    win_ind_run, dom_run, ema_run = we.evaluate_episode(
        episode_return=900.0,
        terminated_unhealthy=False,
        forward_velocity=0.01,
    )
    assert win_ind_run == 1, "Healthy survival meeting r_ref must evaluate to WIN (win_indicator = 1)"


def test_hexapod_all_legs_point_downward() -> None:
    """Verifies that all 6 legs of the Hexapod morphological ant point downwards towards the ground.

    Ensures that Leg 6 (middle-right) has its ankle range oriented so that throughout its valid range
    [30, 70] deg, its geom position in z is strictly below the torso (rel_z < 0), maintaining bilateral
    downward symmetry with Leg 5 (middle-left).
    """
    import mujoco
    from ant_morph_env.xml_gen import ProceduralAntXMLGenerator

    gen = ProceduralAntXMLGenerator()
    xml_str = gen.generate_xml(num_legs=6)

    m = mujoco.MjModel.from_xml_string(xml_str)
    d = mujoco.MjData(m)

    torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
    assert torso_id >= 0

    # Test at min, mid, and max joint angle for each leg's ankle
    for frac in [0.0, 0.5, 1.0]:
        for j in range(1, m.njnt):
            rng = m.jnt_range[j]
            d.qpos[6 + j] = rng[0] + frac * (rng[1] - rng[0])
        mujoco.mj_forward(m, d)

        torso_z = float(d.xpos[torso_id][2])
        for leg_id in range(1, 7):
            geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"ankle_{leg_id}_geom")
            assert geom_id >= 0
            rel_z = float(d.geom_xpos[geom_id][2]) - torso_z
            assert rel_z < 0.0, (
                f"Leg {leg_id} points upwards at frac={frac}: geom_z={d.geom_xpos[geom_id][2]:.4f}, "
                f"torso_z={torso_z:.4f}, rel_z={rel_z:.4f}"
            )

    # Check bilateral symmetry between Leg 5 (middle-left) and Leg 6 (middle-right) at mid-range
    for j in range(1, m.njnt):
        rng = m.jnt_range[j]
        d.qpos[6 + j] = 0.5 * (rng[0] + rng[1])
    mujoco.mj_forward(m, d)

    torso_z = float(d.xpos[torso_id][2])
    g5_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ankle_5_geom")
    g6_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ankle_6_geom")
    rel_z_5 = float(d.geom_xpos[g5_id][2]) - torso_z
    rel_z_6 = float(d.geom_xpos[g6_id][2]) - torso_z

    assert abs(rel_z_5 - rel_z_6) < 1e-4, (
        f"Leg 5 (rel_z={rel_z_5:.4f}) and Leg 6 (rel_z={rel_z_6:.4f}) are not vertically symmetric!"
    )

    # Verify all 6 ankle joints share canonical [30, 70] deg range and positive angle (+action)
    # consistently flexes every foot downward (-z) from 30 deg (frac=0) to 70 deg (frac=1)
    z_at_30 = {}
    for j in range(1, m.njnt):
        d.qpos[6 + j] = m.jnt_range[j][0]
    mujoco.mj_forward(m, d)
    for leg_id in range(1, 7):
        j_ank = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"ankle_{leg_id}")
        np.testing.assert_allclose(np.rad2deg(m.jnt_range[j_ank]), [30.0, 70.0], atol=1e-4)
        g_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"ankle_{leg_id}_geom")
        z_at_30[leg_id] = float(d.geom_xpos[g_id][2])

    for j in range(1, m.njnt):
        d.qpos[6 + j] = m.jnt_range[j][1]
    mujoco.mj_forward(m, d)
    for leg_id in range(1, 7):
        g_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"ankle_{leg_id}_geom")
        z_at_70 = float(d.geom_xpos[g_id][2])
        assert z_at_70 < z_at_30[leg_id] - 0.05, (
            f"Leg {leg_id} positive ankle rotation did not flex foot downward: "
            f"z(30 deg)={z_at_30[leg_id]:.4f}, z(70 deg)={z_at_70:.4f}"
        )


def test_actuator_weakening_scales_linearly() -> None:
    """Verifies w_9 and w_4 scale effective actuator torque linearly (not quadratically)."""
    wrapper = MorphologicalAntBRLWrapper(max_action_capacity=12, fixed_action_space=True)
    nom_gear = wrapper._nom_actuator_gear[:, 0].copy()
    nom_gain = wrapper._nom_actuator_gainprm[:, 0].copy()

    # w_9 = 1000 -> act_scale = 0.40 (must not become 0.16 via gainprm * gear)
    tweak_w9 = np.zeros(18, dtype=np.float32)
    tweak_w9[8] = 1000.0
    wrapper.reset(seed=42, options={"tweak_vector": tweak_w9})
    model = wrapper.mj_model
    np.testing.assert_allclose(model.actuator_gainprm[:, 0], nom_gain, rtol=1e-6)
    np.testing.assert_allclose(model.actuator_gear[:, 0], nom_gear * 0.40, rtol=1e-6)

    # w_4 = 500 + w_9 = 1000 -> leg 4 gear = 0.40 * 0.50 = 0.20 * nom_gear
    tweak_both = np.zeros(18, dtype=np.float32)
    tweak_both[3] = 500.0
    tweak_both[8] = 1000.0
    wrapper.reset(seed=42, options={"tweak_vector": tweak_both})
    model = wrapper.mj_model
    np.testing.assert_allclose(model.actuator_gainprm[:, 0], nom_gain, rtol=1e-6)
    np.testing.assert_allclose(model.actuator_gear[:6, 0], nom_gear[:6] * 0.40, rtol=1e-6)
    np.testing.assert_allclose(model.actuator_gear[6:8, 0], nom_gear[6:8] * 0.20, rtol=1e-6)
    wrapper.close()


def test_fixed_smoothness_and_velocity_curriculum_reward_blending() -> None:
    """Verifies fixed smoothness coef, 1000-step gated rolling 20 raw-return curriculum (0-1000 torque, 0-3000 exploration), and no upside-down penalty."""
    wrapper = MorphologicalAntBRLWrapper(
        max_action_capacity=12,
        fixed_action_space=True,
        action_smoothness_coef=0.15,
        torque_return_ref=1000.0,
        exploration_return_ref=3000.0,
        vel_shift_factor=3000.0,
    )
    try:
        # 1. Smoothness coef is fixed regardless of total_env_steps
        assert wrapper.get_current_smoothness_coef() == pytest.approx(0.15, abs=1e-9)
        wrapper.set_total_env_steps(500000)
        assert wrapper.get_current_smoothness_coef() == pytest.approx(0.15, abs=1e-9)

        # 2. Episodes shorter than 1000 steps or unhealthy must NOT update target_return or enter history
        wrapper.update_return_curriculum(800.0, ep_steps=500, required_steps=1000, terminated_unhealthy=False)
        wrapper.update_return_curriculum(900.0, ep_steps=1000, required_steps=1000, terminated_unhealthy=True)
        assert len(wrapper._recent_ep_returns) == 0
        assert wrapper.target_return == 0.0

        # 3. Rolling 20-episode mean of full 1000-step episodes -> target_return = mean(rolling window up to 20)
        wrapper.update_return_curriculum(500.0, ep_steps=1000, required_steps=1000, terminated_unhealthy=False)
        wrapper.update_return_curriculum(550.0, ep_steps=1000, required_steps=1000, terminated_unhealthy=False)
        wrapper.update_return_curriculum(650.0, ep_steps=1000, required_steps=1000, terminated_unhealthy=False)
        wrapper.update_return_curriculum(700.0, ep_steps=1000, required_steps=1000, terminated_unhealthy=False)
        assert len(wrapper._recent_ep_returns) == 4
        assert wrapper.target_return == pytest.approx(600.0, abs=1e-6)

        # 4. Adding a higher return episode continues to take the simple rolling mean (up to 20 episodes)
        wrapper.update_return_curriculum(1500.0, ep_steps=1000, required_steps=1000, terminated_unhealthy=False)
        # [500, 550, 650, 700, 1500] -> mean is 780.0
        assert wrapper.target_return == pytest.approx(780.0, abs=1e-6)

        # 5. Each step shifts current_return toward target_return by target_return / 3000;
        #    torque/smoothness scales over 0..1000 and exploration scales over 0..3000
        wrapper.reset(seed=42)
        expected_step_shift = 780.0 / 3000.0
        _, rew, _, _, info_step = wrapper.step(np.ones(12, dtype=np.float32) * 0.5)
        assert wrapper.current_return == pytest.approx(expected_step_shift, abs=1e-7)
        alpha_torque = expected_step_shift / 1000.0
        alpha_explore = expected_step_shift / 3000.0
        assert info_step["reward_blend_alpha"] == pytest.approx(alpha_torque, abs=1e-7)
        assert info_step["exploration_progress"] == pytest.approx(alpha_explore, abs=1e-7)
        expected_rew = (1.0 - alpha_torque) * info_step["custom_reward"] + alpha_torque * info_step["raw_env_reward"]
        assert rew == pytest.approx(expected_rew, abs=1e-5)
        assert not info_step["upside_down_terminated"]

        # 6. action_ema_alpha (0.8) converges linearly to 1.0 as current_return approaches 1000.0,
        #    while exploration_progress converges to 1.0 as current_return approaches 3000.0
        assert info_step["action_ema_alpha"] == pytest.approx(0.8 + alpha_torque * 0.2, abs=1e-7)
        wrapper.current_return = 0.0
        assert wrapper.get_current_action_ema_alpha() == pytest.approx(0.8, abs=1e-7)
        assert wrapper.get_exploration_progress() == pytest.approx(0.0, abs=1e-7)
        wrapper.current_return = 500.0
        assert wrapper.get_current_action_ema_alpha() == pytest.approx(0.9, abs=1e-7)
        assert wrapper.get_exploration_progress() == pytest.approx(500.0 / 3000.0, abs=1e-7)
        wrapper.current_return = 1000.0
        assert wrapper.get_reward_blend_alpha() == pytest.approx(1.0, abs=1e-7)
        assert wrapper.get_current_action_ema_alpha() == pytest.approx(1.0, abs=1e-7)
        assert wrapper.get_exploration_progress() == pytest.approx(1.0 / 3.0, abs=1e-7)
        wrapper.current_return = 3000.0
        assert wrapper.get_reward_blend_alpha() == pytest.approx(1.0, abs=1e-7)
        assert wrapper.get_exploration_progress() == pytest.approx(1.0, abs=1e-7)

        # 7. Negative returns clamp to 0.0 for curriculum / torque-penalty control, and rolling 20 window caps at 20
        wrapper._recent_ep_returns.clear()
        wrapper.target_return = 0.0
        wrapper.current_return = 0.0
        wrapper.update_return_curriculum(-450.0, ep_steps=1000, required_steps=1000, terminated_unhealthy=False)
        wrapper.update_return_curriculum(300.0, ep_steps=1000, required_steps=1000, terminated_unhealthy=False)
        wrapper.update_return_curriculum(300.0, ep_steps=1000, required_steps=1000, terminated_unhealthy=False)
        wrapper.update_return_curriculum(300.0, ep_steps=1000, required_steps=1000, terminated_unhealthy=False)
        assert list(wrapper._recent_ep_returns) == pytest.approx([0.0, 300.0, 300.0, 300.0], abs=1e-7)
        assert wrapper.target_return == pytest.approx(225.0, abs=1e-6)
        # Fill 20 episodes with 50.0 -> rolling 20 mean becomes 50.0
        for _ in range(20):
            wrapper.update_return_curriculum(50.0, ep_steps=1000, required_steps=1000, terminated_unhealthy=False)
        assert len(wrapper._recent_ep_returns) == 20
        assert wrapper.target_return == pytest.approx(50.0, abs=1e-6)
        wrapper.current_return = -200.0
        assert wrapper.get_reward_blend_alpha() == pytest.approx(0.0, abs=1e-7)
        assert wrapper.get_exploration_progress() == pytest.approx(0.0, abs=1e-7)
        assert wrapper.get_current_action_ema_alpha() == pytest.approx(0.8, abs=1e-7)
    finally:
        wrapper.close()


def test_front_back_left_right_leg_scaling() -> None:
    """Verifies w[0] (s_front) scales +x legs (1, 4), w[1] (s_back) scales -x legs (2, 3), and w[2] scales +y/-y."""
    wrapper = MorphologicalAntBRLWrapper(max_action_capacity=12, fixed_action_space=True)
    try:
        # 1. Front scaling w[0] = 800 -> Legs 1 (+x,+y) and 4 (+x,-y) elongate; Legs 2, 3 stay nominal
        t_front = np.zeros(18, dtype=np.float32)
        t_front[0] = 800.0
        _, info_f = wrapper.reset(seed=42, options={"tweak_vector": t_front})
        kin_f = info_f["true_limb_kinematics"]
        # Anchor x/y norms: legs 1 & 4 should be > 0.5, legs 2 & 3 should be ~0.283 (sqrt(0.2^2 + 0.2^2))
        norms_f = np.linalg.norm(kin_f[:, :2], axis=1)
        assert norms_f[0] > 0.50 and norms_f[3] > 0.50
        assert norms_f[1] < 0.35 and norms_f[2] < 0.35

        # 2. Back scaling w[1] = 800 -> Legs 2 (-x,+y) and 3 (-x,-y) shrink; Legs 1, 4 stay nominal
        t_back = np.zeros(18, dtype=np.float32)
        t_back[1] = 800.0
        _, info_b = wrapper.reset(seed=42, options={"tweak_vector": t_back})
        norms_b = np.linalg.norm(info_b["true_limb_kinematics"][:, :2], axis=1)
        assert norms_b[1] < 0.20 and norms_b[2] < 0.20
        assert norms_b[0] > 0.25 and norms_b[3] > 0.25

        # 3. Left/right scaling w[2] = 800 -> +y legs (1, 2) elongate; -y legs (3, 4) shrink
        t_lr = np.zeros(18, dtype=np.float32)
        t_lr[2] = 800.0
        _, info_lr = wrapper.reset(seed=42, options={"tweak_vector": t_lr})
        norms_lr = np.linalg.norm(info_lr["true_limb_kinematics"][:, :2], axis=1)
        assert norms_lr[0] > norms_lr[3] and norms_lr[1] > norms_lr[2]
    finally:
        wrapper.close()


def test_velocity_gated_healthy_reward_and_win_evaluator() -> None:
    """Verifies training-only velocity-gated healthy_reward and WinEvaluator min_win_velocity + r_ref_target_mult."""
    from brl_core.interfaces import WinEvaluator

    # 1. WinEvaluator denies stationary wins and raises r_ref past episode_return
    ev = WinEvaluator(
        initial_r_ref=500.0,
        benchmark_r_ref=6000.0,
        beta_w=0.25,
        adaptive_ref_rate=0.5,
        min_win_velocity=0.05,
        r_ref_target_mult=1.02,
    )
    ev.ema_win_rate = 0.60
    # Stationary episode (vel=0.01 < 0.05) loses even with high return
    win_stat, _, _ = ev.evaluate_episode(800.0, terminated_unhealthy=False, forward_velocity=0.01)
    assert win_stat == 0

    # Moving episode (vel=0.20 >= 0.05) wins and pushes r_ref toward 1.02 * 800 = 816 (> 0.90 * 800 = 720)
    ev.ema_win_rate = 0.60
    win_move, _, _ = ev.evaluate_episode(800.0, terminated_unhealthy=False, forward_velocity=0.20)
    assert win_move == 1
    assert ev.r_ref > 500.0
    # After repeated wins at 800, r_ref converges above 800 (not capped at 720)
    for _ in range(25):
        ev.ema_win_rate = 0.80
        ev.evaluate_episode(800.0, terminated_unhealthy=False, forward_velocity=0.20)
    assert ev.r_ref > 800.0

    # 2. Wrapper withholds healthy_reward during stationary training steps, preserves it in eval_mode
    wrapper = MorphologicalAntBRLWrapper(
        max_action_capacity=12,
        fixed_action_space=True,
        action_ema_alpha=1.0,
        action_smoothness_coef=0.0,
        min_healthy_vel=0.10,
    )
    try:
        wrapper.reset(seed=42, options={"eval_mode": False})
        zero_act = np.zeros(12, dtype=np.float32)
        _, train_r, _, _, train_info = wrapper.step(zero_act)
        raw_r = float(train_info["brl_metrics"]["raw_episode_return"])
        survive_r = float(train_info.get("reward_survive", 0.0))
        x_vel = float(train_info["brl_metrics"]["x_velocity"])
        assert survive_r > 0.0
        assert x_vel < 0.10
        expected_gate = float(np.clip(x_vel / 0.10, 0.0, 1.0))
        assert train_r == pytest.approx(raw_r - survive_r * (1.0 - expected_gate), abs=1e-5)

        wrapper.reset(seed=42, options={"eval_mode": True})
        _, eval_r, _, _, eval_info = wrapper.step(zero_act)
        assert eval_r == pytest.approx(float(eval_info["brl_metrics"]["raw_episode_return"]), abs=1e-6)
    finally:
        wrapper.close()


def test_stationary_penalty_smoothed_gate_and_mcts_gradients() -> None:
    """Stationary ant gets net-negative shaped reward (fed to MCTS); eval stays raw; gradients stay finite."""
    import torch
    from config import LAMCTSConfig
    from la_mcts.agent import LatentActionMCTSAgent

    wrapper = MorphologicalAntBRLWrapper(
        max_action_capacity=12,
        fixed_action_space=True,
        action_ema_alpha=1.0,
        action_smoothness_coef=0.0,
        min_healthy_vel=0.10,
        stationary_penalty_coef=0.50,
        stationary_vel_window=20,
    )
    try:
        zero_act = np.zeros(12, dtype=np.float32)
        wrapper.reset(seed=42, options={"eval_mode": False})
        agent_sum, raw_sum = 0.0, 0.0
        infos = []
        for _ in range(300):  # beyond the ~100-step post-reset settling rock
            _, r, term, trunc, info = wrapper.step(zero_act)
            agent_sum += float(r)
            raw_sum += float(info["raw_env_reward"])
            infos.append(info)
            if term or trunc:
                break
        # Standing still: raw Ant-v5 reward is positive, shaped agent reward is net negative
        assert raw_sum > 0.0
        assert agent_sum < 0.0
        last = infos[-1]
        assert last["stationary_penalty"] > 0.0
        assert len(wrapper._recent_step_vels) == 20
        assert last["smooth_x_vel"] == pytest.approx(float(np.mean(list(wrapper._recent_step_vels))), abs=1e-9)

        # Single-step jitter cannot bypass the smoothed gate: one big positive spike in a stationary window
        wrapper._recent_step_vels.clear()
        for v in [0.0] * 19:
            wrapper._recent_step_vels.append(v)
        wrapper._recent_step_vels.append(1.0)  # instantaneous spike
        smooth = float(np.mean(list(wrapper._recent_step_vels)))
        assert smooth == pytest.approx(0.05, abs=1e-9)
        assert float(np.clip(smooth / 0.10, 0.0, 1.0)) < 1.0

        # Eval mode keeps the raw Ant-v5 reward (no healthy/stationary shaping)
        wrapper.reset(seed=42, options={"eval_mode": True})
        assert len(wrapper._recent_step_vels) == 0
        _, eval_r, _, _, eval_info = wrapper.step(zero_act)
        assert eval_info["stationary_penalty"] == 0.0
        assert eval_r == pytest.approx(float(eval_info["raw_env_reward"]), abs=1e-6)
    finally:
        wrapper.close()

    # Negative stationary rewards flow into MCTS training without NaNs
    cfg = LAMCTSConfig(batch_size=4, n_sim=4, k_act=4, unroll_steps=2, td_steps=2)
    agent = LatentActionMCTSAgent(config=cfg, device="cpu")
    obs_dim = cfg.obs_dim
    obs = np.zeros(obs_dim, dtype=np.float32)
    for _ in range(3):
        for t in range(12):
            act = np.zeros(cfg.max_action_dim, dtype=np.float32)
            nxt = obs + 0.01
            agent.observe_transition(obs, act, -0.5, nxt, False, t == 11, {})
            obs = nxt
    metrics = agent.train_step()
    if metrics:
        assert all(np.isfinite(float(v)) for v in metrics.values() if isinstance(v, (int, float)))
    for p in agent.parameters() if hasattr(agent, "parameters") else []:
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_training_shaping_preserves_standard_benchmark_eval() -> None:
    """Verifies forward_reward_weight / ctrl_cost_weight shape training reward only; eval/raw stays standard Ant-v5."""
    wrapper = MorphologicalAntBRLWrapper(
        max_action_capacity=12,
        fixed_action_space=True,
        action_ema_alpha=1.0,
        action_smoothness_coef=0.0,
        min_healthy_vel=0.0,
        stationary_penalty_coef=0.0,
        forward_reward_weight=2.5,
        ctrl_cost_weight=0.15,
        forward_return_ref=5000.0,
    )
    try:
        assert wrapper.get_current_forward_reward_weight() == pytest.approx(2.5, abs=1e-6)
        assert wrapper.get_current_ctrl_cost_weight() == pytest.approx(0.15, abs=1e-6)
        wrapper.current_return = 2500.0
        assert wrapper.get_current_forward_reward_weight() == pytest.approx(1.75, abs=1e-6)
        assert wrapper.get_current_ctrl_cost_weight() == pytest.approx(0.325, abs=1e-6)
        wrapper.current_return = 5000.0
        assert wrapper.get_current_forward_reward_weight() == pytest.approx(1.0, abs=1e-6)
        assert wrapper.get_current_ctrl_cost_weight() == pytest.approx(0.5, abs=1e-6)
        wrapper.current_return = 0.0

        act = np.full(12, 0.5, dtype=np.float32)
        wrapper.reset(seed=42, options={"eval_mode": False})
        _, train_r, _, _, train_info = wrapper.step(act)
        raw_r = float(train_info["raw_env_reward"])
        r_fwd = float(train_info["reward_forward"])
        r_ctrl = float(train_info["reward_ctrl"])
        expected_train = raw_r + (2.5 - 1.0) * r_fwd + (1.0 - 0.15 / 0.5) * (-r_ctrl)
        assert train_r == pytest.approx(expected_train, abs=1e-5)
        assert float(train_info["ctrl_cost_weight"]) == pytest.approx(0.15, abs=1e-6)

        # Mid-curriculum blending in training mode moves both weights halfway toward benchmark
        wrapper.target_return = 2500.0
        wrapper.current_return = 2500.0
        _, mid_r, _, _, mid_info = wrapper.step(act)
        mid_raw_r = float(mid_info["raw_env_reward"])
        mid_fwd = float(mid_info["reward_forward"])
        mid_ctrl = float(mid_info["reward_ctrl"])
        expected_mid = mid_raw_r + (1.75 - 1.0) * mid_fwd + (1.0 - 0.325 / 0.5) * (-mid_ctrl)
        assert mid_r == pytest.approx(expected_mid, abs=1e-5)
        assert float(mid_info["ctrl_cost_weight"]) == pytest.approx(0.325, abs=1e-6)
        wrapper.target_return = 0.0
        wrapper.current_return = 0.0

        # Standard Ant-v5 control cost for 8 active dims at 0.5 is -0.5 * (8 * 0.25) = -1.0
        assert r_ctrl == pytest.approx(-1.0, abs=1e-5)

        wrapper.reset(seed=42, options={"eval_mode": True})
        _, eval_r, _, _, eval_info = wrapper.step(act)
        assert eval_r == pytest.approx(float(eval_info["raw_env_reward"]), abs=1e-6)
        assert float(eval_info["reward_ctrl"]) == pytest.approx(-1.0, abs=1e-5)
        assert float(eval_info["ctrl_cost_weight"]) == pytest.approx(0.5, abs=1e-6)
    finally:
        wrapper.close()


def test_pure_velocity_reward_mode_non_negative_and_blends_1000_to_3000() -> None:
    """Verifies pure_velocity_reward_mode gives exact signed distance-scaled reward w_fwd * v_x up to 1000 raw return and blends linearly to raw_env_reward at 3000."""
    wrapper = MorphologicalAntBRLWrapper(
        fixed_action_space=True,
        action_ema_alpha=1.0,
        action_smoothness_coef=0.5,
        min_healthy_vel=0.5,
        stationary_penalty_coef=1.0,
        forward_reward_weight=3.0,
        ctrl_cost_weight=0.5,
        pure_velocity_reward_mode=True,
        pure_vel_min_threshold=0.0,
        pure_vel_start_return_ref=1000.0,
        pure_vel_end_return_ref=3000.0,
    )
    try:
        wrapper.reset(seed=42, options={"eval_mode": False})
        full_act = np.ones(12, dtype=np.float32)
        dt = float(wrapper.mj_model.opt.timestep) * int(getattr(wrapper.unwrapped, "frame_skip", 5))
        dist_scale = 3.0 / dt  # 60.0 reward per meter of displacement

        # 1) At 0 and 1000 raw return: blend == 0.0; reward is strictly 3.0 * v_x == (3.0 / dt) * delta_x
        for ret in (0.0, 1000.0):
            wrapper.reset(seed=42, options={"eval_mode": False})
            wrapper.target_return = ret
            wrapper.current_return = ret
            assert wrapper.get_current_pure_vel_raw_blend() == pytest.approx(0.0, abs=1e-6)

            # Negative x-velocity gives negative reward proportional to backward displacement
            wrapper.mj_data.qvel[:] = 0.0
            wrapper.mj_data.qvel[0] = -2.0
            prev_x = float(wrapper.mj_data.qpos[0])
            _, r_neg, _, _, info_neg = wrapper.step(full_act)
            delta_x_neg = float(wrapper.mj_data.qpos[0]) - prev_x
            assert delta_x_neg < 0.0
            assert float(info_neg["pure_vel_raw_blend"]) == pytest.approx(0.0, abs=1e-6)
            assert float(info_neg["pure_vel_reward"]) == pytest.approx(dist_scale * delta_x_neg, abs=1e-6)
            assert r_neg == pytest.approx(dist_scale * delta_x_neg, abs=1e-6)

            # Positive x-velocity gives positive reward proportional to forward displacement
            wrapper.mj_data.qvel[:] = 0.0
            wrapper.mj_data.qvel[0] = 2.0
            prev_x = float(wrapper.mj_data.qpos[0])
            _, r_pos, _, _, info_pos = wrapper.step(full_act)
            delta_x_pos = float(wrapper.mj_data.qpos[0]) - prev_x
            assert delta_x_pos > 0.0
            expected_pure = dist_scale * delta_x_pos
            assert float(info_pos["pure_vel_reward"]) == pytest.approx(expected_pure, abs=1e-6)
            assert r_pos == pytest.approx(expected_pure, abs=1e-6)

            # Cumulative episode agent return is an exact scale of completed total_distance:
            # AgRet == (forward_reward_weight / dt) * total_distance
            tot_dist = float(info_pos["brl_metrics"]["total_distance"])
            ag_ret = float(info_pos["brl_metrics"]["agent_episode_return"])
            assert ag_ret == pytest.approx(dist_scale * tot_dist, abs=1e-6)

        # 2) Back-and-forth oscillation yields AgRet == dist_scale * net total_distance,
        #    and synthetic +5m / -10m displacements yield +5*x / -10*x symmetrically
        wrapper.reset(seed=42, options={"eval_mode": False})
        wrapper.target_return = 0.0
        wrapper.current_return = 0.0
        for qv in (2.0, -2.0, 1.5, -1.5):
            wrapper.mj_data.qvel[:] = 0.0
            wrapper.mj_data.qvel[0] = qv
            _, _, _, _, info_osc = wrapper.step(np.zeros(12, dtype=np.float32))
        tot_dist_osc = float(info_osc["brl_metrics"]["total_distance"])
        ag_ret_osc = float(info_osc["brl_metrics"]["agent_episode_return"])
        assert ag_ret_osc == pytest.approx(dist_scale * tot_dist_osc, abs=1e-4)

        # 3) At 2000 raw return (midpoint between 1000 and 3000): blend == 0.5
        wrapper.target_return = 2000.0
        wrapper.current_return = 2000.0
        assert wrapper.get_current_pure_vel_raw_blend() == pytest.approx(0.5, abs=1e-6)
        wrapper.mj_data.qvel[:] = 0.0
        wrapper.mj_data.qvel[0] = 1.5
        _, mid_r, _, _, mid_info = wrapper.step(full_act)
        assert float(mid_info["pure_vel_raw_blend"]) == pytest.approx(0.5, abs=1e-6)
        expected_mid = 0.5 * float(mid_info["pure_vel_reward"]) + 0.5 * float(mid_info["raw_env_reward"])
        assert mid_r == pytest.approx(expected_mid, abs=1e-5)

        # 4) At 3000+ raw return: blend == 1.0 -> 100% raw_env_reward
        for ret in (3000.0, 4000.0):
            wrapper.target_return = ret
            wrapper.current_return = ret
            assert wrapper.get_current_pure_vel_raw_blend() == pytest.approx(1.0, abs=1e-6)
            _, end_r, _, _, end_info = wrapper.step(full_act)
            assert float(end_info["pure_vel_raw_blend"]) == pytest.approx(1.0, abs=1e-6)
            assert end_r == pytest.approx(float(end_info["raw_env_reward"]), abs=1e-5)

        # 5) Eval mode returns raw_env_reward from step(), while still populating info["pure_vel_reward"] for video HUD
        wrapper.target_return = 0.0
        wrapper.current_return = 0.0
        wrapper.reset(seed=42, options={"eval_mode": True})
        wrapper.mj_data.qvel[:] = 0.0
        wrapper.mj_data.qvel[0] = 1.5
        _, eval_r, _, _, eval_info = wrapper.step(full_act)
        assert eval_r == pytest.approx(float(eval_info["raw_env_reward"]), abs=1e-5)
        assert float(eval_info["pure_vel_reward"]) == pytest.approx(
            dist_scale * float(eval_info["brl_metrics"]["total_distance"]), abs=1e-6
        )
    finally:
        wrapper.close()


def test_pure_raw_reward_mode_takes_raw_reward_from_beginning() -> None:
    """Verifies pure_raw_reward_mode=True (with pure_velocity_reward_mode=False) uses 100% raw_env_reward right from episode 1."""
    from config import config_from_dict

    # Verify YAML/config alias support for both pure_raw_reward_mode and pure_raw_reward / pure_velocity_mode
    cfg_alias = config_from_dict(
        {"ant_morph": {"pure_velocity_mode": False, "pure_raw_reward": True}}
    )
    assert cfg_alias.ant_morph.pure_velocity_reward_mode is False
    assert cfg_alias.ant_morph.pure_raw_reward_mode is True
    assert cfg_alias.ant_morph.pure_raw_reward is True

    wrapper = MorphologicalAntBRLWrapper(
        fixed_action_space=True,
        action_ema_alpha=1.0,
        action_smoothness_coef=0.5,
        min_healthy_vel=0.5,
        stationary_penalty_coef=1.0,
        forward_reward_weight=4.0,
        ctrl_cost_weight=0.2,
        pure_velocity_reward_mode=False,
        pure_raw_reward_mode=True,
    )
    try:
        wrapper.reset(seed=42, options={"eval_mode": False})
        wrapper.target_return = 0.0
        wrapper.current_return = 0.0

        for step_idx in range(5):
            act = np.full(12, 0.5 if step_idx % 2 == 0 else -0.5, dtype=np.float32)
            _, rew, term, _, info = wrapper.step(act)
            assert not term
            assert info["pure_raw_reward_mode"] is True
            assert float(info["reward_blend_alpha"]) == pytest.approx(1.0, abs=1e-6)
            assert float(info["pure_vel_raw_blend"]) == pytest.approx(1.0, abs=1e-6)
            assert float(info["forward_reward_weight"]) == pytest.approx(1.0, abs=1e-6)
            assert float(info["ctrl_cost_weight"]) == pytest.approx(0.5, abs=1e-6)
            assert rew == pytest.approx(float(info["raw_env_reward"]), abs=1e-6)
            assert float(info["agent_reward"]) == pytest.approx(
                float(info["raw_env_reward"]), abs=1e-6
            )

        brl_m = info["brl_metrics"]
        assert float(brl_m["agent_episode_return"]) == pytest.approx(
            float(brl_m["raw_episode_return"]), abs=1e-5
        )

        # Disabling pure_raw_reward_mode falls back to the shaped reward curriculum
        wrapper.pure_raw_reward_mode = False
        _, rew_shaped, _, _, info_shaped = wrapper.step(np.ones(12, dtype=np.float32))
        assert info_shaped["pure_raw_reward_mode"] is False
        assert float(info_shaped["forward_reward_weight"]) == pytest.approx(4.0, abs=1e-6)
        assert abs(rew_shaped - float(info_shaped["raw_env_reward"])) > 1e-3
    finally:
        wrapper.close()


def test_random_training_leg_count_sector_angles_and_spawn_yaw() -> None:
    """Verifies random 3-5 leg count, harsh-style angular sector placement, and 0-360 deg spawn yaw on training reset."""
    import math
    import mujoco

    wrapper = MorphologicalAntBRLWrapper(
        max_action_capacity=12,
        fixed_action_space=True,
        random_leg_count=True,
        train_num_legs_min=3,
        train_num_legs_max=5,
        random_leg_angles=True,
        leg_sector_margin=0.08,
        random_spawn_yaw=True,
    )
    try:
        observed_leg_counts = set()
        observed_yaws = []
        wrapper._rng = np.random.default_rng(12345)

        for ep in range(30):
            obs, info = wrapper.reset(options={"eval_mode": False})
            assert obs.shape == (27,)
            assert np.all(np.isfinite(obs))

            n_legs = int(info["num_legs"])
            assert 3 <= n_legs <= 5
            observed_leg_counts.add(n_legs)

            # Verify morphology mask matches 2 * n_legs active joints
            mask = info["morphology_mask"]
            assert np.all(mask[: 2 * n_legs] == 1.0)
            assert np.all(mask[2 * n_legs :] == 0.0)
            assert info["limb_kinematics"].shape == (n_legs, 27)
            assert np.min(info["limb_kinematics"][:, 19]) == pytest.approx(0.0, abs=1e-6)

            # Verify each leg angle belongs to a distinct sector of width 2*pi / n_legs
            leg_angles = info["leg_angles"]
            assert leg_angles is not None and len(leg_angles) == n_legs
            sector_width = (2.0 * math.pi) / float(n_legs)
            margin = 0.08 * sector_width
            assigned_sectors = set()
            for angle in leg_angles:
                sec_idx = int(math.floor(angle / sector_width))
                assert 0 <= sec_idx < n_legs
                assigned_sectors.add(sec_idx)
                low = sec_idx * sector_width + margin - 1e-6
                high = (sec_idx + 1) * sector_width - margin + 1e-6
                assert low <= angle <= high, (
                    f"Leg angle {angle} outside sector {sec_idx} bounds [{low}, {high}]"
                )
            assert len(assigned_sectors) == n_legs

            # Verify random spawn yaw in [0, 2*pi) rotates torso quaternion & world orientation
            spawn_yaw = float(info["spawn_yaw"])
            assert 0.0 <= spawn_yaw < 2.0 * math.pi
            observed_yaws.append(spawn_yaw)
            q_norm = float(np.linalg.norm(wrapper.mj_data.qpos[3:7]))
            assert q_norm == pytest.approx(1.0, abs=1e-4)

        assert observed_leg_counts == {3, 4, 5}, f"Expected all leg counts {{3, 4, 5}}, got {observed_leg_counts}"
        assert max(observed_yaws) - min(observed_yaws) > 1.5, "Spawn yaw did not vary across [0, 2*pi)"

        # Verify explicit spawn_yaw rotates torso X-axis in world frame as expected (e.g. 90 deg and 180 deg)
        for target_yaw in (0.5 * math.pi, math.pi, 1.5 * math.pi):
            wrapper.reset(seed=99, options={"eval_mode": True, "spawn_yaw": target_yaw})
            torso_id = mujoco.mj_name2id(wrapper.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso")
            xmat = wrapper.mj_data.xmat[torso_id].reshape(3, 3)
            actual_yaw = math.atan2(float(xmat[1, 0]), float(xmat[0, 0])) % (2.0 * math.pi)
            assert actual_yaw == pytest.approx(target_yaw, abs=0.08)

        # Verify eval_mode=True defaults to canonical 4 legs, no random angles, and 0 spawn yaw
        _, eval_info = wrapper.reset(seed=42, options={"eval_mode": True})
        assert eval_info["num_legs"] == 4
        assert eval_info["leg_angles"] is None
        assert eval_info["spawn_yaw"] == pytest.approx(0.0, abs=1e-9)
    finally:
        wrapper.close()


def test_upside_down_time_limit_and_penalty() -> None:
    """Verifies training-only upside_down_time_limit termination and identical crash/flip penalty deduction in pure-velocity and normal modes."""
    import mujoco

    wrapper = MorphologicalAntBRLWrapper(
        max_action_capacity=12,
        fixed_action_space=True,
        upside_down_time_limit=0.10,  # 2 steps at dt=0.05s
        upside_down_penalty=50.0,
        pure_velocity_reward_mode=True,
        random_leg_count=False,
        random_leg_angles=False,
        random_spawn_yaw=False,
    )
    try:
        # 1. Training mode (eval_mode=False): flip torso upside down (180 deg around X-axis -> quat = [0, 1, 0, 0])
        wrapper.reset(seed=42, options={"eval_mode": False})
        wrapper.mj_data.qpos[2] = 0.55
        wrapper.mj_data.qpos[3:7] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        wrapper.mj_data.qvel[:] = 0.0
        mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)

        zero_act = np.zeros(12, dtype=np.float32)
        _, rew1, term1, _, info1 = wrapper.step(zero_act)
        assert info1["upside_down_time"] == pytest.approx(0.05, abs=1e-5)
        assert not info1["upside_down_terminated"]
        assert not term1

        # Keep inverted for step 2 -> upside_down_time reaches 0.10 >= upside_down_time_limit
        wrapper.mj_data.qpos[2] = 0.55
        wrapper.mj_data.qpos[3:7] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        wrapper.mj_data.qvel[:] = 0.0
        mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)

        _, rew2, term2, _, info2 = wrapper.step(zero_act)
        assert info2["upside_down_time"] == pytest.approx(0.10, abs=1e-5)
        assert info2["upside_down_terminated"] is True
        assert info2["brl_metrics"]["upside_down_terminated"] is True
        assert term2 is True
        assert rew2 == pytest.approx(info2["pure_vel_reward"] - 50.0, abs=1e-5)
        assert info2["agent_reward"] == pytest.approx(rew2, abs=1e-5)

        # 2. Environment crash (terminated=True from Ant-v5 healthy_z_range) in pure_velocity_reward_mode=True
        wrapper.reset(seed=42, options={"eval_mode": False})
        wrapper.mj_data.qpos[2] = 2.0  # above healthy_z_range[1] -> env crash
        wrapper.mj_data.qvel[:] = 0.0
        mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)
        _, rew_crash_pv, term_crash_pv, _, info_crash_pv = wrapper.step(zero_act)
        assert term_crash_pv is True
        assert info_crash_pv["upside_down_terminated"] is False
        assert rew_crash_pv == pytest.approx(info_crash_pv["pure_vel_reward"] - 50.0, abs=1e-5)
        assert info_crash_pv["agent_reward"] == pytest.approx(rew_crash_pv, abs=1e-5)

        # 3. Environment crash (terminated=True from Ant-v5) in normal mode (pure_velocity_reward_mode=False)
        wrapper.pure_velocity_reward_mode = False
        wrapper.reset(seed=42, options={"eval_mode": False})
        wrapper.mj_data.qpos[2] = 2.0  # above healthy_z_range[1] -> env crash
        wrapper.mj_data.qvel[:] = 0.0
        mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)
        _, rew_crash_norm, term_crash_norm, _, info_crash_norm = wrapper.step(zero_act)
        assert term_crash_norm is True
        assert info_crash_norm["upside_down_terminated"] is False
        assert rew_crash_norm == pytest.approx(info_crash_norm["raw_env_reward"] - 50.0, abs=1e-5)
        assert info_crash_norm["agent_reward"] == pytest.approx(rew_crash_norm, abs=1e-5)
        wrapper.pure_velocity_reward_mode = True

        # 4. Eval mode (eval_mode=True): neither inverted state nor env crash subtracts training penalty
        wrapper.reset(seed=42, options={"eval_mode": True})
        for _ in range(3):
            wrapper.mj_data.qpos[2] = 0.55
            wrapper.mj_data.qpos[3:7] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
            wrapper.mj_data.qvel[:] = 0.0
            mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)
            _, rew_eval, term_eval, _, info_eval = wrapper.step(zero_act)
            assert info_eval["upside_down_terminated"] is False
            assert rew_eval == pytest.approx(info_eval["raw_env_reward"], abs=1e-5)
    finally:
        wrapper.close()


def test_current_geometry_19d_limb_kinematics() -> None:
    """Verifies all 19D current-geometry limb kinematics: torso-relative anchor signs, limb/ankle torso & world angles, lengths, world horizontal position, and command angles."""
    import math
    import mujoco

    wrapper = MorphologicalAntBRLWrapper(
        env_id="Ant-v5",
        use_contact_forces=False,
        random_leg_count=False,
        random_leg_angles=False,
        random_spawn_yaw=False,
    )
    try:
        # 1. Exact cardinal legs at 0 deg (Front), 90 deg (Left in MuJoCo +Y -> -90 deg in Right+), 180 deg (Back), 270 deg (-Y -> +90 deg Right)
        wrapper._rebuild_xml_model(
            np.zeros(18, dtype=np.float64),
            num_legs=4,
            leg_angles=[0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0],
        )
        wrapper.mj_data.qpos[:] = wrapper._init_qpos
        # Set hip = 0 deg, ankle = 90 deg (pointing straight vertical down relative to torso!)
        for i in range(4):
            wrapper.mj_data.qpos[7 + 2 * i] = 0.0
            wrapper.mj_data.qpos[7 + 2 * i + 1] = math.pi / 2.0
        mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)

        kin = wrapper.get_limb_kinematics()
        assert kin.shape == (4, 27)
        # All 4 legs pointing straight vertical down at equal length -> all ankle tips at equal height -> all 0.0
        assert np.allclose(kin[:, 19], 0.0, atol=1e-5)

        # Anchor positions (0..2): front (+x) > 0, back (-x) < 0; right (-y) > 0, left (+y) < 0
        assert kin[0, 0] > 0.20 and abs(kin[0, 1]) < 1e-5  # Leg 1: exact front
        assert abs(kin[1, 0]) < 1e-5 and kin[1, 1] < -0.20  # Leg 2: exact left (right_coord < 0)
        assert kin[2, 0] < -0.20 and abs(kin[2, 1]) < 1e-5  # Leg 3: exact back (fwd_coord < 0)
        assert abs(kin[3, 0]) < 1e-5 and kin[3, 1] > 0.20   # Leg 4: exact right (right_coord > 0)

        # 1st segment (limb) torso-relative yaw (col 3) & pitch (col 4):
        # 0 deg -> 0.0 (front), -90 deg -> -0.5 (left), +/-180 deg -> +/-1.0 (back), +90 deg -> +0.5 (right)
        assert kin[0, 3] == pytest.approx(0.0, abs=1e-4)
        assert kin[1, 3] == pytest.approx(-0.5, abs=1e-4)
        assert abs(kin[2, 3]) == pytest.approx(1.0, abs=1e-4)
        assert kin[3, 3] == pytest.approx(0.5, abs=1e-4)
        # Horizontal upper limbs have pitch == 0.0 (0 deg)
        assert np.allclose(kin[:, 4], 0.0, atol=1e-4)

        # 2nd segment (ankle) torso-relative pitch (col 6): pointing straight down = +90 deg -> +0.5
        assert np.allclose(kin[:, 6], 0.5, atol=1e-4)

        # Lengths (cols 11, 12): nominal limb_length = 0.2 * sqrt(2) = 0.2828427, ankle_length = 0.5656854
        assert np.allclose(kin[:, 11], 0.2 * math.sqrt(2.0), atol=1e-4)
        assert np.allclose(kin[:, 12], 0.4 * math.sqrt(2.0), atol=1e-4)

        # World-forward & torso-center horizontal limb positions (cols 13, 14):
        # Leg 1 (front): (+1, 0), Leg 2 (left): (0, -1), Leg 3 (back): (-1, 0), Leg 4 (right): (0, +1)
        assert kin[0, 13] == pytest.approx(1.0, abs=1e-4) and kin[0, 14] == pytest.approx(0.0, abs=1e-4)
        assert kin[1, 13] == pytest.approx(0.0, abs=1e-4) and kin[1, 14] == pytest.approx(-1.0, abs=1e-4)
        assert kin[2, 13] == pytest.approx(-1.0, abs=1e-4) and kin[2, 14] == pytest.approx(0.0, abs=1e-4)
        assert kin[3, 13] == pytest.approx(0.0, abs=1e-4) and kin[3, 14] == pytest.approx(1.0, abs=1e-4)

        # Rotate torso by +90 deg around world Z (torso now faces world Left/+Y, so Leg 4 [torso Right] points World Forward/+X!)
        wrapper.mj_data.qpos[3:7] = np.array(
            [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)], dtype=np.float64
        )
        mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)
        kin_rot = wrapper.get_limb_kinematics()
        # Torso-relative yaw of Leg 4 is still +0.5 (+90 deg right of torso),
        # but World-relative yaw (col 7) and World horizontal position (cols 13, 14) of Leg 4 is now 0.0 (World Forward, +1, 0)!
        assert kin_rot[3, 3] == pytest.approx(0.5, abs=1e-4)
        assert kin_rot[3, 7] == pytest.approx(0.0, abs=1e-4)
        assert kin_rot[3, 13] == pytest.approx(1.0, abs=1e-4)
        assert kin_rot[3, 14] == pytest.approx(0.0, abs=1e-4)

        # Bijective command angles (cols 15, 16) & range angles (cols 17, 18):
        # Set hip = +15 deg (midpoint 0 deg, range [-30, 30]) and ankle = 65 deg (midpoint 50 deg, range [30, 70])
        for i in range(4):
            wrapper.mj_data.qpos[7 + 2 * i] = math.radians(15.0)
            wrapper.mj_data.qpos[7 + 2 * i + 1] = math.radians(65.0)
        mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)
        kin_cmd = wrapper.get_limb_kinematics()
        assert np.allclose(kin_cmd[:, 15], 15.0 / 30.0, atol=1e-4)
        assert np.allclose(kin_cmd[:, 16], 15.0 / 20.0, atol=1e-4)
        assert np.allclose(kin_cmd[:, 17], 15.0 / 30.0, atol=1e-4)
        assert np.allclose(kin_cmd[:, 18], 15.0 / 20.0, atol=1e-4)

        # Column 19: vertical (+z) distance above lowest limb ankle tip normalized by standard Ant 2nd ankle length (0.4 * sqrt(2))
        wrapper.mj_data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        # Leg 1 horizontal (ankle = 0 rad -> tip_z = torso_z), Legs 2..4 straight down (ankle = pi/2 -> tip_z = torso_z - std_ankle_len)
        wrapper.mj_data.qpos[7] = 0.0
        wrapper.mj_data.qpos[8] = 0.0
        for i in range(1, 4):
            wrapper.mj_data.qpos[7 + 2 * i] = 0.0
            wrapper.mj_data.qpos[7 + 2 * i + 1] = math.pi / 2.0
        mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)
        kin_tip = wrapper.get_limb_kinematics()
        assert kin_tip[0, 19] == pytest.approx(1.0, abs=1e-4)
        assert np.allclose(kin_tip[1:, 19], 0.0, atol=1e-5)

        # Verify reference remains the FIXED standard Ant ankle length (0.4 * sqrt(2)) even when leg lengths are tweaked!
        tweak_scaled = np.zeros(18, dtype=np.float64)
        tweak_scaled[0] = 500.0  # s_front = 1.6 (front ankle length = 1.6 * std_ankle_len)
        tweak_scaled[1] = 500.0  # s_back = 0.675 (back ankle length = 0.675 * std_ankle_len)
        wrapper._rebuild_xml_model(tweak_scaled, num_legs=4)
        wrapper.mj_data.qpos[:] = wrapper._init_qpos
        # Put all 4 legs straight down (ankle = pi/2): front legs (1, 4) reach lower (-1.6 * std) than back legs (2, 3) (-0.675 * std)
        for i in range(4):
            wrapper.mj_data.qpos[7 + 2 * i] = 0.0
            wrapper.mj_data.qpos[7 + 2 * i + 1] = math.pi / 2.0
        mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)
        kin_scaled = wrapper.get_limb_kinematics()
        # Lowest tips (front legs 1 & 4) must be 0.0; back legs (2 & 3) sit (1.6 - 0.675) = 0.925 standard ankle lengths higher!
        assert kin_scaled[0, 19] == pytest.approx(0.0, abs=1e-5)
        assert kin_scaled[3, 19] == pytest.approx(0.0, abs=1e-5)
        assert kin_scaled[1, 19] == pytest.approx(1.6 - 0.675, abs=1e-4)
        assert kin_scaled[2, 19] == pytest.approx(1.6 - 0.675, abs=1e-4)
    finally:
        wrapper.close()


def test_limb_kinematics_27d_jacobians_velocities_and_contacts() -> None:
    """Verifies cols 20..26: joint velocities, ground contact flag, left/right hip forward Jacobian
    symmetry, front/back ankle propulsion Jacobian signs, and 180-deg yaw rotation invariance.
    """
    import math
    import mujoco

    wrapper = MorphologicalAntBRLWrapper(env_id="Ant-v5", use_contact_forces=False)
    try:
        wrapper.reset(seed=0)
        # Canonical 4-leg Ant: Leg 1 (+X,+Y FL), Leg 2 (-X,+Y BL), Leg 3 (-X,-Y BR), Leg 4 (+X,-Y FR)
        wrapper.mj_data.qpos[:] = wrapper._init_qpos
        wrapper.mj_data.qpos[2] = 2.0  # Lift high in the air -> no ground contacts
        wrapper.mj_data.qvel[:] = 0.0
        wrapper.mj_data.qvel[6] = 5.0    # Leg 1 hip +5 rad/s
        wrapper.mj_data.qvel[7] = -10.0  # Leg 1 ankle -10 rad/s
        mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)

        kin_air = wrapper.get_limb_kinematics()
        assert kin_air.shape == (4, 27)
        assert kin_air[0, 20] == pytest.approx(math.tanh(0.5), abs=1e-5)
        assert kin_air[0, 21] == pytest.approx(math.tanh(-1.0), abs=1e-5)
        assert np.allclose(kin_air[:, 22], 0.0)  # Airborne -> 0 contact

        # Left legs (0, 1) have hip_jac_fwd < 0 (+hip swings foot -X backward);
        # Right legs (2, 3) have hip_jac_fwd > 0 (+hip swings foot +X forward)!
        assert kin_air[0, 23] < -0.2 and kin_air[1, 23] < -0.2
        assert kin_air[2, 23] > 0.2 and kin_air[3, 23] > 0.2
        assert kin_air[0, 23] == pytest.approx(-kin_air[3, 23], abs=1e-4)

        # At q_ankle = 0 deg (horizontal capsule), +ankle moves tip purely vertically down (jac_fwd == 0, jac_up < 0)
        assert np.all(kin_air[:, 26] < -0.1)
        assert np.allclose(kin_air[:, 25], 0.0, atol=1e-5)

        # At physical standing midpoint q_ankle = 50 deg (in [30, 70] deg), +ankle pulls inward:
        # Front legs (0, 3) have ankle_jac_fwd < 0 (propels body +X); Back legs (1, 2) have ankle_jac_fwd > 0!
        for i in range(4):
            wrapper.mj_data.qpos[7 + 2 * i + 1] = math.radians(50.0)
        mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)
        kin_50 = wrapper.get_limb_kinematics()
        assert np.all(kin_50[:, 26] < -0.1)
        assert kin_50[0, 25] < -0.15 and kin_50[3, 25] < -0.15
        assert kin_50[1, 25] > 0.15 and kin_50[2, 25] > 0.15

        # Rotate torso by 180 deg yaw: Left/Right world-forward hip & ankle Jacobians flip sign automatically!
        wrapper.mj_data.qpos[3:7] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)
        kin_180 = wrapper.get_limb_kinematics()
        assert kin_180[0, 23] == pytest.approx(-kin_50[0, 23], abs=1e-4)
        assert kin_180[3, 23] == pytest.approx(-kin_50[3, 23], abs=1e-4)
        assert kin_180[0, 25] == pytest.approx(-kin_50[0, 25], abs=1e-4)

        # Lower torso so feet contact the floor -> foot_contact == 1.0
        wrapper.mj_data.qpos[:] = wrapper._init_qpos
        wrapper.mj_data.qpos[2] = 0.28
        for i in range(4):
            wrapper.mj_data.qpos[7 + 2 * i + 1] = math.radians(65.0)
        mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)
        kin_ground = wrapper.get_limb_kinematics()
        assert np.sum(kin_ground[:, 22]) >= 1.0
    finally:
        wrapper.close()


def test_non_mirrored_limb_local_left_hip_and_down_ankle_commands() -> None:
    """Verifies across 3/4/5/6 legs and custom leg angles that:
    1. +hip command (angle_norm=+1) turns EVERY leg (left and right sides alike, non-mirrored)
       to its own limb-local LEFT (top-down counter-clockwise looking outward from hip to foot).
    2. +ankle command (angle_norm=+1) turns EVERY leg's ankle DOWN (-z).
    """
    import math
    import mujoco
    import torch
    from la_mcts.gmm_heads import MorphologicalLimbHead

    def _foot_tip_world(model: mujoco.MjModel, data: mujoco.MjData, leg_idx_1based: int) -> np.ndarray:
        f_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"foot_{leg_idx_1based}")
        v_ankle = 2.0 * (data.xipos[f_id] - data.xpos[f_id])
        return (data.xpos[f_id] + v_ankle).copy()

    wrapper = MorphologicalAntBRLWrapper(env_id="Ant-v5", use_contact_forces=False)
    try:
        configs = [
            (3, None),
            (4, None),
            (5, None),
            (6, None),
            (4, (0.35, 1.95, 3.55, 5.15)),
        ]
        for num_legs, leg_angles in configs:
            _, info = wrapper.reset(
                seed=123,
                options={"num_legs": num_legs, "leg_angles": leg_angles, "spawn_yaw": 0.0},
            )
            j_ranges = torch.as_tensor(info["joint_ranges_rad"], dtype=torch.float32)
            assert j_ranges.shape == (num_legs, 2, 2)

            # Neutral pose: hip = 0 deg, ankle = 50 deg (midpoint of [30, 70] deg)
            base_qpos = wrapper._init_qpos.copy()
            base_qpos[:3] = [0.0, 0.0, 2.0]
            base_qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            for l_idx in range(num_legs):
                base_qpos[7 + 2 * l_idx] = 0.0
                base_qpos[7 + 2 * l_idx + 1] = math.radians(50.0)

            wrapper.mj_data.qpos[:] = base_qpos
            wrapper.mj_data.qvel[:] = 0.0
            mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)

            cur_angles = torch.zeros((num_legs, 2), dtype=torch.float32)
            cur_angles[:, 1] = math.radians(50.0)

            # Identical +1.0 "left" hip command & +1.0 "down" ankle command sent to ALL legs
            cmd_left_down = torch.ones((num_legs, 2), dtype=torch.float32)
            torques_pos = MorphologicalLimbHead.compute_motor_torques(
                angle_norm=cmd_left_down,
                torque_pos=torch.ones((num_legs, 2), dtype=torch.float32),
                stop_flags=torch.zeros((num_legs, 2), dtype=torch.float32),
                current_angles_rad=cur_angles,
                joint_ranges_rad=j_ranges,
            )
            # Identical positive command produces identical positive motor drive on every leg (no sign mirroring)
            assert torch.all(torques_pos > 0.5)
            assert torch.allclose(torques_pos[:, 0], torques_pos[0, 0].expand(num_legs), atol=1e-5)
            assert torch.allclose(torques_pos[:, 1], torques_pos[0, 1].expand(num_legs), atol=1e-5)

            for l_idx in range(num_legs):
                a_id = mujoco.mj_name2id(wrapper.mj_model, mujoco.mjtObj.mjOBJ_BODY, f"aux_{l_idx + 1}")
                hip_xy = wrapper.mj_data.xpos[a_id][:2].copy()
                tip_0 = _foot_tip_world(wrapper.mj_model, wrapper.mj_data, l_idx + 1)
                radial_xy = tip_0[:2] - hip_xy
                radial_norm = float(np.linalg.norm(radial_xy))
                assert radial_norm > 0.1
                u_out = radial_xy / radial_norm
                # Limb-local LEFT unit vector looking outward from hip -> foot: (-u_out_y, +u_out_x)
                u_limb_left = np.array([-u_out[1], u_out[0]], dtype=np.float64)

                # 1) Apply +hip delta driven by positive servo torque -> must move strictly limb-local LEFT
                wrapper.mj_data.qpos[:] = base_qpos
                wrapper.mj_data.qpos[7 + 2 * l_idx] += math.radians(5.0) * float(np.sign(torques_pos[l_idx, 0].item()))
                mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)
                tip_hip_left = _foot_tip_world(wrapper.mj_model, wrapper.mj_data, l_idx + 1)
                left_disp = float(np.dot((tip_hip_left[:2] - tip_0[:2]), u_limb_left))
                assert left_disp > 0.01, f"Leg {l_idx + 1} failed limb-local left displacement: {left_disp}"

                # 2) Apply +ankle delta driven by positive servo torque -> must move strictly DOWN (-z)
                wrapper.mj_data.qpos[:] = base_qpos
                wrapper.mj_data.qpos[7 + 2 * l_idx + 1] += math.radians(5.0) * float(np.sign(torques_pos[l_idx, 1].item()))
                mujoco.mj_forward(wrapper.mj_model, wrapper.mj_data)
                tip_ank_down = _foot_tip_world(wrapper.mj_model, wrapper.mj_data, l_idx + 1)
                dz = float(tip_ank_down[2] - tip_0[2])
                assert dz < -0.01, f"Leg {l_idx + 1} failed downward ankle displacement: {dz}"
    finally:
        wrapper.close()


def test_variable_leg_positions_shift_and_actor_18d_compatibility() -> None:
    """Verifies BRL variable leg position shifts (x: up/down, y: left/right), exact 1000-pt scaling,
    additive perception distortion composition, and that Actor perceived_tweak_vector stays 18D.
    """
    import math
    import mujoco
    from ant_morph_env.xml_gen import ProceduralAntXMLGenerator

    # 1. Disabled by default: identical XML, 18D tweak & perceived_tweak_vector, no shifts
    gen = ProceduralAntXMLGenerator()
    xml_nom = gen.generate_xml(num_legs=4)
    xml_zero_shifts = gen.generate_xml(num_legs=4, leg_pos_shifts_deg=[(0.0, 0.0)] * 4)
    assert xml_nom == xml_zero_shifts

    env_off = MorphologicalAntBRLWrapper(variable_leg_positions=False)
    try:
        _, info_off = env_off.reset(seed=7, options={"tweak_vector": np.full(20, 1000.0, dtype=np.float32)})
        assert info_off["tweak_vector"].shape == (18,)
        assert info_off["perceived_tweak_vector"].shape == (18,)
        assert info_off["leg_pos_shifts_deg"] is None
    finally:
        env_off.close()

    # 2. Enabled: exact 3D elevation (x) & azimuth (y) shifts + perception composition + 18D Actor context
    env_on = MorphologicalAntBRLWrapper(
        variable_leg_positions=True,
        leg_pos_max_shift_x_deg=2.0,
        leg_pos_max_shift_y_deg=2.0,
    )
    try:
        explicit_shifts = [(2.0, -2.0), (-2.0, 2.0), (1.5, 0.0), (0.0, -1.5)]
        tweak_20 = np.zeros(20, dtype=np.float32)
        tweak_20[12] = 400.0  # Perception distortion active on top of physical leg shifts
        tweak_20[13] = 400.0
        tweak_20[18] = 1000.0
        tweak_20[19] = 1000.0

        obs, info = env_on.reset(
            seed=11,
            options={"tweak_vector": tweak_20, "leg_pos_shifts_deg": explicit_shifts},
        )
        assert obs.shape == (27,)
        assert info["tweak_vector"].shape == (20,)
        assert info["perceived_tweak_vector"].shape == (18,)
        assert info["leg_pos_shifts_deg"] == tuple(explicit_shifts)
        assert not np.allclose(info["limb_kinematics"], info["true_limb_kinematics"], atol=1e-4)

        # Verify exact 3D elevation & azimuth of each leg's hip anchor (aux_i) in torso frame
        model = env_on.mj_model
        data = env_on.mj_data
        torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        torso_pos = data.xpos[torso_id]
        torso_mat = data.xmat[torso_id].reshape(3, 3)
        nom_azimuths_deg = [45.0, 135.0, -135.0, -45.0]

        for idx, (exp_x_deg, exp_y_deg) in enumerate(explicit_shifts):
            a_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"aux_{idx + 1}")
            rel = torso_mat.T @ (data.xpos[a_id] - torso_pos)
            elev_deg = math.degrees(math.atan2(float(rel[2]), math.hypot(float(rel[0]), float(rel[1]))))
            azim_deg = math.degrees(math.atan2(float(rel[1]), float(rel[0])))
            diff_azim = ((azim_deg - nom_azimuths_deg[idx] + 180.0) % 360.0) - 180.0
            assert elev_deg == pytest.approx(exp_x_deg, abs=1e-3), f"Leg {idx+1} elev mismatch"
            assert diff_azim == pytest.approx(exp_y_deg, abs=1e-3), f"Leg {idx+1} azim mismatch"

        # Verify true_limb_kinematics anchor_up reflects exact vertical tilt sign
        true_kin = info["true_limb_kinematics"]
        assert true_kin[0, 2] > 0.005  # +2.0 deg up -> +anchor_up
        assert true_kin[1, 2] < -0.005  # -2.0 deg down -> -anchor_up
        assert abs(true_kin[3, 2]) < 1e-4  # 0.0 deg -> 0 anchor_up

        # 3. Random sampling at w[18]=1000, w[19]=1000 bounded strictly within [-2.0, +2.0] deg
        tweak_max = np.zeros(20, dtype=np.float32)
        tweak_max[18] = 1000.0
        tweak_max[19] = 1000.0
        _, info_rand = env_on.reset(seed=99, options={"tweak_vector": tweak_max})
        shifts_rand = info_rand["leg_pos_shifts_deg"]
        assert shifts_rand is not None and len(shifts_rand) == 4
        for sx, sy in shifts_rand:
            assert -2.0 <= sx <= 2.0
            assert -2.0 <= sy <= 2.0
        assert len({round(sx, 6) for sx, _ in shifts_rand}) > 1

        # 4. Zero points (w[18]=0, w[19]=0) and eval_mode=True produce None (0 deg shift)
        _, info_zero = env_on.reset(seed=100, options={"tweak_vector": np.zeros(20, dtype=np.float32)})
        assert info_zero["leg_pos_shifts_deg"] is None

        _, info_eval = env_on.reset(
            seed=101, options={"tweak_vector": tweak_max, "eval_mode": True}
        )
        assert info_eval["leg_pos_shifts_deg"] is None
    finally:
        env_on.close()


def test_symmetric_benchmark_foot_friction() -> None:
    """All leg geoms use symmetric Ant-v5 benchmark friction (1.0, 0.5, 0.5)."""
    import mujoco
    from ant_morph_env.xml_gen import ProceduralAntXMLGenerator

    gen = ProceduralAntXMLGenerator()
    for n_legs in (4, 6):
        xml = gen.generate_xml(tweak_vector=np.zeros(12, dtype=np.float32), num_legs=n_legs)
        model = mujoco.MjModel.from_xml_string(xml)
        leg_geoms = []
        for g_id in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g_id) or ""
            if any(name.startswith(prefix) for prefix in ("aux_", "leg_", "ankle_")):
                leg_geoms.append((name, model.geom_friction[g_id].copy()))
        assert len(leg_geoms) == 3 * n_legs
        for name, fric in leg_geoms:
            np.testing.assert_allclose(
                fric,
                np.array([1.0, 0.5, 0.5], dtype=np.float64),
                atol=1e-6,
                err_msg=f"{n_legs}-leg geom {name} friction mismatch: {fric}",
            )





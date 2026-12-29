"""Comprehensive test suite for 3D Kinematic Anchor + Pointing Direction Morphological Limb Head."""

from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from ant_morph_env.wrapper import MorphologicalAntBRLWrapper
from config import LAMCTSConfig
from dog_morph_env.wrapper import MorphologicalDogBRLWrapper
from humanoid_morph_env.wrapper import MorphologicalHumanoidBRLWrapper
from la_mcts.agent import LatentActionMCTSAgent
from la_mcts.gmm_heads import MorphologicalLimbHead, MultiPeakGMMActorHead
from la_mcts.sampled_mcts import SampledContinuousMCTS


def test_harmonic_kinematic_embedding():
    """Verifies that encode_kinematics maps 27D (or legacy 5D/8D/11D/19D/20D) to 43D with harmonic continuity."""
    kin = torch.tensor([
        [0.2, -0.2, 0.0, -1.0, 0.0, -1.0, 0.5, -1.0, 0.0, -1.0, 0.5, 0.28, 0.56, 1.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.0, 0.1, -0.2, 1.0, -0.7, -0.7, -0.3, -0.7],
        [0.2, -0.2, 0.0,  1.0, 0.0,  1.0, 0.5,  1.0, 0.0,  1.0, 0.5, 0.28, 0.56, 1.0, 0.0, 0.1, 0.2, 0.3, 0.4, 1.0, 0.1, -0.2, 1.0, -0.7, -0.7, -0.3, -0.7],
    ], dtype=torch.float32)

    emb = MorphologicalLimbHead.encode_kinematics(kin)
    assert emb.shape == (2, 43)

    # Periodic continuity across -pi (-1.0) / +pi (+1.0) boundary for all yaw angles
    assert torch.allclose(emb[0, 4], emb[1, 4], atol=1e-5)   # cos(pi * limb_torso_yaw)
    assert torch.allclose(emb[0, 5], emb[1, 5], atol=1e-5)   # sin(pi * limb_torso_yaw)
    assert torch.allclose(emb[0, 10], emb[1, 10], atol=1e-5) # cos(pi * ankle_torso_yaw)
    assert torch.allclose(emb[0, 11], emb[1, 11], atol=1e-5) # sin(pi * ankle_torso_yaw)
    assert torch.allclose(emb[0, 16], emb[1, 16], atol=1e-5) # cos(pi * limb_world_yaw)
    assert torch.allclose(emb[0, 17], emb[1, 17], atol=1e-5) # sin(pi * limb_world_yaw)
    assert torch.allclose(emb[0, 22], emb[1, 22], atol=1e-5) # cos(pi * ankle_world_yaw)
    assert torch.allclose(emb[0, 23], emb[1, 23], atol=1e-5) # sin(pi * ankle_world_yaw)
    # Tail 16D features preserved at indices 27..43
    assert torch.allclose(emb[:, 27:], kin[:, 11:27], atol=1e-6)

    # Legacy 5D, 8D, 11D, 19D, and 20D input backward compatibility
    for legacy_d in (5, 8, 11, 19, 20):
        emb_legacy = MorphologicalLimbHead.encode_kinematics(kin[:, :legacy_d])
        assert emb_legacy.shape == (2, 43)


def test_torso_leg_xyz_angle_diff_in_transformer_embedding():
    """Verifies X, Y, Z torso-to-leg angle difference math and its effect on Transformer leg embeddings."""
    import math
    from brl_core.perception import compute_torso_leg_angle_diff

    eye = np.eye(3, dtype=np.float64)
    assert compute_torso_leg_angle_diff(eye, eye) == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)

    # 90 deg rotation around Z axis
    rz90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dx, dy, dz = compute_torso_leg_angle_diff(rz90, eye)
    assert dx == pytest.approx(0.0, abs=1e-6)
    assert dy == pytest.approx(0.0, abs=1e-6)
    assert dz == pytest.approx(0.5, abs=1e-6)

    # 45 deg rotation around X axis
    a = math.pi / 4.0
    rx45 = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]], dtype=np.float64)
    dx, dy, dz = compute_torso_leg_angle_diff(rx45, eye)
    assert dx == pytest.approx(0.25, abs=1e-6)
    assert dy == pytest.approx(0.0, abs=1e-6)
    assert dz == pytest.approx(0.0, abs=1e-6)

    # 60 deg rotation around Y axis
    b = math.pi / 3.0
    ry60 = np.array([[math.cos(b), 0.0, math.sin(b)], [0.0, 1.0, 0.0], [-math.sin(b), 0.0, math.cos(b)]], dtype=np.float64)
    dx, dy, dz = compute_torso_leg_angle_diff(ry60, eye)
    assert dx == pytest.approx(0.0, abs=1e-6)
    assert dy == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert dz == pytest.approx(0.0, abs=1e-6)

    # Transformer leg head output must respond to diff_rx, diff_ry, diff_rz and world_rx, world_ry, world_rz
    head = MorphologicalLimbHead(latent_dim=64, num_peaks=3, max_joints_per_limb=2, hidden_dim=32)
    z_t = torch.randn(2, 64)
    kin_a = torch.zeros(4, 11)
    kin_b = kin_a.clone()
    kin_b[:, 5:8] = torch.tensor([[0.25, -0.3, 0.5]] * 4)
    kin_c = kin_a.clone()
    kin_c[:, 8:11] = torch.tensor([[-0.4, 0.2, 0.6]] * 4)
    w_a, mu_a, _, _ = head.forward_all_limbs(z_t, kin_a, return_weights=True)
    w_b, mu_b, _, _ = head.forward_all_limbs(z_t, kin_b, return_weights=True)
    w_c, mu_c, _, _ = head.forward_all_limbs(z_t, kin_c, return_weights=True)
    assert not torch.allclose(mu_a, mu_b)
    assert not torch.allclose(w_a, w_b)
    assert not torch.allclose(mu_a, mu_c)
    assert not torch.allclose(w_a, w_c)


def test_limb_head_single_limb_query():
    """Verifies single limb query returns valid mu and log_std parameters."""
    head = MorphologicalLimbHead(latent_dim=256, num_peaks=5, max_joints_per_limb=4, hidden_dim=128)
    z_t = torch.randn(256)

    # Query 2 joints (e.g. Ant leg)
    mu_ant, log_std_ant = head.forward_single_limb(
        z_t, anchor=(0.2, 0.2, 0.0), yaw=0.125, pitch=0.5, num_joints=2
    )
    assert mu_ant.shape == (5, 2)
    assert log_std_ant.shape == (5, 2)

    # Query 3 joints (e.g. Dog leg)
    mu_dog, log_std_dog = head.forward_single_limb(
        z_t, anchor=(0.188, -0.08, 0.0), yaw=0.875, pitch=0.25, num_joints=3
    )
    assert mu_dog.shape == (5, 3)
    assert log_std_dog.shape == (5, 3)


def test_pitch_and_z_distinguishes_arm_from_leg():
    """Verifies that Humanoid pelvis anchor (z=-0.46, pitch=0.0) vs shoulder anchor (z=+0.06, pitch=0.31) produce distinct outputs."""
    head = MorphologicalLimbHead(latent_dim=256, num_peaks=5, max_joints_per_limb=4, hidden_dim=128)
    z_t = torch.randn(256)

    # Leg query (pelvis socket, downward)
    mu_leg, _ = head.forward_single_limb(
        z_t, anchor=(-0.016, 0.106, -0.464), yaw=0.15, pitch=0.0, num_joints=3
    )
    # Arm query (shoulder socket, outward/upward)
    mu_arm, _ = head.forward_single_limb(
        z_t, anchor=(-0.002, 0.169, 0.063), yaw=0.63, pitch=0.31, num_joints=3
    )

    diff = torch.norm(mu_leg - mu_arm).item()
    assert diff > 1e-4, f"Limb head failed to distinguish arm from leg: diff={diff}"


def test_anchor_xy_distinguishes_dog_front_from_rear():
    """Verifies Dog front hip (+x) vs rear hip (-x) produces distinct specialized movements."""
    head = MorphologicalLimbHead(latent_dim=256, num_peaks=5, max_joints_per_limb=3, hidden_dim=128)
    z_t = torch.randn(256)

    mu_front, _ = head.forward_single_limb(
        z_t, anchor=(0.188, 0.08, 0.0), yaw=0.125, pitch=0.25, num_joints=3
    )
    mu_rear, _ = head.forward_single_limb(
        z_t, anchor=(-0.188, 0.08, 0.0), yaw=0.375, pitch=0.25, num_joints=3
    )

    diff = torch.norm(mu_front - mu_rear).item()
    assert diff > 1e-4, f"Limb head failed to distinguish front from rear: diff={diff}"


def test_parameter_sharing_across_all_limbs():
    """Verifies that all limbs share identical Transformer Encoder-Decoder weights in MorphologicalLimbHead."""
    head = MorphologicalLimbHead(latent_dim=256, num_peaks=5, max_joints_per_limb=4, hidden_dim=128)
    num_params = sum(p.numel() for p in head.parameters())
    assert num_params < 600000, f"Too many parameters for shared Transformer limb head: {num_params}"

    # Parameter count is strictly invariant to number of queried limbs (4 vs 6)
    z_t = torch.randn(2, 256)
    kin_4 = torch.randn(2, 4, 5)
    kin_6 = torch.randn(2, 6, 5)
    mu_4, _ = head.forward_all_limbs(z_t, kin_4)
    mu_6, _ = head.forward_all_limbs(z_t, kin_6)
    assert mu_4.shape == (2, 5, 16)
    assert mu_6.shape == (2, 5, 24)


def test_inter_limb_coordination_attention():
    """Verifies that changing another limb's position/angle alters a limb's output via Transformer attention."""
    head = MorphologicalLimbHead(latent_dim=256, num_peaks=5, max_joints_per_limb=2, hidden_dim=128)
    head.eval()
    z_t = torch.randn(1, 256)

    kin_a = torch.tensor([[
        [ 0.2,  0.2, 0.0, 0.125, 0.50],
        [-0.2,  0.2, 0.0, 0.875, 0.50],
        [-0.2, -0.2, 0.0, 0.375, 0.50],
        [ 0.2, -0.2, 0.0, 0.625, 0.50],
    ]], dtype=torch.float32)

    kin_b = kin_a.clone()
    # Perturb limb 2 (index 1) significantly
    kin_b[0, 1] = torch.tensor([-0.2, 0.2, 0.0, 0.25, 0.90])

    with torch.no_grad():
        mu_a, _ = head.forward_all_limbs(z_t, kin_a, limb_joint_counts=[2, 2, 2, 2])
        mu_b, _ = head.forward_all_limbs(z_t, kin_b, limb_joint_counts=[2, 2, 2, 2])

    # Limb 1 (joints 0:2) must respond to Limb 2's state change
    limb1_diff = torch.norm(mu_a[0, :, :2] - mu_b[0, :, :2]).item()
    assert limb1_diff > 1e-4, f"Limb 1 failed to attend to Limb 2's kinematics: diff={limb1_diff}"


def test_actor_head_all_environments_shape():
    """Verifies MultiPeakGMMActorHead forward passes across Ant, Dog, and Humanoid shapes."""
    z = torch.randn(4, 256)

    # 1. Ant (8 action dims)
    actor_ant = MultiPeakGMMActorHead(latent_dim=256, action_dim=8, num_peaks=5)
    dist_ant = actor_ant(z)
    samples_ant = dist_ant.sample()
    assert samples_ant.shape == (4, 8)
    assert torch.all(samples_ant >= -1.0) and torch.all(samples_ant <= 1.0)

    # 2. Dog (12 action dims)
    actor_dog = MultiPeakGMMActorHead(latent_dim=256, action_dim=12, num_peaks=5)
    dist_dog = actor_dog(z)
    samples_dog = dist_dog.sample()
    assert samples_dog.shape == (4, 12)

    # 3. Humanoid (17 action dims)
    actor_hum = MultiPeakGMMActorHead(latent_dim=256, action_dim=17, num_peaks=5)
    dist_hum = actor_hum(z)
    samples_hum = dist_hum.sample()
    assert samples_hum.shape == (4, 17)


def test_env_wrappers_provide_limb_kinematics():
    """Verifies that Ant, Dog, and Humanoid wrappers provide 27D limb_kinematics in reset() and step()."""
    # Ant
    ant_env = MorphologicalAntBRLWrapper()
    obs_ant, info_ant = ant_env.reset()
    assert "limb_kinematics" in info_ant
    kin_ant = info_ant["limb_kinematics"]
    assert kin_ant.shape == (4, 27)
    assert np.all(np.abs(kin_ant[:, 3:11]) <= 1.0 + 1e-6)
    assert np.all(kin_ant[:, 11:13] > 0.0)
    assert np.all(np.abs(kin_ant[:, 13:19]) <= 1.0 + 1e-6)
    assert np.min(kin_ant[:, 19]) == pytest.approx(0.0, abs=1e-6)
    _, _, _, _, step_info_ant = ant_env.step(np.zeros(8, dtype=np.float32))
    assert "limb_kinematics" in step_info_ant
    assert step_info_ant["limb_kinematics"].shape == (4, 27)
    assert np.min(step_info_ant["limb_kinematics"][:, 19]) == pytest.approx(0.0, abs=1e-6)

    # Dog
    dog_env = MorphologicalDogBRLWrapper()
    obs_dog, info_dog = dog_env.reset()
    assert "limb_kinematics" in info_dog
    kin_dog = info_dog["limb_kinematics"]
    assert kin_dog.shape == (4, 27)
    assert np.all(np.abs(kin_dog[:, 3:11]) <= 1.0 + 1e-6)
    assert np.min(kin_dog[:, 19]) == pytest.approx(0.0, abs=1e-6)
    _, _, _, _, step_info_dog = dog_env.step(np.zeros(12, dtype=np.float32))
    assert "limb_kinematics" in step_info_dog
    assert step_info_dog["limb_kinematics"].shape == (4, 27)

    # Humanoid
    hum_env = MorphologicalHumanoidBRLWrapper()
    obs_hum, info_hum = hum_env.reset()
    assert "limb_kinematics" in info_hum
    kin_hum = info_hum["limb_kinematics"]
    assert kin_hum.shape == (5, 27)
    assert np.all(np.abs(kin_hum[:, 3:11]) <= 1.0 + 1e-6)
    assert np.min(kin_hum[:, 19]) == pytest.approx(0.0, abs=1e-6)
    _, _, _, _, step_info_hum = hum_env.step(np.zeros(17, dtype=np.float32))
    assert "limb_kinematics" in step_info_hum
    assert step_info_hum["limb_kinematics"].shape == (5, 27)


def test_agent_get_limb_movement():
    """Verifies that LatentActionMCTSAgent.get_limb_movement produces valid limb actions."""
    cfg = LAMCTSConfig(obs_dim=27, max_action_dim=8, n_sim=5, k_act=4)
    agent = LatentActionMCTSAgent(config=cfg, device="cpu")

    obs = np.zeros(27, dtype=np.float32)
    # Query front-left leg
    limb_action = agent.get_limb_movement(
        obs=obs,
        anchor=(0.2, 0.2, 0.0),
        yaw=0.125,
        pitch=0.50,
        num_joints=2,
        deterministic=True,
    )
    assert isinstance(limb_action, np.ndarray)
    assert limb_action.shape == (2,)
    assert np.all(limb_action >= -1.0) and np.all(limb_action <= 1.0)


def test_mcts_search_with_kinematic_limb_head():
    """Verifies that MCTS search runs seamlessly with limb kinematics."""
    cfg = LAMCTSConfig(obs_dim=27, max_action_dim=8, n_sim=10, k_act=8)
    agent = LatentActionMCTSAgent(config=cfg, device="cpu")

    kin = np.array([
        [ 0.2,  0.2, 0.0, 0.125, 0.50],
        [-0.2,  0.2, 0.0, 0.875, 0.50],
        [-0.2, -0.2, 0.0, 0.375, 0.50],
        [ 0.2, -0.2, 0.0, 0.625, 0.50],
    ], dtype=np.float32)

    agent.set_episode_context(tweak_vector=np.zeros(18), limb_kinematics=kin)
    obs = np.zeros(27, dtype=np.float32)

    action = agent.select_action(obs, deterministic=False)
    assert action.shape == (8,)
    assert np.all(action >= -1.0) and np.all(action <= 1.0)


def test_end_to_end_training_unroll_gradient():
    """Verifies gradient propagation back through the morphological limb head during training."""
    cfg = LAMCTSConfig(obs_dim=27, max_action_dim=8, n_sim=5, k_act=4, unroll_steps=2, batch_size=2)
    agent = LatentActionMCTSAgent(config=cfg, device="cpu")

    # Record dummy transitions ending with terminated=True
    for step in range(5):
        obs = np.zeros(27, dtype=np.float32)
        act = np.zeros(8, dtype=np.float32)
        is_done = (step == 4)
        agent.observe_transition(obs, act, 1.0, obs, is_done, False, {})

    # Verify trajectory in replay buffer
    assert len(agent.replay_buffer) > 0

    # Execute a train step
    metrics = agent.train_step()
    assert "loss_total" in metrics

    # Verify that MorphologicalLimbHead parameters received gradients
    has_grads = any(
        p.grad is not None and torch.norm(p.grad) > 0
        for p in agent.actor_head.limb_head.parameters()
    )
    assert has_grads, "MorphologicalLimbHead parameters received no gradients during train step!"


@pytest.mark.parametrize(
    "obs_dim,act_dim,n_limbs",
    [
        (27, 8, 4),    # Ant
        (43, 12, 4),   # Dog (Unitree Go1)
        (376, 17, 5),  # Humanoid
    ],
)
def test_per_step_limb_kinematics_propagation(obs_dim: int, act_dim: int, n_limbs: int):
    """Verifies per-step limb_kinematics storage, unroll batching, reanalyze, and gradients across Ant, Dog, and Humanoid."""
    cfg = LAMCTSConfig(
        obs_dim=obs_dim,
        max_action_dim=act_dim,
        n_sim=4,
        k_act=4,
        unroll_steps=2,
        batch_size=2,
    )
    agent = LatentActionMCTSAgent(config=cfg, device="cpu")
    kin_init = np.random.randn(n_limbs, 5).astype(np.float32)
    agent.set_episode_context(tweak_vector=np.zeros(18), limb_kinematics=kin_init)

    for step in range(5):
        obs = np.zeros(obs_dim, dtype=np.float32)
        step_kin = np.random.randn(n_limbs, 5).astype(np.float32)
        act = agent.select_action(obs, deterministic=False, limb_kinematics=step_kin)
        agent.observe_transition(obs, act, 1.0, obs, step == 4, False, {"limb_kinematics": step_kin})

    assert len(agent.replay_buffer) == 1
    assert len(agent.replay_buffer.trajectories[0].limb_kinematics_seq) == 5

    batch = agent.replay_buffer.sample_unroll_batch(batch_size=2, device=torch.device("cpu"))
    kin_batch = batch[9]
    assert kin_batch is not None
    assert kin_batch.shape == (2, 3, n_limbs, 5)

    agent.reanalyze_batch(num_states=2)
    metrics = agent.train_step()
    assert "loss_total" in metrics
    assert any(
        p.grad is not None and torch.norm(p.grad) > 0
        for p in agent.actor_head.limb_head.parameters()
    )


def test_compositional_peak_pos_encoding_and_weights():
    """Verifies peak positional encoding [0..K-1], per-limb per-peak weights, and composition selection."""
    head = MorphologicalLimbHead(latent_dim=256, num_peaks=5, max_joints_per_limb=2, hidden_dim=128)
    z_t = torch.randn(3, 256)
    kin = torch.randn(3, 4, 5)
    peak_logits, mu, log_std, limb_weights = head.forward_all_limbs(
        z_t, kin, limb_joint_counts=[2, 2, 2, 2], return_weights=True
    )
    assert peak_logits.shape == (3, 5)
    assert mu.shape == (3, 5, 8)
    assert log_std.shape == (3, 5, 8)
    assert limb_weights.shape == (3, 5, 4)
    assert not torch.allclose(mu[:, 0, :], mu[:, 1, :])
    actor = MultiPeakGMMActorHead(latent_dim=256, action_dim=8, num_peaks=5)
    action, selected_peak, peak_probs = actor.select_composition(z_t, limb_kinematics=kin)
    assert action.shape == (3, 8)
    assert selected_peak.shape == (3,)
    assert peak_probs.shape == (3, 5)
    assert torch.allclose(peak_probs.sum(dim=-1), torch.ones(3), atol=1e-5)


def test_entropy_regularization_and_adaptive_exploration():
    """Verifies differentiable policy entropy proxy and adaptive MCTS exploration scaling."""
    actor = MultiPeakGMMActorHead(latent_dim=256, action_dim=8, num_peaks=4)
    z_t = torch.randn(2, 256, requires_grad=True)
    mask = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.float32)
    tot_ent, peak_ent, mean_std = actor.entropy_proxy(z_t, action_mask=mask)
    assert tot_ent.shape == (2,)
    assert peak_ent.shape == (2,)
    assert mean_std.shape == (2,)
    tot_ent.mean().backward()
    assert z_t.grad is not None and torch.norm(z_t.grad) > 0

    cfg = LAMCTSConfig(
        obs_dim=27,
        max_action_dim=8,
        n_sim=4,
        k_act=4,
        unroll_steps=2,
        batch_size=2,
        adaptive_exploration=True,
        min_policy_std_target=0.55,
        exploration_boost_max=2.0,
    )
    agent = LatentActionMCTSAgent(config=cfg, device="cpu")
    agent._diagnostics["policy_std"] = 0.275  # half of target -> boost should be 2.0
    obs = np.zeros(27, dtype=np.float32)
    _ = agent.select_action(obs, deterministic=False)
    assert abs(agent.get_diagnostics()["exploration_scale"] - 2.0) < 1e-5


def test_mixed_leg_count_batching_and_offline_actor_critic_update():
    """Verifies replay buffer batching across mixed 3-, 4-, and 5-leg trajectories and offline disciple Actor-Critic training."""
    cfg = LAMCTSConfig(
        obs_dim=27,
        max_action_dim=12,
        n_sim=4,
        k_act=4,
        unroll_steps=2,
        batch_size=6,
    )
    agent = LatentActionMCTSAgent(config=cfg, device="cpu")

    # Add trajectories with 3, 4, and 5 legs (offline disciple transitions without select_action)
    for n_legs in (3, 4, 5):
        mask = np.zeros(12, dtype=np.float32)
        mask[: 2 * n_legs] = 1.0
        kin = np.random.randn(n_legs, 11).astype(np.float32)
        agent.set_episode_context(tweak_vector=np.zeros(18), action_mask=mask, limb_kinematics=kin)
        for step in range(4):
            obs = np.random.randn(27).astype(np.float32)
            act = np.tanh(np.random.randn(12)).astype(np.float32) * mask
            step_kin = np.random.randn(n_legs, 11).astype(np.float32)
            agent.observe_transition(
                obs, act, float(step + 1), obs, step == 3, False, {"limb_kinematics": step_kin}
            )

    assert len(agent.replay_buffer) == 3
    batch = agent.replay_buffer.sample_unroll_batch(batch_size=6, device=torch.device("cpu"))
    kin_batch = batch[9]
    assert kin_batch is not None
    assert kin_batch.shape[0] == 6 and kin_batch.shape[1] == 3 and kin_batch.shape[3] == 11
    assert kin_batch.shape[2] >= 3

    metrics = agent.train_step()
    assert "loss_total" in metrics
    assert np.isfinite(metrics["loss_total"])
    assert any(
        p.grad is not None and torch.norm(p.grad) > 0
        for p in agent.actor_head.limb_head.parameters()
    )


def test_six_head_joint_ready_distribution_shapes_and_bounds():
    """Verifies 6-head per-limb architecture: 2-peak angle [-1, 1], 4-peak positive torque (0, 1), and boolean stop."""
    actor = MultiPeakGMMActorHead(
        latent_dim=64,
        action_dim=8,
        num_peaks=4,
        joints_per_limb=2,
        joint_ready_mode=True,
        num_angle_peaks=2,
        num_torque_peaks=4,
    )
    z_t = torch.randn(3, 64, requires_grad=True)
    kin = torch.randn(3, 4, 11)

    params = actor.get_joint_ready_distribution_params(z_t, limb_kinematics=kin)
    # 4 legs, 2 joints per leg (hip, knee)
    assert params.angle_logits.shape == (3, 4, 2)
    assert params.angle_mu.shape == (3, 4, 2, 2)
    assert params.angle_std.shape == (3, 4, 2, 2)
    assert params.torque_logits.shape == (3, 4, 4)
    assert params.torque_mu.shape == (3, 4, 4, 2)
    assert params.torque_std.shape == (3, 4, 4, 2)
    assert params.stop_logits.shape == (3, 4, 2)

    sampled, priors = actor.sample_actions(z_t, k_act=8, limb_kinematics=kin)
    assert sampled.shape == (3, 8, 8)
    assert priors.shape == (3, 8)
    assert torch.all(sampled >= -1.0) and torch.all(sampled <= 1.0)

    assert actor.last_sampled_joint_commands is not None
    angle_cmd, torque_cmd, stop_cmd = actor.last_sampled_joint_commands
    assert angle_cmd.shape == (3, 8, 4, 2)
    assert torque_cmd.shape == (3, 8, 4, 2)
    assert stop_cmd.shape == (3, 8, 4, 2)
    # Angle head in [-1, 1], Torque head strictly positive in [0, 1], Stop head boolean in {0, 1}
    assert torch.all(angle_cmd >= -1.0) and torch.all(angle_cmd <= 1.0)
    assert torch.all(torque_cmd > 0.0) and torch.all(torque_cmd <= 1.0)
    assert torch.all((stop_cmd == 0.0) | (stop_cmd == 1.0))

    # Verify gradients flow through all 6 heads during log_prob + entropy evaluation
    lp, tot_ent, peak_ent, mean_std, mu_comb = actor.compute_log_prob_pre_tanh_and_entropy(
        z_t, sampled, limb_kinematics=kin, return_mu=True
    )
    assert lp.shape == (3, 8)
    assert tot_ent.shape == (3,)
    assert peak_ent.shape == (3,)
    assert mean_std.shape == (3,)
    assert mu_comb.shape == (3, 4, 8)
    loss = -(lp.mean() + 0.1 * tot_ent.mean())
    loss.backward()
    for head_mod in (
        actor.limb_head.angle_weight_head,
        actor.limb_head.angle_mu_head,
        actor.limb_head.angle_log_std_head,
        actor.limb_head.torque_weight_head,
        actor.limb_head.torque_mu_head,
        actor.limb_head.torque_log_std_head,
        actor.limb_head.stop_head,
    ):
        assert any(
            p.grad is not None and torch.norm(p.grad) > 0 for p in head_mod.parameters()
        )


def test_absolute_degree_mapping_hip_and_ankle():
    """Verifies [-1, 1] maps bijectively onto [r_min, r_max] for hip [-30, 30] and ankle [30, 70],
    and verifies smooth proportional-damped servoing with gravity-holding support.
    """
    ranges_deg = torch.tensor(
        [
            [[-30.0, 30.0], [30.0, 70.0]],
        ],
        dtype=torch.float32,
    )
    ranges_rad = torch.deg2rad(ranges_deg)

    # 0.0 -> midpoint (0 deg for hip, 50 deg for ankle)
    zero_norm = torch.zeros((1, 2), dtype=torch.float32)
    raw_0, reach_0 = MorphologicalLimbHead.angle_norm_to_target_rad(zero_norm, ranges_rad)
    assert torch.allclose(torch.rad2deg(raw_0), torch.tensor([[0.0, 50.0]]), atol=1e-4)
    assert torch.allclose(torch.rad2deg(reach_0), torch.tensor([[0.0, 50.0]]), atol=1e-4)

    # +0.5 -> +half_range * 0.5 (+15 deg hip, +60 deg ankle)
    norm_half = torch.full((1, 2), 0.5, dtype=torch.float32)
    raw_h, reach_h = MorphologicalLimbHead.angle_norm_to_target_rad(norm_half, ranges_rad)
    assert torch.allclose(torch.rad2deg(raw_h), torch.tensor([[15.0, 60.0]]), atol=1e-4)
    assert torch.allclose(torch.rad2deg(reach_h), torch.tensor([[15.0, 60.0]]), atol=1e-4)

    # +1.0 / -1.0 -> exact physical limits (+30/+70 and -30/+30)
    norm_max = torch.ones((1, 2), dtype=torch.float32)
    _, reach_max = MorphologicalLimbHead.angle_norm_to_target_rad(norm_max, ranges_rad)
    assert torch.allclose(torch.rad2deg(reach_max), torch.tensor([[30.0, 70.0]]), atol=1e-4)
    _, reach_min = MorphologicalLimbHead.angle_norm_to_target_rad(-norm_max, ranges_rad)
    assert torch.allclose(torch.rad2deg(reach_min), torch.tensor([[-30.0, 30.0]]), atol=1e-4)

    # Smooth proportional servo: |err| >= 15 deg saturates at ±torque_pos; small sag holds proportionally!
    cur_far = torch.deg2rad(torch.tensor([[-5.0, 40.0]], dtype=torch.float32))  # err = +20 deg, +20 deg >= 15 deg
    torque_pos = torch.tensor([[0.6, 0.8]], dtype=torch.float32)
    stop_none = torch.zeros((1, 2), dtype=torch.float32)
    torques_far = MorphologicalLimbHead.compute_motor_torques(
        norm_half, torque_pos, stop_none, cur_far, ranges_rad
    )
    assert torch.allclose(torques_far, torch.tensor([[0.6, 0.8]]), atol=1e-5)

    # Near target (e.g. stance ankle sagging 5 deg below 60 deg at 55 deg even when ready): holds +(5/15)*0.8!
    cur_near = torch.deg2rad(torch.tensor([[20.0, 55.0]], dtype=torch.float32))  # err = -5 deg, +5 deg
    torques_near = MorphologicalLimbHead.compute_motor_torques(
        norm_half, torque_pos, stop_none, cur_near, ranges_rad,
        hinge_ready_mask=torch.ones((1, 2), dtype=torch.float32),
    )
    assert torch.allclose(torques_near, torch.tensor([[-0.6 * (5.0 / 15.0), 0.8 * (5.0 / 15.0)]]), atol=1e-5)

    stop_hip = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    torques_stopped = MorphologicalLimbHead.compute_motor_torques(
        norm_half, torque_pos, stop_hip, cur_far, ranges_rad
    )
    assert torch.allclose(torques_stopped, torch.tensor([[0.0, 0.8]]), atol=1e-5)


def test_per_limb_multi_step_execution_and_all_stop_recalculation():
    """Verifies multi-step angle completion, early single-ankle stop within a joint,
    waiting-STOP wakeup on another joint's completion, and every-step recalculation when all joints are on STOP.
    """
    from config import load_config

    sys_cfg = load_config("config/default_config.yaml")
    assert sys_cfg.la_mcts.joint_ready_mode is True
    assert sys_cfg.la_mcts.max_limb_action_steps == 18
    assert sys_cfg.la_mcts.action_prob_drop_threshold == pytest.approx(0.10)
    assert sys_cfg.ant_morph.random_leg_count is False
    assert sys_cfg.ant_morph.random_leg_angles is False
    assert isinstance(sys_cfg.ant_morph.random_spawn_yaw, bool)

    cfg = LAMCTSConfig(
        obs_dim=27,
        max_action_dim=8,
        n_sim=4,
        k_act=4,
        joint_ready_mode=True,
        joint_ready_require_all_ankles=True,
        angle_tolerance_deg=2.0,
        max_limb_action_steps=0,
        action_prob_drop_threshold=1.0,  # isolate pure angle-arrival & STOP wakeup logic here
        marginal_control_mode=False,
    )
    agent = LatentActionMCTSAgent(config=cfg, device="cpu")
    agent.set_episode_context(tweak_vector=np.zeros(18))

    # Step 0: initial sample sets targets for all 4 joints
    obs0 = np.zeros(27, dtype=np.float32)
    # Set current joint angles to midpoints: hip=0 rad, ankle=50 deg in rad
    for l_idx in range(4):
        obs0[5 + 2 * l_idx] = 0.0
        obs0[5 + 2 * l_idx + 1] = math.radians(50.0)
    _ = agent.select_action(obs0, deterministic=False)
    assert np.all(agent._last_resample_mask[:4])

    # Manually configure Joint 0 as actively moving (hip target +20 deg, knee target +65 deg),
    # Joint 1 as waiting on STOP (both ankles stopped), and Joints 2 & 3 as moving to +20/+65 deg.
    agent._limb_target_angle_rad[:, 0] = math.radians(20.0)
    agent._limb_target_angle_rad[:, 1] = math.radians(65.0)
    agent._limb_start_angle_rad[:, 0] = 0.0
    agent._limb_start_angle_rad[:, 1] = math.radians(50.0)
    agent._limb_torque_mag[:, :] = 0.75
    agent._limb_stop_flag[:, :] = False
    agent._hinge_ready[:, :] = False
    agent._limb_waiting_stop[:] = False

    # Put Joint 1 on STOP
    agent._limb_stop_flag[1, :] = True
    agent._hinge_ready[1, :] = True
    agent._limb_waiting_stop[1] = True

    # Step 1: Joint 0's hip reaches +20 deg early, while Joint 0's knee is at +55 deg (10 deg away from +65 deg).
    obs1 = obs0.copy()
    obs1[5] = math.radians(20.0)       # Joint 0 hip at exact target (err=0 -> 0.0 torque, holds if sagging)
    obs1[6] = math.radians(55.0)       # Joint 0 knee 10 deg away -> proportional (10/15)*0.75 = +0.50 torque
    act1 = agent.select_action(obs1, deterministic=False)
    # Neither Joint 0 nor waiting Joint 1 should resample yet because Joint 0's knee is not ready!
    assert not np.any(agent._last_resample_mask[:4])
    assert act1[0] == pytest.approx(0.0, abs=1e-6)
    assert act1[1] == pytest.approx((10.0 / 15.0) * 0.75, abs=1e-5)
    # Waiting Joint 1 has 0.0 torque on both ankles
    assert act1[2] == pytest.approx(0.0, abs=1e-6)
    assert act1[3] == pytest.approx(0.0, abs=1e-6)

    # Verify gravity-holding support: if Joint 0's ready hip sags 3 deg below target (17 deg < 20 deg)
    # while Joint 0's knee is still moving, it applies +(3/15)*0.75 = +0.15 holding torque instead of going limp!
    obs1_sag = obs1.copy()
    obs1_sag[5] = math.radians(17.0)
    act1_sag = agent.select_action(obs1_sag, deterministic=False)
    assert not np.any(agent._last_resample_mask[:4])
    assert act1_sag[0] == pytest.approx((3.0 / 15.0) * 0.75, abs=1e-5)

    # Step 2: Now Joint 0's knee also reaches +65 deg (while Joints 2 and 3 are still at 5 deg / 55 deg).
    obs2 = obs1.copy()
    obs2[6] = math.radians(65.0)       # Joint 0 knee reached target!
    obs2[9] = math.radians(5.0)        # Joint 2 hip still moving
    obs2[10] = math.radians(55.0)      # Joint 2 knee still moving
    obs2[11] = math.radians(5.0)       # Joint 3 hip still moving
    obs2[12] = math.radians(55.0)      # Joint 3 knee still moving
    _ = agent.select_action(obs2, deterministic=False)
    # Joint 0 (finished) AND Joint 1 (waiting on STOP) must resample together, while Joints 2 & 3 do not!
    assert bool(agent._last_resample_mask[0]) is True
    assert bool(agent._last_resample_mask[1]) is True
    assert bool(agent._last_resample_mask[2]) is False
    assert bool(agent._last_resample_mask[3]) is False

    # Step 3: When ALL joints and ankles are on STOP, all joints must recalculate on the next step
    agent._limb_stop_flag[:, :] = True
    agent._hinge_ready[:, :] = True
    agent._limb_waiting_stop[:] = True
    _ = agent.select_action(obs2, deterministic=False)
    assert np.all(agent._last_resample_mask[:4])


def test_dynamic_prob_drop_recalculation_and_mcts_skip(monkeypatch):
    """Verifies per-step Network-2 angle/torque probability-drop recalculation, MCTS rollout skipping,
    removal of the 12-step fixed timeout, and configurable action_prob_drop_threshold.
    """
    cfg = LAMCTSConfig(
        obs_dim=27,
        max_action_dim=8,
        n_sim=4,
        k_act=4,
        joint_ready_mode=True,
        joint_ready_require_all_ankles=True,
        angle_tolerance_deg=5.0,
        max_limb_action_steps=0,
        action_prob_drop_threshold=0.10,
        marginal_control_mode=False,
    )
    agent = LatentActionMCTSAgent(config=cfg, device="cpu")
    agent.set_episode_context(tweak_vector=np.zeros(18))

    mcts_calls = {"count": 0}
    orig_search = agent.mcts.search

    def counted_search(*args, **kwargs):
        mcts_calls["count"] += 1
        return orig_search(*args, **kwargs)

    monkeypatch.setattr(agent.mcts, "search", counted_search)

    obs = np.zeros(27, dtype=np.float32)
    for l_idx in range(4):
        obs[5 + 2 * l_idx] = 0.0
        obs[5 + 2 * l_idx + 1] = math.radians(50.0)
    kin = np.zeros((4, 27), dtype=np.float32)

    # Initial step runs MCTS once to choose initial commands
    _ = agent.select_action(obs, deterministic=False, limb_kinematics=kin)
    assert mcts_calls["count"] == 1
    assert agent._last_mcts_executed is True

    # Force all 4 limbs into an active ongoing movement toward (+25 deg hip, +70 deg ankle)
    agent._limb_target_angle_norm[:4, 0] = 25.0 / 30.0
    agent._limb_target_angle_norm[:4, 1] = 1.0
    agent._limb_target_angle_rad[:4, 0] = math.radians(25.0)
    agent._limb_target_angle_rad[:4, 1] = math.radians(70.0)
    agent._limb_start_angle_rad[:4, 0] = 0.0
    agent._limb_start_angle_rad[:4, 1] = math.radians(50.0)
    agent._limb_torque_mag[:4, :] = 0.65
    agent._limb_stop_flag[:4, :] = False
    agent._hinge_ready[:4, :] = False
    agent._limb_waiting_stop[:4] = False

    # Case 1: Current probability is 0.20, previous selected probability was 0.15 (0.20 >= 0.90 * 0.15 = 0.135)
    # -> Must NOT recalculate, must NOT run MCTS rollout, and must continue past 12 steps (e.g., 16 steps)!
    agent._limb_prev_angle_log_prob[:4] = math.log(0.15)
    agent._limb_prev_torque_log_prob[:4] = math.log(0.15)

    fixed_angle_lp = torch.full((1, 4), math.log(0.20), dtype=torch.float32)
    fixed_torque_lp = torch.full((1, 4), math.log(0.20), dtype=torch.float32)
    monkeypatch.setattr(
        agent.actor_head,
        "evaluate_joint_command_log_probs",
        lambda params, angle_norm, torque_pos, action_mask=None: (
            fixed_angle_lp.clone(),
            fixed_torque_lp.clone(),
        ),
    )

    mcts_calls["count"] = 0
    for step_i in range(16):
        act = agent.select_action(obs, deterministic=False, limb_kinematics=kin)
        agent.observe_transition(obs, act, 1.0, obs, False, False, {"limb_kinematics": kin})
        assert mcts_calls["count"] == 0, f"MCTS should be skipped on step {step_i}"
        assert agent._last_mcts_executed is False
        assert not np.any(agent._last_resample_mask[:4])
        assert np.allclose(act[:8], 0.65, atol=1e-6)
    assert np.all(agent._limb_steps_active[:4] >= 16)

    # Case 2: Angle probability drops from 0.30 -> 0.20 (< 0.90 * 0.30 = 0.27) on Limb 0 only
    # -> Must trigger MCTS rollout and recalculate Limb 0 (while keeping Limbs 1..3)!
    agent._limb_prev_angle_log_prob[:4] = math.log(0.15)
    agent._limb_prev_torque_log_prob[:4] = math.log(0.15)
    agent._limb_prev_angle_log_prob[0] = math.log(0.30)  # 0.20 < 0.27 triggers!

    _ = agent.select_action(obs, deterministic=False, limb_kinematics=kin)
    assert mcts_calls["count"] == 1
    assert agent._last_mcts_executed is True
    assert bool(agent._last_resample_mask[0]) is True
    assert not np.any(agent._last_resample_mask[1:4])

    # Reset Limb 0 to moving again and verify TORQUE probability drop (0.30 -> 0.20) ALSO triggers MCTS!
    agent._limb_target_angle_rad[0, 0] = math.radians(25.0)
    agent._limb_target_angle_rad[0, 1] = math.radians(70.0)
    agent._limb_stop_flag[0, :] = False
    agent._hinge_ready[0, :] = False
    agent._limb_waiting_stop[0] = False
    agent._limb_prev_angle_log_prob[:4] = math.log(0.15)
    agent._limb_prev_torque_log_prob[:4] = math.log(0.15)
    agent._limb_prev_torque_log_prob[2] = math.log(0.30)  # Torque 0.20 < 0.27 on Limb 2 triggers!

    mcts_calls["count"] = 0
    _ = agent.select_action(obs, deterministic=False, limb_kinematics=kin)
    assert mcts_calls["count"] == 1
    assert agent._last_mcts_executed is True
    assert bool(agent._last_resample_mask[2]) is True
    assert bool(agent._last_resample_mask[0]) is False

    # Case 3: Configurable threshold: raise action_prob_drop_threshold to 0.40 (requires >40% drop, i.e. < 0.60 * 0.30 = 0.18)
    # Now 0.30 -> 0.20 (33.3% drop) must NOT trigger MCTS, whereas 0.35 -> 0.20 (42.9% drop < 0.21) MUST trigger!
    agent.cfg.action_prob_drop_threshold = 0.40
    agent._limb_target_angle_rad[:4, 0] = math.radians(25.0)
    agent._limb_target_angle_rad[:4, 1] = math.radians(70.0)
    agent._limb_stop_flag[:4, :] = False
    agent._hinge_ready[:4, :] = False
    agent._limb_waiting_stop[:4] = False
    agent._limb_prev_angle_log_prob[:4] = math.log(0.30)
    agent._limb_prev_torque_log_prob[:4] = math.log(0.30)

    mcts_calls["count"] = 0
    _ = agent.select_action(obs, deterministic=False, limb_kinematics=kin)
    assert mcts_calls["count"] == 0
    assert agent._last_mcts_executed is False

    agent._limb_prev_torque_log_prob[1] = math.log(0.35)  # 0.60 * 0.35 = 0.21 > 0.20 -> triggers!
    _ = agent.select_action(obs, deterministic=False, limb_kinematics=kin)
    assert mcts_calls["count"] == 1
    assert bool(agent._last_resample_mask[1]) is True


def test_joint_command_policy_loss_and_hexapod_backbone_tokens():
    """Verifies:
    1) Network 1 (SelfAttentionBackbone) distinguishes Hexapod legs 5 & 6 via per-limb tokens even when 27D obs is identical.
    2) Network 2 policy loss trains angle_mu, torque_mu, and stop_logits on true joint_commands (angle, torque, stop)
       even when executed motor torques are 0.0 (at target), without inflating std or forcing stop=1.
    3) Legacy 20D/36D checkpoints load cleanly into the 27D/43D + limb-token agent.
    """
    cfg = LAMCTSConfig(
        obs_dim=27,
        max_action_dim=12,
        n_sim=4,
        k_act=4,
        joint_ready_mode=True,
        joint_ready_require_all_ankles=True,
    )
    agent = LatentActionMCTSAgent(config=cfg, device="cpu")

    # 1) Network 1 sees Hexapod legs 5 & 6 via limb_kinematics tokens
    obs_t = torch.zeros((1, 27), dtype=torch.float32)
    ctx_t = torch.zeros((1, 18), dtype=torch.float32)
    kin_hex_a = torch.zeros((1, 6, 27), dtype=torch.float32)
    kin_hex_a[:, :, 11:13] = 0.35
    kin_hex_b = kin_hex_a.clone()
    # Change ONLY legs 5 & 6 (indices 4 & 5, which are truncated out of 27D obs!)
    kin_hex_b[:, 4, 17:19] = torch.tensor([0.8, -0.7])
    kin_hex_b[:, 5, 19] = 0.9
    with torch.no_grad():
        z_a = agent.backbone(obs_t, context=ctx_t, limb_kinematics=kin_hex_a)
        z_b = agent.backbone(obs_t, context=ctx_t, limb_kinematics=kin_hex_b)
    assert torch.norm(z_a - z_b).item() > 1e-3

    # 2) Network 2 trains cleanly on true joint_commands even when motor actions are 0.0
    actor = MultiPeakGMMActorHead(
        latent_dim=32,
        action_dim=8,
        num_peaks=2,
        joints_per_limb=2,
        joint_ready_mode=True,
        num_angle_peaks=2,
        num_torque_peaks=2,
        log_std_bounds=(-2.0, -0.15),
    )
    opt = torch.optim.Adam(actor.parameters(), lr=1e-2)
    z_fixed = torch.ones((4, 32), dtype=torch.float32) * 0.5
    kin_4 = torch.zeros((4, 4, 27), dtype=torch.float32)
    kin_4[:, :, 11:13] = 0.4
    zero_motor = torch.zeros((4, 1, 8), dtype=torch.float32)  # Hinge already at target -> 0 motor torque!
    true_jcmd = torch.zeros((4, 1, 4, 2, 3), dtype=torch.float32)
    true_jcmd[..., 0] = -0.60  # True target angle_norm = -0.60 (NOT 0.0!)
    true_jcmd[..., 1] = 0.80   # True positive torque = 0.80 (NOT 0.0!)
    true_jcmd[..., 2] = 0.0    # True stop flag = 0.0 (NOT 1.0!)

    for _ in range(60):
        opt.zero_grad()
        lp, _, _, _ = actor.compute_log_prob_pre_tanh_and_entropy(
            z_fixed, zero_motor, limb_kinematics=kin_4, joint_commands=true_jcmd
        )
        (-lp.mean()).backward()
        opt.step()

    with torch.no_grad():
        params_trained = actor.get_joint_ready_distribution_params(z_fixed[:1], limb_kinematics=kin_4[:1])
        stop_prob = torch.sigmoid(params_trained.stop_logits).mean().item()
        best_a = torch.argmax(params_trained.angle_logits, dim=-1, keepdim=True).unsqueeze(-1).expand(1, 4, 1, 2)
        best_t = torch.argmax(params_trained.torque_logits, dim=-1, keepdim=True).unsqueeze(-1).expand(1, 4, 1, 2)
        pred_angle = torch.tanh(torch.gather(params_trained.angle_mu, 2, best_a)).mean().item()
        pred_torque = (0.5 * (torch.tanh(torch.gather(params_trained.torque_mu, 2, best_t)) + 1.0)).mean().item()
    assert stop_prob < 0.20, f"stop_prob should stay low (~0), got {stop_prob}"
    assert abs(pred_angle - (-0.60)) < 0.15, f"pred_angle should converge near -0.60, got {pred_angle}"
    assert abs(pred_torque - 0.80) < 0.15, f"pred_torque should converge near 0.80, got {pred_torque}"

    # 3) Legacy 36D kin_proj and pre-limb-token backbone state_dict load cleanly
    legacy_sd = agent.state_dict()
    legacy_sd["actor_head"]["limb_head.kin_proj.0.weight"] = legacy_sd["actor_head"]["limb_head.kin_proj.0.weight"][:, :36].clone()
    legacy_sd["backbone"].pop("tokenizer.history_pos_embedding", None)
    for k in list(legacy_sd["backbone"].keys()):
        if k.startswith("tokenizer.limb_"):
            legacy_sd["backbone"].pop(k)
    agent_reloaded = LatentActionMCTSAgent(config=cfg, device="cpu")
    agent_reloaded.load_state_dict(legacy_sd)


def test_deterministic_eval_to_disciple_unroll_shape_safety():
    """Regression test for post-eval Disciple crash:
    1) Running deterministic select_action (where n_cand = num_torque_peaks = 4 != k_act = 12)
       followed by set_episode_context and Disciple observe_transition must never mix (4, D)
       and (12, D) mcts_policy_samples in the replay buffer.
    2) Even if a legacy trajectory contains mixed candidate counts across steps, sample_unroll_batch
       and train_step align them without raising ValueError.
    """
    cfg = LAMCTSConfig(
        obs_dim=27,
        max_action_dim=12,
        n_sim=4,
        n_sim_eval=4,
        k_act=12,
        num_torque_peaks=4,
        num_angle_peaks=2,
        batch_size=8,
        unroll_steps=3,
        joint_ready_mode=True,
    )
    disciple = LatentActionMCTSAgent(config=cfg, device="cpu")

    # Simulate end of Hexapod deterministic eval (select_action with deterministic=True, NO observe_transition)
    obs_hex = np.zeros(27, dtype=np.float32)
    kin_hex = np.zeros((6, 27), dtype=np.float32)
    kin_hex[:, 11:13] = 0.35
    disciple.set_episode_context(
        tweak_vector=np.zeros(18, dtype=np.float32),
        action_mask=np.ones(12, dtype=np.float32),
        limb_kinematics=kin_hex,
    )
    _ = disciple.select_action(obs_hex, deterministic=True, limb_kinematics=kin_hex)
    assert disciple._last_mcts_info is not None

    # Next episode: Disciple receives set_episode_context + observe_transition only (never calls select_action)
    kin_4 = np.zeros((4, 27), dtype=np.float32)
    kin_4[:, 11:13] = 0.35
    mask_4 = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float32)
    disciple.set_episode_context(
        tweak_vector=np.zeros(18, dtype=np.float32),
        action_mask=mask_4,
        limb_kinematics=kin_4,
    )
    assert disciple._last_mcts_info is None
    assert disciple._last_mcts_joint_commands is None

    exec_jc = np.zeros((4, 2, 3), dtype=np.float32)
    exec_jc[..., 1] = 0.6
    for step_i in range(6):
        done = step_i == 5
        disciple.observe_transition(
            obs=obs_hex,
            action=np.zeros(8, dtype=np.float32),
            reward=1.0,
            next_obs=obs_hex,
            terminated=done,
            truncated=False,
            info={"limb_kinematics": kin_4, "executed_joint_command": exec_jc},
        )

    assert len(disciple.replay_buffer) == 1
    traj = disciple.replay_buffer.trajectories[0]
    for s_arr, w_arr, jc_arr in zip(
        traj.mcts_policy_samples, traj.mcts_policy_weights, traj.mcts_joint_commands
    ):
        assert s_arr.shape == (12, 12)
        assert w_arr.shape == (12,)
        assert jc_arr is not None and jc_arr.shape == (12, 4, 2, 3)

    # Also corrupt step 0 in-place to (4, 12) / (4,) / (4, 4, 2, 3) to verify sample_unroll_batch resilience
    traj.mcts_policy_samples[0] = traj.mcts_policy_samples[0][:4].copy()
    traj.mcts_policy_weights[0] = np.full(4, 0.25, dtype=np.float32)
    traj.mcts_joint_commands[0] = traj.mcts_joint_commands[0][:4].copy()

    metrics = disciple.train_step()
    assert np.isfinite(metrics["loss_total"])





def _bf_ell(params, m, l, j, a, t):
    """Brute-force pre-squash 2D control log-density of ankle (l, j) under peak m."""
    ua = torch.atanh(torch.clamp(torch.as_tensor(a), -1 + 1e-5, 1 - 1e-5))
    ut = torch.atanh(torch.clamp(2.0 * torch.clamp(torch.as_tensor(t), 1e-5, 1 - 1e-5) - 1.0, -1 + 1e-5, 1 - 1e-5))
    da = torch.distributions.Normal(params.angle_mu[0, m, l, j], params.angle_std[0, m, l, j])
    dt = torch.distributions.Normal(params.torque_mu[0, m, l, j], params.torque_std[0, m, l, j])
    return da.log_prob(ua) + dt.log_prob(ut)


def test_whole_body_marginal_and_conditional_control_densities():
    """Closed-form marginal / leave-one-out conditional densities match brute force; grads flow."""
    torch.manual_seed(0)
    actor = MultiPeakGMMActorHead(
        latent_dim=32,
        action_dim=8,
        num_peaks=3,
        joints_per_limb=2,
        joint_ready_mode=True,
        marginal_control_mode=True,
    )
    kin = torch.zeros((4, 27), dtype=torch.float32)
    kin[:, 11:13] = 0.35
    z = torch.rand(1, 32, requires_grad=True)
    params = actor.get_whole_body_control_params(z, limb_kinematics=kin)
    assert params.peak_logits.shape == (1, 3)
    assert params.angle_mu.shape == (1, 3, 4, 2)
    assert params.torque_std.shape == (1, 3, 4, 2)
    assert params.stop_logits.shape == (1, 4, 2)

    curr_a = torch.empty(1, 4, 2).uniform_(-0.8, 0.8)
    curr_t = torch.empty(1, 4, 2).uniform_(0.2, 0.9)
    oth_a = torch.empty(1, 4, 2).uniform_(-0.8, 0.8)
    oth_t = torch.empty(1, 4, 2).uniform_(0.2, 0.9)
    lp_m, lp_c = actor.evaluate_per_ankle_marginal_and_conditional_log_probs(
        params, curr_a, curr_t, oth_a, oth_t
    )
    assert lp_m.shape == (1, 4, 2) and lp_c.shape == (1, 4, 2)

    log_pi = torch.log_softmax(params.peak_logits[0], dim=-1)
    for l in range(4):
        for j in range(2):
            ca, ct = curr_a[0, l, j], curr_t[0, l, j]
            jac = torch.log(1 - ca.clamp(-1 + 1e-5, 1 - 1e-5) ** 2 + 1e-6) + torch.log(
                2 * ct.clamp(1e-5, 1 - 1e-5) * (1 - ct.clamp(1e-5, 1 - 1e-5)) + 1e-6
            )
            marg = torch.logsumexp(
                torch.stack([log_pi[m] + _bf_ell(params, m, l, j, ca, ct) for m in range(3)]), dim=0
            ) - jac
            post = []
            for m in range(3):
                s = log_pi[m]
                for l2 in range(4):
                    for j2 in range(2):
                        if (l2, j2) != (l, j):
                            s = s + _bf_ell(params, m, l2, j2, oth_a[0, l2, j2], oth_t[0, l2, j2])
                post.append(s)
            log_w = torch.log_softmax(torch.stack(post), dim=0)
            cond = torch.logsumexp(
                torch.stack([log_w[m] + _bf_ell(params, m, l, j, ca, ct) for m in range(3)]), dim=0
            ) - jac
            assert torch.allclose(lp_m[0, l, j], marg, atol=1e-4)
            assert torch.allclose(lp_c[0, l, j], cond, atol=1e-4)

    # Amputation mask invariance: masked ankles never influence active ankles' conditionals
    mask = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.float32)
    oth_a2 = oth_a.clone()
    oth_a2[0, 3, :] = 0.9
    _, c1 = actor.evaluate_per_ankle_marginal_and_conditional_log_probs(
        params, curr_a, curr_t, oth_a, oth_t, action_mask=mask
    )
    _, c2 = actor.evaluate_per_ankle_marginal_and_conditional_log_probs(
        params, curr_a, curr_t, oth_a2, oth_t, action_mask=mask
    )
    assert torch.allclose(c1[:, :3], c2[:, :3], atol=1e-5)

    # Joint whole-body policy gradients
    z2 = torch.rand(2, 32, requires_grad=True)
    sampled, priors = actor.sample_actions(z2, k_act=6, limb_kinematics=kin)
    assert sampled.shape == (2, 6, 8) and priors.shape == (2, 6)
    assert torch.allclose(priors.sum(dim=-1), torch.ones(2), atol=1e-5)
    jc = torch.stack(actor.last_sampled_joint_commands, dim=-1)
    lp, tot_ent, peak_ent, mean_std, mu_flat = actor.compute_log_prob_pre_tanh_and_entropy(
        z2, sampled, limb_kinematics=kin, return_mu=True, joint_commands=jc
    )
    assert lp.shape == (2, 6) and mu_flat.shape == (2, 3, 8)
    (-(lp.mean() + 0.1 * tot_ent.mean())).backward()
    assert z2.grad is not None and float(z2.grad.abs().sum()) > 0.0
    for head_mod in (actor.limb_head.angle_mu_head, actor.limb_head.torque_mu_head, actor.limb_head.stop_head):
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in head_mod.parameters())


def test_sequential_one_pass_ankle_gating_10_percent_threshold():
    """The sequential gate matches an independent step-by-step reference and obeys the threshold."""
    from la_mcts.gmm_heads import WholeBodyControlParams

    torch.manual_seed(3)
    actor = MultiPeakGMMActorHead(
        latent_dim=16, action_dim=8, num_peaks=3, joints_per_limb=2, joint_ready_mode=True,
        marginal_control_mode=True,
    )
    m_p, n_l, n_j = 3, 4, 2
    params = WholeBodyControlParams(
        peak_logits=torch.randn(1, m_p),
        angle_mu=torch.randn(1, m_p, n_l, n_j) * 1.5,
        angle_std=torch.empty(1, m_p, n_l, n_j).uniform_(0.2, 0.6),
        torque_mu=torch.randn(1, m_p, n_l, n_j),
        torque_std=torch.empty(1, m_p, n_l, n_j).uniform_(0.2, 0.6),
        stop_logits=torch.zeros(1, n_l, n_j),
        per_limb_logits=torch.zeros(1, m_p, n_l),
    )
    curr_a = torch.empty(n_l, n_j).uniform_(-0.9, 0.9)
    curr_t = torch.empty(n_l, n_j).uniform_(0.1, 0.9)
    curr_s = torch.zeros(n_l, n_j)
    new_a = torch.empty(1, 5, n_l, n_j).uniform_(-0.9, 0.9)
    new_t = torch.empty(1, 5, n_l, n_j).uniform_(0.1, 0.9)
    new_s = torch.zeros(1, 5, n_l, n_j)
    must = torch.zeros(n_l, n_j, dtype=torch.bool)
    must[0, 0] = True

    for thresh in (0.10, 0.5):
        out_a, out_t, _, changed = actor.sequential_gate_ankle_controls(
            params, curr_a, curr_t, curr_s, new_a, new_t, new_s, must, cond_prob_threshold=thresh
        )
        assert out_a.shape == (1, 5, n_l, n_j)
        for k in range(5):
            work_a, work_t = new_a[:, k].clone(), new_t[:, k].clone()

            def ratio(i, work_a=work_a, work_t=work_t):
                l, j = divmod(i, n_j)
                m_, c_ = actor.evaluate_per_ankle_marginal_and_conditional_log_probs(
                    params, curr_a.unsqueeze(0), curr_t.unsqueeze(0), work_a, work_t
                )
                return float(c_[0, l, j] - m_[0, l, j])

            ongoing = [i for i in range(n_l * n_j) if not bool(must.reshape(-1)[i])]
            order = sorted(ongoing, key=ratio)
            kept = set()
            for i in order:
                l, j = divmod(i, n_j)
                if ratio(i) >= math.log(thresh):
                    work_a[0, l, j] = curr_a[l, j]
                    work_t[0, l, j] = curr_t[l, j]
                    kept.add(i)
            assert torch.allclose(out_a[0, k], work_a[0], atol=1e-6)
            assert torch.allclose(out_t[0, k], work_t[0], atol=1e-6)
            # must-resample ankle always takes the new control
            assert torch.allclose(out_a[0, k, 0, 0], new_a[0, k, 0, 0])
            for i in range(n_l * n_j):
                l, j = divmod(i, n_j)
                assert bool(changed[0, k, l, j]) == (i not in kept)

    # thresh <= 0 keeps every ongoing ankle; thresh >= 1 changes every ankle
    out_a, _, _, changed = actor.sequential_gate_ankle_controls(
        params, curr_a, curr_t, curr_s, new_a, new_t, new_s, must, cond_prob_threshold=0.0
    )
    assert not bool(changed.reshape(1, 5, -1)[..., 1:].any())
    assert torch.allclose(out_a[0, 0, 1:], curr_a[1:])
    out_a, _, _, changed = actor.sequential_gate_ankle_controls(
        params, curr_a, curr_t, curr_s, new_a, new_t, new_s, must, cond_prob_threshold=1.0
    )
    assert bool(changed.all())
    assert torch.allclose(out_a, new_a)


def test_marginal_mode_agent_skips_and_triggers_mcts(monkeypatch):
    """Agent skips MCTS while all ongoing ankles are compatible and triggers it on arrival / <threshold."""
    cfg = LAMCTSConfig(
        obs_dim=27, max_action_dim=8, n_sim=4, k_act=4,
        joint_ready_mode=True, marginal_control_mode=True,
        angle_tolerance_deg=2.0, max_limb_action_steps=0,
        control_cond_prob_threshold=0.0,
    )
    agent = LatentActionMCTSAgent(config=cfg, device="cpu")
    agent.set_episode_context(tweak_vector=np.zeros(18))
    calls = {"n": 0}
    orig = agent.mcts.search

    def counted(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(agent.mcts, "search", counted)

    obs = np.zeros(27, dtype=np.float32)
    for l_idx in range(4):
        obs[5 + 2 * l_idx] = 0.0
        obs[5 + 2 * l_idx + 1] = math.radians(50.0)
    act = agent.select_action(obs, deterministic=False)
    assert calls["n"] == 1 and agent._last_mcts_executed is True
    assert np.all(np.isfinite(act)) and act.shape == (8,)

    # All ankles moving toward far targets, threshold 0 -> never changed -> MCTS skipped
    agent._limb_target_angle_rad[:, 0] = math.radians(25.0)
    agent._limb_target_angle_rad[:, 1] = math.radians(70.0)
    agent._limb_start_angle_rad[:, 0] = 0.0
    agent._limb_start_angle_rad[:, 1] = math.radians(50.0)
    agent._limb_torque_mag[:, :] = 0.6
    agent._limb_stop_flag[:, :] = False
    agent._hinge_ready[:, :] = False
    agent._ankle_waiting_stop[:, :] = False
    calls["n"] = 0
    act = agent.select_action(obs, deterministic=False)
    assert calls["n"] == 0 and agent._last_mcts_executed is False
    assert not np.any(agent._last_ankle_resample_mask[:4])

    # One ankle (limb 1, ankle 1) arrives at its target -> MCTS triggered for that ankle
    obs2 = obs.copy()
    obs2[5 + 2 * 1 + 1] = math.radians(70.0)
    act = agent.select_action(obs2, deterministic=False)
    assert calls["n"] == 1 and agent._last_mcts_executed is True
    assert bool(agent._last_ankle_resample_mask[1, 1]) is True

    # Threshold 1.0 -> any ongoing ankle counts as incompatible -> MCTS triggered without arrival
    agent.cfg.control_cond_prob_threshold = 1.0
    agent._limb_target_angle_rad[:, 0] = math.radians(25.0)
    agent._limb_target_angle_rad[:, 1] = math.radians(70.0)
    agent._limb_start_angle_rad[:, 0] = 0.0
    agent._limb_start_angle_rad[:, 1] = math.radians(50.0)
    agent._hinge_ready[:, :] = False
    agent._ankle_waiting_stop[:, :] = False
    agent._limb_stop_flag[:, :] = False
    calls["n"] = 0
    agent.select_action(obs, deterministic=False)
    assert calls["n"] == 1


def test_marginal_control_per_joint_peak_sep_and_torque_floor() -> None:
    """Options A & B: per-joint separation on angle_mu + torque_mu and annealed torque_mu floor."""
    from la_mcts.backbone import SelfAttentionBackbone
    from la_mcts.gmm_heads import MultiPeakGMMActorHead, SupportCriticHead
    from la_mcts.rep_trainer import ModelRepresentationTrainer

    torch.manual_seed(0)
    B, K, D, A, M = 2, 1, 16, 8, 3
    bb = SelfAttentionBackbone(
        obs_dim=27, k_tok=4, d_model=16, n_heads=2, l_enc=1, latent_dim=D, context_dim=18, history_len=2, max_action_dim=A
    )
    actor = MultiPeakGMMActorHead(
        latent_dim=D,
        action_dim=A,
        num_peaks=M,
        joint_ready_mode=True,
        marginal_control_mode=True,
        use_morphological_limbs=True,
        joints_per_limb=2,
        log_std_bounds=(-2.0, -0.15),
    )
    critic = SupportCriticHead(latent_dim=D, use_categorical=True, support_min=-10.0, support_max=10.0, num_bins=21)
    trainer = ModelRepresentationTrainer(latent_dim=D, action_dim=A, num_blocks=1, proj_dim=16, pred_dim=16)

    obs_seq = torch.zeros(B, K + 1, 27)
    act_seq = torch.zeros(B, K, A)
    rew_seq = torch.zeros(B, K)
    val_seq = torch.zeros(B, K + 1)
    samp = torch.zeros(B, K + 1, 4, A)
    weights = torch.full((B, K + 1, 4), 0.25)

    def _run_with_custom_params(
        angle_mu_val: torch.Tensor,
        torque_mu_val: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        lambda_torque_floor: float = 0.0,
        peak_probs_val: torch.Tensor | None = None,
    ) -> dict:
        orig_fn = actor.compute_log_prob_pre_tanh_and_entropy

        def _wrapped(z_t, actions, **kwargs):
            out = orig_fn(z_t, actions, **kwargs)
            n = z_t.shape[0]
            reg = actor._last_marginal_reg
            assert reg is not None
            assert "peak_probs" in reg and reg["peak_probs"].shape == (n, M)
            am = angle_mu_val.unsqueeze(0).expand(n, -1, -1).clone().requires_grad_(True)
            tm = torque_mu_val.unsqueeze(0).expand(n, -1, -1).clone().requires_grad_(True)
            new_reg = {
                "angle_mu": am,
                "torque_mu": tm,
                "angle_std_mix": reg["angle_std_mix"],
                "torque_std_mix": reg["torque_std_mix"],
                "mask": reg["mask"],
            }
            if peak_probs_val is not None:
                new_reg["peak_probs"] = peak_probs_val.unsqueeze(0).expand(n, -1).clone()
            actor._last_marginal_reg = new_reg
            return out

        actor.compute_log_prob_pre_tanh_and_entropy = _wrapped
        try:
            _, metrics = trainer.compute_unrolled_loss(
                obs_seq=obs_seq,
                action_seq=act_seq,
                reward_seq=rew_seq,
                target_value_seq=val_seq,
                mcts_policy_samples=samp,
                mcts_policy_weights=weights,
                backbone=bb,
                actor_head=actor,
                critic_head=critic,
                action_mask=action_mask,
                lambda_peak_sep=0.5,
                min_peak_separation=0.35,
                torque_mu_floor=-1.2,
                lambda_torque_floor=lambda_torque_floor,
            )
            assert actor._last_marginal_reg is None
            return metrics
        finally:
            actor.compute_log_prob_pre_tanh_and_entropy = orig_fn

    # Case 1: Angle peaks widely separated, torque peaks ALL collapsed at 0.0
    ang_sep = torch.tensor([[-0.9] * A, [0.0] * A, [0.9] * A])
    trq_col = torch.zeros(M, A)
    m_col = _run_with_custom_params(ang_sep, trq_col)
    assert m_col["loss_peak_sep"] > 0.05

    # Case 2: Only L0_ankle (idx 1) has wide separation (0.70+) while L1..L3 ankles are collapsed.
    # Old cross-leg RMS gave rms([0.7, 0, 0, 0]) == 0.35 -> 0 penalty; per-joint must penalize.
    trq_single = torch.zeros(M, A)
    trq_single[:, 1] = torch.tensor([-2.0, 0.0, 2.0])
    ang_single = torch.zeros(M, A)
    ang_single[:, 1] = torch.tensor([-2.0, 0.0, 2.0])
    m_single = _run_with_custom_params(ang_single, trq_single)
    assert m_single["loss_peak_sep"] > 0.10

    # Case 3 (Option B): L1..L3 torque_mu collapsed below -1.2 (tanh saturation zone)
    trq_low = torch.full((M, A), -2.5)
    trq_low[:, 1] = 0.5
    m_floor_on = _run_with_custom_params(ang_sep, trq_low, lambda_torque_floor=0.25)
    m_floor_off = _run_with_custom_params(ang_sep, trq_low, lambda_torque_floor=0.0)
    assert m_floor_on["loss_torque_floor"] > 0.10
    assert m_floor_off["loss_torque_floor"] == 0.0

    # Case 4: Masking out L3 (idx 6, 7) excludes it from torque_mu floor penalty
    trq_only_l3_low = torch.zeros(M, A)
    trq_only_l3_low[:, 6:8] = -2.5
    mask_3leg = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.float32)
    m_masked = _run_with_custom_params(
        ang_sep, trq_only_l3_low, action_mask=mask_3leg, lambda_torque_floor=0.25
    )
    assert m_masked["loss_torque_floor"] == 0.0

    # Case 5 (Option 2): Probability-weighted expected torque_mu floor catches a
    # collapsed limb hiding behind a low-probability dummy high-torque peak.
    trq_dummy_peak = torch.tensor([[0.5] * A, [-2.5] * A, [-2.5] * A])
    p_dead_dummy = torch.tensor([0.01, 0.495, 0.495])
    p_active_peak = torch.tensor([0.98, 0.01, 0.01])
    m_dummy = _run_with_custom_params(
        ang_sep, trq_dummy_peak, lambda_torque_floor=0.25, peak_probs_val=p_dead_dummy
    )
    m_active = _run_with_custom_params(
        ang_sep, trq_dummy_peak, lambda_torque_floor=0.25, peak_probs_val=p_active_peak
    )
    # E_p[torque_mu] = 0.01*0.5 + 0.99*(-2.5) = -2.47 < -1.2 -> penalized
    assert m_dummy["loss_torque_floor"] > 0.25
    # E_p[torque_mu] = 0.98*0.5 + 0.02*(-2.5) = +0.44 > -1.2 -> 0 penalty
    assert m_active["loss_torque_floor"] == 0.0


def test_default_torque_mu_floor_is_raised_option_a() -> None:
    """Option A: default torque_mu_floor is -0.4 (~31% torque) in dataclass and YAML."""
    from config import SystemConfig, load_config

    assert SystemConfig().la_mcts.torque_mu_floor == pytest.approx(-0.4)
    y_cfg = load_config("config/default_config.yaml")
    assert y_cfg.la_mcts.torque_mu_floor == pytest.approx(-0.4)
    assert y_cfg.brl.warmup_episodes == 400
    assert y_cfg.brl.warmup_target_survival_steps == pytest.approx(900.0)
    assert y_cfg.run.arena_start_episode == 50


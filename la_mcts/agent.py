"""Trainable Latent-Action MCTS Agent with Trajectory Replay Buffer and Reanalyze."""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
import math
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from brl_core.interfaces import AbstractBRLSolverAgent
from config import LAMCTSConfig
from la_mcts.backbone import SelfAttentionBackbone, combine_cumulative_rep, min_max_normalize
from la_mcts.gmm_heads import MultiPeakGMMActorHead, SupportCriticHead
from la_mcts.rep_trainer import ModelRepresentationTrainer
from la_mcts.sampled_mcts import SampledContinuousMCTS


@dataclass
class EpisodeTrajectory:
    """Stores a single episode's transitions and MCTS targets for K-step unroll training."""

    obs: List[np.ndarray] = field(default_factory=list)
    actions: List[np.ndarray] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    mcts_values: List[float] = field(default_factory=list)
    mcts_policy_samples: List[np.ndarray] = field(default_factory=list)
    mcts_policy_weights: List[np.ndarray] = field(default_factory=list)
    mcts_joint_commands: List[Optional[np.ndarray]] = field(default_factory=list)
    context: np.ndarray = field(
        default_factory=lambda: np.zeros(18, dtype=np.float32)
    )
    action_mask: np.ndarray = field(
        default_factory=lambda: np.ones(17, dtype=np.float32)
    )
    limb_kinematics: Optional[np.ndarray] = None
    limb_kinematics_seq: List[Optional[np.ndarray]] = field(default_factory=list)
    executed_controls: List[Optional[np.ndarray]] = field(default_factory=list)
    terminated: bool = True
    truncated: bool = False

    def __len__(self) -> int:
        return len(self.rewards)


def build_step_history(
    traj: EpisodeTrajectory,
    step: int,
    history_len: int,
    obs_dim: int,
    max_action_dim: int,
) -> np.ndarray:
    """Builds a flattened [history_len * (obs_dim + max_action_dim)] array of transitions before step."""
    trans_dim = obs_dim + max_action_dim
    hist = np.zeros((history_len, trans_dim), dtype=np.float32)
    for slot_idx, t in enumerate(range(step - history_len, step)):
        if 0 <= t < len(traj):
            o = traj.obs[t]
            if o.shape[0] < obs_dim:
                o = np.pad(o, (0, obs_dim - o.shape[0]))
            elif o.shape[0] > obs_dim:
                o = o[:obs_dim]

            a = traj.actions[t]
            if a.shape[0] < max_action_dim:
                a = np.pad(a, (0, max_action_dim - a.shape[0]))
            elif a.shape[0] > max_action_dim:
                a = a[:max_action_dim]

            hist[slot_idx, :obs_dim] = o
            hist[slot_idx, obs_dim:] = a
    return hist.reshape(-1)


def build_step_hist_limb_kinematics(
    traj: EpisodeTrajectory,
    step: int,
    history_len: int,
) -> Optional[np.ndarray]:
    """Builds a (history_len, max_limbs, kin_dim) array aligned to build_step_history slots.

    Returns None if no valid 2D limb_kinematics exist in the history window.
    """
    slots: List[Optional[np.ndarray]] = []
    max_limbs = 0
    kin_dim: Optional[int] = None
    for t in range(step - history_len, step):
        if 0 <= t < len(traj):
            sk = (
                traj.limb_kinematics_seq[t]
                if t < len(traj.limb_kinematics_seq)
                else traj.limb_kinematics
            )
            if sk is None:
                sk = traj.limb_kinematics
            if sk is not None:
                arr = np.asarray(sk, dtype=np.float32)
                if arr.ndim == 2 and arr.shape[0] > 0:
                    if kin_dim is None:
                        kin_dim = int(arr.shape[1])
                    if int(arr.shape[1]) == kin_dim:
                        max_limbs = max(max_limbs, int(arr.shape[0]))
                        slots.append(arr)
                        continue
        slots.append(None)

    if kin_dim is None or max_limbs == 0:
        return None
    out = np.zeros((history_len, max_limbs, kin_dim), dtype=np.float32)
    for idx, arr in enumerate(slots):
        if arr is not None:
            out[idx, : arr.shape[0], :] = arr
    return out


class TrajectoryReplayBuffer:
    """Prioritized Trajectory Replay Buffer supporting K-step unrolls and MuZero Reanalyze."""

    def __init__(
        self,
        capacity_steps: int = 50000,
        unroll_steps: int = 5,
        td_steps: int = 5,
        gamma: float = 0.99,
        history_len: int = 4,
        obs_dim: int = 111,
        max_action_dim: int = 17,
        mcts_step_horizon: int = 6,
        critic_horizon_steps: int = 40,
    ) -> None:
        self.mcts_step_horizon = max(1, int(mcts_step_horizon))
        self.critic_horizon_steps = int(critic_horizon_steps)
        self.capacity_steps = capacity_steps
        self.unroll_steps = unroll_steps
        self.td_steps = td_steps
        self.gamma = gamma
        self.history_len = history_len
        self.obs_dim = obs_dim
        self.max_action_dim = max_action_dim
        self.trajectories: Deque[EpisodeTrajectory] = deque()
        self.total_steps: int = 0

    def __len__(self) -> int:
        return len(self.trajectories)

    def add_trajectory(self, traj: EpisodeTrajectory) -> None:
        if len(traj) == 0:
            return
        self.trajectories.append(traj)
        self.total_steps += len(traj)
        while self.total_steps > self.capacity_steps and len(self.trajectories) > 1:
            removed = self.trajectories.popleft()
            self.total_steps -= len(removed)

    def compute_td_target(self, traj: EpisodeTrajectory, idx: int) -> float:
        """Computes the value target at idx.

        With critic_horizon_steps > 0: undiscounted cumulative reward over the next H_V steps
        (exact; zero after a fall; tail-bootstrapped only for healthy time-limit truncations).
        Otherwise: legacy n_td-step bootstrapped target.
        """
        if self.critic_horizon_steps > 0:
            h_v = int(self.critic_horizon_steps)
            t_len = len(traj)
            end_s = min(t_len, idx + h_v)
            val = float(sum(float(traj.rewards[s]) for s in range(idx, end_s)))
            if (
                idx + h_v > t_len
                and traj.truncated
                and not traj.terminated
                and len(traj.mcts_values) >= t_len
            ):
                val += (float(h_v - (t_len - idx)) / float(h_v)) * float(
                    traj.mcts_values[t_len - 1]
                )
            return val
        return self._compute_legacy_td_target(traj, idx)

    def _compute_legacy_td_target(self, traj: EpisodeTrajectory, idx: int) -> float:
        """Computes n_td-step bootstrapped target value V_{t+k}^target."""
        T = len(traj)
        value_target = 0.0
        discount = 1.0
        for j in range(self.td_steps):
            step = idx + j
            if step < T:
                value_target += discount * float(traj.rewards[step])
                discount *= self.gamma
            else:
                break
        boot_idx = idx + self.td_steps
        if boot_idx < len(traj.mcts_values):
            value_target += discount * float(traj.mcts_values[boot_idx])
        return value_target

    def sample_unroll_batch(
        self,
        batch_size: int,
        device: torch.device,
        return_joint_commands: bool = False,
        return_controls: bool = False,
    ) -> Tuple[Any, ...]:
        """Samples a batch of K-step unroll windows from stored trajectories."""
        valid_trajs = [t for t in self.trajectories if len(t) >= 1]
        if not valid_trajs:
            raise ValueError("Replay buffer is empty.")

        K = self.unroll_steps
        obs_batch = []
        act_batch = []
        rew_batch = []
        val_batch = []
        samp_seqs: List[List[np.ndarray]] = []
        w_seqs: List[List[np.ndarray]] = []
        max_samp_k_cand = 1
        ctx_batch = []
        mask_batch = []
        hist_batch = []
        kin_seqs: List[List[np.ndarray]] = []
        kin_feat_dim: Optional[int] = None
        max_limbs_batch = 0
        kin_valid = True
        jcmd_seqs: List[List[np.ndarray]] = []
        jcmd_n_j: Optional[int] = None
        max_jcmd_limbs = 0
        jcmd_valid = True
        refs: List[Tuple[EpisodeTrajectory, int]] = []
        stride = max(1, int(self.mcts_step_horizon))
        ctrl_seqs: List[List[np.ndarray]] = []
        valid_rows: List[List[float]] = []
        ctrl_valid = True

        traj_indices = np.random.randint(0, len(valid_trajs), size=batch_size)
        for t_idx in traj_indices:
            traj = valid_trajs[int(t_idx)]
            T = len(traj)
            start = int(np.random.randint(0, T))
            refs.append((traj, start))

            obs_seq = []
            act_seq = []
            rew_seq = []
            val_seq = []
            samp_seq: List[np.ndarray] = []
            w_seq: List[np.ndarray] = []
            hist_seq = []
            kin_seq: List[np.ndarray] = []
            jcmd_seq: List[np.ndarray] = []
            ctrl_seq: List[np.ndarray] = []
            valid_row: List[float] = []

            for k in range(K + 1):
                raw_step = start + k * stride
                step = min(raw_step, T - 1)
                obs_seq.append(traj.obs[step])
                val_seq.append(self.compute_td_target(traj, step))
                raw_s = np.asarray(traj.mcts_policy_samples[step], dtype=np.float32)
                if raw_s.ndim == 1:
                    raw_s = raw_s[np.newaxis, :]
                if raw_s.shape[1] < self.max_action_dim:
                    raw_s = np.pad(raw_s, ((0, 0), (0, self.max_action_dim - raw_s.shape[1])))
                elif raw_s.shape[1] > self.max_action_dim:
                    raw_s = raw_s[:, : self.max_action_dim]
                raw_w = np.asarray(traj.mcts_policy_weights[step], dtype=np.float32).reshape(-1)
                max_samp_k_cand = max(max_samp_k_cand, int(raw_s.shape[0]))
                samp_seq.append(raw_s)
                w_seq.append(raw_w)
                hist_seq.append(
                    build_step_history(
                        traj,
                        raw_step,
                        self.history_len,
                        self.obs_dim,
                        self.max_action_dim,
                    )
                )
                step_kin = (
                    traj.limb_kinematics_seq[step]
                    if step < len(traj.limb_kinematics_seq)
                    else traj.limb_kinematics
                )
                if step_kin is None:
                    step_kin = traj.limb_kinematics
                if step_kin is None:
                    kin_valid = False
                else:
                    arr_k = np.asarray(step_kin, dtype=np.float32)
                    if arr_k.ndim != 2:
                        kin_valid = False
                    else:
                        if kin_feat_dim is None:
                            kin_feat_dim = int(arr_k.shape[1])
                        elif int(arr_k.shape[1]) != kin_feat_dim:
                            kin_valid = False
                        max_limbs_batch = max(max_limbs_batch, int(arr_k.shape[0]))
                        kin_seq.append(arr_k)

                step_jcmd = (
                    traj.mcts_joint_commands[step]
                    if step < len(traj.mcts_joint_commands)
                    else None
                )
                if step_jcmd is None:
                    jcmd_valid = False
                else:
                    arr_jc = np.asarray(step_jcmd, dtype=np.float32)
                    if arr_jc.ndim != 4 or arr_jc.shape[-1] != 3 or arr_jc.shape[0] < 1:
                        jcmd_valid = False
                    else:
                        if jcmd_n_j is None:
                            jcmd_n_j = int(arr_jc.shape[2])
                        elif int(arr_jc.shape[2]) != jcmd_n_j:
                            jcmd_valid = False
                        max_samp_k_cand = max(max_samp_k_cand, int(arr_jc.shape[0]))
                        max_jcmd_limbs = max(max_jcmd_limbs, int(arr_jc.shape[1]))
                        jcmd_seq.append(arr_jc)

                if k < K:
                    if raw_step < T:
                        act_seq.append(traj.actions[raw_step])
                        end_r = min(T, raw_step + stride)
                        rew_seq.append(
                            float(sum(float(traj.rewards[s]) for s in range(raw_step, end_r)))
                        )
                        valid_row.append(
                            1.0 if (raw_step + stride <= T or traj.terminated) else 0.0
                        )
                    else:
                        act_seq.append(np.zeros_like(traj.actions[-1]))
                        rew_seq.append(0.0)
                        valid_row.append(0.0)
                    ec_idx = min(raw_step, T - 1)
                    ec = (
                        traj.executed_controls[ec_idx]
                        if ec_idx < len(traj.executed_controls)
                        else None
                    )
                    if ec is None:
                        ctrl_valid = False
                    else:
                        ec_arr = np.asarray(ec, dtype=np.float32)
                        if ec_arr.ndim != 3 or ec_arr.shape[-1] != 3:
                            ctrl_valid = False
                        else:
                            ctrl_seq.append(ec_arr)

            obs_batch.append(np.stack(obs_seq, axis=0))
            act_batch.append(np.stack(act_seq, axis=0))
            rew_batch.append(np.array(rew_seq, dtype=np.float32))
            val_batch.append(np.array(val_seq, dtype=np.float32))
            samp_seqs.append(samp_seq)
            w_seqs.append(w_seq)
            ctx_batch.append(traj.context)
            mask_batch.append(traj.action_mask)
            hist_batch.append(np.stack(hist_seq, axis=0))
            if kin_valid:
                kin_seqs.append(kin_seq)
            if jcmd_valid:
                jcmd_seqs.append(jcmd_seq)
            ctrl_seqs.append(ctrl_seq)
            valid_rows.append(valid_row)

        samples_batch = []
        weights_batch = []
        for s_seq, w_seq in zip(samp_seqs, w_seqs):
            aligned_s = []
            aligned_w = []
            for raw_s, raw_w in zip(s_seq, w_seq):
                n_r = int(raw_s.shape[0])
                if n_r != max_samp_k_cand:
                    r_idx = np.arange(max_samp_k_cand) % max(1, n_r)
                    raw_s = raw_s[r_idx]
                    raw_w = raw_w[np.arange(max_samp_k_cand) % max(1, raw_w.shape[0])]
                elif raw_w.shape[0] != max_samp_k_cand:
                    raw_w = raw_w[np.arange(max_samp_k_cand) % max(1, raw_w.shape[0])]
                w_sum = float(np.sum(raw_w))
                if w_sum > 1e-8 and np.isfinite(w_sum):
                    raw_w = (raw_w / w_sum).astype(np.float32)
                else:
                    raw_w = np.full(
                        max_samp_k_cand, 1.0 / float(max_samp_k_cand), dtype=np.float32
                    )
                aligned_s.append(raw_s)
                aligned_w.append(raw_w)
            samples_batch.append(np.stack(aligned_s, axis=0))
            weights_batch.append(np.stack(aligned_w, axis=0))

        kin_tensor: Optional[torch.Tensor] = None
        if (
            kin_valid
            and len(kin_seqs) == len(traj_indices)
            and max_limbs_batch > 0
            and kin_feat_dim is not None
        ):
            kin_batch = []
            for seq in kin_seqs:
                padded_seq = []
                for arr_k in seq:
                    if arr_k.shape[0] < max_limbs_batch:
                        pad_rows = max_limbs_batch - arr_k.shape[0]
                        arr_k = np.pad(arr_k, ((0, pad_rows), (0, 0)))
                    padded_seq.append(arr_k)
                kin_batch.append(np.stack(padded_seq, axis=0))
            kin_tensor = torch.as_tensor(
                np.stack(kin_batch), dtype=torch.float32, device=device
            )

        jcmd_tensor: Optional[torch.Tensor] = None
        if (
            jcmd_valid
            and len(jcmd_seqs) == len(traj_indices)
            and max_jcmd_limbs > 0
            and jcmd_n_j is not None
        ):
            jcmd_batch = []
            for seq in jcmd_seqs:
                padded_jc = []
                for arr_jc in seq:
                    if arr_jc.shape[0] != max_samp_k_cand:
                        r_idx = np.arange(max_samp_k_cand) % max(1, arr_jc.shape[0])
                        arr_jc = arr_jc[r_idx]
                    if arr_jc.shape[1] < max_jcmd_limbs:
                        pad_l = max_jcmd_limbs - arr_jc.shape[1]
                        pad_arr = np.zeros(
                            (arr_jc.shape[0], pad_l, arr_jc.shape[2], 3), dtype=np.float32
                        )
                        pad_arr[..., 1] = 0.5
                        arr_jc = np.concatenate([arr_jc, pad_arr], axis=1)
                    padded_jc.append(arr_jc)
                jcmd_batch.append(np.stack(padded_jc, axis=0))
            jcmd_tensor = torch.as_tensor(
                np.stack(jcmd_batch), dtype=torch.float32, device=device
            )

        ctrl_tensor: Optional[torch.Tensor] = None
        if ctrl_valid and ctrl_seqs and all(len(s) == K for s in ctrl_seqs) and K > 0:
            max_l = max(a.shape[0] for s in ctrl_seqs for a in s)
            max_j = max(a.shape[1] for s in ctrl_seqs for a in s)
            ctrl_batch = []
            for s in ctrl_seqs:
                padded_c = []
                for a in s:
                    out_c = np.zeros((max_l, max_j, 3), dtype=np.float32)
                    out_c[..., 1] = 0.5
                    out_c[: a.shape[0], : a.shape[1]] = a
                    padded_c.append(out_c)
                ctrl_batch.append(np.stack(padded_c, axis=0))
            ctrl_tensor = torch.as_tensor(np.stack(ctrl_batch), dtype=torch.float32, device=device)
        valid_tensor = torch.as_tensor(
            np.asarray(valid_rows, dtype=np.float32).reshape(len(valid_rows), K),
            dtype=torch.float32,
            device=device,
        )

        base_out = (
            torch.as_tensor(np.stack(obs_batch), dtype=torch.float32, device=device),
            torch.as_tensor(np.stack(act_batch), dtype=torch.float32, device=device),
            torch.as_tensor(np.stack(rew_batch), dtype=torch.float32, device=device),
            torch.as_tensor(np.stack(val_batch), dtype=torch.float32, device=device),
            torch.as_tensor(
                np.stack(samples_batch), dtype=torch.float32, device=device
            ),
            torch.as_tensor(
                np.stack(weights_batch), dtype=torch.float32, device=device
            ),
            torch.as_tensor(np.stack(ctx_batch), dtype=torch.float32, device=device),
            torch.as_tensor(np.stack(mask_batch), dtype=torch.float32, device=device),
            torch.as_tensor(np.stack(hist_batch), dtype=torch.float32, device=device),
            kin_tensor,
            refs,
        )
        if return_controls:
            return (*base_out, jcmd_tensor, ctrl_tensor, valid_tensor)
        if return_joint_commands:
            return (*base_out, jcmd_tensor)
        return base_out


class LatentActionMCTSAgent(AbstractBRLSolverAgent):
    """Complete Framework 1 Agent combining Backbone, GMM Heads, Rep Trainer, and MCTS."""

    def __init__(
        self,
        config: Optional[LAMCTSConfig] = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.cfg = config or LAMCTSConfig()
        self.device = torch.device(device)

        self.backbone = SelfAttentionBackbone(
            obs_dim=self.cfg.obs_dim,
            k_tok=self.cfg.k_tok,
            d_model=self.cfg.d_model,
            n_heads=self.cfg.n_heads,
            l_enc=self.cfg.l_enc,
            latent_dim=self.cfg.latent_dim,
            context_dim=self.cfg.context_dim,
            history_len=self.cfg.history_len,
            max_action_dim=self.cfg.max_action_dim,
        ).to(self.device)

        use_joint_ready = (
            bool(getattr(self.cfg, "joint_ready_mode", True))
            and (self.cfg.obs_dim in (27, 105))
            and self.cfg.max_action_dim >= 8
        )
        self.actor_head = MultiPeakGMMActorHead(
            latent_dim=self.cfg.latent_dim,
            action_dim=self.cfg.max_action_dim,
            num_peaks=self.cfg.num_peaks,
            log_std_bounds=self.cfg.log_std_bounds,
            joints_per_limb=(2 if self.cfg.obs_dim <= 35 else None),
            joint_ready_mode=use_joint_ready,
            num_angle_peaks=int(getattr(self.cfg, "num_angle_peaks", 2)),
            num_torque_peaks=int(getattr(self.cfg, "num_torque_peaks", self.cfg.num_peaks)),
            servo_kp_deg=float(getattr(self.cfg, "servo_kp_deg", 15.0)),
            servo_kd=float(getattr(self.cfg, "servo_kd", 0.02)),
            marginal_control_mode=bool(getattr(self.cfg, "marginal_control_mode", True)),
            control_cond_prob_threshold=float(
                getattr(self.cfg, "control_cond_prob_threshold", 0.10)
            ),
        ).to(self.device)

        self.critic_head = SupportCriticHead(
            latent_dim=self.cfg.latent_dim,
            use_categorical=self.cfg.use_categorical_critic,
            support_min=self.cfg.support_min,
            support_max=self.cfg.support_max,
            num_bins=self.cfg.num_bins,
        ).to(self.device)

        latent_ema_decay = float(getattr(self.cfg, "latent_ema_decay", 0.4))
        self.rep_trainer = ModelRepresentationTrainer(
            latent_dim=self.cfg.latent_dim,
            action_dim=self.cfg.max_action_dim,
            num_blocks=self.cfg.l_dyn,
            proj_dim=self.cfg.proj_dim,
            pred_dim=self.cfg.pred_dim,
            beta_mse=self.cfg.beta_mse,
            latent_ema_decay=latent_ema_decay,
            mcts_step_horizon=int(getattr(self.cfg, "mcts_step_horizon", 6)),
            critic_horizon_steps=int(getattr(self.cfg, "critic_horizon_steps", 40)),
        ).to(self.device)

        # EMA target networks for stable n-step TD bootstrapping and representation targets
        self.target_backbone = copy.deepcopy(self.backbone).to(self.device)
        self.target_critic_head = copy.deepcopy(self.critic_head).to(self.device)
        self.target_projector = copy.deepcopy(
            self.rep_trainer.consistency_head.projector
        ).to(self.device)
        for mod in (self.target_backbone, self.target_critic_head, self.target_projector):
            mod.eval()
            mod.requires_grad_(False)

        self.mcts = SampledContinuousMCTS(
            actor_head=self.actor_head,
            critic_head=self.critic_head,
            rep_trainer=self.rep_trainer,
            n_sim=self.cfg.n_sim,
            k_act=self.cfg.k_act,
            gamma=self.cfg.gamma,
            c_1=self.cfg.c_1,
            c_2=self.cfg.c_2,
            root_tau_beta=self.cfg.root_tau_beta,
            inner_tau_beta=self.cfg.inner_tau_beta,
            tau_act=self.cfg.tau_act_train,
            root_dirichlet_alpha=getattr(self.cfg, "root_dirichlet_alpha", 0.3),
            root_exploration_fraction=getattr(self.cfg, "root_exploration_fraction", 0.0),
            latent_ema_decay=latent_ema_decay,
            mcts_step_horizon=int(getattr(self.cfg, "mcts_step_horizon", 6)),
            critic_horizon_steps=int(getattr(self.cfg, "critic_horizon_steps", 40)),
        )

        params = (
            list(self.backbone.parameters())
            + list(self.actor_head.parameters())
            + list(self.critic_head.parameters())
            + list(self.rep_trainer.parameters())
        )
        self.optimizer = optim.AdamW(params, lr=self.cfg.lr, weight_decay=1e-5)

        self.replay_buffer = TrajectoryReplayBuffer(
            capacity_steps=self.cfg.buffer_capacity,
            unroll_steps=self.cfg.unroll_steps,
            td_steps=self.cfg.td_steps,
            gamma=self.cfg.gamma,
            history_len=self.cfg.history_len,
            obs_dim=self.cfg.obs_dim,
            max_action_dim=self.cfg.max_action_dim,
            mcts_step_horizon=int(getattr(self.cfg, "mcts_step_horizon", 6)),
            critic_horizon_steps=int(getattr(self.cfg, "critic_horizon_steps", 40)),
        )

        # Active episode state
        self.current_context = np.zeros(self.cfg.context_dim, dtype=np.float32)
        self.current_action_mask = np.ones(self.cfg.max_action_dim, dtype=np.float32)
        self.current_limb_kinematics: Optional[np.ndarray] = None
        self.episode_history_deque: Deque[Tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=self.cfg.history_len
        )
        self._running_prev_cum: Optional[torch.Tensor] = None
        self._pending_history_step: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.current_trajectory = EpisodeTrajectory(
            context=self.current_context.copy(),
            action_mask=self.current_action_mask.copy(),
            limb_kinematics=None,
        )
        self._last_mcts_info: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
        self._last_mcts_joint_commands: Optional[np.ndarray] = None
        self.last_executed_joint_command: Optional[np.ndarray] = None
        self._last_limb_kinematics: Optional[np.ndarray] = None
        self._latent_noise_unit: Optional[torch.Tensor] = None
        self._committed_peak: Optional[int] = None
        self._mode_hold_remaining: int = 0
        self._max_tracked_limbs = max(4, self.cfg.max_action_dim // 2)
        self._reset_joint_ready_state()
        self.total_transitions_observed: int = 0
        self.exploration_progress: float = 0.0
        self._diagnostics: Dict[str, float] = {
            "v_s0": 0.0,
            "td_error": 0.0,
            "loss_total": 0.0,
            "loss_rep": 0.0,
            "policy_std": float(self.cfg.min_policy_std_target),
            "policy_entropy": 0.0,
            "peak_entropy": 0.0,
            "exploration_scale": 1.0,
            "exploration_progress": 0.0,
            "effective_std_target": float(self.cfg.min_policy_std_target),
            "effective_tau_act": float(self.cfg.tau_act_train),
            "effective_latent_noise_std": float(getattr(self.cfg, "latent_noise_std", 0.08)),
            "effective_lambda_peak_ent": float(getattr(self.cfg, "lambda_peak_ent", 0.15)),
            "effective_lambda_torque_floor": max(
                0.0, float(getattr(self.cfg, "lambda_torque_floor", 0.25))
            ),
            "critic_warmup_scale": (
                1.0 if int(getattr(self.cfg, "critic_warmup_steps", 5000)) <= 0 else 0.15
            ),
        }

    def set_exploration_progress(self, progress: float) -> None:
        """Updates return-driven exploration progress alpha in [0, 1]."""
        self.exploration_progress = float(np.clip(progress, 0.0, 1.0))
        self._diagnostics["exploration_progress"] = self.exploration_progress
        self._diagnostics["effective_std_target"] = self.get_current_std_target()
        self._diagnostics["effective_tau_act"] = self.get_current_tau_act_train()
        self._diagnostics["effective_latent_noise_std"] = self.get_current_latent_noise_std()
        self._diagnostics["effective_lambda_peak_ent"] = self.get_current_lambda_peak_ent()
        self._diagnostics["effective_lambda_torque_floor"] = (
            self.get_current_lambda_torque_floor()
        )

    def get_current_lambda_torque_floor(self) -> float:
        """Returns the annealed torque_mu floor penalty weight (decays to 0 with exploration progress)."""
        base = float(getattr(self.cfg, "lambda_torque_floor", 0.25))
        return max(0.0, base * (1.0 - float(self.exploration_progress)))

    def get_current_std_target(self) -> float:
        """Returns the annealed policy std floor target interpolating from start to end with exploration progress."""
        start = float(self.cfg.min_policy_std_target)
        end = float(getattr(self.cfg, "min_policy_std_target_end", start))
        return float(start + self.exploration_progress * (end - start))

    def get_current_tau_act_train(self) -> float:
        """Returns the annealed training MCTS action selection temperature."""
        start = float(self.cfg.tau_act_train)
        end = float(getattr(self.cfg, "tau_act_train_end", start))
        return float(start + self.exploration_progress * (end - start))

    def get_current_root_exploration_fraction(self) -> float:
        """Returns the annealed MCTS root Dirichlet noise fraction."""
        start = float(self.cfg.root_exploration_fraction)
        end = float(getattr(self.cfg, "root_exploration_fraction_end", start))
        return float(start + self.exploration_progress * (end - start))

    def get_current_latent_noise_std(self) -> float:
        """Returns annealed global latent exploration std in z-space (Point A)."""
        start = float(getattr(self.cfg, "latent_noise_std", 0.08))
        end = float(getattr(self.cfg, "latent_noise_std_end", 0.0))
        return float(max(0.0, start + self.exploration_progress * (end - start)))

    def get_current_mode_hold_steps(self) -> int:
        """Returns annealed K-step mode commitment horizon (Point B)."""
        start = max(1, int(getattr(self.cfg, "mode_hold_steps", 8)))
        eff = 1.0 + (1.0 - self.exploration_progress) * float(start - 1)
        return max(1, int(round(eff)))

    def get_current_mode_commitment_prob(self) -> float:
        """Returns annealed probability mass mixed onto committed GMM peak (Point B)."""
        start = float(getattr(self.cfg, "mode_commitment_prob", 0.70))
        return float(max(0.0, start * (1.0 - self.exploration_progress)))

    def get_current_lambda_peak_ent(self) -> float:
        """Returns annealed GMM mixture-weight entropy regularization weight (Point C)."""
        start = float(getattr(self.cfg, "lambda_peak_ent", 0.15))
        end = float(getattr(self.cfg, "lambda_peak_ent_end", 0.02))
        return float(max(0.0, start + self.exploration_progress * (end - start)))

    def get_current_peak_entropy_floor_ratio(self) -> float:
        """Returns annealed fraction of uniform mixture entropy log(M) enforced early (Point C)."""
        start = float(getattr(self.cfg, "peak_entropy_floor_ratio", 0.70))
        return float(max(0.0, start * (1.0 - self.exploration_progress)))

    def get_current_lambda_peak_sep(self) -> float:
        """Returns annealed pairwise GMM peak-mean separation regularization weight."""
        start = float(getattr(self.cfg, "lambda_peak_sep", 0.25))
        end = float(getattr(self.cfg, "lambda_peak_sep_end", 0.05))
        return float(max(0.0, start + self.exploration_progress * (end - start)))

    def get_critic_warmup_scale(self) -> float:
        """Returns [0.15, 1.0] critic pre-conditioning ramp factor over critic_warmup_steps (Point D)."""
        warmup_steps = int(getattr(self.cfg, "critic_warmup_steps", 5000))
        if warmup_steps <= 0:
            return 1.0
        obs_steps = max(
            int(self.total_transitions_observed), int(self.replay_buffer.total_steps)
        )
        return float(np.clip(max(0.15, float(obs_steps) / float(warmup_steps)), 0.15, 1.0))

    def get_current_q_advantage_weight(self) -> float:
        """Returns Q-advantage sharpening weight in MCTS policy selection scaled by critic warmup (Point D)."""
        return float(4.0 * self.get_critic_warmup_scale())

    def _refresh_latent_noise(self, rho: float = 0.5) -> None:
        """Updates temporally correlated unit-scale latent noise direction in z-space (Point A)."""
        eps = torch.randn(self.cfg.latent_dim, device=self.device, dtype=torch.float32)
        if self._latent_noise_unit is None:
            self._latent_noise_unit = eps
        else:
            blend = math.sqrt(max(0.0, 1.0 - rho * rho))
            self._latent_noise_unit = rho * self._latent_noise_unit + blend * eps

    def _get_actor_latent_root(
        self,
        z_root: torch.Tensor,
        prev_cum_root: Optional[torch.Tensor],
        ema_decay: float,
    ) -> Optional[torch.Tensor]:
        """Builds coherent perturbed latent intention z_actor for Network 2 without altering Critic z_cum (Point A)."""
        latent_std = self.get_current_latent_noise_std()
        if latent_std <= 1e-6 or self._latent_noise_unit is None:
            return None
        z_cum_root = combine_cumulative_rep(z_root, prev_cum_root, alpha=ema_decay)
        return min_max_normalize(
            z_cum_root + latent_std * self._latent_noise_unit, eps=1e-6
        )

    def _reset_joint_ready_state(
        self, joint_ranges_rad: Optional[np.ndarray] = None
    ) -> None:
        """Resets per-limb multi-step target-angle, positive-torque, and stop execution state."""
        n_l = int(self._max_tracked_limbs)
        self._joint_ready_initialized: bool = False
        self._limb_target_angle_norm = np.zeros((n_l, 2), dtype=np.float32)
        self._limb_target_angle_rad = np.zeros((n_l, 2), dtype=np.float32)
        self._limb_start_angle_rad = np.zeros((n_l, 2), dtype=np.float32)
        self._limb_torque_mag = np.zeros((n_l, 2), dtype=np.float32)
        self._limb_stop_flag = np.zeros((n_l, 2), dtype=bool)
        self._hinge_ready = np.ones((n_l, 2), dtype=bool)
        self._limb_waiting_stop = np.zeros(n_l, dtype=bool)
        self._limb_steps_active = np.zeros(n_l, dtype=np.int32)
        self._ankle_waiting_stop = np.zeros((n_l, 2), dtype=bool)
        self._ankle_steps_active = np.zeros((n_l, 2), dtype=np.int32)
        self._last_ankle_resample_mask = np.ones((n_l, 2), dtype=bool)
        self._last_resample_mask = np.ones(n_l, dtype=bool)
        self._limb_prev_angle_log_prob = np.full(n_l, -np.inf, dtype=np.float32)
        self._limb_prev_torque_log_prob = np.full(n_l, -np.inf, dtype=np.float32)
        self._last_mcts_executed: bool = False
        ranges = np.zeros((n_l, 2, 2), dtype=np.float32)
        ranges[:, 0, 0] = math.radians(-30.0)
        ranges[:, 0, 1] = math.radians(30.0)
        ranges[:, 1, 0] = math.radians(30.0)
        ranges[:, 1, 1] = math.radians(70.0)
        if joint_ranges_rad is not None:
            jr = np.asarray(joint_ranges_rad, dtype=np.float32)
            if jr.ndim == 3 and jr.shape[1] >= 2 and jr.shape[2] == 2:
                n_copy = min(n_l, jr.shape[0])
                ranges[:n_copy] = jr[:n_copy, :2, :]
        self._joint_ranges_rad = ranges
        if hasattr(self, "actor_head"):
            self.actor_head.set_active_joint_ready_context()

    def _extract_current_joint_angles_rad(
        self,
        obs_aligned: np.ndarray,
        n_limbs: int,
        live_limb_kinematics: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Extracts (n_limbs, 2) current [hip, ankle] joint angles in radians uniformly from
        live `limb_kinematics` (>=19D) when provided, falling back to canonical Ant `obs`.
        """
        angles = np.zeros((n_limbs, 2), dtype=np.float32)
        if (
            live_limb_kinematics is not None
            and np.ndim(live_limb_kinematics) == 2
            and live_limb_kinematics.shape[1] >= 19
        ):
            n_copy = min(n_limbs, int(live_limb_kinematics.shape[0]), int(self._joint_ranges_rad.shape[0]))
            r_min = self._joint_ranges_rad[:n_copy, :, 0]
            r_max = self._joint_ranges_rad[:n_copy, :, 1]
            mid = 0.5 * (r_min + r_max)
            half = np.maximum(0.5 * (r_max - r_min), 1e-6)
            angles[:n_copy] = mid + np.clip(live_limb_kinematics[:n_copy, 17:19], -1.0, 1.0) * half
            return angles

        if obs_aligned.shape[0] >= 13:
            n_copy = min(n_limbs, 4)
            angles[:n_copy] = obs_aligned[5 : 5 + 2 * n_copy].reshape(n_copy, 2)
        return angles

    def _extract_current_joint_vels_rad(
        self,
        obs_aligned: np.ndarray,
        n_limbs: int,
        live_limb_kinematics: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Extracts (n_limbs, 2) current [hip, ankle] joint angular velocities in rad/s."""
        qvels = np.zeros((n_limbs, 2), dtype=np.float32)
        if (
            live_limb_kinematics is not None
            and np.ndim(live_limb_kinematics) == 2
            and live_limb_kinematics.shape[1] >= 22
        ):
            n_copy = min(n_limbs, int(live_limb_kinematics.shape[0]))
            qvn = np.clip(live_limb_kinematics[:n_copy, 20:22], -0.999, 0.999)
            qvels[:n_copy] = 10.0 * np.arctanh(qvn)
            return qvels

        if obs_aligned.shape[0] >= 27:
            n_copy = min(n_limbs, 4)
            qvels[:n_copy] = obs_aligned[19 : 19 + 2 * n_copy].reshape(n_copy, 2)
        return qvels

    def set_episode_context(
        self,
        tweak_vector: Optional[np.ndarray] = None,
        action_mask: Optional[np.ndarray] = None,
        limb_kinematics: Optional[np.ndarray] = None,
        joint_ranges_rad: Optional[np.ndarray] = None,
    ) -> None:
        """Sets the context token (normalized tweak vector w_e / 1000), morphology mask, and limb kinematics."""
        if tweak_vector is not None:
            norm_w = np.asarray(tweak_vector, dtype=np.float32) / 1000.0
            if norm_w.shape[0] < self.cfg.context_dim:
                norm_w = np.pad(norm_w, (0, self.cfg.context_dim - norm_w.shape[0]))
            self.current_context = norm_w[: self.cfg.context_dim].copy()
        if action_mask is not None:
            mask = np.asarray(action_mask, dtype=np.float32)
            if mask.shape[0] < self.cfg.max_action_dim:
                mask = np.pad(mask, (0, self.cfg.max_action_dim - mask.shape[0]))
            self.current_action_mask = mask[: self.cfg.max_action_dim].copy()
        if limb_kinematics is not None:
            self.current_limb_kinematics = np.asarray(limb_kinematics, dtype=np.float32).copy()
            self._last_limb_kinematics = self.current_limb_kinematics.copy()
        else:
            self._last_limb_kinematics = None

        self.episode_history_deque.clear()
        self._running_prev_cum = None
        self._pending_history_step = None
        self._last_mcts_info = None
        self._last_mcts_joint_commands = None
        self.last_executed_joint_command = None
        self._latent_noise_unit = None
        self._committed_peak = None
        self._mode_hold_remaining = 0
        self._reset_joint_ready_state(joint_ranges_rad=joint_ranges_rad)
        self.current_trajectory.context = self.current_context.copy()
        self.current_trajectory.action_mask = self.current_action_mask.copy()
        self.current_trajectory.limb_kinematics = (
            self.current_limb_kinematics.copy() if self.current_limb_kinematics is not None else None
        )

    def _align_obs(self, obs: np.ndarray) -> np.ndarray:
        obs_arr = np.asarray(obs, dtype=np.float32).flatten()
        if obs_arr.shape[0] == self.cfg.obs_dim:
            return obs_arr
        if obs_arr.shape[0] < self.cfg.obs_dim:
            return np.pad(obs_arr, (0, self.cfg.obs_dim - obs_arr.shape[0]))
        return obs_arr[: self.cfg.obs_dim]

    def _get_current_history_tensor(self) -> torch.Tensor:
        """Constructs a (1, history_len * (obs_dim + max_action_dim)) tensor for the active step."""
        trans_dim = self.cfg.obs_dim + self.cfg.max_action_dim
        hist = np.zeros((self.cfg.history_len, trans_dim), dtype=np.float32)
        n_avail = len(self.episode_history_deque)
        pad_slots = self.cfg.history_len - n_avail
        for idx, (o, a) in enumerate(self.episode_history_deque):
            hist[pad_slots + idx, : self.cfg.obs_dim] = o
            hist[pad_slots + idx, self.cfg.obs_dim :] = a
        return torch.as_tensor(
            hist.reshape(1, -1), dtype=torch.float32, device=self.device
        )

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
        limb_kinematics: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Runs Sampled Continuous MCTS from z_t = backbone(obs, context, history) to choose an action."""
        if self._pending_history_step is not None:
            self.episode_history_deque.append(self._pending_history_step)
            self._pending_history_step = None

        obs_aligned = self._align_obs(obs)
        active_kin = limb_kinematics if limb_kinematics is not None else self.current_limb_kinematics
        self._last_limb_kinematics = (
            np.asarray(active_kin, dtype=np.float32).copy()
            if active_kin is not None
            else None
        )
        with torch.inference_mode():
            obs_t = torch.as_tensor(
                obs_aligned, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            ctx_t = torch.as_tensor(
                self.current_context, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            hist_t = self._get_current_history_tensor()
            mask_t = torch.as_tensor(
                self.current_action_mask, dtype=torch.float32, device=self.device
            )
            kin_t = (
                torch.as_tensor(active_kin, dtype=torch.float32, device=self.device)
                if active_kin is not None
                else None
            )

            active_n_limbs = (
                int(active_kin.shape[0])
                if (active_kin is not None and np.ndim(active_kin) == 2)
                else 4
            )
            active_n_limbs = min(active_n_limbs, int(self._max_tracked_limbs))
            cur_angles_rad = self._extract_current_joint_angles_rad(
                obs_aligned, int(self._max_tracked_limbs), live_limb_kinematics=limb_kinematics
            )
            cur_qvels_rad = self._extract_current_joint_vels_rad(
                obs_aligned, int(self._max_tracked_limbs), live_limb_kinematics=limb_kinematics
            )
            if (
                limb_kinematics is None
                and active_kin is not None
                and np.ndim(active_kin) == 2
                and active_kin.shape[1] >= 17
                and active_n_limbs > 4
            ):
                for extra_l in range(4, active_n_limbs):
                    r_min_e = self._joint_ranges_rad[extra_l, :, 0]
                    r_max_e = self._joint_ranges_rad[extra_l, :, 1]
                    mid_e = 0.5 * (r_min_e + r_max_e)
                    half_e = np.maximum(0.5 * (r_max_e - r_min_e), 1e-6)
                    if active_kin.shape[1] >= 19:
                        cur_angles_rad[extra_l] = mid_e + np.clip(active_kin[extra_l, 17:19], -1.0, 1.0) * half_e
                    else:
                        cur_angles_rad[extra_l] = mid_e + active_kin[extra_l, 15:17] * half_e

            tol_rad = math.radians(float(getattr(self.cfg, "angle_tolerance_deg", 5.0)))
            raw_max_limb_steps = int(getattr(self.cfg, "max_limb_action_steps", 0))
            req_all_ankles = bool(getattr(self.cfg, "joint_ready_require_all_ankles", True))
            prob_drop_thresh = float(getattr(self.cfg, "action_prob_drop_threshold", 0.10))

            # 1) Encode global latent state (with per-limb tokens) so Network 1 & 2 observe all legs
            z_root = self.backbone(
                obs_t, context=ctx_t, history=hist_t, limb_kinematics=kin_t
            ).squeeze(0)
            ema_decay = float(getattr(self.cfg, "latent_ema_decay", 0.4))
            if len(self.episode_history_deque) == 0:
                prev_cum_root = None
            elif self._running_prev_cum is not None:
                prev_cum_root = self._running_prev_cum
            else:
                prev_cum_t = self.backbone.compute_prev_cumulative(
                    ctx_t, hist_t, alpha=ema_decay
                )
                prev_cum_root = prev_cum_t.squeeze(0) if prev_cum_t is not None else None
            z_cum_root = combine_cumulative_rep(
                z_root, prev_cum_root, alpha=ema_decay
            )
            self._running_prev_cum = z_cum_root.detach()

            params_curr = None
            need_mcts = True
            marg = bool(
                self.actor_head.joint_ready_mode and self.actor_head.marginal_control_mode
            )
            ankle_must_2d: Optional[np.ndarray] = None
            if marg:
                max_l = int(self._max_tracked_limbs)
                params_w = self.actor_head.get_whole_body_control_params(
                    z_cum_root.unsqueeze(0),
                    temperature=1.0,
                    limb_kinematics=kin_t,
                    action_mask=mask_t,
                )
                active_n_limbs = min(
                    active_n_limbs, int(params_w.angle_mu.shape[2]), max_l
                )
                mask_np = np.zeros(active_n_limbs * 2, dtype=np.float32)
                n_m = min(mask_np.shape[0], self.current_action_mask.shape[0])
                mask_np[:n_m] = self.current_action_mask[:n_m]
                active_ankles = mask_np.reshape(active_n_limbs, 2) > 0.5
                n_lw = int(params_w.angle_mu.shape[2])

                if not self._joint_ready_initialized:
                    ankle_must_2d = np.zeros((max_l, 2), dtype=bool)
                    ankle_must_2d[:active_n_limbs] = True
                    ankle_trigger = ankle_must_2d.copy()
                else:
                    for l_idx in range(active_n_limbs):
                        for j_idx in range(2):
                            if not self._hinge_ready[l_idx, j_idx]:
                                timed_out = (
                                    raw_max_limb_steps > 0
                                    and int(self._ankle_steps_active[l_idx, j_idx])
                                    >= raw_max_limb_steps
                                )
                                cur_a = float(cur_angles_rad[l_idx, j_idx])
                                targ_a = float(self._limb_target_angle_rad[l_idx, j_idx])
                                start_a = float(self._limb_start_angle_rad[l_idx, j_idx])
                                crossed = (cur_a - targ_a) * (start_a - targ_a) <= 0.0
                                if abs(cur_a - targ_a) <= tol_rad or crossed or timed_out:
                                    self._hinge_ready[l_idx, j_idx] = True

                    waiting = self._ankle_waiting_stop[:active_n_limbs]
                    all_on_stop = bool(np.all(waiting | (~active_ankles)))
                    ankle_must_2d = np.zeros((max_l, 2), dtype=bool)
                    ankle_trigger = np.zeros((max_l, 2), dtype=bool)
                    if all_on_stop:
                        ankle_must_2d[:active_n_limbs] = active_ankles
                        ankle_trigger = ankle_must_2d.copy()
                    else:
                        finished_active = (
                            (~waiting)
                            & self._hinge_ready[:active_n_limbs]
                            & active_ankles
                        )
                        # Probe: mode center of the committed (while >= thresh * max) or MAP peak
                        pk_logits = params_w.peak_logits[0]
                        pk_probs = torch.softmax(pk_logits, dim=-1)
                        max_pk_prob = float(pk_probs.max().item())
                        eff_thresh = float(
                            getattr(self.cfg, "control_cond_prob_threshold", 0.10)
                        )
                        if (
                            (not deterministic)
                            and self._committed_peak is not None
                            and 0 <= int(self._committed_peak) < int(pk_logits.shape[0])
                            and float(pk_probs[int(self._committed_peak)].item())
                            >= eff_thresh * max_pk_prob
                        ):
                            pk = int(self._committed_peak)
                        else:
                            pk = int(torch.argmax(pk_logits).item())
                        p_a = torch.tanh(params_w.angle_mu[0, pk])
                        p_t = 0.5 * (torch.tanh(params_w.torque_mu[0, pk]) + 1.0)
                        p_s = (torch.sigmoid(params_w.stop_logits[0]) > 0.5).to(
                            dtype=p_a.dtype
                        )
                        must_t = torch.zeros((n_lw, 2), dtype=torch.bool, device=self.device)
                        must_t[:active_n_limbs] = torch.as_tensor(
                            finished_active, dtype=torch.bool, device=self.device
                        )
                        ong_a_t = torch.as_tensor(
                            self._limb_target_angle_norm[:n_lw], dtype=torch.float32, device=self.device
                        )
                        ong_t_t = torch.as_tensor(
                            self._limb_torque_mag[:n_lw], dtype=torch.float32, device=self.device
                        )
                        ong_s_t = torch.as_tensor(
                            self._limb_stop_flag[:n_lw].astype(np.float32),
                            dtype=torch.float32,
                            device=self.device,
                        )
                        _, _, _, changed_t = self.actor_head.sequential_gate_ankle_controls(
                            params_w,
                            ong_a_t, ong_t_t, ong_s_t,
                            p_a.unsqueeze(0).unsqueeze(0),
                            p_t.unsqueeze(0).unsqueeze(0),
                            p_s.unsqueeze(0).unsqueeze(0),
                            must_resample_mask=must_t,
                            action_mask=mask_t,
                            cond_prob_threshold=float(
                                getattr(self.cfg, "control_cond_prob_threshold", 0.10)
                            ),
                        )
                        changed_np = changed_t[0, 0].detach().cpu().numpy()[:active_n_limbs, :2]
                        triggered = finished_active | (changed_np & active_ankles)
                        if bool(np.any(triggered)):
                            ankle_must_2d[:active_n_limbs] = (finished_active | waiting) & active_ankles
                            ankle_trigger[:active_n_limbs] = (triggered | waiting) & active_ankles
                        elif bool(np.all(self._hinge_ready[:active_n_limbs] | (~active_ankles))):
                            ankle_must_2d[:active_n_limbs] = active_ankles
                            ankle_trigger[:active_n_limbs] = active_ankles

                self._last_ankle_resample_mask = ankle_trigger.copy()
                resample_mask = np.any(ankle_trigger, axis=-1)
                self._last_resample_mask = resample_mask.copy()
                need_mcts = bool(np.any(ankle_trigger[:active_n_limbs]))
            elif self.actor_head.joint_ready_mode:
                # Forward current limb kinematics through Network 2 every step
                params_curr = self.actor_head.get_joint_ready_distribution_params(
                    z_cum_root.unsqueeze(0), temperature=1.0, limb_kinematics=kin_t
                )
                active_n_limbs = min(
                    active_n_limbs, int(params_curr.angle_mu.shape[1]), int(self._max_tracked_limbs)
                )

                if not self._joint_ready_initialized:
                    resample_mask = np.ones(int(self._max_tracked_limbs), dtype=bool)
                else:
                    # 1a) Check arrival of moving hinges at target angle (within angle_tolerance_deg)
                    for l_idx in range(active_n_limbs):
                        timed_out = (
                            raw_max_limb_steps > 0
                            and int(self._limb_steps_active[l_idx]) >= raw_max_limb_steps
                        )
                        for j_idx in range(2):
                            if not self._hinge_ready[l_idx, j_idx]:
                                cur_a = float(cur_angles_rad[l_idx, j_idx])
                                targ_a = float(self._limb_target_angle_rad[l_idx, j_idx])
                                start_a = float(self._limb_start_angle_rad[l_idx, j_idx])
                                err = abs(cur_a - targ_a)
                                crossed = (cur_a - targ_a) * (start_a - targ_a) <= 0.0
                                if err <= tol_rad or crossed or timed_out:
                                    # When one ankle in the joint reaches its desired position early,
                                    # it stops immediately (torque=0) while the other ankle finishes.
                                    self._hinge_ready[l_idx, j_idx] = True

                    # 1b) Check per-limb angle & torque probability drop under Network 2
                    cur_angle_lp_t, cur_torque_lp_t = (
                        self.actor_head.evaluate_joint_command_log_probs(
                            params_curr,
                            torch.as_tensor(
                                self._limb_target_angle_norm[:active_n_limbs],
                                dtype=torch.float32,
                                device=self.device,
                            ),
                            torch.as_tensor(
                                self._limb_torque_mag[:active_n_limbs],
                                dtype=torch.float32,
                                device=self.device,
                            ),
                            action_mask=mask_t,
                        )
                    )
                    cur_angle_lp = cur_angle_lp_t.squeeze(0).detach().cpu().numpy()
                    cur_torque_lp = cur_torque_lp_t.squeeze(0).detach().cpu().numpy()

                    prob_dropped = np.zeros(active_n_limbs, dtype=bool)
                    if prob_drop_thresh < 1.0:
                        keep_ratio = max(1e-8, 1.0 - max(0.0, prob_drop_thresh))
                        log_keep_ratio = math.log(keep_ratio)
                        for l_idx in range(active_n_limbs):
                            if (
                                not self._limb_waiting_stop[l_idx]
                                and np.isfinite(self._limb_prev_angle_log_prob[l_idx])
                                and np.isfinite(self._limb_prev_torque_log_prob[l_idx])
                            ):
                                angle_drop = (
                                    float(cur_angle_lp[l_idx])
                                    < float(self._limb_prev_angle_log_prob[l_idx]) + log_keep_ratio
                                )
                                torque_drop = (
                                    float(cur_torque_lp[l_idx])
                                    < float(self._limb_prev_torque_log_prob[l_idx]) + log_keep_ratio
                                )
                                prob_dropped[l_idx] = bool(angle_drop or torque_drop)

                    # 1c) Determine which limbs recalculate via MCTS
                    all_on_stop = bool(np.all(self._limb_waiting_stop[:active_n_limbs]))
                    if all_on_stop:
                        resample_mask = np.ones(int(self._max_tracked_limbs), dtype=bool)
                    else:
                        if req_all_ankles:
                            limb_done = (
                                self._hinge_ready[:active_n_limbs, 0]
                                & self._hinge_ready[:active_n_limbs, 1]
                            )
                        else:
                            limb_done = (
                                self._hinge_ready[:active_n_limbs, 0]
                                | self._hinge_ready[:active_n_limbs, 1]
                            )
                        finished_active = (
                            ~self._limb_waiting_stop[:active_n_limbs]
                        ) & limb_done
                        triggered = finished_active | prob_dropped
                        resample_mask = np.zeros(int(self._max_tracked_limbs), dtype=bool)
                        if bool(np.any(triggered)):
                            # Resample triggered joint(s) AND any waiting STOP joint(s) together
                            resample_mask[:active_n_limbs] = (
                                triggered | self._limb_waiting_stop[:active_n_limbs]
                            )
                        elif bool(
                            np.all(
                                self._hinge_ready[:active_n_limbs, 0]
                                & self._hinge_ready[:active_n_limbs, 1]
                            )
                        ):
                            resample_mask[:active_n_limbs] = True

                self._last_resample_mask = resample_mask.copy()
                need_mcts = bool(np.any(resample_mask[:active_n_limbs]))

            if need_mcts:
                if self.actor_head.joint_ready_mode:
                    self.actor_head.set_active_joint_ready_context(
                        ankle_resample_mask=(
                            torch.as_tensor(ankle_must_2d, dtype=torch.bool, device=self.device)
                            if (marg and ankle_must_2d is not None)
                            else None
                        ),
                        current_angles_rad=torch.as_tensor(
                            cur_angles_rad, dtype=torch.float32, device=self.device
                        ),
                        joint_ranges_rad=torch.as_tensor(
                            self._joint_ranges_rad, dtype=torch.float32, device=self.device
                        ),
                        limb_resample_mask=torch.as_tensor(
                            self._last_resample_mask, dtype=torch.bool, device=self.device
                        ),
                        ongoing_angle_norm=torch.as_tensor(
                            self._limb_target_angle_norm, dtype=torch.float32, device=self.device
                        ),
                        ongoing_torque_pos=torch.as_tensor(
                            self._limb_torque_mag, dtype=torch.float32, device=self.device
                        ),
                        ongoing_stop_flags=torch.as_tensor(
                            self._limb_stop_flag.astype(np.float32),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        hinge_ready_mask=torch.as_tensor(
                            self._hinge_ready.astype(np.float32),
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        current_qvels_rad=torch.as_tensor(
                            cur_qvels_rad, dtype=torch.float32, device=self.device
                        ),
                    )

                n_sim = self.cfg.n_sim_eval if deterministic else self.cfg.n_sim
                if deterministic:
                    tau_act = self.cfg.tau_act_eval
                    root_tau_beta = None
                    root_exp_frac = None
                    z_actor_root = None
                    commit_peak_in = None
                    commit_prob_in = 0.0
                    q_adv_weight = 4.0
                    eff_hold_steps = 1
                    starting_new_window = False
                else:
                    eff_hold_steps = self.get_current_mode_hold_steps()
                    eff_commit_prob = self.get_current_mode_commitment_prob()
                    starting_new_window = (
                        self._mode_hold_remaining <= 0 or self._committed_peak is None
                    )
                    if starting_new_window:
                        self._refresh_latent_noise(rho=0.5)
                        commit_peak_in = None
                        commit_prob_in = 0.0
                    else:
                        commit_peak_in = self._committed_peak
                        commit_prob_in = eff_commit_prob
                    z_actor_root = self._get_actor_latent_root(
                        z_root, prev_cum_root, ema_decay=ema_decay
                    )

                    std_target = self.get_current_std_target()
                    base_tau_act = self.get_current_tau_act_train()
                    base_root_exp = self.get_current_root_exploration_fraction()
                    explore_scale = 1.0
                    if self.cfg.adaptive_exploration:
                        cur_std = float(
                            self._diagnostics.get("policy_std", std_target)
                        )
                        boost_cap = 1.0 + (float(self.cfg.exploration_boost_max) - 1.0) * (
                            1.0 - 0.5 * self.exploration_progress
                        )
                        explore_scale = float(
                            np.clip(
                                std_target / max(cur_std, 1e-3),
                                1.0,
                                max(1.0, boost_cap),
                            )
                        )
                    self._diagnostics["exploration_scale"] = explore_scale
                    self._diagnostics["effective_std_target"] = std_target
                    self._diagnostics["effective_latent_noise_std"] = (
                        self.get_current_latent_noise_std()
                    )
                    self._diagnostics["critic_warmup_scale"] = self.get_critic_warmup_scale()
                    tau_act = base_tau_act * explore_scale
                    self._diagnostics["effective_tau_act"] = tau_act
                    root_tau_beta = self.cfg.root_tau_beta * explore_scale
                    root_exp_frac = min(0.65, base_root_exp * explore_scale)
                    q_adv_weight = self.get_current_q_advantage_weight()

                chosen_action, policy_weights, root_samples, root_value, root_node = (
                    self.mcts.search(
                        z_root,
                        deterministic=deterministic,
                        tau_act=tau_act,
                        n_sim=n_sim,
                        action_mask=mask_t,
                        limb_kinematics=kin_t,
                        root_tau_beta=root_tau_beta,
                        root_exploration_fraction=root_exp_frac,
                        prev_cum_state=prev_cum_root,
                        z_actor_root=z_actor_root,
                        committed_peak=commit_peak_in,
                        mode_commitment_prob=commit_prob_in,
                        q_advantage_weight=q_adv_weight,
                    )
                )
                self._last_mcts_executed = True
                if not deterministic:
                    chosen_peak = getattr(root_node, "chosen_peak", None)
                    if eff_hold_steps <= 1:
                        self._committed_peak = chosen_peak
                        self._mode_hold_remaining = 0
                    elif starting_new_window:
                        self._committed_peak = chosen_peak
                        self._mode_hold_remaining = eff_hold_steps - 1
                    else:
                        if chosen_peak is not None:
                            self._committed_peak = chosen_peak
                        self._mode_hold_remaining = max(0, self._mode_hold_remaining - 1)
            else:
                # Ongoing limb actions remain plausible under Network 2 and have not reached target angles:
                # continue executing the ongoing actions without running an MCTS rollout.
                root_node = None
                self._last_mcts_executed = False
                if not deterministic:
                    self._mode_hold_remaining = max(0, self._mode_hold_remaining - 1)
                root_value = float(self.critic_head(z_cum_root.unsqueeze(0)).squeeze().item())
                chosen_action = np.zeros_like(self.current_action_mask, dtype=np.float32)

            root_jcmds: Optional[np.ndarray] = None
            if self.actor_head.joint_ready_mode:
                if need_mcts and root_node is not None:
                    root_jcmds = getattr(root_node, "sampled_joint_commands_np", None)
                    chosen_cmd = getattr(root_node, "chosen_joint_command", None)
                    if (
                        marg
                        and chosen_cmd is not None
                        and bool(np.any(self._last_ankle_resample_mask[:active_n_limbs]))
                    ):
                        c_angle, c_torque, c_stop = chosen_cmd
                        n_cmd_limbs = min(active_n_limbs, c_angle.shape[0])
                        for l_idx in range(n_cmd_limbs):
                            r_min = self._joint_ranges_rad[l_idx, :, 0]
                            r_max = self._joint_ranges_rad[l_idx, :, 1]
                            mid_rad = 0.5 * (r_min + r_max)
                            half_rad = np.maximum(0.5 * (r_max - r_min), 1e-6)
                            for j_idx in range(min(2, c_angle.shape[1])):
                                if not active_ankles[l_idx, j_idx]:
                                    continue
                                ca = float(c_angle[l_idx, j_idx])
                                ct = float(np.clip(c_torque[l_idx, j_idx], 0.0, 1.0))
                                cs = bool(c_stop[l_idx, j_idx] >= 0.5)
                                ankle_changed = (
                                    bool(ankle_must_2d[l_idx, j_idx])
                                    or abs(ca - float(self._limb_target_angle_norm[l_idx, j_idx])) > 1e-6
                                    or abs(ct - float(self._limb_torque_mag[l_idx, j_idx])) > 1e-6
                                    or cs != bool(self._limb_stop_flag[l_idx, j_idx])
                                )
                                if not ankle_changed:
                                    continue
                                self._limb_target_angle_norm[l_idx, j_idx] = ca
                                self._limb_target_angle_rad[l_idx, j_idx] = float(
                                    np.clip(
                                        mid_rad[j_idx] + ca * half_rad[j_idx],
                                        r_min[j_idx],
                                        r_max[j_idx],
                                    )
                                )
                                self._limb_start_angle_rad[l_idx, j_idx] = float(
                                    cur_angles_rad[l_idx, j_idx]
                                )
                                self._limb_torque_mag[l_idx, j_idx] = ct
                                self._limb_stop_flag[l_idx, j_idx] = cs
                                self._ankle_steps_active[l_idx, j_idx] = 0
                                at_targ = (
                                    abs(
                                        float(cur_angles_rad[l_idx, j_idx])
                                        - float(self._limb_target_angle_rad[l_idx, j_idx])
                                    )
                                    <= tol_rad
                                )
                                self._hinge_ready[l_idx, j_idx] = bool(cs or at_targ)
                                self._ankle_waiting_stop[l_idx, j_idx] = bool(cs)
                        self._joint_ready_initialized = True
                    elif (
                        (not marg)
                        and chosen_cmd is not None
                        and bool(np.any(self._last_resample_mask[:active_n_limbs]))
                    ):
                        c_angle, c_torque, c_stop = chosen_cmd
                        n_cmd_limbs = min(active_n_limbs, c_angle.shape[0])
                        for l_idx in range(n_cmd_limbs):
                            if self._last_resample_mask[l_idx]:
                                self._limb_target_angle_norm[l_idx] = c_angle[l_idx, :2]
                                r_min = self._joint_ranges_rad[l_idx, :, 0]
                                r_max = self._joint_ranges_rad[l_idx, :, 1]
                                mid_rad = 0.5 * (r_min + r_max)
                                half_rad = np.maximum(0.5 * (r_max - r_min), 1e-6)
                                self._limb_target_angle_rad[l_idx] = np.clip(
                                    mid_rad + c_angle[l_idx, :2] * half_rad,
                                    r_min,
                                    r_max,
                                )
                                self._limb_start_angle_rad[l_idx] = cur_angles_rad[l_idx].copy()
                                self._limb_torque_mag[l_idx] = np.clip(c_torque[l_idx, :2], 0.0, 1.0)
                                self._limb_stop_flag[l_idx] = c_stop[l_idx, :2] >= 0.5
                                self._limb_steps_active[l_idx] = 0
                                for j_idx in range(2):
                                    at_targ = (
                                        abs(
                                            float(cur_angles_rad[l_idx, j_idx])
                                            - float(self._limb_target_angle_rad[l_idx, j_idx])
                                        )
                                        <= tol_rad
                                    )
                                    self._hinge_ready[l_idx, j_idx] = bool(
                                        self._limb_stop_flag[l_idx, j_idx] or at_targ
                                    )
                                self._limb_waiting_stop[l_idx] = bool(
                                    self._hinge_ready[l_idx, 0] and self._hinge_ready[l_idx, 1]
                                )
                        if params_curr is not None:
                            sel_angle_lp_t, sel_torque_lp_t = (
                                self.actor_head.evaluate_joint_command_log_probs(
                                    params_curr,
                                    torch.as_tensor(
                                        self._limb_target_angle_norm[:active_n_limbs],
                                        dtype=torch.float32,
                                        device=self.device,
                                    ),
                                    torch.as_tensor(
                                        self._limb_torque_mag[:active_n_limbs],
                                        dtype=torch.float32,
                                        device=self.device,
                                    ),
                                    action_mask=mask_t,
                                )
                            )
                            sel_angle_lp = sel_angle_lp_t.squeeze(0).detach().cpu().numpy()
                            sel_torque_lp = sel_torque_lp_t.squeeze(0).detach().cpu().numpy()
                            for l_idx in range(n_cmd_limbs):
                                if self._last_resample_mask[l_idx]:
                                    self._limb_prev_angle_log_prob[l_idx] = float(sel_angle_lp[l_idx])
                                    self._limb_prev_torque_log_prob[l_idx] = float(sel_torque_lp[l_idx])
                        self._joint_ready_initialized = True

                # Smooth proportional-damped servoing bounded by torque_mag (holding posture against gravity)
                servo_kp_rad = max(
                    math.radians(float(getattr(self.cfg, "servo_kp_deg", 15.0))), 1e-4
                )
                servo_kd = float(getattr(self.cfg, "servo_kd", 0.02))
                motor_out = np.zeros((int(self._max_tracked_limbs), 2), dtype=np.float32)
                for l_idx in range(active_n_limbs):
                    for j_idx in range(2):
                        if self._limb_stop_flag[l_idx, j_idx]:
                            motor_out[l_idx, j_idx] = 0.0
                        else:
                            err_rad = float(self._limb_target_angle_rad[l_idx, j_idx]) - float(
                                cur_angles_rad[l_idx, j_idx]
                            )
                            if servo_kd > 0.0:
                                err_rad -= servo_kd * float(cur_qvels_rad[l_idx, j_idx])
                            drive = float(np.clip(err_rad / servo_kp_rad, -1.0, 1.0))
                            motor_out[l_idx, j_idx] = float(
                                drive * self._limb_torque_mag[l_idx, j_idx]
                            )
                    if not self._limb_waiting_stop[l_idx]:
                        self._limb_steps_active[l_idx] += 1
                if marg:
                    for l_idx in range(active_n_limbs):
                        for j_idx in range(2):
                            if not self._ankle_waiting_stop[l_idx, j_idx]:
                                self._ankle_steps_active[l_idx, j_idx] += 1

                exec_jcmd = np.stack(
                    [
                        self._limb_target_angle_norm[:active_n_limbs],
                        self._limb_torque_mag[:active_n_limbs],
                        self._limb_stop_flag[:active_n_limbs].astype(np.float32),
                    ],
                    axis=-1,
                ).astype(np.float32)
                self.last_executed_joint_command = exec_jcmd.copy()

                flat_motor = motor_out.reshape(-1)
                if flat_motor.shape[0] < chosen_action.shape[0]:
                    flat_motor = np.pad(
                        flat_motor, (0, chosen_action.shape[0] - flat_motor.shape[0])
                    )
                else:
                    flat_motor = flat_motor[: chosen_action.shape[0]]
                chosen_action = flat_motor
                self.actor_head.set_active_joint_ready_context()

                if not need_mcts:
                    cand_rows = (
                        int(self.actor_head.num_torque_peaks)
                        if (deterministic and self.actor_head.use_morphological_limbs)
                        else int(self.cfg.k_act)
                    )
                    masked_cont = (chosen_action * self.current_action_mask).astype(np.float32)
                    if masked_cont.shape[0] < self.cfg.max_action_dim:
                        masked_cont = np.pad(
                            masked_cont, (0, self.cfg.max_action_dim - masked_cont.shape[0])
                        )
                    else:
                        masked_cont = masked_cont[: self.cfg.max_action_dim]
                    root_samples = np.tile(masked_cont, (cand_rows, 1))
                    policy_weights = np.full(
                        cand_rows, 1.0 / float(max(1, cand_rows)), dtype=np.float32
                    )
                    root_jcmds = np.tile(exec_jcmd[np.newaxis, ...], (cand_rows, 1, 1, 1))
            else:
                self.last_executed_joint_command = None

            if not deterministic:
                prev_rate = float(self._diagnostics.get("mcts_recalc_rate", 1.0))
                self._diagnostics["mcts_recalc_rate"] = 0.98 * prev_rate + 0.02 * (
                    1.0 if self._last_mcts_executed else 0.0
                )

        self._last_mcts_info = (root_samples, policy_weights, root_value)
        self._last_mcts_joint_commands = root_jcmds
        if not deterministic and len(self.current_trajectory) == 0:
            self._diagnostics["v_s0"] = float(root_value)

        final_act = chosen_action * self.current_action_mask
        act_arr = np.asarray(final_act, dtype=np.float32).flatten()
        if act_arr.shape[0] < self.cfg.max_action_dim:
            act_arr = np.pad(act_arr, (0, self.cfg.max_action_dim - act_arr.shape[0]))
        else:
            act_arr = act_arr[: self.cfg.max_action_dim]
        self._pending_history_step = (obs_aligned, act_arr)

        return final_act

    def get_limb_movement(
        self,
        obs: np.ndarray,
        anchor: Tuple[float, float, float] | Sequence[float],
        yaw: float,
        pitch: float,
        num_joints: Optional[int] = None,
        deterministic: bool = False,
        peak_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Computes movement action vector for a specific limb from its 3D anchor and direction angles."""
        obs_aligned = self._align_obs(obs)
        with torch.inference_mode():
            obs_t = torch.as_tensor(
                obs_aligned, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            ctx_t = torch.as_tensor(
                self.current_context, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            hist_t = self._get_current_history_tensor()
            kin_t = (
                torch.as_tensor(
                    self.current_limb_kinematics, dtype=torch.float32, device=self.device
                )
                if self.current_limb_kinematics is not None
                else None
            )
            z_t = self.backbone(
                obs_t, context=ctx_t, history=hist_t, limb_kinematics=kin_t
            ).squeeze(0)
            ema_decay = float(getattr(self.cfg, "latent_ema_decay", 0.4))
            prev_cum_t = self.backbone.compute_prev_cumulative(
                ctx_t, hist_t, alpha=ema_decay
            )
            prev_cum = prev_cum_t.squeeze(0) if prev_cum_t is not None else None
            cum_z_t = combine_cumulative_rep(z_t, prev_cum, alpha=ema_decay)
            limb_act_t = self.actor_head.get_limb_action(
                cum_z_t,
                anchor=anchor,
                yaw=yaw,
                pitch=pitch,
                num_joints=num_joints,
                deterministic=deterministic,
                peak_idx=peak_idx,
                all_limbs_kinematics=kin_t,
            )
            return limb_act_t.detach().cpu().numpy()

    def observe_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
        truncated: bool,
        info: Dict[str, Any],
    ) -> None:
        obs_aligned = self._align_obs(obs)
        act_arr = np.asarray(action, dtype=np.float32).flatten()
        if act_arr.shape[0] < self.cfg.max_action_dim:
            act_arr = np.pad(act_arr, (0, self.cfg.max_action_dim - act_arr.shape[0]))
        else:
            act_arr = act_arr[: self.cfg.max_action_dim]

        target_k = max(1, int(self.cfg.k_act))
        if self._last_mcts_info is not None:
            raw_samples, raw_weights, root_value = self._last_mcts_info
            rs = np.asarray(raw_samples, dtype=np.float32)
            if rs.ndim == 1:
                rs = rs[np.newaxis, :]
            if rs.shape[1] < self.cfg.max_action_dim:
                rs = np.pad(rs, ((0, 0), (0, self.cfg.max_action_dim - rs.shape[1])))
            elif rs.shape[1] > self.cfg.max_action_dim:
                rs = rs[:, : self.cfg.max_action_dim]
            rw = np.asarray(raw_weights, dtype=np.float32).reshape(-1)
            if rs.shape[0] != target_k or rw.shape[0] != target_k:
                r_idx = np.arange(target_k) % max(1, rs.shape[0])
                w_idx = np.arange(target_k) % max(1, rw.shape[0])
                rs = rs[r_idx]
                rw = rw[w_idx]
            w_sum = float(np.sum(rw))
            if w_sum > 1e-8 and np.isfinite(w_sum):
                policy_weights = (rw / w_sum).astype(np.float32)
            else:
                policy_weights = np.full(target_k, 1.0 / float(target_k), dtype=np.float32)
            root_samples = rs.astype(np.float32, copy=False)

            raw_jc = self._last_mcts_joint_commands
            if raw_jc is not None:
                jc_arr = np.asarray(raw_jc, dtype=np.float32)
                if jc_arr.ndim == 4 and jc_arr.shape[-1] == 3 and jc_arr.shape[0] >= 1:
                    if jc_arr.shape[0] != target_k:
                        jc_arr = jc_arr[np.arange(target_k) % jc_arr.shape[0]]
                    step_jcmds = jc_arr
                else:
                    step_jcmds = None
            else:
                step_jcmds = None
        else:
            root_samples = np.tile(act_arr, (target_k, 1))
            policy_weights = np.full(
                target_k, 1.0 / float(target_k), dtype=np.float32
            )
            root_value = float(reward)
            exec_jc_in = info.get("executed_joint_command", None)
            if exec_jc_in is not None:
                jc_arr = np.asarray(exec_jc_in, dtype=np.float32)
                if jc_arr.ndim == 3 and jc_arr.shape[-1] == 3:
                    step_jcmds = np.tile(jc_arr[np.newaxis, ...], (target_k, 1, 1, 1))
                else:
                    step_jcmds = None
            else:
                step_jcmds = None

        self.current_trajectory.obs.append(obs_aligned)
        self.current_trajectory.actions.append(act_arr)
        self.current_trajectory.rewards.append(float(reward))
        self.current_trajectory.mcts_values.append(float(root_value))
        self.current_trajectory.mcts_policy_samples.append(root_samples)
        self.current_trajectory.mcts_policy_weights.append(policy_weights)
        self.current_trajectory.mcts_joint_commands.append(
            step_jcmds.copy() if step_jcmds is not None else None
        )
        exec_ctrl_in = info.get("executed_joint_command", None)
        if exec_ctrl_in is None:
            exec_ctrl_in = self.last_executed_joint_command
        self.current_trajectory.executed_controls.append(
            np.asarray(exec_ctrl_in, dtype=np.float32).copy()
            if exec_ctrl_in is not None
            else None
        )
        step_kin = (
            self._last_limb_kinematics
            if self._last_limb_kinematics is not None
            else info.get("limb_kinematics", self.current_limb_kinematics)
        )
        self.current_trajectory.limb_kinematics_seq.append(
            np.asarray(step_kin, dtype=np.float32).copy()
            if step_kin is not None
            else None
        )
        self._last_mcts_info = None
        self._last_mcts_joint_commands = None
        self._last_limb_kinematics = None
        if "joint_ranges_rad" in info and info["joint_ranges_rad"] is not None:
            jr = np.asarray(info["joint_ranges_rad"], dtype=np.float32)
            if jr.ndim == 3 and jr.shape[1] >= 2 and jr.shape[2] == 2:
                n_copy = min(self._joint_ranges_rad.shape[0], jr.shape[0])
                self._joint_ranges_rad[:n_copy] = jr[:n_copy, :2, :]

        # Record transition to rolling history
        self._pending_history_step = None
        self.episode_history_deque.append((obs_aligned, act_arr))
        self.total_transitions_observed += 1

        if terminated or truncated:
            self.current_trajectory.terminated = bool(terminated)
            self.current_trajectory.truncated = bool(truncated) and not bool(terminated)
            self.replay_buffer.add_trajectory(self.current_trajectory)
            self.episode_history_deque.clear()
            self._running_prev_cum = None
            self._pending_history_step = None
            self.last_executed_joint_command = None
            self._latent_noise_unit = None
            self._committed_peak = None
            self._mode_hold_remaining = 0
            self._reset_joint_ready_state()
            self.current_trajectory = EpisodeTrajectory(
                context=self.current_context.copy(),
                action_mask=self.current_action_mask.copy(),
                limb_kinematics=(
                    self.current_limb_kinematics.copy()
                    if self.current_limb_kinematics is not None
                    else None
                ),
            )

    def reanalyze_batch(self, num_states: int = 8) -> None:
        """MuZero Reanalyze: refreshes stored MCTS policy/value targets using latest networks."""
        valid_trajs = [t for t in self.replay_buffer.trajectories if len(t) >= 1]
        if not valid_trajs:
            return

        with torch.inference_mode():
            for _ in range(num_states):
                traj = valid_trajs[int(np.random.randint(0, len(valid_trajs)))]
                step = int(np.random.randint(0, len(traj)))
                obs_t = torch.as_tensor(
                    traj.obs[step], dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                ctx_t = torch.as_tensor(
                    traj.context, dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                hist_arr = build_step_history(
                    traj,
                    step,
                    self.cfg.history_len,
                    self.cfg.obs_dim,
                    self.cfg.max_action_dim,
                )
                hist_t = torch.as_tensor(
                    hist_arr, dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                mask_t = torch.as_tensor(
                    traj.action_mask, dtype=torch.float32, device=self.device
                )
                step_kin = (
                    traj.limb_kinematics_seq[step]
                    if step < len(traj.limb_kinematics_seq)
                    else traj.limb_kinematics
                )
                if step_kin is None:
                    step_kin = traj.limb_kinematics
                kin_t = (
                    torch.as_tensor(step_kin, dtype=torch.float32, device=self.device)
                    if step_kin is not None
                    else None
                )
                z_root = self.backbone(
                    obs_t, context=ctx_t, history=hist_t, limb_kinematics=kin_t
                ).squeeze(0)
                ema_decay = float(getattr(self.cfg, "latent_ema_decay", 0.4))
                hist_kin_arr = build_step_hist_limb_kinematics(
                    traj, step, self.cfg.history_len
                )
                hist_kin_t = (
                    torch.as_tensor(hist_kin_arr, dtype=torch.float32, device=self.device)
                    if hist_kin_arr is not None
                    else None
                )
                prev_cum_t = self.backbone.compute_prev_cumulative(
                    ctx_t, hist_t, alpha=ema_decay, hist_limb_kinematics=hist_kin_t
                )
                prev_cum_root = prev_cum_t.squeeze(0) if prev_cum_t is not None else None
                if self.actor_head.joint_ready_mode:
                    self.actor_head.set_active_joint_ready_context(
                        joint_ranges_rad=torch.as_tensor(
                            self._joint_ranges_rad, dtype=torch.float32, device=self.device
                        )
                    )
                _, policy_weights, root_samples, root_value, re_root = self.mcts.search(
                    z_root,
                    deterministic=False,
                    tau_act=self.get_current_tau_act_train(),
                    n_sim=max(16, self.cfg.n_sim // 2),
                    action_mask=mask_t,
                    limb_kinematics=kin_t,
                    root_exploration_fraction=self.get_current_root_exploration_fraction(),
                    prev_cum_state=prev_cum_root,
                    q_advantage_weight=self.get_current_q_advantage_weight(),
                )
                if self.actor_head.joint_ready_mode:
                    self.actor_head.set_active_joint_ready_context()
                traj.mcts_policy_samples[step] = root_samples
                traj.mcts_policy_weights[step] = policy_weights
                traj.mcts_values[step] = float(root_value)
                re_jcmds = getattr(re_root, "sampled_joint_commands_np", None)
                if re_jcmds is not None and step < len(traj.mcts_joint_commands):
                    traj.mcts_joint_commands[step] = re_jcmds

    def _target_pairs(self) -> List[Tuple[nn.Module, nn.Module]]:
        """Returns (target_module, online_module) pairs tracked by Polyak EMA."""
        return [
            (self.target_backbone, self.backbone),
            (self.target_critic_head, self.critic_head),
            (self.target_projector, self.rep_trainer.consistency_head.projector),
        ]

    @torch.no_grad()
    def _soft_update_target_networks(self, tau: Optional[float] = None) -> None:
        """Polyak averages target networks toward online networks: theta- <- (1-tau)*theta- + tau*theta."""
        alpha = float(getattr(self.cfg, "target_tau", 0.01) if tau is None else tau)
        for target_mod, online_mod in self._target_pairs():
            for p_targ, p_on in zip(target_mod.parameters(), online_mod.parameters()):
                p_targ.data.lerp_(p_on.data, alpha)

    @torch.no_grad()
    def _compute_target_td_values(
        self, refs: List[Tuple[EpisodeTrajectory, int]]
    ) -> torch.Tensor:
        """Computes fresh n_td-step bootstrapped target values using EMA target networks."""
        K = self.cfg.unroll_steps
        td_steps = self.cfg.td_steps
        gamma = self.cfg.gamma
        ema_decay = float(getattr(self.cfg, "latent_ema_decay", 0.4))
        h_v = int(getattr(self.cfg, "critic_horizon_steps", 40))
        stride_h = max(1, int(getattr(self.cfg, "mcts_step_horizon", 6)))

        targets = np.zeros((len(refs), K + 1), dtype=np.float32)
        H = self.cfg.history_len
        unique_step_keys: Dict[Tuple[int, int], int] = {}
        step_obs: List[np.ndarray] = []
        step_ctx: List[np.ndarray] = []
        step_hist: List[np.ndarray] = []
        step_kin_list: List[np.ndarray] = []
        boot_kin_valid = True
        boot_kin_dim: Optional[int] = None
        boot_max_limbs = 0
        unique_boot_keys: Dict[Tuple[int, int], int] = {}
        boot_chains: List[List[int]] = []
        boot_links: List[Tuple[int, int, int, float]] = []

        for b, (traj, start) in enumerate(refs):
            T = len(traj)
            traj_id = id(traj)
            for k in range(K + 1):
                step = min(start + k * stride_h, T - 1)
                n_ret = 0.0
                discount = 1.0
                if h_v > 0:
                    end_s = min(T, step + h_v)
                    n_ret = float(sum(float(traj.rewards[s]) for s in range(step, end_s)))
                    if step + h_v > T and traj.truncated and not traj.terminated:
                        discount = float(h_v - (T - step)) / float(h_v)
                        boot_idx = T - 1
                    else:
                        boot_idx = T
                else:
                    for j in range(td_steps):
                        s = step + j
                        if s < T:
                            n_ret += discount * float(traj.rewards[s])
                            discount *= gamma
                        else:
                            break
                    boot_idx = step + td_steps
                targets[b, k] = n_ret

                if boot_idx < T:
                    boot_key = (traj_id, boot_idx)
                    q_idx = unique_boot_keys.get(boot_key)
                    if q_idx is None:
                        q_idx = len(boot_chains)
                        unique_boot_keys[boot_key] = q_idx
                        s_start = max(0, boot_idx - H)
                        chain: List[int] = []
                        for s_idx in range(s_start, boot_idx + 1):
                            s_key = (traj_id, s_idx)
                            u_idx = unique_step_keys.get(s_key)
                            if u_idx is None:
                                u_idx = len(step_obs)
                                unique_step_keys[s_key] = u_idx
                                step_obs.append(traj.obs[s_idx])
                                step_ctx.append(traj.context)
                                step_hist.append(
                                    build_step_history(
                                        traj,
                                        s_idx,
                                        H,
                                        self.cfg.obs_dim,
                                        self.cfg.max_action_dim,
                                    )
                                )
                                sk = (
                                    traj.limb_kinematics_seq[s_idx]
                                    if s_idx < len(traj.limb_kinematics_seq)
                                    else traj.limb_kinematics
                                )
                                if sk is None:
                                    sk = traj.limb_kinematics
                                if sk is None:
                                    boot_kin_valid = False
                                else:
                                    sk_arr = np.asarray(sk, dtype=np.float32)
                                    if sk_arr.ndim != 2:
                                        boot_kin_valid = False
                                    else:
                                        if boot_kin_dim is None:
                                            boot_kin_dim = int(sk_arr.shape[1])
                                        elif int(sk_arr.shape[1]) != boot_kin_dim:
                                            boot_kin_valid = False
                                        boot_max_limbs = max(boot_max_limbs, int(sk_arr.shape[0]))
                                        step_kin_list.append(sk_arr)
                            chain.append(u_idx)
                        boot_chains.append(chain)
                    boot_links.append((b, k, q_idx, discount))

        targets_t = torch.as_tensor(targets, dtype=torch.float32, device=self.device)
        if boot_chains:
            obs_t = torch.as_tensor(
                np.stack(step_obs), dtype=torch.float32, device=self.device
            )
            ctx_t = torch.as_tensor(
                np.stack(step_ctx), dtype=torch.float32, device=self.device
            )
            hist_t = torch.as_tensor(
                np.stack(step_hist), dtype=torch.float32, device=self.device
            )
            kin_boot_t: Optional[torch.Tensor] = None
            if (
                boot_kin_valid
                and len(step_kin_list) == len(step_obs)
                and boot_max_limbs > 0
                and boot_kin_dim is not None
            ):
                padded_boot_kin = [
                    np.pad(k_a, ((0, boot_max_limbs - k_a.shape[0]), (0, 0)))
                    if k_a.shape[0] < boot_max_limbs
                    else k_a
                    for k_a in step_kin_list
                ]
                kin_boot_t = torch.as_tensor(
                    np.stack(padded_boot_kin), dtype=torch.float32, device=self.device
                )
            z_all = self.target_backbone(
                obs_t, context=ctx_t, history=hist_t, limb_kinematics=kin_boot_t
            )

            max_chain = H + 1
            n_boot = len(boot_chains)
            chain_idx_np = np.zeros((n_boot, max_chain), dtype=np.int64)
            chain_start_np = np.zeros(n_boot, dtype=np.int64)
            for q_i, ch in enumerate(boot_chains):
                ch_len = len(ch)
                start_col = max_chain - ch_len
                chain_start_np[q_i] = start_col
                chain_idx_np[q_i, start_col:] = ch

            chain_idx_t = torch.as_tensor(
                chain_idx_np, dtype=torch.long, device=self.device
            )
            chain_start_t = torch.as_tensor(
                chain_start_np, dtype=torch.long, device=self.device
            )
            cum_boot = z_all[chain_idx_t[:, 0]]
            for slot in range(max_chain):
                z_slot = z_all[chain_idx_t[:, slot]]
                if slot == 0:
                    cum_boot = z_slot
                else:
                    combined = combine_cumulative_rep(
                        z_slot, cum_boot, alpha=ema_decay
                    )
                    is_start = (chain_start_t == slot).unsqueeze(-1)
                    Active = (chain_start_t <= slot).unsqueeze(-1)
                    cum_boot = torch.where(
                        is_start, z_slot, torch.where(Active, combined, cum_boot)
                    )

            v_boot = self.target_critic_head(cum_boot).squeeze(-1)

            b_idx = torch.tensor(
                [item[0] for item in boot_links], dtype=torch.long, device=self.device
            )
            k_idx = torch.tensor(
                [item[1] for item in boot_links], dtype=torch.long, device=self.device
            )
            q_idx_t = torch.tensor(
                [item[2] for item in boot_links], dtype=torch.long, device=self.device
            )
            disc_t = torch.tensor(
                [item[3] for item in boot_links], dtype=torch.float32, device=self.device
            )
            targets_t[b_idx, k_idx] += disc_t * v_boot[q_idx_t]

        return targets_t

    def train_step(self) -> Dict[str, float]:
        """Executes a K-step unrolled gradient update on the replay buffer."""
        if len(self.replay_buffer.trajectories) == 0:
            return dict(self._diagnostics)

        bsz = min(self.cfg.batch_size, max(4, self.replay_buffer.total_steps))
        (
            obs_seq,
            act_seq,
            rew_seq,
            _stored_val_seq,
            samples_seq,
            weights_seq,
            ctx_batch,
            mask_batch,
            hist_batch,
            kin_batch,
            refs,
            jcmd_batch,
            ctrl_batch,
            valid_mask_batch,
        ) = self.replay_buffer.sample_unroll_batch(
            bsz, self.device, return_joint_commands=True, return_controls=True
        )

        target_val_seq = self._compute_target_td_values(refs)
        unroll_k = int(self.cfg.unroll_steps)
        stride_h = max(1, int(getattr(self.cfg, "mcts_step_horizon", 6)))
        step_valid_np = np.zeros((len(refs), unroll_k + 1), dtype=np.float32)
        done_seq_np = np.zeros((len(refs), unroll_k), dtype=np.float32)
        hk_list: List[Optional[np.ndarray]] = []
        hk_max_limbs = 0
        hk_dim: Optional[int] = None
        for b_i, (traj_i, start_i) in enumerate(refs):
            t_len = len(traj_i)
            for k_i in range(unroll_k + 1):
                raw_s = start_i + k_i * stride_h
                step_valid_np[b_i, k_i] = 1.0 if raw_s < t_len else 0.0
                if k_i < unroll_k and raw_s < t_len and traj_i.terminated:
                    if raw_s + stride_h >= t_len:
                        done_seq_np[b_i, k_i] = 1.0
            hk = build_step_hist_limb_kinematics(traj_i, start_i, self.cfg.history_len)
            if hk is not None:
                if hk_dim is None:
                    hk_dim = int(hk.shape[2])
                if int(hk.shape[2]) == hk_dim:
                    hk_max_limbs = max(hk_max_limbs, int(hk.shape[1]))
                    hk_list.append(hk)
                else:
                    hk_list.append(None)
            else:
                hk_list.append(None)

        step_valid_mask_t = torch.as_tensor(
            step_valid_np, dtype=torch.float32, device=self.device
        )
        done_seq_t = torch.as_tensor(
            done_seq_np, dtype=torch.float32, device=self.device
        )
        hist_kin_0_t: Optional[torch.Tensor] = None
        if hk_dim is not None and hk_max_limbs > 0:
            hk_batch = np.zeros(
                (len(refs), self.cfg.history_len, hk_max_limbs, hk_dim),
                dtype=np.float32,
            )
            for b_i, hk in enumerate(hk_list):
                if hk is not None:
                    hk_batch[b_i, :, : hk.shape[1], :] = hk
            hist_kin_0_t = torch.as_tensor(
                hk_batch, dtype=torch.float32, device=self.device
            )

        warmup_scale = self.get_critic_warmup_scale()
        eff_lambda_p = float(self.cfg.lambda_p) * warmup_scale
        eff_lambda_peak_ent = self.get_current_lambda_peak_ent()
        eff_peak_floor_ratio = self.get_current_peak_entropy_floor_ratio()
        eff_lambda_peak_sep = self.get_current_lambda_peak_sep()
        eff_min_peak_sep = float(getattr(self.cfg, "min_peak_separation", 0.40))
        eff_lambda_torque_floor = self.get_current_lambda_torque_floor()
        eff_torque_mu_floor = float(getattr(self.cfg, "torque_mu_floor", -0.4))
        self._diagnostics["critic_warmup_scale"] = warmup_scale
        self._diagnostics["effective_lambda_peak_ent"] = eff_lambda_peak_ent
        self._diagnostics["effective_lambda_torque_floor"] = eff_lambda_torque_floor

        self.optimizer.zero_grad()
        total_loss, metrics = self.rep_trainer.compute_unrolled_loss(
            obs_seq=obs_seq,
            action_seq=act_seq,
            reward_seq=rew_seq,
            target_value_seq=target_val_seq,
            mcts_policy_samples=samples_seq,
            mcts_policy_weights=weights_seq,
            backbone=self.backbone,
            actor_head=self.actor_head,
            critic_head=self.critic_head,
            context=ctx_batch,
            history=hist_batch,
            action_mask=mask_batch,
            limb_kinematics=kin_batch,
            lambda_v=self.cfg.lambda_v,
            lambda_p=eff_lambda_p,
            lambda_r=self.cfg.lambda_r,
            lambda_rep=self.cfg.lambda_rep,
            lambda_ent=self.cfg.lambda_ent,
            c_reg=self.cfg.c_reg,
            target_backbone=self.target_backbone,
            target_projector=self.target_projector,
            target_critic_head=self.target_critic_head,
            gamma=self.cfg.gamma,
            q_advantage_weight=self.get_current_q_advantage_weight(),
            min_policy_std_target=self.get_current_std_target(),
            lambda_peak_ent=eff_lambda_peak_ent,
            peak_entropy_floor_ratio=eff_peak_floor_ratio,
            lambda_peak_sep=eff_lambda_peak_sep,
            min_peak_separation=eff_min_peak_sep,
            mcts_joint_commands=jcmd_batch,
            control_seq=ctrl_batch,
            unroll_valid_mask=valid_mask_batch,
            torque_mu_floor=eff_torque_mu_floor,
            lambda_torque_floor=eff_lambda_torque_floor,
            hist_limb_kinematics_0=hist_kin_0_t,
            step_valid_mask=step_valid_mask_t,
            done_seq=done_seq_t,
        )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.backbone.parameters())
            + list(self.actor_head.parameters())
            + list(self.critic_head.parameters())
            + list(self.rep_trainer.parameters()),
            max_norm=5.0,
        )
        self.optimizer.step()
        self._soft_update_target_networks()

        self._diagnostics.update(metrics)
        self._diagnostics["td_error"] = float(metrics.get("loss_v", 0.0))
        return dict(self._diagnostics)

    def get_diagnostics(self) -> Dict[str, float]:
        return dict(self._diagnostics)

    def state_dict(self) -> Dict[str, Any]:
        """Returns a serializable state dictionary of all Agent networks and optimizer."""
        return {
            "backbone": self.backbone.state_dict(),
            "actor_head": self.actor_head.state_dict(),
            "critic_head": self.critic_head.state_dict(),
            "rep_trainer": self.rep_trainer.state_dict(),
            "target_backbone": self.target_backbone.state_dict(),
            "target_critic_head": self.target_critic_head.state_dict(),
            "target_projector": self.target_projector.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "diagnostics": dict(self._diagnostics),
            "total_transitions_observed": int(self.total_transitions_observed),
        }

    @staticmethod
    def _load_compatible_backbone_state(
        backbone_mod: nn.Module, saved_sd: Dict[str, Any]
    ) -> None:
        sd = dict(saved_sd)
        cur_sd = backbone_mod.state_dict()
        if (
            "tokenizer.history_pos_embedding" not in sd
            and "tokenizer.context_pos_embedding" in sd
        ):
            sd["tokenizer.history_pos_embedding"] = sd["tokenizer.context_pos_embedding"].clone()
        w_limb = "tokenizer.limb_proj.0.weight"
        if w_limb in sd and w_limb in cur_sd and sd[w_limb].shape[1] < cur_sd[w_limb].shape[1]:
            sd[w_limb] = torch.nn.functional.pad(
                sd[w_limb], (0, cur_sd[w_limb].shape[1] - sd[w_limb].shape[1])
            )
        for k, v in cur_sd.items():
            if k not in sd or sd[k].shape != v.shape:
                sd[k] = v
        backbone_mod.load_state_dict(sd, strict=False)

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restores Agent networks and optimizer from a state dictionary."""
        if "backbone" in state:
            self._load_compatible_backbone_state(self.backbone, state["backbone"])
        if "actor_head" in state:
            actor_state = dict(state["actor_head"])
            cur_actor_sd = self.actor_head.state_dict()
            w_key = "limb_head.kin_proj.0.weight"
            if w_key in actor_state and w_key in cur_actor_sd:
                saved_w = actor_state[w_key]
                cur_w = cur_actor_sd[w_key]
                if saved_w.shape[1] < cur_w.shape[1]:
                    pad_cols = cur_w.shape[1] - saved_w.shape[1]
                    actor_state[w_key] = torch.nn.functional.pad(
                        saved_w, (0, pad_cols)
                    )
            for k, v in cur_actor_sd.items():
                if k not in actor_state or actor_state[k].shape != v.shape:
                    actor_state[k] = v
            self.actor_head.load_state_dict(actor_state, strict=False)
        if "critic_head" in state:
            self.critic_head.load_state_dict(state["critic_head"])
        if "rep_trainer" in state:
            rep_state = dict(state["rep_trainer"])
            cur_rep_sd = self.rep_trainer.state_dict()
            w_ae = "action_emb.0.weight"
            if w_ae in rep_state and w_ae in cur_rep_sd:
                if rep_state[w_ae].shape[1] < cur_rep_sd[w_ae].shape[1]:
                    rep_state[w_ae] = torch.nn.functional.pad(
                        rep_state[w_ae], (0, cur_rep_sd[w_ae].shape[1] - rep_state[w_ae].shape[1])
                    )
            for k, v in cur_rep_sd.items():
                if k not in rep_state or rep_state[k].shape != v.shape:
                    rep_state[k] = v
            self.rep_trainer.load_state_dict(rep_state, strict=False)
        if "target_backbone" in state:
            self._load_compatible_backbone_state(self.target_backbone, state["target_backbone"])
        elif "backbone" in state:
            self.target_backbone.load_state_dict(self.backbone.state_dict())
        if "target_critic_head" in state:
            self.target_critic_head.load_state_dict(state["target_critic_head"])
        elif "critic_head" in state:
            self.target_critic_head.load_state_dict(self.critic_head.state_dict())
        if "target_projector" in state:
            self.target_projector.load_state_dict(state["target_projector"])
        elif "rep_trainer" in state:
            self.target_projector.load_state_dict(
                self.rep_trainer.consistency_head.projector.state_dict()
            )
        for mod in (self.target_backbone, self.target_critic_head, self.target_projector):
            mod.eval()
            mod.requires_grad_(False)
        if "optimizer" in state:
            opt_sd = copy.deepcopy(state["optimizer"])
            param_list = [p for group in self.optimizer.param_groups for p in group["params"]]
            saved_keys = [
                k for group in opt_sd.get("param_groups", []) for k in group.get("params", [])
            ]
            if len(param_list) == len(saved_keys) and "state" in opt_sd:
                for p, k in zip(param_list, saved_keys):
                    if k in opt_sd["state"]:
                        st = opt_sd["state"][k]
                        for buf_name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                            if (
                                buf_name in st
                                and torch.is_tensor(st[buf_name])
                                and st[buf_name].shape != p.shape
                            ):
                                if (
                                    st[buf_name].dim() == 2
                                    and p.dim() == 2
                                    and st[buf_name].shape[0] == p.shape[0]
                                    and st[buf_name].shape[1] < p.shape[1]
                                ):
                                    pad_c = p.shape[1] - st[buf_name].shape[1]
                                    st[buf_name] = torch.nn.functional.pad(
                                        st[buf_name], (0, pad_c)
                                    )
                                else:
                                    opt_sd["state"].pop(k, None)
                                    break
                self.optimizer.load_state_dict(opt_sd)
        if "diagnostics" in state:
            self._diagnostics.update(state["diagnostics"])
        if "total_transitions_observed" in state:
            self.total_transitions_observed = max(0, int(state["total_transitions_observed"]))

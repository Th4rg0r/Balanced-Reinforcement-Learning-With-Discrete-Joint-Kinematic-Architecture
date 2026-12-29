"""Model Representation Trainer and SimSiam Consistency Head for LA-MCTS."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from la_mcts.backbone import min_max_normalize, SelfAttentionBackbone, combine_cumulative_rep
from la_mcts.gmm_heads import MultiPeakGMMActorHead, SupportCriticHead


class SimSiamConsistencyHead(nn.Module):
    """SimSiam-style Projector and Predictor MLPs for self-supervised representation consistency."""

    def __init__(
        self,
        latent_dim: int = 256,
        proj_dim: int = 512,
        pred_dim: int = 256,
        beta_mse: float = 1.0,
    ) -> None:
        super().__init__()
        self.beta_mse = beta_mse
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.SiLU(),
            nn.Linear(proj_dim, proj_dim),
            nn.LayerNorm(proj_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(proj_dim, pred_dim),
            nn.LayerNorm(pred_dim),
            nn.SiLU(),
            nn.Linear(pred_dim, proj_dim),
        )

    def project(self, z: torch.Tensor) -> torch.Tensor:
        return self.projector(z)

    def predict(self, p: torch.Tensor) -> torch.Tensor:
        return self.predictor(p)

    def forward_per_sample(
        self,
        z_hat: torch.Tensor,
        z_true: torch.Tensor,
        target_projector: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        """Per-sample hybrid SimSiam cosine + stop-gradient MSE loss of shape (B,)."""
        p_hat = self.projector(z_hat)
        q_hat = self.predictor(p_hat)
        proj = target_projector if target_projector is not None else self.projector
        with torch.no_grad():
            p_true = proj(z_true.detach()).detach()
        cos_sim = F.cosine_similarity(q_hat, p_true, dim=-1, eps=1e-8)
        mse = (z_hat - z_true.detach()).pow(2).mean(dim=-1)
        return (1.0 - cos_sim) + self.beta_mse * mse

    def forward(
        self,
        z_hat: torch.Tensor,
        z_true: torch.Tensor,
        target_projector: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        """Computes hybrid SimSiam negative cosine similarity + stop-gradient MSE loss."""
        return self.forward_per_sample(z_hat, z_true, target_projector).mean()


class FiLMResidualBlock(nn.Module):
    """Action-Conditioned FiLM Residual Block: h + W2 * SiLU(gamma * LN(W1 * h) + beta)."""

    def __init__(self, latent_dim: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, latent_dim)
        self.ln = nn.LayerNorm(latent_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(latent_dim, latent_dim)

    def forward(
        self, h: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor
    ) -> torch.Tensor:
        mod = gamma * self.ln(self.fc1(h)) + beta
        return h + self.fc2(self.act(mod))


class ModelRepresentationTrainer(nn.Module):
    """Latent dynamics and reward model g_psi(z_t, a_t) -> (z_hat_{t+1}, r_hat_t)."""

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 8,
        num_blocks: int = 3,
        proj_dim: int = 512,
        pred_dim: int = 256,
        beta_mse: float = 1.0,
        latent_ema_decay: float = 0.4,
        mcts_step_horizon: int = 6,
        critic_horizon_steps: int = 40,
    ) -> None:
        super().__init__()
        self.mcts_step_horizon = max(1, int(mcts_step_horizon))
        self.critic_horizon_steps = int(critic_horizon_steps)
        self.control_dim = 3 * int(action_dim)
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.num_blocks = num_blocks
        self.proj_dim = proj_dim
        self.pred_dim = pred_dim
        self.latent_ema_decay = float(latent_ema_decay)

        # Action encoder producing FiLM modulation parameters (gamma_a, beta_a)
        self.action_emb = nn.Sequential(
            nn.Linear(self.control_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, 2 * latent_dim),
        )

        self.blocks = nn.ModuleList(
            [FiLMResidualBlock(latent_dim=latent_dim) for _ in range(num_blocks)]
        )
        self.out_ln = nn.LayerNorm(latent_dim)

        self.reward_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.SiLU(),
            nn.Linear(latent_dim // 2, 1),
        )

        # Termination probability head d_psi(z_t, a_t) predicting P(terminated | z_t, a_t)
        self.done_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.SiLU(),
            nn.Linear(latent_dim // 2, 1),
        )
        nn.init.constant_(self.done_head[-1].bias, -4.0)

        self.consistency_head = SimSiamConsistencyHead(
            latent_dim=latent_dim,
            proj_dim=proj_dim,
            pred_dim=pred_dim,
            beta_mse=beta_mse,
        )

    def _align_control_input(self, control_or_action: torch.Tensor) -> torch.Tensor:
        """Maps whole-body control sets / flat controls / legacy motor torques to (B, 3 * action_dim)."""
        x = control_or_action
        if x.dim() >= 4 or (x.dim() == 3 and x.shape[-1] == 3):
            if x.dim() == 3:
                x = x.unsqueeze(0)
            b = x.shape[0]
            x = x.reshape(b, -1, 3)
            n_ank = x.shape[1]
            if n_ank < self.action_dim:
                pad = torch.zeros(
                    b, self.action_dim - n_ank, 3, device=x.device, dtype=x.dtype
                )
                x = torch.cat([x, pad], dim=1)
            else:
                x = x[:, : self.action_dim]
            return x.reshape(b, self.control_dim)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.shape[-1] == self.control_dim and self.control_dim != self.action_dim:
            return x
        a = self._align_action_dim(x)
        lifted = torch.stack(
            [a, a.abs(), (a.abs() < 1e-6).to(dtype=a.dtype)], dim=-1
        )
        return lifted.reshape(a.shape[0], self.control_dim)

    def _align_action_dim(self, action: torch.Tensor) -> torch.Tensor:
        cur_dim = action.shape[-1]
        if cur_dim == self.action_dim:
            return action
        if cur_dim < self.action_dim:
            pad = torch.zeros(
                *action.shape[:-1],
                self.action_dim - cur_dim,
                device=action.device,
                dtype=action.dtype,
            )
            return torch.cat([action, pad], dim=-1)
        return action[..., : self.action_dim]

    def _forward_core(
        self, z_t: torch.Tensor, a_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Runs FiLM residual dynamics predicting (z_next, r_hat, done_logit, squeeze_out)."""
        squeeze_out = False
        if z_t.dim() == 1:
            z_t = z_t.unsqueeze(0)
            squeeze_out = True
        if a_t.dim() == 1:
            a_t = a_t.unsqueeze(0)

        a_t = self._align_control_input(a_t)
        film_params = self.action_emb(a_t)
        gamma_a, beta_a = torch.chunk(film_params, 2, dim=-1)
        # Center gamma around 1.0 for stable identity initialization
        gamma_a = 1.0 + gamma_a

        h = z_t
        for block in self.blocks:
            h = block(h, gamma_a, beta_a)

        z_next = min_max_normalize(self.out_ln(h), eps=1e-6)
        r_hat = self.reward_head(h)
        done_logit = self.done_head(h)
        return z_next, r_hat, done_logit, squeeze_out

    def forward(
        self, z_t: torch.Tensor, a_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicts next penultimate representation z_hat_{t+1} in [0, 1]^d and reward r_hat_t."""
        z_next, r_hat, _, squeeze_out = self._forward_core(z_t, a_t)
        if squeeze_out:
            return z_next.squeeze(0), r_hat.squeeze(0)
        return z_next, r_hat

    def forward_with_done(
        self, z_t: torch.Tensor, a_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predicts (z_hat_{t+1}, r_hat_t, done_prob_t) with sigmoid termination probability."""
        z_next, r_hat, done_logit, squeeze_out = self._forward_core(z_t, a_t)
        done_prob = torch.sigmoid(done_logit)
        if squeeze_out:
            return z_next.squeeze(0), r_hat.squeeze(0), done_prob.squeeze(0)
        return z_next, r_hat, done_prob

    def compute_unrolled_loss(
        self,
        obs_seq: torch.Tensor,
        action_seq: torch.Tensor,
        reward_seq: torch.Tensor,
        target_value_seq: torch.Tensor,
        mcts_policy_samples: torch.Tensor,
        mcts_policy_weights: torch.Tensor,
        backbone: SelfAttentionBackbone,
        actor_head: MultiPeakGMMActorHead,
        critic_head: SupportCriticHead,
        context: Optional[torch.Tensor] = None,
        history: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
        limb_kinematics: Optional[torch.Tensor] = None,
        lambda_v: float = 0.5,
        lambda_p: float = 1.0,
        lambda_r: float = 1.0,
        lambda_rep: float = 4.0,
        lambda_ent: float = 0.05,
        c_reg: float = 1e-4,
        target_backbone: Optional[SelfAttentionBackbone] = None,
        target_projector: Optional[nn.Module] = None,
        target_critic_head: Optional[SupportCriticHead] = None,
        gamma: float = 0.99,
        q_advantage_weight: float = 2.0,
        min_policy_std_target: float = 0.22,
        lambda_peak_ent: float = 0.15,
        peak_entropy_floor_ratio: float = 0.70,
        lambda_peak_sep: float = 0.25,
        min_peak_separation: float = 0.40,
        mcts_joint_commands: Optional[torch.Tensor] = None,
        control_seq: Optional[torch.Tensor] = None,
        unroll_valid_mask: Optional[torch.Tensor] = None,
        torque_mu_floor: float = -1.2,
        lambda_torque_floor: float = 0.0,
        hist_limb_kinematics_0: Optional[torch.Tensor] = None,
        step_valid_mask: Optional[torch.Tensor] = None,
        done_seq: Optional[torch.Tensor] = None,
        lambda_done: float = 0.5,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Computes K-step unrolled total loss with SimSiam representation consistency.

        Args:
            obs_seq: (B, K+1, D_s)
            action_seq: (B, K, N)
            reward_seq: (B, K)
            target_value_seq: (B, K+1)
            mcts_policy_samples: (B, K+1, K_act, N)
            mcts_policy_weights: (B, K+1, K_act)
        """
        bsz, k_plus_1, obs_dim = obs_seq.shape
        unroll_k = k_plus_1 - 1

        # Encode step k = 0 with online backbone so gradients flow into representation
        hist_0 = history[:, 0, :] if (history is not None and history.dim() == 3) else history
        if limb_kinematics is None:
            kin_0 = None
        elif limb_kinematics.dim() == 4:
            kin_0 = limb_kinematics[:, 0]
        else:
            kin_0 = limb_kinematics
        z_hat = backbone(obs_seq[:, 0], context=context, history=hist_0, limb_kinematics=kin_0)
        prev_cum_0 = backbone.compute_prev_cumulative(
            context,
            hist_0,
            alpha=self.latent_ema_decay,
            hist_limb_kinematics=hist_limb_kinematics_0,
        )
        cum_hat = combine_cumulative_rep(z_hat, prev_cum_0, alpha=self.latent_ema_decay)

        # Encode k = 1..K target representations under no_grad using target_backbone when provided
        z_target_seq: Optional[torch.Tensor] = None
        if unroll_k > 0:
            targ_bb = target_backbone if target_backbone is not None else backbone
            with torch.no_grad():
                flat_obs_targ = obs_seq[:, 1:].reshape(bsz * unroll_k, obs_dim)
                flat_ctx_targ = (
                    context.unsqueeze(1)
                    .expand(bsz, unroll_k, -1)
                    .reshape(bsz * unroll_k, -1)
                    if context is not None
                    else None
                )
                flat_hist_targ = None
                if history is not None:
                    if history.dim() == 3:
                        flat_hist_targ = history[:, 1:].reshape(bsz * unroll_k, -1)
                    elif history.dim() == 2:
                        flat_hist_targ = (
                            history.unsqueeze(1)
                            .expand(bsz, unroll_k, -1)
                            .reshape(bsz * unroll_k, -1)
                        )
                flat_kin_targ = None
                if limb_kinematics is not None:
                    if limb_kinematics.dim() == 4:
                        flat_kin_targ = limb_kinematics[:, 1 : 1 + unroll_k].reshape(
                            bsz * unroll_k, limb_kinematics.size(2), limb_kinematics.size(3)
                        )
                    elif limb_kinematics.dim() == 3:
                        flat_kin_targ = (
                            limb_kinematics.unsqueeze(1)
                            .expand(bsz, unroll_k, limb_kinematics.size(1), limb_kinematics.size(2))
                            .reshape(bsz * unroll_k, limb_kinematics.size(1), limb_kinematics.size(2))
                        )
                    elif limb_kinematics.dim() == 2:
                        flat_kin_targ = limb_kinematics.unsqueeze(0).expand(
                            bsz * unroll_k, limb_kinematics.size(0), limb_kinematics.size(1)
                        )
                z_target_seq = targ_bb(
                    flat_obs_targ,
                    context=flat_ctx_targ,
                    history=flat_hist_targ,
                    limb_kinematics=flat_kin_targ,
                ).view(bsz, unroll_k, -1)

        # Active action dimension scaling for pre-tanh log-prob (avoids negative Jacobian offset)
        if action_mask is not None:
            active_dims = (
                action_mask.sum().clamp_min(1.0)
                if action_mask.dim() == 1
                else action_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
            )
        else:
            active_dims = float(actor_head.action_dim)
        loss_r = torch.tensor(0.0, device=obs_seq.device, dtype=obs_seq.dtype)
        loss_rep = torch.tensor(0.0, device=obs_seq.device, dtype=obs_seq.dtype)
        loss_done = torch.tensor(0.0, device=obs_seq.device, dtype=obs_seq.dtype)
        z_list = [z_hat]
        cum_list = [cum_hat]

        for k in range(1, unroll_k + 1):
            step_ctrl = control_seq[:, k - 1] if control_seq is not None else action_seq[:, k - 1]
            z_hat, r_hat, done_logit_hat, _ = self._forward_core(z_hat, step_ctrl)
            # MuZero / EfficientZero 0.5 gradient scaling across unroll steps
            z_hat = 0.5 * z_hat + 0.5 * z_hat.detach()
            cum_hat = combine_cumulative_rep(z_hat, cum_hat, alpha=self.latent_ema_decay)
            z_list.append(z_hat)
            cum_list.append(cum_hat)

            z_target_k = z_target_seq[:, k - 1, :]
            rep_k = self.consistency_head.forward_per_sample(
                z_hat, z_target_k, target_projector=target_projector
            )
            rew_k = F.smooth_l1_loss(
                r_hat.squeeze(-1), reward_seq[:, k - 1], beta=1.0, reduction="none"
            )
            if done_seq is not None:
                done_k = F.binary_cross_entropy_with_logits(
                    done_logit_hat.squeeze(-1),
                    done_seq[:, k - 1].to(dtype=done_logit_hat.dtype),
                    reduction="none",
                )
            else:
                done_k = None
            if unroll_valid_mask is not None:
                w_k = unroll_valid_mask[:, k - 1].to(dtype=rep_k.dtype)
                loss_rep = loss_rep + (rep_k * w_k).sum()
                loss_r = loss_r + (rew_k * w_k).sum()
                if done_k is not None:
                    loss_done = loss_done + (done_k * w_k).sum()
            else:
                loss_rep = loss_rep + rep_k.mean()
                loss_r = loss_r + rew_k.mean()
                if done_k is not None:
                    loss_done = loss_done + done_k.mean()

        n_steps = unroll_k + 1
        z_seq = torch.stack(z_list, dim=1)  # (B, K+1, D)
        z_flat = z_seq.reshape(bsz * n_steps, -1)
        cum_seq = torch.stack(cum_list, dim=1)  # (B, K+1, D)
        cum_flat = cum_seq.reshape(bsz * n_steps, -1)
        target_v_flat = target_value_seq[:, :n_steps].reshape(bsz * n_steps)
        if step_valid_mask is not None:
            sv_mask = step_valid_mask[:, :n_steps].to(dtype=obs_seq.dtype)
            sv_denom = sv_mask.sum().clamp_min(1.0)
            loss_v_per = critic_head.compute_loss_per_sample(cum_flat, target_v_flat).view(
                bsz, n_steps
            )
            loss_v = (loss_v_per * sv_mask).sum() / sv_denom
        else:
            sv_mask = None
            sv_denom = None
            loss_v = critic_head.compute_loss(cum_flat, target_v_flat) * float(n_steps)

        if limb_kinematics is None:
            kin_flat = None
        elif limb_kinematics.dim() == 4:
            kin_flat = limb_kinematics[:, :n_steps].reshape(
                bsz * n_steps, limb_kinematics.size(2), limb_kinematics.size(3)
            )
        elif limb_kinematics.dim() == 3:
            kin_flat = (
                limb_kinematics.unsqueeze(1)
                .expand(bsz, n_steps, limb_kinematics.size(1), limb_kinematics.size(2))
                .reshape(bsz * n_steps, limb_kinematics.size(1), limb_kinematics.size(2))
            )
        else:
            kin_flat = limb_kinematics

        if action_mask is None or action_mask.dim() == 1:
            mask_flat = action_mask
        else:
            mask_flat = (
                action_mask.unsqueeze(1)
                .expand(bsz, n_steps, action_mask.size(-1))
                .reshape(bsz * n_steps, action_mask.size(-1))
            )

        samples_flat = mcts_policy_samples[:, :n_steps].reshape(
            bsz * n_steps, mcts_policy_samples.size(2), mcts_policy_samples.size(3)
        )
        jcmd_flat: Optional[torch.Tensor] = None
        if mcts_joint_commands is not None and mcts_joint_commands.dim() == 6:
            jcmd_flat = mcts_joint_commands[:, :n_steps].reshape(
                bsz * n_steps,
                mcts_joint_commands.size(2),
                mcts_joint_commands.size(3),
                mcts_joint_commands.size(4),
                mcts_joint_commands.size(5),
            )
        weights_seq = mcts_policy_weights[:, :n_steps]

        # Off-policy Actor-Critic Q-advantage weighting for offline ("disciple") or skipped-MCTS steps
        # where MCTS tree search was not run (all K_act candidate rows hold a_beh).
        k_act_cand = samples_flat.size(1)
        if k_act_cand >= 2:
            cand_spread = (
                (samples_flat[:, 1:, :] - samples_flat[:, :1, :])
                .abs()
                .amax(dim=(-2, -1))
            )
            if jcmd_flat is not None:
                jcmd_spread = (
                    (jcmd_flat[:, 1:] - jcmd_flat[:, :1])
                    .abs()
                    .amax(dim=(-4, -3, -2, -1))
                )
                cand_spread = torch.maximum(cand_spread, jcmd_spread)
            is_offline_flat = cand_spread <= 1e-6
            if bool(is_offline_flat.any()):
                with torch.no_grad():
                    off_idx = torch.nonzero(is_offline_flat, as_tuple=False).squeeze(-1)
                    m_off = int(off_idx.numel())
                    z_off = z_flat[off_idx].detach()
                    cum_off = cum_flat[off_idx].detach()
                    mask_off = (
                        mask_flat[off_idx]
                        if (mask_flat is not None and mask_flat.dim() == 2)
                        else mask_flat
                    )
                    kin_off = (
                        kin_flat[off_idx]
                        if (kin_flat is not None and kin_flat.dim() == 3)
                        else kin_flat
                    )
                    a_beh = samples_flat[off_idx, 0:1, :]  # (M, 1, N)
                    a_own, _ = actor_head.sample_actions(
                        cum_off,
                        k_act=k_act_cand - 1,
                        temperature=1.0,
                        action_mask=mask_off,
                        limb_kinematics=kin_off,
                    )
                    if a_own.dim() == 2:
                        a_own = a_own.unsqueeze(1)
                    cand_actions = torch.cat([a_beh, a_own], dim=1)  # (M, K_act, N)

                    if jcmd_flat is not None and actor_head.last_sampled_joint_commands is not None:
                        own_a_c, own_t_c, own_s_c = actor_head.last_sampled_joint_commands
                        if own_a_c.dim() == 3:
                            own_a_c = own_a_c.unsqueeze(0)
                            own_t_c = own_t_c.unsqueeze(0)
                            own_s_c = own_s_c.unsqueeze(0)
                        jcmd_own = torch.stack([own_a_c, own_t_c, own_s_c], dim=-1)
                        if jcmd_own.dim() == 4:
                            jcmd_own = jcmd_own.unsqueeze(1)
                        l_buf = jcmd_flat.size(2)
                        j_buf = jcmd_flat.size(3)
                        if jcmd_own.size(2) < l_buf:
                            pad_l = torch.zeros(
                                m_off, k_act_cand - 1, l_buf - jcmd_own.size(2), jcmd_own.size(3), 3,
                                device=jcmd_own.device, dtype=jcmd_own.dtype,
                            )
                            pad_l[..., 1] = 0.5
                            jcmd_own = torch.cat([jcmd_own, pad_l], dim=2)
                        else:
                            jcmd_own = jcmd_own[:, :, :l_buf]
                        if jcmd_own.size(3) < j_buf:
                            pad_j = torch.zeros(
                                m_off, k_act_cand - 1, l_buf, j_buf - jcmd_own.size(3), 3,
                                device=jcmd_own.device, dtype=jcmd_own.dtype,
                            )
                            pad_j[..., 1] = 0.5
                            jcmd_own = torch.cat([jcmd_own, pad_j], dim=3)
                        else:
                            jcmd_own = jcmd_own[:, :, :, :j_buf]
                        jcmd_beh = jcmd_flat[off_idx, 0:1]
                        jcmd_flat = jcmd_flat.clone()
                        jcmd_flat[off_idx] = torch.cat([jcmd_beh, jcmd_own], dim=1)

                    z_off_exp = (
                        z_off.unsqueeze(1)
                        .expand(m_off, k_act_cand, -1)
                        .reshape(m_off * k_act_cand, -1)
                    )
                    cum_off_exp = (
                        cum_off.unsqueeze(1)
                        .expand(m_off, k_act_cand, -1)
                        .reshape(m_off * k_act_cand, -1)
                    )
                    a_cand_flat = cand_actions.reshape(m_off * k_act_cand, -1)
                    if jcmd_flat is not None:
                        ctrl_cand = jcmd_flat[off_idx].reshape(
                            m_off * k_act_cand, jcmd_flat.size(2), jcmd_flat.size(3), 3
                        )
                        z_next_pred, r_pred, done_pred = self.forward_with_done(
                            z_off_exp, ctrl_cand
                        )
                    else:
                        z_next_pred, r_pred, done_pred = self.forward_with_done(
                            z_off_exp, a_cand_flat
                        )
                    cum_next_pred = combine_cumulative_rep(
                        z_next_pred, cum_off_exp, alpha=self.latent_ema_decay
                    )
                    eval_critic = (
                        target_critic_head
                        if target_critic_head is not None
                        else critic_head
                    )
                    v_next_pred = eval_critic(cum_next_pred).squeeze(-1)
                    if self.critic_horizon_steps > 0:
                        stage_disc = max(
                            0.0, float(self.critic_horizon_steps - self.mcts_step_horizon)
                        ) / float(self.critic_horizon_steps)
                    else:
                        stage_disc = float(gamma) ** self.mcts_step_horizon
                    cont_mask = 1.0 - done_pred.squeeze(-1)
                    # Evaluate all candidates (including slot 0) on the same model basis
                    # so systematic reward/value bias affects all candidates symmetrically.
                    # Softmax is shift-invariant, so centering by q_cand.mean() avoids a
                    # redundant critic(cum_off) forward pass.
                    q_cand = (
                        r_pred.squeeze(-1) + cont_mask * float(stage_disc) * v_next_pred
                    ).view(m_off, k_act_cand)
                    q_mean = q_cand.mean(dim=-1, keepdim=True)
                    q_std = q_cand.std(dim=-1, keepdim=True).clamp_min(0.1)
                    adv_norm = (q_cand - q_mean) / q_std
                    w_off = F.softmax(float(q_advantage_weight) * adv_norm, dim=-1)

                    samples_flat = samples_flat.clone()
                    samples_flat[off_idx] = cand_actions
                    weights_flat = weights_seq.reshape(bsz * n_steps, k_act_cand).clone()
                    weights_flat[off_idx] = w_off
                    weights_seq = weights_flat.view(bsz, n_steps, k_act_cand)

        log_probs_flat, policy_entropy, peak_entropy, mean_policy_std, mu_flat = (
            actor_head.compute_log_prob_pre_tanh_and_entropy(
                cum_flat,
                samples_flat,
                action_mask=mask_flat,
                limb_kinematics=kin_flat,
                return_mu=True,
                joint_commands=jcmd_flat,
            )
        )
        marg_reg = getattr(actor_head, "_last_marginal_reg", None)
        if marg_reg is not None:
            actor_head._last_marginal_reg = None
        log_probs_seq = log_probs_flat.view(bsz, n_steps, -1)
        loss_p_per = -torch.sum(weights_seq * log_probs_seq, dim=-1) / active_dims
        if sv_mask is not None and sv_denom is not None:
            loss_p = (loss_p_per * sv_mask).sum() / sv_denom
        else:
            loss_p = loss_p_per.mean(dim=0).sum() / float(k_plus_1)
            loss_v = loss_v / float(k_plus_1)
        if unroll_k > 0:
            if unroll_valid_mask is not None:
                denom_valid = unroll_valid_mask[:, :unroll_k].sum().clamp_min(1.0).to(
                    dtype=loss_r.dtype
                )
                loss_r = loss_r / denom_valid
                loss_rep = loss_rep / denom_valid
                if done_seq is not None:
                    loss_done = loss_done / denom_valid
            else:
                loss_r = loss_r / float(unroll_k)
                loss_rep = loss_rep / float(unroll_k)
                if done_seq is not None:
                    loss_done = loss_done / float(unroll_k)

        # L2 weight regularization
        reg_loss = torch.tensor(0.0, device=obs_seq.device, dtype=obs_seq.dtype)
        if c_reg > 0.0:
            for p in self.parameters():
                reg_loss = reg_loss + p.pow(2).sum()
            for p in backbone.parameters():
                reg_loss = reg_loss + p.pow(2).sum()

        # Mixture-weight categorical entropy regularization (Point C):
        # keeps all GMM modes alive and distinct while the critic warms up,
        # without forcing destructive per-joint Gaussian variance.
        max_peak_ent = math.log(max(1, int(actor_head.num_peaks)))
        clamped_floor_ratio = min(1.0, max(0.0, float(peak_entropy_floor_ratio)))
        peak_ent_floor = clamped_floor_ratio * max_peak_ent
        peak_floor_penalty = F.relu(peak_ent_floor - peak_entropy).mean() * 2.0
        eff_lambda_peak = max(0.0, float(lambda_peak_ent))
        loss_peak_ent = eff_lambda_peak * (peak_floor_penalty - peak_entropy.mean())

        # Pairwise geometric separation between GMM peak means tanh(mu_i), tanh(mu_j)
        # enforced PER JOINT over active masked DOFs so one wide-separation leg (e.g., L0)
        # can never mask collapsed peaks on passive legs (L1-L3). In marginal_control_mode,
        # separation is enforced independently on both angle_mu and torque_mu.
        def _per_joint_sep_loss(
            mu_t: torch.Tensor,
            mask_t: Optional[torch.Tensor],
            target_sep: float,
            triu: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            sq = torch.tanh(mu_t)
            pair_d = (sq.unsqueeze(2) - sq.unsqueeze(1)).abs()[:, triu, :]  # (N, P, A)
            pen = F.relu(target_sep - pair_d)
            if mask_t is not None:
                m_j = mask_t.unsqueeze(1).expand_as(pen)
                denom_j = m_j.sum().clamp_min(1.0)
                return (pen * m_j).sum() / denom_j, (pair_d * m_j).sum() / denom_j
            return pen.mean(), pair_d.mean()

        m_peaks = mu_flat.size(1)
        loss_torque_floor = torch.tensor(0.0, device=obs_seq.device, dtype=obs_seq.dtype)
        if m_peaks >= 2:
            triu_mask = torch.triu(
                torch.ones((m_peaks, m_peaks), device=mu_flat.device, dtype=torch.bool),
                diagonal=1,
            )
            eff_lambda_sep = max(0.0, float(lambda_peak_sep))
            sep_target = float(min_peak_separation)
            if marg_reg is not None:
                marg_mask = marg_reg["mask"]
                sep_a, dist_a = _per_joint_sep_loss(
                    marg_reg["angle_mu"], marg_mask, sep_target, triu_mask
                )
                sep_t, dist_t = _per_joint_sep_loss(
                    marg_reg["torque_mu"], marg_mask, sep_target, triu_mask
                )
                peak_mean_sep = 0.5 * (dist_a + dist_t)
                loss_peak_sep = eff_lambda_sep * 0.5 * (sep_a + sep_t)
            else:
                if mask_flat is not None:
                    sep_mask = (
                        mask_flat.unsqueeze(0).expand(mu_flat.size(0), -1)
                        if mask_flat.dim() == 1
                        else mask_flat
                    )
                else:
                    sep_mask = None
                sep_all, peak_mean_sep = _per_joint_sep_loss(
                    mu_flat, sep_mask, sep_target, triu_mask
                )
                loss_peak_sep = eff_lambda_sep * sep_all
        else:
            peak_mean_sep = torch.tensor(0.0, device=obs_seq.device, dtype=obs_seq.dtype)
            loss_peak_sep = torch.tensor(0.0, device=obs_seq.device, dtype=obs_seq.dtype)

        # Annealed soft lower bound on per-joint expected torque_mu (Option B):
        # uses probability-weighted mean E_p[torque_mu] over GMM peaks so a collapsed limb
        # cannot satisfy the floor with a low-probability dummy peak while executing near-zero
        # torque. Falls back to max_peak if peak_probs is absent from marg_reg.
        if marg_reg is not None and float(lambda_torque_floor) > 0.0:
            marg_mask = marg_reg["mask"]
            t_mu = marg_reg["torque_mu"]  # (N, M, A)
            peak_probs = marg_reg.get("peak_probs")
            if peak_probs is not None and peak_probs.shape[:2] == t_mu.shape[:2]:
                p_norm = peak_probs / peak_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                eff_t_mu = (p_norm.unsqueeze(-1) * t_mu).sum(dim=1)  # (N, A)
            else:
                eff_t_mu = t_mu.max(dim=1).values  # (N, A)
            t_floor_pen = (
                F.relu(float(torque_mu_floor) - eff_t_mu) * marg_mask
            ).sum() / marg_mask.sum().clamp_min(1.0)
            loss_torque_floor = float(lambda_torque_floor) * t_floor_pen

        # Per-joint Gaussian std bounds [std_floor, std_ceil]
        # In marginal_control_mode, apply the floor per joint on both angle_std and torque_std
        # so passive legs cannot silently collapse std while active legs keep the global mean high.
        std_floor = max(0.05, float(min_policy_std_target))
        std_ceil = max(std_floor + 0.15, 0.45)
        if marg_reg is not None:
            marg_mask = marg_reg["mask"]
            m_denom = marg_mask.sum().clamp_min(1.0)
            a_floor = (
                F.relu(std_floor - marg_reg["angle_std_mix"]) * marg_mask
            ).sum() / m_denom
            t_floor = (
                F.relu(std_floor - marg_reg["torque_std_mix"]) * marg_mask
            ).sum() / m_denom
            std_floor_bonus = -0.5 * (a_floor + t_floor) * 5.0
        else:
            std_floor_bonus = -F.relu(std_floor - mean_policy_std).mean() * 5.0
        std_ceil_penalty = F.relu(mean_policy_std - std_ceil).pow(2).mean() * 5.0
        loss_ent = std_floor_bonus - std_ceil_penalty

        eff_lambda_done = float(lambda_done) if done_seq is not None else 0.0
        total_loss = (
            lambda_v * loss_v
            + lambda_p * loss_p
            + lambda_r * loss_r
            + lambda_rep * loss_rep
            + eff_lambda_done * loss_done
            - lambda_ent * loss_ent
            + loss_peak_ent
            + loss_peak_sep
            + loss_torque_floor
            + c_reg * reg_loss
        )

        metrics = {
            "loss_total": float(total_loss.detach().item()),
            "loss_v": float(loss_v.detach().item()),
            "loss_p": float(loss_p.detach().item()),
            "loss_r": float(loss_r.detach().item()),
            "loss_rep": float(loss_rep.detach().item()),
            "loss_done": float(loss_done.detach().item()),
            "loss_peak_ent": float(loss_peak_ent.detach().item()),
            "loss_peak_sep": float(loss_peak_sep.detach().item()),
            "loss_torque_floor": float(loss_torque_floor.detach().item()),
            "policy_entropy": float(policy_entropy.mean().detach().item()),
            "peak_entropy": float(peak_entropy.mean().detach().item()),
            "peak_ent_floor": float(peak_ent_floor),
            "peak_mean_sep": float(peak_mean_sep.detach().item()),
            "policy_std": float(mean_policy_std.mean().detach().item()),
        }
        return total_loss, metrics

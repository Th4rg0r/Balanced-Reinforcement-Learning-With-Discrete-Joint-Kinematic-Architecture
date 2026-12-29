"""Multi-Peak GMM Actor Head and Categorical Support Critic Head for LA-MCTS."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as D

from la_mcts.backbone import LIMB_GEOM_DIM, encode_limb_kinematics


@dataclass
class JointReadyDistributionParams:
    """Per-limb (per-joint) 6-head distribution parameters for (angle, positive_torque, stop).

    For each limb l in {0..n_limbs-1} and its 2 hinges (0: hip, 1: knee/ankle):
    - angle_logits: (..., n_limbs, num_angle_peaks) mixture weights combining hip & knee angles
    - angle_mu: (..., n_limbs, num_angle_peaks, joints_per_limb) pre-tanh means -> tanh in [-1, 1] (mid ± 90 deg)
    - angle_std: (..., n_limbs, num_angle_peaks, joints_per_limb) stds for angle peaks
    - torque_logits: (..., n_limbs, num_torque_peaks) mixture weights combining hip & knee positive torques
    - torque_mu: (..., n_limbs, num_torque_peaks, joints_per_limb) pre-squash means -> 0.5*(tanh+1) in (0, 1)
    - torque_std: (..., n_limbs, num_torque_peaks, joints_per_limb) stds for positive torque peaks
    - stop_logits: (..., n_limbs, joints_per_limb) Bernoulli logits for boolean stop per hinge
    """

    angle_logits: torch.Tensor
    angle_mu: torch.Tensor
    angle_std: torch.Tensor
    torque_logits: torch.Tensor
    torque_mu: torch.Tensor
    torque_std: torch.Tensor
    stop_logits: torch.Tensor


@dataclass
class WholeBodyControlParams:
    """Whole-body M-peak (angle, torque) GMM over ALL ankles jointly plus per-ankle stop logits.

    - peak_logits: (B, M) shared mixture logits coupling every ankle's angle and torque
    - angle_mu / angle_std: (B, M, n_limbs, n_j) pre-tanh Gaussian parameters
    - torque_mu / torque_std: (B, M, n_limbs, n_j) pre-squash Gaussian parameters
    - stop_logits: (B, n_limbs, n_j)
    - per_limb_logits: (B, M, n_limbs)
    """

    peak_logits: torch.Tensor
    angle_mu: torch.Tensor
    angle_std: torch.Tensor
    torque_mu: torch.Tensor
    torque_std: torch.Tensor
    stop_logits: torch.Tensor
    per_limb_logits: torch.Tensor


class TanhMixtureSameFamily:
    """Bijective tanh-squashed Gaussian Mixture Model distribution in [-1, 1]^N.

    Wraps torch.distributions.MixtureSameFamily with exact Jacobian-corrected log_prob
    and optional action-dimension masking for variable morphologies.
    """

    def __init__(
        self,
        logits: torch.Tensor,
        mu: torch.Tensor,
        std: torch.Tensor,
        eps: float = 1e-6,
    ) -> None:
        self.logits = logits
        self.mu = mu
        self.std = std
        self.eps = eps

        self.mix = D.Categorical(logits=logits, validate_args=False)
        self.comp = D.Independent(
            D.Normal(loc=mu, scale=std, validate_args=False),
            reinterpreted_batch_ndims=1,
            validate_args=False,
        )
        self.gmm = D.MixtureSameFamily(
            mixture_distribution=self.mix,
            component_distribution=self.comp,
            validate_args=False,
        )

    @property
    def batch_shape(self) -> torch.Size:
        return self.gmm.batch_shape

    @property
    def event_shape(self) -> torch.Size:
        return self.gmm.event_shape

    def sample(
        self,
        sample_shape: torch.Size | Tuple[int, ...] = torch.Size(),
        action_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Draws samples u ~ GMM and applies a = tanh(u) in (-1, 1)^N."""
        if isinstance(sample_shape, int):
            sample_shape = (sample_shape,)
        u = self.gmm.sample(torch.Size(sample_shape))
        a = torch.tanh(u)
        if action_mask is not None:
            a = a * action_mask
        return a

    def rsample_mode(self, action_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Deterministic evaluation action selecting the highest-weight mixture mode."""
        best_peak = torch.argmax(self.logits, dim=-1)  # (...,)
        idx = best_peak.unsqueeze(-1).unsqueeze(-1).expand(*best_peak.shape, 1, self.mu.shape[-1])
        chosen_mu = torch.gather(self.mu, dim=-2, index=idx).squeeze(-2)
        a = torch.tanh(chosen_mu)
        if action_mask is not None:
            a = a * action_mask
        return a

    def log_prob(
        self, a: torch.Tensor, action_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Computes exact Jacobian-corrected log probability density log pi(a | z_t)."""
        a_safe = torch.clamp(a, -0.999999, 0.999999)
        u = torch.atanh(a_safe)

        if action_mask is None:
            log_p_u = self.gmm.log_prob(u)
            jacobian = torch.sum(torch.log(1.0 - a_safe.pow(2) + self.eps), dim=-1)
            return log_p_u - jacobian

        # Masked evaluation across active joint dimensions
        # u shape: (..., N), mu/std shape: (..., M, N)
        u_exp = u.unsqueeze(-2)  # (..., 1, N)
        mask_exp = action_mask.unsqueeze(-2)  # (..., 1, N)
        var = self.std.pow(2)
        log_comp_per_dim = -0.5 * (
            ((u_exp - self.mu) / self.std).pow(2)
            + 2.0 * torch.log(self.std)
            + math.log(2.0 * math.pi)
        )
        log_comp = torch.sum(log_comp_per_dim * mask_exp, dim=-1)  # (..., M)
        log_mix = F.log_softmax(self.logits, dim=-1)  # (..., M)
        log_p_u = torch.logsumexp(log_mix + log_comp, dim=-1)
        jacobian = torch.sum(
            action_mask * torch.log(1.0 - a_safe.pow(2) + self.eps), dim=-1
        )
        return log_p_u - jacobian


class PeakPositionalEncoding(nn.Module):
    """Positional encoder for GMM peak indices [0, 1, ..., num_peaks - 1]."""

    def __init__(self, num_peaks: int, hidden_dim: int) -> None:
        super().__init__()
        self.num_peaks = num_peaks
        self.hidden_dim = hidden_dim
        pe = torch.zeros(num_peaks, hidden_dim)
        position = torch.arange(0, num_peaks, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / max(1, hidden_dim))
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: hidden_dim // 2])
        self.register_buffer("sinusoidal_pe", pe)
        self.learnable_pe = nn.Embedding(num_peaks, hidden_dim)
        nn.init.normal_(self.learnable_pe.weight, mean=0.0, std=0.02)

    def forward(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Returns peak positional encodings of shape (1, num_peaks, 1, hidden_dim)."""
        idx = torch.arange(self.num_peaks, device=device)
        pe = self.sinusoidal_pe.to(device=device, dtype=dtype) + self.learnable_pe(idx).to(dtype=dtype)
        return pe.view(1, self.num_peaks, 1, self.hidden_dim)


class MorphologicalLimbHead(nn.Module):
    """Universal Morphological Limb Network f_phi(z_t, k_i(t)) with Transformer Encoder-Decoder.

    Projects the central overall latent representation z_t and all limbs' 8D harmonic
    kinematic embeddings (3D anchor + yaw/pitch direction) into a shared hidden dimension d_limb.
    A Pre-LN Transformer Encoder lets every limb attend to the global state and all other limbs
    for inter-limb coordination, and a Pre-LN Transformer Decoder cross-attends each limb query
    against the coordinated memory before predicting per-limb GMM parameters (mu, log_std).
    """

    def __init__(
        self,
        latent_dim: int = 256,
        num_peaks: int = 5,
        max_joints_per_limb: int = 4,
        hidden_dim: int = 128,
        log_std_bounds: Tuple[float, float] = (-3.0, 2.0),
        n_heads: int = 4,
        n_enc_layers: int = 1,
        n_dec_layers: int = 1,
        num_angle_peaks: int = 2,
        num_torque_peaks: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_peaks = num_peaks
        self.num_angle_peaks = int(num_angle_peaks)
        self.num_torque_peaks = int(num_torque_peaks if num_torque_peaks is not None else num_peaks)
        self.max_joints_per_limb = max_joints_per_limb
        self.hidden_dim = hidden_dim
        self.log_std_bounds = log_std_bounds
        self.n_heads = n_heads

        # 43D geometric & dynamic query embedding from 27D per-limb kinematics:
        # - 3D anchor: [anchor_fwd, anchor_right, anchor_up]
        # - 24D harmonic angles (8 angles x [a, cos(pi*a), sin(pi*a)])
        # - 16D physical/dynamic tail: [limb_length, ankle_length, world_pos_fwd, world_pos_right,
        #   cmd_hip_norm, cmd_ankle_norm, range_hip_norm, range_ankle_norm, tip_height_norm,
        #   qvel_hip_norm, qvel_ankle_norm, foot_contact,
        #   hip_jac_fwd, hip_jac_right, ankle_jac_fwd, ankle_jac_up]
        self.geom_dim = LIMB_GEOM_DIM

        # Project global latent z_t and per-limb kinematics into shared token dimension
        self.global_proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.kin_proj = nn.Sequential(
            nn.Linear(self.geom_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # Role embeddings (global state vs. limb token) - permutation-invariant across morphologies
        self.global_type_emb = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.limb_type_emb = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        # Peak positional encoding [0, 1, ..., num_peaks - 1] + limb query fusion for the Decoder
        self.peak_pos_encoder = PeakPositionalEncoding(num_peaks=self.num_torque_peaks, hidden_dim=hidden_dim)
        self.angle_peak_pos_encoder = PeakPositionalEncoding(num_peaks=self.num_angle_peaks, hidden_dim=hidden_dim)
        self.dec_query_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=n_enc_layers, enable_nested_tensor=False
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_dec_layers)
        self.out_ln = nn.LayerNorm(hidden_dim)

        # Per-(peak, limb) output heads:
        # 1) Torque heads (default 4 peaks, positive (0, 1) in joint_ready_mode; or signed [-1, 1] in legacy mode)
        self.weight_head = nn.Linear(hidden_dim, 1)
        self.mu_head = nn.Linear(hidden_dim, max_joints_per_limb)
        self.log_std_head = nn.Linear(hidden_dim, max_joints_per_limb)
        self.torque_weight_head = self.weight_head
        self.torque_mu_head = self.mu_head
        self.torque_log_std_head = self.log_std_head

        # 2) Angle heads (default 2 peaks, [-1, 1] representing mid_deg ± 90 deg for [hip, knee])
        self.angle_weight_head = nn.Linear(hidden_dim, 1)
        self.angle_mu_head = nn.Linear(hidden_dim, max_joints_per_limb)
        self.angle_log_std_head = nn.Linear(hidden_dim, max_joints_per_limb)
        nn.init.zeros_(self.angle_weight_head.weight)
        nn.init.zeros_(self.angle_weight_head.bias)

        # 3) Stop boolean heads (Bernoulli logits for [hip_stop, knee_stop])
        self.stop_head = nn.Linear(hidden_dim, max_joints_per_limb)
        nn.init.normal_(self.stop_head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.stop_head.bias, -1.5)

        self.last_limb_weights: Optional[torch.Tensor] = None
        self.last_peak_logits: Optional[torch.Tensor] = None
        self.last_angle_logits: Optional[torch.Tensor] = None
        self.last_torque_logits: Optional[torch.Tensor] = None
        self.last_stop_logits: Optional[torch.Tensor] = None

    encode_kinematics = staticmethod(encode_limb_kinematics)

    def _encode_and_decode(
        self,
        z_flat: torch.Tensor,
        query_geom: torch.Tensor,
        context_geom: Optional[torch.Tensor] = None,
        limb_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Runs Transformer Encoder over [global, context_limbs] and Decoder over query_limbs.

        Args:
            z_flat: (B, latent_dim)
            query_geom: (B, N_query, 8)
            context_geom: (B, N_ctx, 8); defaults to query_geom when None.
            limb_padding_mask: Optional bool tensor (B, N_ctx) where True indicates a padded limb slot.
        Returns:
            h: (B, N_query, hidden_dim)
        """
        e_global = self.global_proj(z_flat).unsqueeze(1) + self.global_type_emb  # (B, 1, D)
        e_query = self.kin_proj(query_geom) + self.limb_type_emb  # (B, N_q, D)
        if context_geom is None:
            e_ctx = e_query
        else:
            e_ctx = self.kin_proj(context_geom) + self.limb_type_emb  # (B, N_ctx, D)

        enc_seq = torch.cat([e_global, e_ctx], dim=1)  # (B, 1 + N_ctx, D)
        bsz, n_query, _ = e_query.shape
        enc_key_mask: Optional[torch.Tensor] = None
        if limb_padding_mask is not None and bool(limb_padding_mask.any()):
            global_valid = torch.zeros(
                (bsz, 1), dtype=torch.bool, device=z_flat.device
            )
            enc_key_mask = torch.cat([global_valid, limb_padding_mask], dim=1)
        memory = self.encoder(enc_seq, src_key_padding_mask=enc_key_mask)
        peak_pe = self.peak_pos_encoder(z_flat.device, z_flat.dtype)
        peak_exp = peak_pe.expand(bsz, self.num_peaks, n_query, self.hidden_dim)
        limb_exp = e_query.unsqueeze(1).expand(bsz, self.num_peaks, n_query, self.hidden_dim)
        dec_queries = (
            self.dec_query_proj(torch.cat([limb_exp, peak_exp], dim=-1))
            + limb_exp
            + peak_exp
        ).reshape(bsz, self.num_peaks * n_query, self.hidden_dim)
        dec_out = self.decoder(
            tgt=dec_queries,
            memory=memory,
            memory_key_padding_mask=enc_key_mask,
        )
        return self.out_ln(dec_out).view(bsz, self.num_peaks, n_query, self.hidden_dim)

    def forward_single_limb(
        self,
        z_t: torch.Tensor,
        anchor: Tuple[float, float, float] | Sequence[float] | torch.Tensor,
        yaw: float | torch.Tensor,
        pitch: float | torch.Tensor,
        num_joints: Optional[int] = None,
        all_limbs_kinematics: Optional[torch.Tensor] = None,
        return_weights: bool = False,
        angle_diff: Optional[Tuple[float, float, float] | Sequence[float] | torch.Tensor] = None,
        world_euler: Optional[Tuple[float, float, float] | Sequence[float] | torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Computes per-peak (mu, log_std) [and weight when return_weights=True] for a single limb."""
        device = z_t.device
        dtype = z_t.dtype
        if not torch.is_tensor(anchor):
            anchor_t = torch.tensor(anchor, dtype=dtype, device=device)
        else:
            anchor_t = anchor.to(device=device, dtype=dtype)
        if not torch.is_tensor(yaw):
            yaw_t = torch.tensor([yaw], dtype=dtype, device=device)
        else:
            yaw_t = yaw.to(device=device, dtype=dtype).view(-1)
        if not torch.is_tensor(pitch):
            pitch_t = torch.tensor([pitch], dtype=dtype, device=device)
        else:
            pitch_t = pitch.to(device=device, dtype=dtype).view(-1)

        n_rows = anchor_t.view(-1, 3).shape[0]
        if angle_diff is None:
            diff_t = torch.zeros(n_rows, 3, dtype=dtype, device=device)
        elif not torch.is_tensor(angle_diff):
            diff_t = torch.tensor(angle_diff, dtype=dtype, device=device).view(-1, 3)
        else:
            diff_t = angle_diff.to(device=device, dtype=dtype).view(-1, 3)

        if world_euler is None:
            world_t = torch.zeros(n_rows, 3, dtype=dtype, device=device)
        elif not torch.is_tensor(world_euler):
            world_t = torch.tensor(world_euler, dtype=dtype, device=device).view(-1, 3)
        else:
            world_t = world_euler.to(device=device, dtype=dtype).view(-1, 3)

        kin_11d = torch.cat(
            [anchor_t.view(-1, 3), yaw_t.view(-1, 1), pitch_t.view(-1, 1), diff_t, world_t],
            dim=-1,
        )
        geom = self.encode_kinematics(kin_11d).unsqueeze(1)  # (B_or_1, 1, 26)

        if z_t.dim() == 1:
            z_t_in = z_t.unsqueeze(0)
        else:
            z_t_in = z_t

        bsz = z_t_in.shape[0]
        if geom.shape[0] == 1 and bsz > 1:
            geom = geom.expand(bsz, -1, -1)

        ctx_geom = None
        if all_limbs_kinematics is not None:
            ctx_t = all_limbs_kinematics.to(device=device, dtype=dtype)
            if ctx_t.dim() == 2:
                ctx_t = ctx_t.unsqueeze(0).expand(bsz, -1, -1)
            ctx_geom = self.encode_kinematics(ctx_t)

        h = self._encode_and_decode(z_t_in, query_geom=geom, context_geom=ctx_geom).squeeze(2)
        weight_raw = self.weight_head(h).squeeze(-1)
        mu_raw = self.mu_head(h).view(bsz, self.num_peaks, self.max_joints_per_limb)
        log_std_raw = self.log_std_head(h).view(bsz, self.num_peaks, self.max_joints_per_limb)
        n_j = num_joints if num_joints is not None else self.max_joints_per_limb
        mu_raw = mu_raw[..., :n_j]
        log_std_raw = log_std_raw[..., :n_j]
        self.last_limb_weights = weight_raw.unsqueeze(-1).detach()
        self.last_peak_logits = weight_raw.detach()
        if z_t.dim() == 1:
            if return_weights:
                return weight_raw.squeeze(0), mu_raw.squeeze(0), log_std_raw.squeeze(0)
            return mu_raw.squeeze(0), log_std_raw.squeeze(0)
        if return_weights:
            return weight_raw, mu_raw, log_std_raw
        return mu_raw, log_std_raw

    def forward_all_limbs(
        self,
        z_t: torch.Tensor,
        limb_kinematics: torch.Tensor,
        limb_joint_counts: Optional[Sequence[int]] = None,
        target_action_dim: Optional[int] = None,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """Vectorized forward pass over all creature limbs and all GMM peaks."""
        orig_shape = z_t.shape[:-1]
        z_flat = z_t.view(-1, self.latent_dim)
        bsz = z_flat.shape[0]

        kin_dim = limb_kinematics.shape[-1]
        if limb_kinematics.dim() == 2:
            n_limbs = limb_kinematics.shape[0]
            kin_flat = limb_kinematics.unsqueeze(0).expand(bsz, n_limbs, kin_dim)
        elif limb_kinematics.dim() >= 3:
            n_limbs = limb_kinematics.shape[-2]
            kin_flat = limb_kinematics.reshape(-1, n_limbs, kin_dim)
            if kin_flat.shape[0] == 1 and bsz > 1:
                kin_flat = kin_flat.expand(bsz, n_limbs, kin_dim)
        else:
            raise ValueError(f"Unsupported limb_kinematics shape: {limb_kinematics.shape}")

        row_nonzero = kin_flat.abs().sum(dim=-1) > 1e-6  # (bsz, n_limbs)
        sample_has_nonzero = row_nonzero.any(dim=-1, keepdim=True)
        limb_padding_mask = sample_has_nonzero & (~row_nonzero)

        geom_emb = self.encode_kinematics(kin_flat)  # (bsz, n_limbs, 26)
        h = self._encode_and_decode(
            z_flat,
            query_geom=geom_emb,
            limb_padding_mask=limb_padding_mask,
        )  # (bsz, num_peaks, n_limbs, hidden_dim)
        limb_weights = self.weight_head(h).squeeze(-1)  # (bsz, num_peaks, n_limbs)
        mu_limbs = self.mu_head(h)  # (bsz, num_peaks, n_limbs, max_joints_per_limb)
        log_std_limbs = self.log_std_head(h)  # (bsz, num_peaks, n_limbs, max_joints_per_limb)
        if limb_joint_counts is not None:
            pieces_mu = []
            pieces_std = []
            active_limb_indices = []
            for i, j_count in enumerate(limb_joint_counts):
                if i < n_limbs and j_count > 0:
                    pieces_mu.append(mu_limbs[:, :, i, :j_count])
                    pieces_std.append(log_std_limbs[:, :, i, :j_count])
                    active_limb_indices.append(i)
            mu_assembled = torch.cat(pieces_mu, dim=-1)
            log_std_assembled = torch.cat(pieces_std, dim=-1)
            if bool(limb_padding_mask.any()) and active_limb_indices:
                valid_f = (~limb_padding_mask[:, active_limb_indices]).to(
                    dtype=limb_weights.dtype
                ).unsqueeze(1)
                peak_logits = (
                    limb_weights[:, :, active_limb_indices] * valid_f
                ).sum(dim=-1) / valid_f.sum(dim=-1).clamp_min(1.0)
            else:
                peak_logits = (
                    limb_weights[:, :, active_limb_indices].mean(dim=-1)
                    if active_limb_indices
                    else limb_weights.mean(dim=-1)
                )
        else:
            mu_assembled = mu_limbs.reshape(bsz, self.num_peaks, n_limbs * self.max_joints_per_limb)
            log_std_assembled = log_std_limbs.reshape(bsz, self.num_peaks, n_limbs * self.max_joints_per_limb)
            if bool(limb_padding_mask.any()):
                valid_f = (~limb_padding_mask).to(dtype=limb_weights.dtype).unsqueeze(1)
                peak_logits = (limb_weights * valid_f).sum(dim=-1) / valid_f.sum(
                    dim=-1
                ).clamp_min(1.0)
            else:
                peak_logits = limb_weights.mean(dim=-1)

        if target_action_dim is not None:
            cur_dim = mu_assembled.shape[-1]
            if cur_dim < target_action_dim:
                pad_size = target_action_dim - cur_dim
                mu_pad = torch.zeros(bsz, self.num_peaks, pad_size, device=z_t.device, dtype=z_t.dtype)
                std_pad = torch.zeros(bsz, self.num_peaks, pad_size, device=z_t.device, dtype=z_t.dtype)
                mu_assembled = torch.cat([mu_assembled, mu_pad], dim=-1)
                log_std_assembled = torch.cat([log_std_assembled, std_pad], dim=-1)
            elif cur_dim > target_action_dim:
                mu_assembled = mu_assembled[..., :target_action_dim]
                log_std_assembled = log_std_assembled[..., :target_action_dim]

        if orig_shape:
            mu_assembled = mu_assembled.view(*orig_shape, self.num_peaks, mu_assembled.shape[-1])
            log_std_assembled = log_std_assembled.view(*orig_shape, self.num_peaks, log_std_assembled.shape[-1])
            peak_logits = peak_logits.view(*orig_shape, self.num_peaks)
            limb_weights = limb_weights.view(*orig_shape, self.num_peaks, n_limbs)
        self.last_limb_weights = limb_weights.detach()
        self.last_peak_logits = peak_logits.detach()
        if return_weights:
            return peak_logits, mu_assembled, log_std_assembled, limb_weights
        return mu_assembled, log_std_assembled

    def _encode_and_decode_joint_ready(
        self,
        z_flat: torch.Tensor,
        query_geom: torch.Tensor,
        context_geom: Optional[torch.Tensor] = None,
        limb_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs Transformer Encoder once and Decoder over [angle_peaks, torque_peaks] per limb."""
        e_global = self.global_proj(z_flat).unsqueeze(1) + self.global_type_emb  # (B, 1, D)
        e_query = self.kin_proj(query_geom) + self.limb_type_emb  # (B, N_q, D)
        e_ctx = e_query if context_geom is None else (self.kin_proj(context_geom) + self.limb_type_emb)

        enc_seq = torch.cat([e_global, e_ctx], dim=1)
        bsz, n_query, _ = e_query.shape
        enc_key_mask: Optional[torch.Tensor] = None
        if limb_padding_mask is not None and bool(limb_padding_mask.any()):
            global_valid = torch.zeros((bsz, 1), dtype=torch.bool, device=z_flat.device)
            enc_key_mask = torch.cat([global_valid, limb_padding_mask], dim=1)
        memory = self.encoder(enc_seq, src_key_padding_mask=enc_key_mask)

        angle_pe = self.angle_peak_pos_encoder(z_flat.device, z_flat.dtype)  # (1, M_a, 1, D)
        torque_pe = self.peak_pos_encoder(z_flat.device, z_flat.dtype)  # (1, M_t, 1, D)
        total_peaks = self.num_angle_peaks + self.num_torque_peaks
        combined_pe = torch.cat([angle_pe, torque_pe], dim=1).expand(
            bsz, total_peaks, n_query, self.hidden_dim
        )
        limb_exp = e_query.unsqueeze(1).expand(bsz, total_peaks, n_query, self.hidden_dim)
        dec_queries = (
            self.dec_query_proj(torch.cat([limb_exp, combined_pe], dim=-1))
            + limb_exp
            + combined_pe
        ).reshape(bsz, total_peaks * n_query, self.hidden_dim)
        dec_out = self.decoder(
            tgt=dec_queries,
            memory=memory,
            memory_key_padding_mask=enc_key_mask,
        )
        h_all = self.out_ln(dec_out).view(bsz, total_peaks, n_query, self.hidden_dim)
        h_angle = h_all[:, : self.num_angle_peaks, :, :]
        h_torque = h_all[:, self.num_angle_peaks :, :, :]
        return h_angle, h_torque

    def forward_all_limbs_joint_ready(
        self,
        z_t: torch.Tensor,
        limb_kinematics: torch.Tensor,
        num_joints: int = 2,
        temperature: float = 1.0,
    ) -> JointReadyDistributionParams:
        """Evaluates the 6 per-limb heads (2x angle [2 peaks], 2x positive torque [4 peaks], 2x boolean stop)."""
        orig_shape = z_t.shape[:-1]
        z_flat = z_t.view(-1, self.latent_dim)
        bsz = z_flat.shape[0]

        kin_dim = limb_kinematics.shape[-1]
        if limb_kinematics.dim() == 2:
            n_limbs = limb_kinematics.shape[0]
            kin_flat = limb_kinematics.unsqueeze(0).expand(bsz, n_limbs, kin_dim)
        elif limb_kinematics.dim() >= 3:
            n_limbs = limb_kinematics.shape[-2]
            kin_flat = limb_kinematics.reshape(-1, n_limbs, kin_dim)
            if kin_flat.shape[0] == 1 and bsz > 1:
                kin_flat = kin_flat.expand(bsz, n_limbs, kin_dim)
        else:
            raise ValueError(f"Unsupported limb_kinematics shape: {limb_kinematics.shape}")

        row_nonzero = kin_flat.abs().sum(dim=-1) > 1e-6
        sample_has_nonzero = row_nonzero.any(dim=-1, keepdim=True)
        limb_padding_mask = sample_has_nonzero & (~row_nonzero)

        geom_emb = self.encode_kinematics(kin_flat)
        h_angle, h_torque = self._encode_and_decode_joint_ready(
            z_flat,
            query_geom=geom_emb,
            limb_padding_mask=limb_padding_mask,
        )
        n_j = min(int(num_joints), int(self.max_joints_per_limb))

        # 1) Angle distribution per limb (num_angle_peaks = 2, combining hip & knee)
        angle_logits = self.angle_weight_head(h_angle).squeeze(-1).transpose(1, 2)  # (B, n_limbs, M_a)
        angle_mu_raw = self.angle_mu_head(h_angle)[..., :n_j].permute(0, 2, 1, 3)  # (B, n_limbs, M_a, n_j)
        angle_log_std_raw = self.angle_log_std_head(h_angle)[..., :n_j].permute(0, 2, 1, 3)
        angle_mu = 5.0 * torch.tanh(angle_mu_raw / 5.0)
        angle_std = torch.exp(
            torch.clamp(angle_log_std_raw, min=self.log_std_bounds[0], max=self.log_std_bounds[1])
        )

        # 2) Positive torque distribution per limb (num_torque_peaks = 4, combining hip & knee)
        torque_logits = self.torque_weight_head(h_torque).squeeze(-1).transpose(1, 2)  # (B, n_limbs, M_t)
        torque_mu_raw = self.torque_mu_head(h_torque)[..., :n_j].permute(0, 2, 1, 3)  # (B, n_limbs, M_t, n_j)
        torque_log_std_raw = self.torque_log_std_head(h_torque)[..., :n_j].permute(0, 2, 1, 3)
        torque_mu = 5.0 * torch.tanh(torque_mu_raw / 5.0)
        torque_std = torch.exp(
            torch.clamp(torque_log_std_raw, min=self.log_std_bounds[0], max=self.log_std_bounds[1])
        )

        # 3) Boolean Stop head per limb (hip_stop, knee_stop)
        h_limb = 0.5 * (h_angle.mean(dim=1) + h_torque.mean(dim=1))  # (B, n_limbs, D)
        stop_logits = self.stop_head(h_limb)[..., :n_j]  # (B, n_limbs, n_j)

        if temperature != 1.0 and temperature > 0.0:
            angle_logits = angle_logits / temperature
            torque_logits = torque_logits / temperature
            stop_logits = stop_logits / temperature
            std_min = math.exp(self.log_std_bounds[0])
            std_max = math.exp(self.log_std_bounds[1]) * 2.0
            scale_t = math.sqrt(temperature)
            angle_std = torch.clamp(angle_std * scale_t, min=std_min, max=std_max)
            torque_std = torch.clamp(torque_std * scale_t, min=std_min, max=std_max)

        if orig_shape:
            angle_logits = angle_logits.view(*orig_shape, n_limbs, self.num_angle_peaks)
            angle_mu = angle_mu.view(*orig_shape, n_limbs, self.num_angle_peaks, n_j)
            angle_std = angle_std.view(*orig_shape, n_limbs, self.num_angle_peaks, n_j)
            torque_logits = torque_logits.view(*orig_shape, n_limbs, self.num_torque_peaks)
            torque_mu = torque_mu.view(*orig_shape, n_limbs, self.num_torque_peaks, n_j)
            torque_std = torque_std.view(*orig_shape, n_limbs, self.num_torque_peaks, n_j)
            stop_logits = stop_logits.view(*orig_shape, n_limbs, n_j)

        self.last_angle_logits = angle_logits.detach()
        self.last_torque_logits = torque_logits.detach()
        self.last_stop_logits = stop_logits.detach()
        self.last_limb_weights = torque_logits.transpose(-2, -1).detach()
        self.last_peak_logits = torque_logits.mean(dim=-2).detach()
        return JointReadyDistributionParams(
            angle_logits=angle_logits,
            angle_mu=angle_mu,
            angle_std=angle_std,
            torque_logits=torque_logits,
            torque_mu=torque_mu,
            torque_std=torque_std,
            stop_logits=stop_logits,
        )

    def forward_whole_body_controls(
        self,
        z_t: torch.Tensor,
        limb_kinematics: torch.Tensor,
        num_joints: int = 2,
        action_mask: Optional[torch.Tensor] = None,
    ) -> WholeBodyControlParams:
        """Unified Encoder-Decoder pass producing M whole-body peaks over all ankles' (angle, torque)."""
        if z_t.dim() == 1:
            z_t = z_t.unsqueeze(0)
        z_flat = z_t.reshape(-1, self.latent_dim)
        bsz = z_flat.shape[0]

        kin_dim = limb_kinematics.shape[-1]
        if limb_kinematics.dim() == 2:
            n_limbs = limb_kinematics.shape[0]
            kin_flat = limb_kinematics.unsqueeze(0).expand(bsz, n_limbs, kin_dim)
        else:
            n_limbs = limb_kinematics.shape[-2]
            kin_flat = limb_kinematics.reshape(-1, n_limbs, kin_dim)
            if kin_flat.shape[0] == 1 and bsz > 1:
                kin_flat = kin_flat.expand(bsz, n_limbs, kin_dim)

        row_nonzero = kin_flat.abs().sum(dim=-1) > 1e-6
        sample_has_nonzero = row_nonzero.any(dim=-1, keepdim=True)
        limb_padding_mask = sample_has_nonzero & (~row_nonzero)

        geom_emb = self.encode_kinematics(kin_flat)
        e_global = self.global_proj(z_flat).unsqueeze(1) + self.global_type_emb
        e_query = self.kin_proj(geom_emb) + self.limb_type_emb
        enc_seq = torch.cat([e_global, e_query], dim=1)
        enc_key_mask: Optional[torch.Tensor] = None
        if bool(limb_padding_mask.any()):
            global_valid = torch.zeros((bsz, 1), dtype=torch.bool, device=z_flat.device)
            enc_key_mask = torch.cat([global_valid, limb_padding_mask], dim=1)
        memory = self.encoder(enc_seq, src_key_padding_mask=enc_key_mask)

        m_peaks = int(self.num_peaks)
        pe_full = self.peak_pos_encoder(z_flat.device, z_flat.dtype)  # (1, M_t, 1, D)
        pe_idx = torch.arange(m_peaks, device=z_flat.device) % pe_full.shape[1]
        peak_pe = pe_full[:, pe_idx].expand(bsz, m_peaks, n_limbs, self.hidden_dim)
        limb_exp = e_query.unsqueeze(1).expand(bsz, m_peaks, n_limbs, self.hidden_dim)
        dec_queries = (
            self.dec_query_proj(torch.cat([limb_exp, peak_pe], dim=-1)) + limb_exp + peak_pe
        ).reshape(bsz, m_peaks * n_limbs, self.hidden_dim)
        dec_out = self.decoder(
            tgt=dec_queries, memory=memory, memory_key_padding_mask=enc_key_mask
        )
        h = self.out_ln(dec_out).view(bsz, m_peaks, n_limbs, self.hidden_dim)

        n_j = min(int(num_joints), int(self.max_joints_per_limb))
        per_limb_logits = self.weight_head(h).squeeze(-1)  # (B, M, n_limbs)
        valid_f = (~limb_padding_mask).to(dtype=per_limb_logits.dtype)
        if action_mask is not None:
            am = torch.as_tensor(action_mask, dtype=per_limb_logits.dtype, device=z_flat.device)
            if am.dim() == 1:
                am = am.unsqueeze(0)
            tot = n_limbs * n_j
            if am.shape[-1] < tot:
                am = torch.cat(
                    [am, torch.zeros(am.shape[0], tot - am.shape[-1], device=am.device, dtype=am.dtype)],
                    dim=-1,
                )
            am = am[..., :tot].reshape(am.shape[0], n_limbs, n_j)
            limb_active = (am.sum(dim=-1) > 0).to(dtype=valid_f.dtype)
            if limb_active.shape[0] == 1 and bsz > 1:
                limb_active = limb_active.expand(bsz, -1)
            if bool((valid_f * limb_active).sum(dim=-1).min() > 0):
                valid_f = valid_f * limb_active
        valid_f = valid_f.unsqueeze(1)
        peak_logits = (per_limb_logits * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp_min(1.0)

        angle_mu = 5.0 * torch.tanh(self.angle_mu_head(h)[..., :n_j] / 5.0)
        angle_std = torch.exp(
            torch.clamp(
                self.angle_log_std_head(h)[..., :n_j],
                min=self.log_std_bounds[0],
                max=self.log_std_bounds[1],
            )
        )
        torque_mu = 5.0 * torch.tanh(self.torque_mu_head(h)[..., :n_j] / 5.0)
        torque_std = torch.exp(
            torch.clamp(
                self.torque_log_std_head(h)[..., :n_j],
                min=self.log_std_bounds[0],
                max=self.log_std_bounds[1],
            )
        )
        stop_logits = self.stop_head(h.mean(dim=1))[..., :n_j]

        self.last_limb_weights = per_limb_logits.detach()
        self.last_peak_logits = peak_logits.detach()
        return WholeBodyControlParams(
            peak_logits=peak_logits,
            angle_mu=angle_mu,
            angle_std=angle_std,
            torque_mu=torque_mu,
            torque_std=torque_std,
            stop_logits=stop_logits,
            per_limb_logits=per_limb_logits,
        )

    @staticmethod
    def angle_norm_to_target_rad(
        angle_norm: torch.Tensor,
        joint_ranges_rad: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Maps angle_norm in [-1, 1] bijectively onto physical joint limits [min_rad, max_rad]
        via mid_rad + angle_norm * half_range_rad.
        """
        r_min = joint_ranges_rad[..., 0]
        r_max = joint_ranges_rad[..., 1]
        mid_rad = 0.5 * (r_min + r_max)
        half_rad = torch.clamp(0.5 * (r_max - r_min), min=1e-6)
        raw_target_rad = mid_rad + angle_norm * half_rad
        reachable_target_rad = torch.clamp(raw_target_rad, min=r_min, max=r_max)
        return raw_target_rad, reachable_target_rad

    @staticmethod
    def compute_motor_torques(
        angle_norm: torch.Tensor,
        torque_pos: torch.Tensor,
        stop_flags: torch.Tensor,
        current_angles_rad: torch.Tensor,
        joint_ranges_rad: torch.Tensor,
        hinge_ready_mask: Optional[torch.Tensor] = None,
        current_qvels_rad: Optional[torch.Tensor] = None,
        servo_kp_rad: float = math.radians(15.0),
        servo_kd: float = 0.02,
    ) -> torch.Tensor:
        """Computes signed actuator torques in [-1, 1] via smooth proportional-damped servoing
        bounded by torque_pos (holding posture against gravity when near target, while stop_flags == 1
        explicitly commands passive 0.0 torque).
        """
        _, target_rad = MorphologicalLimbHead.angle_norm_to_target_rad(
            angle_norm, joint_ranges_rad
        )
        err = target_rad - current_angles_rad
        if current_qvels_rad is not None and servo_kd > 0.0:
            err = err - float(servo_kd) * current_qvels_rad
        kp = max(float(servo_kp_rad), 1e-4)
        drive = torch.clamp(err / kp, -1.0, 1.0)
        active = 1.0 - stop_flags.to(dtype=torque_pos.dtype)
        return drive * torque_pos * active


class MultiPeakGMMActorHead(nn.Module):
    """Multi-Peak Gaussian Mixture Model Actor Head operating directly on z_t.

    Supports universal parameter sharing across limbs via MorphologicalLimbHead,
    evaluating limbs in parallel using their 3D connection anchor (x, y, z) and
    instantaneous pointing direction (yaw, pitch).
    """

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 8,
        num_peaks: int = 5,
        log_std_bounds: Tuple[float, float] = (-3.0, 2.0),
        use_morphological_limbs: bool = True,
        joints_per_limb: Optional[int] = None,
        joint_ready_mode: bool = False,
        num_angle_peaks: int = 2,
        num_torque_peaks: Optional[int] = None,
        servo_kp_deg: float = 15.0,
        servo_kd: float = 0.02,
        marginal_control_mode: bool = False,
        control_cond_prob_threshold: float = 0.10,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.marginal_control_mode = bool(marginal_control_mode)
        self.control_cond_prob_threshold = float(control_cond_prob_threshold)
        self.num_peaks = num_peaks
        self.num_angle_peaks = int(num_angle_peaks)
        self.num_torque_peaks = int(num_torque_peaks if num_torque_peaks is not None else num_peaks)
        self.log_std_bounds = log_std_bounds
        self.use_morphological_limbs = use_morphological_limbs
        self.joints_per_limb = joints_per_limb
        self.joint_ready_mode = bool(joint_ready_mode)
        self.servo_kp_deg = float(servo_kp_deg)
        self.servo_kd = float(servo_kd)

        # Mixture mode selection logits net
        self.logits_net = nn.Linear(latent_dim, num_peaks)

        # Baseline direct linear layers (for legacy fallback)
        self.mu_net = nn.Linear(latent_dim, num_peaks * action_dim)
        self.log_std_net = nn.Linear(latent_dim, num_peaks * action_dim)

        # Configure default kinematics and joint partitioning based on action_dim
        if action_dim == 8:
            # Ant (4 legs, 2 joints each)
            self.default_joint_counts = [2, 2, 2, 2]
            max_j = 2
            def_kin = torch.tensor([
                [ 0.2, -0.2, 0.0, -0.25, 0.0, -0.25, 0.25, -0.25, 0.0, -0.25, 0.25, 0.2828, 0.5657,  0.7071, -0.7071, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.7071, -0.7071, -0.35, -0.70],
                [-0.2, -0.2, 0.0, -0.75, 0.0, -0.75, 0.25, -0.75, 0.0, -0.75, 0.25, 0.2828, 0.5657, -0.7071, -0.7071, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.7071,  0.7071,  0.35, -0.70],
                [-0.2,  0.2, 0.0,  0.75, 0.0,  0.75, 0.25,  0.75, 0.0,  0.75, 0.25, 0.2828, 0.5657, -0.7071,  0.7071, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,  0.7071,  0.7071,  0.35, -0.70],
                [ 0.2,  0.2, 0.0,  0.25, 0.0,  0.25, 0.25,  0.25, 0.0,  0.25, 0.25, 0.2828, 0.5657,  0.7071,  0.7071, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,  0.7071, -0.7071, -0.35, -0.70],
            ], dtype=torch.float32)
        elif action_dim == 12:
            # Dog / Hexapod (4 legs * 3 joints, or 6 legs * 2 joints)
            j_lim = joints_per_limb if joints_per_limb is not None else 3
            self.default_joint_counts = [j_lim] * 4
            max_j = 3
            def_kin = torch.tensor([
                [ 0.188,  0.08, 0.0,  0.25, 0.25,  0.25, 0.25,  0.25, 0.25,  0.25, 0.25, 0.21, 0.21,  0.92,  0.39, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,  0.5, -0.5, -0.3, -0.5],
                [ 0.188, -0.08, 0.0, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25, 0.21, 0.21,  0.92, -0.39, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.5, -0.5, -0.3, -0.5],
                [-0.188,  0.08, 0.0,  0.75, 0.25,  0.75, 0.25,  0.75, 0.25,  0.75, 0.25, 0.21, 0.21, -0.92,  0.39, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,  0.5,  0.5,  0.3, -0.5],
                [-0.188, -0.08, 0.0, -0.75, 0.25, -0.75, 0.25, -0.75, 0.25, -0.75, 0.25, 0.21, 0.21, -0.92, -0.39, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.5,  0.5,  0.3, -0.5],
            ], dtype=torch.float32)
        elif action_dim == 17:
            # Humanoid (waist: 3, r_leg: 4, l_leg: 4, r_arm: 3, l_arm: 3)
            self.default_joint_counts = [3, 4, 4, 3, 3]
            max_j = 4
            def_kin = torch.tensor([
                [ 0.000,  0.000,  0.000,  0.00, 0.00,  0.00, 0.00,  0.00, 0.00,  0.00, 0.00, 0.20, 0.20,  1.00,  0.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [-0.010,  0.100, -0.465,  0.50, 0.50,  0.50, 0.50,  0.50, 0.50,  0.50, 0.50, 0.34, 0.30, -0.10,  0.99, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.3, 0.2],
                [-0.008, -0.100, -0.465, -0.50, 0.50, -0.50, 0.50, -0.50, 0.50, -0.50, 0.50, 0.34, 0.30, -0.08, -1.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.3, 0.2],
                [ 0.000,  0.170,  0.060,  0.50, 0.25,  0.50, 0.25,  0.50, 0.25,  0.50, 0.25, 0.24, 0.24,  0.00,  1.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.2, 0.2],
                [ 0.000, -0.170,  0.060, -0.50, 0.25, -0.50, 0.25, -0.50, 0.25, -0.50, 0.25, 0.24, 0.24,  0.00, -1.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.2, 0.2],
            ], dtype=torch.float32)
        else:
            j_per = max(1, action_dim // 4)
            rem = action_dim - j_per * 3
            self.default_joint_counts = [j_per, j_per, j_per, rem]
            max_j = max(j_per, rem)
            def_kin = torch.tensor([
                [ 0.2, -0.2, 0.0, -0.25, 0.0, -0.25, 0.25, -0.25, 0.0, -0.25, 0.25, 0.2828, 0.5657,  0.7071, -0.7071, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.7071, -0.7071, -0.35, -0.70],
                [-0.2, -0.2, 0.0, -0.75, 0.0, -0.75, 0.25, -0.75, 0.0, -0.75, 0.25, 0.2828, 0.5657, -0.7071, -0.7071, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.7071,  0.7071,  0.35, -0.70],
                [-0.2,  0.2, 0.0,  0.75, 0.0,  0.75, 0.25,  0.75, 0.0,  0.75, 0.25, 0.2828, 0.5657, -0.7071,  0.7071, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,  0.7071,  0.7071,  0.35, -0.70],
                [ 0.2,  0.2, 0.0,  0.25, 0.0,  0.25, 0.25,  0.25, 0.0,  0.25, 0.25, 0.2828, 0.5657,  0.7071,  0.7071, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,  0.7071, -0.7071, -0.35, -0.70],
            ], dtype=torch.float32)

        self.register_buffer("default_limb_kinematics", def_kin)

        effective_max_j = joints_per_limb if joints_per_limb is not None else max_j
        self.limb_head = MorphologicalLimbHead(
            latent_dim=latent_dim,
            num_peaks=num_peaks,
            max_joints_per_limb=effective_max_j,
            hidden_dim=128,
            log_std_bounds=log_std_bounds,
            num_angle_peaks=self.num_angle_peaks,
            num_torque_peaks=self.num_torque_peaks,
        )
        self.last_limb_weights: Optional[torch.Tensor] = None
        self._last_per_limb_logits: Optional[torch.Tensor] = None
        self.last_sampled_peaks: Optional[torch.Tensor] = None
        self.last_sampled_joint_commands: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._active_current_angles_rad: Optional[torch.Tensor] = None
        self._active_current_qvels_rad: Optional[torch.Tensor] = None
        self._active_joint_ranges_rad: Optional[torch.Tensor] = None
        self._active_limb_resample_mask: Optional[torch.Tensor] = None
        self._active_ongoing_angle_norm: Optional[torch.Tensor] = None
        self._active_ongoing_torque_pos: Optional[torch.Tensor] = None
        self._active_ongoing_stop_flags: Optional[torch.Tensor] = None
        self._active_hinge_ready_mask: Optional[torch.Tensor] = None
        self._active_ankle_resample_mask: Optional[torch.Tensor] = None
        nn.init.zeros_(self.limb_head.weight_head.weight)
        nn.init.zeros_(self.limb_head.weight_head.bias)

    def set_active_joint_ready_context(
        self,
        current_angles_rad: Optional[torch.Tensor] = None,
        joint_ranges_rad: Optional[torch.Tensor] = None,
        limb_resample_mask: Optional[torch.Tensor] = None,
        ongoing_angle_norm: Optional[torch.Tensor] = None,
        ongoing_torque_pos: Optional[torch.Tensor] = None,
        ongoing_stop_flags: Optional[torch.Tensor] = None,
        hinge_ready_mask: Optional[torch.Tensor] = None,
        current_qvels_rad: Optional[torch.Tensor] = None,
        ankle_resample_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Sets active per-limb multi-step execution state for MCTS candidate generation."""
        self._active_ankle_resample_mask = ankle_resample_mask
        self._active_current_angles_rad = current_angles_rad
        self._active_current_qvels_rad = current_qvels_rad
        self._active_joint_ranges_rad = joint_ranges_rad
        self._active_limb_resample_mask = limb_resample_mask
        self._active_ongoing_angle_norm = ongoing_angle_norm
        self._active_ongoing_torque_pos = ongoing_torque_pos
        self._active_ongoing_stop_flags = ongoing_stop_flags
        self._active_hinge_ready_mask = hinge_ready_mask

    def _get_default_joint_ranges_rad(
        self, n_limbs: int, n_joints: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        ranges = torch.zeros((n_limbs, n_joints, 2), device=device, dtype=dtype)
        ranges[:, 0, 0] = math.radians(-30.0)
        ranges[:, 0, 1] = math.radians(30.0)
        if n_joints >= 2:
            ranges[:, 1, 0] = math.radians(30.0)
            ranges[:, 1, 1] = math.radians(70.0)
        if n_joints > 2:
            ranges[:, 2:, 0] = math.radians(-45.0)
            ranges[:, 2:, 1] = math.radians(45.0)
        return ranges

    def get_joint_ready_distribution_params(
        self,
        z_t: torch.Tensor,
        temperature: float = 1.0,
        limb_kinematics: Optional[torch.Tensor] = None,
    ) -> JointReadyDistributionParams:
        """Evaluates the 6-head per-limb (angle [2 peaks], positive torque [4 peaks], stop) parameters."""
        kin = limb_kinematics
        if kin is None:
            kin = self.default_limb_kinematics.to(z_t.device)
        elif not torch.is_tensor(kin):
            kin = torch.as_tensor(kin, dtype=torch.float32, device=z_t.device)

        n_j = self.joints_per_limb if self.joints_per_limb is not None else self.limb_head.max_joints_per_limb
        params = self.limb_head.forward_all_limbs_joint_ready(
            z_t, kin, num_joints=n_j, temperature=1.0
        )
        logits_base = self.logits_net(z_t)  # (..., M)
        m_t = params.torque_logits.shape[-1]
        m_a = params.angle_logits.shape[-1]
        if logits_base.shape[-1] >= m_t:
            torque_logits = params.torque_logits + logits_base[..., :m_t].unsqueeze(-2)
        else:
            torque_logits = params.torque_logits
        if logits_base.shape[-1] >= m_a:
            angle_logits = params.angle_logits + logits_base[..., :m_a].unsqueeze(-2)
        else:
            angle_logits = params.angle_logits

        angle_std = params.angle_std
        torque_std = params.torque_std
        stop_logits = params.stop_logits

        if temperature != 1.0 and temperature > 0.0:
            angle_logits = angle_logits / temperature
            torque_logits = torque_logits / temperature
            stop_logits = stop_logits / temperature
            std_min = math.exp(self.log_std_bounds[0])
            std_max = math.exp(self.log_std_bounds[1]) * 2.0
            scale_t = math.sqrt(temperature)
            angle_std = torch.clamp(angle_std * scale_t, min=std_min, max=std_max)
            torque_std = torch.clamp(torque_std * scale_t, min=std_min, max=std_max)

        self._last_per_limb_logits = torque_logits.transpose(-2, -1)
        self.last_limb_weights = params.torque_logits.transpose(-2, -1).detach()
        return JointReadyDistributionParams(
            angle_logits=angle_logits,
            angle_mu=params.angle_mu,
            angle_std=angle_std,
            torque_logits=torque_logits,
            torque_mu=params.torque_mu,
            torque_std=torque_std,
            stop_logits=stop_logits,
        )

    def evaluate_joint_command_log_probs(
        self,
        params: JointReadyDistributionParams,
        angle_norm: torch.Tensor,
        torque_pos: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluates per-limb Jacobian-corrected GMM log probability densities separately
        for angle_norm in (-1, 1) and torque_pos in (0, 1) under `params`.

        Returns:
            (log_p_angle, log_p_torque) each of shape (B, n_limbs) or (n_limbs,) matching `params`.
        """
        single = params.angle_logits.dim() == 2
        if single:
            a_logits = params.angle_logits.unsqueeze(0)
            a_mu = params.angle_mu.unsqueeze(0)
            a_std = params.angle_std.unsqueeze(0)
            t_logits = params.torque_logits.unsqueeze(0)
            t_mu = params.torque_mu.unsqueeze(0)
            t_std = params.torque_std.unsqueeze(0)
        else:
            a_logits = params.angle_logits
            a_mu = params.angle_mu
            a_std = params.angle_std
            t_logits = params.torque_logits
            t_mu = params.torque_mu
            t_std = params.torque_std

        bsz, n_limbs, _ = a_logits.shape
        n_j = a_mu.shape[-1]
        device = a_logits.device
        dtype = a_logits.dtype

        a_in = torch.as_tensor(angle_norm, dtype=dtype, device=device)
        t_in = torch.as_tensor(torque_pos, dtype=dtype, device=device)
        if a_in.dim() == 2:
            a_in = a_in[:n_limbs, :n_j].unsqueeze(0).expand(bsz, -1, -1)
        else:
            a_in = a_in[:, :n_limbs, :n_j]
        if t_in.dim() == 2:
            t_in = t_in[:n_limbs, :n_j].unsqueeze(0).expand(bsz, -1, -1)
        else:
            t_in = t_in[:, :n_limbs, :n_j]

        mask_j: Optional[torch.Tensor] = None
        if action_mask is not None:
            m_in = torch.as_tensor(action_mask, dtype=dtype, device=device)
            if m_in.dim() == 1:
                m_in = m_in.unsqueeze(0).expand(bsz, -1)
            total_j = n_limbs * n_j
            if m_in.shape[-1] < total_j:
                m_pad = torch.zeros(bsz, total_j - m_in.shape[-1], device=device, dtype=dtype)
                m_in = torch.cat([m_in, m_pad], dim=-1)
            else:
                m_in = m_in[:, :total_j]
            mask_j = m_in.view(bsz, n_limbs, n_j)

        # 1) Angle GMM log-density per limb
        a_safe = torch.clamp(a_in, -1.0 + 1e-5, 1.0 - 1e-5)
        u_a = torch.atanh(a_safe).unsqueeze(-2)  # (B, n_limbs, 1, n_j)
        log_comp_a_j = -0.5 * (
            ((u_a - a_mu) / a_std).pow(2)
            + 2.0 * torch.log(a_std)
            + math.log(2.0 * math.pi)
        )
        jac_a_j = torch.log(1.0 - a_safe.pow(2) + 1e-6)
        if mask_j is not None:
            log_comp_a_j = log_comp_a_j * mask_j.unsqueeze(-2)
            jac_a_j = jac_a_j * mask_j
        log_comp_a = log_comp_a_j.sum(dim=-1)  # (B, n_limbs, M_a)
        log_mix_a = F.log_softmax(a_logits, dim=-1)
        log_p_angle = torch.logsumexp(log_mix_a + log_comp_a, dim=-1) - jac_a_j.sum(dim=-1)

        # 2) Positive-torque GMM log-density per limb: tau = 0.5 * (tanh(u_t) + 1)
        t_safe = torch.clamp(t_in, 1e-5, 1.0 - 1e-5)
        s_t = torch.clamp(2.0 * t_safe - 1.0, -1.0 + 1e-5, 1.0 - 1e-5)
        u_t = torch.atanh(s_t).unsqueeze(-2)  # (B, n_limbs, 1, n_j)
        log_comp_t_j = -0.5 * (
            ((u_t - t_mu) / t_std).pow(2)
            + 2.0 * torch.log(t_std)
            + math.log(2.0 * math.pi)
        )
        jac_t_j = torch.log(2.0 * t_safe * (1.0 - t_safe) + 1e-6)
        if mask_j is not None:
            log_comp_t_j = log_comp_t_j * mask_j.unsqueeze(-2)
            jac_t_j = jac_t_j * mask_j
        log_comp_t = log_comp_t_j.sum(dim=-1)  # (B, n_limbs, M_t)
        log_mix_t = F.log_softmax(t_logits, dim=-1)
        log_p_torque = torch.logsumexp(log_mix_t + log_comp_t, dim=-1) - jac_t_j.sum(dim=-1)

        if single:
            return log_p_angle.squeeze(0), log_p_torque.squeeze(0)
        return log_p_angle, log_p_torque

    # ------------------------------------------------------------------
    # Whole-body M-peak (angle, torque) control GMM + marginal/conditional ankle gate
    # ------------------------------------------------------------------
    def get_whole_body_control_params(
        self,
        z_t: torch.Tensor,
        temperature: float = 1.0,
        limb_kinematics: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> WholeBodyControlParams:
        """Evaluates the unified whole-body M-peak control GMM for latent z_t of shape (B, D) or (D,)."""
        if z_t.dim() == 1:
            z_t = z_t.unsqueeze(0)
        z_t = z_t.reshape(-1, self.latent_dim)
        kin = limb_kinematics
        if kin is None:
            kin = self.default_limb_kinematics.to(z_t.device)
        elif not torch.is_tensor(kin):
            kin = torch.as_tensor(kin, dtype=torch.float32, device=z_t.device)
        n_j = (
            self.joints_per_limb
            if self.joints_per_limb is not None
            else self.limb_head.max_joints_per_limb
        )
        p = self.limb_head.forward_whole_body_controls(
            z_t, kin, num_joints=n_j, action_mask=action_mask
        )
        base = self.logits_net(z_t)  # (B, M)
        peak_logits = p.peak_logits + base
        per_limb_logits = p.per_limb_logits + base.unsqueeze(-1)
        self._last_per_limb_logits = per_limb_logits
        self.last_limb_weights = p.per_limb_logits.detach()
        angle_std = p.angle_std
        torque_std = p.torque_std
        stop_logits = p.stop_logits
        if temperature != 1.0 and temperature > 0.0:
            peak_logits = peak_logits / temperature
            per_limb_logits = per_limb_logits / temperature
            stop_logits = stop_logits / temperature
            std_min = math.exp(self.log_std_bounds[0])
            std_max = math.exp(self.log_std_bounds[1]) * 2.0
            scale_t = math.sqrt(temperature)
            angle_std = torch.clamp(angle_std * scale_t, min=std_min, max=std_max)
            torque_std = torch.clamp(torque_std * scale_t, min=std_min, max=std_max)
        return WholeBodyControlParams(
            peak_logits=peak_logits,
            angle_mu=p.angle_mu,
            angle_std=angle_std,
            torque_mu=p.torque_mu,
            torque_std=torque_std,
            stop_logits=stop_logits,
            per_limb_logits=per_limb_logits,
        )

    @staticmethod
    def _ankle_weight(
        action_mask: Optional[torch.Tensor],
        bsz: int,
        n_limbs: int,
        n_j: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Returns the (B, n_limbs * n_j) active-ankle weight (1 = active, 0 = amputated/padded)."""
        total_j = n_limbs * n_j
        if action_mask is None:
            return torch.ones(bsz, total_j, device=device, dtype=dtype)
        m_in = torch.as_tensor(action_mask, dtype=dtype, device=device)
        if m_in.dim() == 1:
            m_in = m_in.unsqueeze(0)
        if m_in.shape[-1] < total_j:
            pad = torch.zeros(m_in.shape[0], total_j - m_in.shape[-1], device=device, dtype=dtype)
            m_in = torch.cat([m_in, pad], dim=-1)
        else:
            m_in = m_in[..., :total_j]
        if m_in.shape[0] == 1 and bsz > 1:
            m_in = m_in.expand(bsz, -1)
        return m_in

    @staticmethod
    def _whole_body_ell(
        params: WholeBodyControlParams,
        angle_norm: torch.Tensor,
        torque_pos: torch.Tensor,
        weight: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-peak, per-ankle pre-squash control log-density ell (B, K, M, A) and Jacobian (B, K, A).

        angle_norm / torque_pos: (B, K, L, J); weight: (B, A) or (B, K, A).
        """
        bsz, k_c, n_l, n_j = angle_norm.shape
        m_p = params.angle_mu.shape[1]
        a_safe = torch.clamp(angle_norm, -1.0 + 1e-5, 1.0 - 1e-5)
        t_safe = torch.clamp(torque_pos, 1e-5, 1.0 - 1e-5)
        u_a = torch.atanh(a_safe).unsqueeze(2)
        u_t = torch.atanh(torch.clamp(2.0 * t_safe - 1.0, -1.0 + 1e-5, 1.0 - 1e-5)).unsqueeze(2)
        mu_a = params.angle_mu.unsqueeze(1)
        sd_a = params.angle_std.unsqueeze(1)
        mu_t = params.torque_mu.unsqueeze(1)
        sd_t = params.torque_std.unsqueeze(1)
        c = math.log(2.0 * math.pi)
        ell = -0.5 * (((u_a - mu_a) / sd_a).pow(2) + 2.0 * torch.log(sd_a) + c)
        ell = ell + (-0.5 * (((u_t - mu_t) / sd_t).pow(2) + 2.0 * torch.log(sd_t) + c))
        ell = ell.reshape(bsz, k_c, m_p, n_l * n_j)
        jac = (
            torch.log(1.0 - a_safe.pow(2) + 1e-6) + torch.log(2.0 * t_safe * (1.0 - t_safe) + 1e-6)
        ).reshape(bsz, k_c, n_l * n_j)
        w = weight if weight.dim() == 3 else weight.unsqueeze(1)
        ell = ell * w.unsqueeze(2)
        return ell, jac * w

    def evaluate_per_ankle_marginal_and_conditional_log_probs(
        self,
        params: WholeBodyControlParams,
        curr_angle_norm: torch.Tensor,
        curr_torque_pos: torch.Tensor,
        other_angle_norm: Optional[torch.Tensor] = None,
        other_torque_pos: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact per-ankle (log p_marginal(c_i), log p(c_i | c_-i = other)) with tanh/sigmoid Jacobians.

        Inputs are (B, L, J) or (L, J). Returns two tensors of shape (B, L, J).
        """
        def _prep(x: torch.Tensor) -> torch.Tensor:
            x = torch.as_tensor(x, dtype=params.angle_mu.dtype, device=params.angle_mu.device)
            if x.dim() == 2:
                x = x.unsqueeze(0)
            return x.unsqueeze(1)

        ca, ct = _prep(curr_angle_norm), _prep(curr_torque_pos)
        oa = ca if other_angle_norm is None else _prep(other_angle_norm)
        ot = ct if other_torque_pos is None else _prep(other_torque_pos)
        bsz = params.angle_mu.shape[0]
        n_l, n_j = ca.shape[-2], ca.shape[-1]
        if ca.shape[0] == 1 and bsz > 1:
            ca, ct, oa, ot = (t.expand(bsz, -1, -1, -1) for t in (ca, ct, oa, ot))
        w = self._ankle_weight(action_mask, bsz, n_l, n_j, ca.device, ca.dtype)
        ell_c, jac_c = self._whole_body_ell(params, ca, ct, w)
        ell_o, _ = self._whole_body_ell(params, oa, ot, w)
        log_pi = F.log_softmax(params.peak_logits, dim=-1).unsqueeze(1).unsqueeze(-1)  # (B,1,M,1)
        lp_marg = torch.logsumexp(log_pi + ell_c, dim=2) - jac_c
        loo = ell_o.sum(dim=-1, keepdim=True) - ell_o
        log_w = F.log_softmax(log_pi + loo, dim=2)
        lp_cond = torch.logsumexp(log_w + ell_c, dim=2) - jac_c
        return (
            lp_marg.squeeze(1).reshape(bsz, n_l, n_j),
            lp_cond.squeeze(1).reshape(bsz, n_l, n_j),
        )

    def sequential_gate_ankle_controls(
        self,
        params: WholeBodyControlParams,
        curr_angle_norm: torch.Tensor,
        curr_torque_pos: torch.Tensor,
        curr_stop_flags: torch.Tensor,
        new_angle_norm: torch.Tensor,
        new_torque_pos: torch.Tensor,
        new_stop_flags: torch.Tensor,
        must_resample_mask: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        cond_prob_threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sequential 1-pass ankle gate.

        An ongoing ankle keeps its current control while p(c_i^curr | c_-i^work, z) >=
        threshold * p_marginal(c_i^curr | z); otherwise it takes the newly sampled control.
        Ankles flagged in `must_resample_mask` always take the new control. Ongoing ankles are
        visited in ascending order of their initial conditional/marginal ratio and later ankles
        condition on the actual kept/changed controls.

        new_*: (B, K, L, J); curr_*: (L, J) / (B, L, J) / (B, K, L, J); must_resample: (L, J) bool.
        Returns (angle, torque, stop, changed_mask) each (B, K, L, J).
        """
        thresh = self.control_cond_prob_threshold if cond_prob_threshold is None else float(cond_prob_threshold)
        bsz, k_c, n_l, n_j = new_angle_norm.shape
        device, dtype = new_angle_norm.device, new_angle_norm.dtype
        a_dim = n_l * n_j

        def _bk(x: torch.Tensor) -> torch.Tensor:
            x = torch.as_tensor(x, dtype=dtype, device=device)
            if x.dim() == 2:
                x = x.unsqueeze(0).unsqueeze(0)
            elif x.dim() == 3:
                x = x.unsqueeze(1)
            return x.expand(bsz, k_c, n_l, n_j)

        c_a, c_t, c_s = _bk(curr_angle_norm), _bk(curr_torque_pos), _bk(curr_stop_flags)
        w_a, w_t, w_s = new_angle_norm, new_torque_pos, new_stop_flags
        active = self._ankle_weight(action_mask, bsz, n_l, n_j, device, dtype)  # (B, A)
        must = torch.as_tensor(must_resample_mask, dtype=torch.bool, device=device).reshape(1, 1, a_dim)
        ongoing = (~must) & (active.unsqueeze(1) > 0.5)  # (B, K, A)
        ongoing = ongoing.expand(bsz, k_c, a_dim)

        ell_c, _ = self._whole_body_ell(params, c_a, c_t, active)
        work_ell, _ = self._whole_body_ell(params, w_a, w_t, active)
        log_pi = F.log_softmax(params.peak_logits, dim=-1).unsqueeze(1)  # (B,1,M)
        lp_marg = torch.logsumexp(log_pi.unsqueeze(-1) + ell_c, dim=2)  # (B,K,A)
        sum_ell = work_ell.sum(dim=-1)  # (B,K,M)

        loo0 = sum_ell.unsqueeze(-1) - work_ell
        log_w0 = F.log_softmax(log_pi.unsqueeze(-1) + loo0, dim=2)
        ratio0 = torch.logsumexp(log_w0 + ell_c, dim=2) - lp_marg
        sort_key = torch.where(ongoing, ratio0, torch.full_like(ratio0, float("inf")))
        order = torch.argsort(sort_key, dim=-1)  # ascending: most incompatible first

        if thresh <= 0.0:
            log_thresh = float("-inf")
        elif thresh >= 1.0:
            log_thresh = float("inf")
        else:
            log_thresh = math.log(thresh)

        f_a = w_a.reshape(bsz, k_c, a_dim).clone()
        f_t = w_t.reshape(bsz, k_c, a_dim).clone()
        f_s = w_s.reshape(bsz, k_c, a_dim).clone()
        cf_a, cf_t, cf_s = c_a.reshape(bsz, k_c, a_dim), c_t.reshape(bsz, k_c, a_dim), c_s.reshape(bsz, k_c, a_dim)
        kept = torch.zeros(bsz, k_c, a_dim, dtype=torch.bool, device=device)
        m_p = ell_c.shape[2]

        for step in range(a_dim):
            a_idx = order[..., step]  # (B,K)
            idx1 = a_idx.unsqueeze(-1)
            ong_i = torch.gather(ongoing, -1, idx1).squeeze(-1)
            if not bool(ong_i.any()):
                break
            idx_m = idx1.unsqueeze(2).expand(bsz, k_c, m_p, 1)
            ell_curr_i = torch.gather(ell_c, 3, idx_m).squeeze(-1)  # (B,K,M)
            ell_work_i = torch.gather(work_ell, 3, idx_m).squeeze(-1)
            log_w = F.log_softmax(log_pi + (sum_ell - ell_work_i), dim=-1)
            lp_cond_i = torch.logsumexp(log_w + ell_curr_i, dim=-1)
            lp_marg_i = torch.gather(lp_marg, -1, idx1).squeeze(-1)
            keep = ong_i & ((lp_cond_i - lp_marg_i) >= log_thresh)
            new_ell_i = torch.where(keep.unsqueeze(-1), ell_curr_i, ell_work_i)
            work_ell = work_ell.scatter(3, idx_m, new_ell_i.unsqueeze(-1))
            sum_ell = sum_ell + (new_ell_i - ell_work_i)
            for flat, cur in ((f_a, cf_a), (f_t, cf_t), (f_s, cf_s)):
                old_i = torch.gather(flat, -1, idx1).squeeze(-1)
                cur_i = torch.gather(cur, -1, idx1).squeeze(-1)
                flat.scatter_(-1, idx1, torch.where(keep, cur_i, old_i).unsqueeze(-1))
            kept.scatter_(-1, idx1, keep.unsqueeze(-1))

        changed = (active.unsqueeze(1) > 0.5) & (~kept)
        shape4 = (bsz, k_c, n_l, n_j)
        return (
            f_a.reshape(shape4),
            f_t.reshape(shape4),
            f_s.reshape(shape4),
            changed.reshape(shape4),
        )

    def _resolve_joint_context(
        self,
        n_limbs: int,
        n_j: int,
        device: torch.device,
        dtype: torch.dtype,
        limb_kinematics: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Returns (j_ranges_exp, cur_angles, cur_qvels) broadcastable to (B, K, n_limbs, n_j[, 2])."""
        if self._active_joint_ranges_rad is not None:
            j_ranges = self._active_joint_ranges_rad.to(device=device, dtype=dtype)
            if j_ranges.shape[0] < n_limbs:
                def_r = self._get_default_joint_ranges_rad(n_limbs, n_j, device, dtype)
                def_r[: j_ranges.shape[0]] = j_ranges[:, :n_j]
                j_ranges = def_r
            else:
                j_ranges = j_ranges[:n_limbs, :n_j]
        else:
            j_ranges = self._get_default_joint_ranges_rad(n_limbs, n_j, device, dtype)
        mid_r = 0.5 * (j_ranges[..., 0] + j_ranges[..., 1])
        half_r = torch.clamp(0.5 * (j_ranges[..., 1] - j_ranges[..., 0]), min=1e-6)

        kin_t: Optional[torch.Tensor] = None
        if limb_kinematics is not None:
            kin_t = (
                limb_kinematics.to(device=device, dtype=dtype)
                if torch.is_tensor(limb_kinematics)
                else torch.as_tensor(limb_kinematics, dtype=dtype, device=device)
            )
        if self._active_current_angles_rad is not None:
            cur_angles = self._active_current_angles_rad.to(device=device, dtype=dtype)
            if cur_angles.dim() == 2:
                cur_angles = cur_angles[:n_limbs, :n_j].unsqueeze(0).unsqueeze(0)
            elif cur_angles.dim() == 3:
                cur_angles = cur_angles[:, :n_limbs, :n_j].unsqueeze(1)
        elif kin_t is not None and kin_t.shape[-1] >= 19 and n_j <= 2:
            if kin_t.dim() == 2:
                rn = torch.clamp(kin_t[:n_limbs, 17 : 17 + n_j], -1.0, 1.0)
                cur_angles = (mid_r + rn * half_r).unsqueeze(0).unsqueeze(0)
            else:
                rn = torch.clamp(kin_t[:, :n_limbs, 17 : 17 + n_j], -1.0, 1.0)
                cur_angles = (mid_r.unsqueeze(0) + rn * half_r.unsqueeze(0)).unsqueeze(1)
        else:
            cur_angles = mid_r.unsqueeze(0).unsqueeze(0)

        cur_qvels: Optional[torch.Tensor] = None
        if self._active_current_qvels_rad is not None:
            cur_qvels = self._active_current_qvels_rad.to(device=device, dtype=dtype)
            if cur_qvels.dim() == 2:
                cur_qvels = cur_qvels[:n_limbs, :n_j].unsqueeze(0).unsqueeze(0)
            elif cur_qvels.dim() == 3:
                cur_qvels = cur_qvels[:, :n_limbs, :n_j].unsqueeze(1)
        elif kin_t is not None and kin_t.shape[-1] >= 22 and n_j <= 2:
            if kin_t.dim() == 2:
                qvn = torch.clamp(kin_t[:n_limbs, 20 : 20 + n_j], -0.999, 0.999)
                cur_qvels = (10.0 * torch.atanh(qvn)).unsqueeze(0).unsqueeze(0)
            else:
                qvn = torch.clamp(kin_t[:, :n_limbs, 20 : 20 + n_j], -0.999, 0.999)
                cur_qvels = (10.0 * torch.atanh(qvn)).unsqueeze(1)
        return j_ranges.unsqueeze(0).unsqueeze(0), cur_angles, cur_qvels

    def _apply_root_gate(
        self,
        params_targ: WholeBodyControlParams,
        angle_norm: torch.Tensor,
        torque_pos: torch.Tensor,
        stop_flags: torch.Tensor,
        action_mask: Optional[torch.Tensor],
        n_l: int,
        n_j: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Applies the sequential marginal/conditional ankle gate against active ongoing controls."""
        if (
            self._active_ongoing_angle_norm is None
            or self._active_ongoing_torque_pos is None
            or self._active_ongoing_stop_flags is None
            or self._active_ankle_resample_mask is None
        ):
            return angle_norm, torque_pos, stop_flags
        must = self._active_ankle_resample_mask.to(device=device, dtype=torch.bool)
        if must.shape[0] < n_l or must.shape[1] < n_j:
            return angle_norm, torque_pos, stop_flags
        must = must[:n_l, :n_j]
        if bool(must.all()):
            return angle_norm, torque_pos, stop_flags
        ong_a = self._active_ongoing_angle_norm.to(device=device, dtype=dtype)[:n_l, :n_j]
        ong_t = self._active_ongoing_torque_pos.to(device=device, dtype=dtype)[:n_l, :n_j]
        ong_s = self._active_ongoing_stop_flags.to(device=device, dtype=dtype)[:n_l, :n_j]
        a, t, s, _ = self.sequential_gate_ankle_controls(
            params_targ,
            ong_a, ong_t, ong_s,
            angle_norm, torque_pos, stop_flags,
            must_resample_mask=must,
            action_mask=action_mask,
        )
        return a, t, s

    def sample_actions_marginal_control(
        self,
        z_t: torch.Tensor,
        k_act: int = 16,
        temperature: float = 1.0,
        action_mask: Optional[torch.Tensor] = None,
        limb_kinematics: Optional[torch.Tensor] = None,
        committed_peak: Optional[int] = None,
        mode_commitment_prob: float = 0.0,
        return_peaks: bool = False,
        deterministic_candidates: bool = False,
        include_peak_means: bool = True,
    ) -> Tuple[torch.Tensor, ...]:
        """Samples K_act whole-body control combinations (all ankles jointly from one GMM peak)."""
        single = z_t.dim() == 1
        if single:
            z_t = z_t.unsqueeze(0)
        bsz = z_t.shape[0]
        device, dtype = z_t.device, z_t.dtype

        params_targ = self.get_whole_body_control_params(
            z_t, temperature=1.0, limb_kinematics=limb_kinematics, action_mask=action_mask
        )
        m_p = params_targ.peak_logits.shape[-1]
        n_l = params_targ.angle_mu.shape[2]
        n_j = params_targ.angle_mu.shape[3]
        ankle_w = self._ankle_weight(action_mask, bsz, n_l, n_j, device, dtype)  # (B, A)
        j_ranges_exp, cur_angles, cur_qvels = self._resolve_joint_context(
            n_l, n_j, device, dtype, limb_kinematics
        )
        rank = torch.argsort(params_targ.peak_logits, dim=-1, descending=True)  # (B, M)

        def _gather_peak(t: torch.Tensor, idx_bk: torch.Tensor) -> torch.Tensor:
            idx = idx_bk.unsqueeze(-1).unsqueeze(-1).expand(bsz, idx_bk.shape[1], n_l, n_j)
            return torch.gather(t, 1, idx)

        if deterministic_candidates:
            kk = rank
            angle_norm = torch.tanh(_gather_peak(params_targ.angle_mu, kk))
            torque_pos = 0.5 * (torch.tanh(_gather_peak(params_targ.torque_mu, kk)) + 1.0)
            stop_flags = (
                (torch.sigmoid(params_targ.stop_logits) > 0.5)
                .to(dtype=dtype)
                .unsqueeze(1)
                .expand(bsz, m_p, n_l, n_j)
            )
            pw = torch.gather(F.softmax(params_targ.peak_logits, dim=-1), 1, kk)
            prior_weights = pw / pw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            angle_norm, torque_pos, stop_flags = self._apply_root_gate(
                params_targ, angle_norm, torque_pos, stop_flags, action_mask, n_l, n_j, device, dtype
            )
        else:
            params_prop = (
                self.get_whole_body_control_params(
                    z_t, temperature=temperature, limb_kinematics=limb_kinematics, action_mask=action_mask
                )
                if (temperature != 1.0 and temperature > 0.0)
                else params_targ
            )
            probs = F.softmax(params_prop.peak_logits, dim=-1)
            commit_active = (
                committed_peak is not None and float(mode_commitment_prob) > 0.0 and m_p > 0
            )
            if commit_active:
                c_prob = float(min(max(float(mode_commitment_prob), 0.0), 0.95))
                oh = F.one_hot(
                    torch.tensor(int(committed_peak) % m_p, device=device, dtype=torch.long),
                    num_classes=m_p,
                ).to(dtype=dtype).view(1, m_p)
                probs = (1.0 - c_prob) * probs + c_prob * oh
            kk = torch.multinomial(probs, num_samples=k_act, replacement=True)  # (B, K)
            anchored = include_peak_means and k_act > m_p
            if anchored:
                kk = torch.cat([rank, kk[:, m_p:]], dim=-1)
            mu_a = _gather_peak(params_prop.angle_mu, kk)
            sd_a = _gather_peak(params_prop.angle_std, kk)
            mu_t = _gather_peak(params_prop.torque_mu, kk)
            sd_t = _gather_peak(params_prop.torque_std, kk)
            u_a = mu_a + sd_a * torch.randn_like(mu_a)
            u_t = mu_t + sd_t * torch.randn_like(mu_t)
            stop_probs = torch.sigmoid(params_prop.stop_logits).unsqueeze(1).expand(bsz, k_act, n_l, n_j)
            stop_flags = torch.bernoulli(stop_probs)
            if anchored:
                u_a[:, :m_p] = _gather_peak(params_targ.angle_mu, rank)
                u_t[:, :m_p] = _gather_peak(params_targ.torque_mu, rank)
                stop_flags[:, :m_p] = (
                    (torch.sigmoid(params_targ.stop_logits) > 0.5)
                    .to(dtype=dtype)
                    .unsqueeze(1)
                    .expand(bsz, m_p, n_l, n_j)
                )
            angle_norm_raw = torch.tanh(u_a)
            torque_pos_raw = torch.clamp(0.5 * (torch.tanh(u_t) + 1.0), min=1e-6, max=1.0 - 1e-6)
            stop_flags_raw = stop_flags

            # Marginal/conditional gate: ongoing ankles keep their control unless it became < threshold
            angle_norm, torque_pos, stop_flags = self._apply_root_gate(
                params_targ,
                angle_norm_raw,
                torque_pos_raw,
                stop_flags_raw,
                action_mask,
                n_l,
                n_j,
                device,
                dtype,
            )

            # Policy-informed PUCT priors:
            # - At T=1 without mode commitment, samples are already drawn from pi_targ,
            #   so use uniform priors (avoiding double-counting pi_targ).
            # - Otherwise, compute importance weights pi_targ(c) / pi_prop(c) on the
            #   pre-gate samples (including stop logits on active ankles).
            if abs(temperature - 1.0) < 1e-6 and not commit_active:
                n_cand = angle_norm.shape[1]
                prior_weights = torch.full(
                    (bsz, n_cand),
                    1.0 / float(max(1, n_cand)),
                    device=device,
                    dtype=dtype,
                )
            else:
                w_m = ankle_w.unsqueeze(1).view(bsz, 1, n_l, n_j)
                ell_t, _ = self._whole_body_ell(
                    params_targ, angle_norm_raw, torque_pos_raw, ankle_w
                )
                lp_stop_t = (
                    -F.binary_cross_entropy_with_logits(
                        params_targ.stop_logits.unsqueeze(1).expand_as(stop_flags_raw),
                        stop_flags_raw,
                        reduction="none",
                    )
                    * w_m
                ).sum(dim=(-2, -1))
                lp_targ = (
                    torch.logsumexp(
                        F.log_softmax(params_targ.peak_logits, dim=-1).unsqueeze(1)
                        + ell_t.sum(dim=-1),
                        dim=-1,
                    )
                    + lp_stop_t
                )
                ell_p, _ = self._whole_body_ell(
                    params_prop, angle_norm_raw, torque_pos_raw, ankle_w
                )
                lp_stop_p = (
                    -F.binary_cross_entropy_with_logits(
                        params_prop.stop_logits.unsqueeze(1).expand_as(stop_flags_raw),
                        stop_flags_raw,
                        reduction="none",
                    )
                    * w_m
                ).sum(dim=(-2, -1))
                lp_prop = (
                    torch.logsumexp(
                        torch.log(probs.clamp_min(1e-8)).unsqueeze(1)
                        + ell_p.sum(dim=-1),
                        dim=-1,
                    )
                    + lp_stop_p
                )
                prior_weights = F.softmax(
                    torch.clamp(lp_targ - lp_prop, -10.0, 10.0), dim=-1
                )

        motor_torques = MorphologicalLimbHead.compute_motor_torques(
            angle_norm=angle_norm,
            torque_pos=torque_pos,
            stop_flags=stop_flags,
            current_angles_rad=cur_angles,
            joint_ranges_rad=j_ranges_exp,
            hinge_ready_mask=None,
            current_qvels_rad=cur_qvels,
            servo_kp_rad=math.radians(self.servo_kp_deg),
            servo_kd=self.servo_kd,
        )
        n_cand_out = motor_torques.shape[1]
        sampled = motor_torques.reshape(bsz, n_cand_out, n_l * n_j)
        if sampled.shape[-1] < self.action_dim:
            pad = torch.zeros(
                bsz, n_cand_out, self.action_dim - sampled.shape[-1], device=device, dtype=dtype
            )
            sampled = torch.cat([sampled, pad], dim=-1)
        elif sampled.shape[-1] > self.action_dim:
            sampled = sampled[..., : self.action_dim]
        if action_mask is not None:
            mask_b = (
                action_mask.unsqueeze(1) if action_mask.dim() == sampled.dim() - 1 else action_mask
            )
            sampled = sampled * mask_b

        peaks_out = kk.squeeze(0) if single else kk
        self.last_sampled_peaks = peaks_out.detach()
        if single:
            self.last_sampled_joint_commands = (
                angle_norm.squeeze(0).detach(),
                torque_pos.squeeze(0).detach(),
                stop_flags.squeeze(0).detach(),
            )
            if return_peaks:
                return sampled.squeeze(0), prior_weights.squeeze(0), peaks_out
            return sampled.squeeze(0), prior_weights.squeeze(0)
        self.last_sampled_joint_commands = (
            angle_norm.detach(),
            torque_pos.detach(),
            stop_flags.detach(),
        )
        if return_peaks:
            return sampled, prior_weights, peaks_out
        return sampled, prior_weights

    def _compute_log_prob_and_entropy_marginal_control(
        self,
        z_t: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        limb_kinematics: Optional[torch.Tensor] = None,
        return_mu: bool = False,
        joint_commands: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Whole-body GMM log-prob (all ankles summed inside each peak before logsumexp) + entropy."""
        params = self.get_whole_body_control_params(
            z_t, temperature=temperature, limb_kinematics=limb_kinematics, action_mask=action_mask
        )
        bsz = z_t.shape[0]
        m_p = params.peak_logits.shape[-1]
        n_l = params.angle_mu.shape[2]
        n_j = params.angle_mu.shape[3]
        total_j = n_l * n_j
        w_ank = self._ankle_weight(action_mask, bsz, n_l, n_j, z_t.device, z_t.dtype)  # (B, A)
        m_sq = w_ank.view(bsz, n_l, n_j)

        p_pk = F.softmax(params.peak_logits, dim=-1)
        log_p_pk = F.log_softmax(params.peak_logits, dim=-1)
        ent_global = -(p_pk * log_p_pk).sum(dim=-1)
        p_l = F.softmax(params.per_limb_logits, dim=1)
        ent_limb = -(p_l * F.log_softmax(params.per_limb_logits, dim=1)).sum(dim=1).mean(dim=-1)
        peak_ent = 0.5 * (ent_global + ent_limb)

        p_s = torch.sigmoid(params.stop_logits).clamp(1e-6, 1.0 - 1e-6)
        ent_stop = -(p_s * torch.log(p_s) + (1.0 - p_s) * torch.log(1.0 - p_s))
        p_pk_exp = p_pk.view(bsz, m_p, 1, 1)
        angle_std_mix = (p_pk_exp * params.angle_std).sum(dim=1)  # (B, L, J)
        torque_std_mix = (p_pk_exp * params.torque_std).sum(dim=1)  # (B, L, J)
        std_mix = 0.5 * (angle_std_mix + torque_std_mix)  # (B, L, J)
        gauss_joint = 0.5 * math.log(2.0 * math.pi * math.e) + torch.log(std_mix.clamp_min(1e-6))
        denom_j = m_sq.sum(dim=(-2, -1)).clamp_min(1.0)
        mean_std = (std_mix * m_sq).sum(dim=(-2, -1)) / denom_j
        gauss_ent = (gauss_joint * m_sq).sum(dim=(-2, -1)) / denom_j
        stop_ent_mean = (ent_stop * m_sq).sum(dim=(-2, -1)) / denom_j
        total_ent = peak_ent + gauss_ent + 0.25 * stop_ent_mean

        if actions is None and joint_commands is None:
            return total_ent, peak_ent, mean_std

        if joint_commands is not None:
            jc = joint_commands.to(device=z_t.device, dtype=z_t.dtype)
            squeeze_k = jc.dim() == 4
            if squeeze_k:
                jc = jc.unsqueeze(1)
            k_cand = jc.shape[1]
            if jc.shape[2] < n_l:
                pad_l = torch.zeros(
                    bsz, k_cand, n_l - jc.shape[2], jc.shape[3], 3, device=z_t.device, dtype=z_t.dtype
                )
                pad_l[..., 1] = 0.5
                jc = torch.cat([jc, pad_l], dim=2)
            else:
                jc = jc[:, :, :n_l]
            if jc.shape[3] < n_j:
                pad_j = torch.zeros(
                    bsz, k_cand, n_l, n_j - jc.shape[3], 3, device=z_t.device, dtype=z_t.dtype
                )
                pad_j[..., 1] = 0.5
                jc = torch.cat([jc, pad_j], dim=3)
            else:
                jc = jc[:, :, :, :n_j]
            target_angle_norm = jc[..., 0]
            target_torque_pos = jc[..., 1]
            is_stop = torch.clamp(jc[..., 2], 0.0, 1.0)
            active_cmd_weight = 1.0 - 0.85 * is_stop
        else:
            assert actions is not None
            squeeze_k = actions.dim() == z_t.dim()
            act_k = actions.unsqueeze(1) if squeeze_k else actions
            if act_k.shape[-1] < total_j:
                a_pad = torch.zeros(
                    *act_k.shape[:-1], total_j - act_k.shape[-1], device=z_t.device, dtype=z_t.dtype
                )
                act_k_use = torch.cat([act_k, a_pad], dim=-1)
            else:
                act_k_use = act_k[..., :total_j]
            a_limbs = act_k_use.view(bsz, -1, n_l, n_j)
            target_angle_norm = a_limbs
            target_torque_pos = a_limbs.abs().clamp_min(0.05)
            is_stop = (a_limbs.abs() < 1e-4).to(dtype=z_t.dtype)
            active_cmd_weight = torch.ones_like(is_stop)
            k_cand = a_limbs.shape[1]

        stop_logits_exp = params.stop_logits.unsqueeze(1).expand_as(is_stop)
        lp_stop_j = -F.binary_cross_entropy_with_logits(stop_logits_exp, is_stop, reduction="none")
        lp_stop = (lp_stop_j * m_sq.unsqueeze(1)).sum(dim=(-2, -1))  # (B, K)

        weight = (m_sq.unsqueeze(1) * active_cmd_weight).reshape(bsz, -1, total_j)
        ell, _ = self._whole_body_ell(
            params,
            target_angle_norm,
            torch.clamp(target_torque_pos, 1e-4, 1.0 - 1e-4),
            weight,
        )
        s_peak = ell.sum(dim=-1)  # (B, K, M)
        lp_gmm = torch.logsumexp(log_p_pk.unsqueeze(1) + s_peak, dim=-1)  # (B, K)
        lp = 0.5 * lp_gmm + 0.25 * lp_stop
        if squeeze_k:
            lp = lp.squeeze(1)

        if not return_mu:
            return lp, total_ent, peak_ent, mean_std

        def _align_action_dim(t: torch.Tensor) -> torch.Tensor:
            if t.shape[-1] < self.action_dim:
                pad = torch.zeros(
                    *t.shape[:-1],
                    self.action_dim - t.shape[-1],
                    device=z_t.device,
                    dtype=z_t.dtype,
                )
                return torch.cat([t, pad], dim=-1)
            if t.shape[-1] > self.action_dim:
                return t[..., : self.action_dim]
            return t

        mu_flat = _align_action_dim(params.angle_mu.reshape(bsz, m_p, total_j))
        torque_mu_flat = _align_action_dim(params.torque_mu.reshape(bsz, m_p, total_j))
        angle_std_flat = _align_action_dim(angle_std_mix.reshape(bsz, total_j))
        torque_std_flat = _align_action_dim(torque_std_mix.reshape(bsz, total_j))
        mask_aligned = _align_action_dim(m_sq.reshape(bsz, total_j))
        self._last_marginal_reg = {
            "angle_mu": mu_flat,
            "torque_mu": torque_mu_flat,
            "angle_std_mix": angle_std_flat,
            "torque_std_mix": torque_std_flat,
            "peak_probs": p_pk,
            "mask": mask_aligned,
        }
        return lp, total_ent, peak_ent, mean_std, mu_flat

    def get_distribution_params(
        self,
        z_t: torch.Tensor,
        temperature: float = 1.0,
        limb_kinematics: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projects z_t -> (logits, mu, std) with soft-clamped means and bounded log_std."""
        batch_shape = z_t.shape[:-1]
        logits_base = self.logits_net(z_t)

        if self.use_morphological_limbs:
            kin = limb_kinematics
            if kin is None:
                kin = self.default_limb_kinematics.to(z_t.device)
            elif not torch.is_tensor(kin):
                kin = torch.as_tensor(kin, dtype=torch.float32, device=z_t.device)

            n_limbs = kin.shape[-2]
            if self.joints_per_limb is not None:
                counts = [self.joints_per_limb] * n_limbs
            elif len(self.default_joint_counts) == n_limbs:
                counts = self.default_joint_counts
            else:
                counts = None
            peak_logits_limb, mu_raw, log_std_raw, limb_weights = (
                self.limb_head.forward_all_limbs(
                    z_t,
                    kin,
                    limb_joint_counts=counts,
                    target_action_dim=self.action_dim,
                    return_weights=True,
                )
            )
            logits = logits_base + peak_logits_limb
            per_limb_logits = logits_base.unsqueeze(-1) + limb_weights
            if temperature != 1.0 and temperature > 0.0:
                per_limb_logits = per_limb_logits / temperature
            self._last_per_limb_logits = per_limb_logits
            self.last_limb_weights = limb_weights.detach()
            mu = 5.0 * torch.tanh(mu_raw / 5.0)
            log_std = torch.clamp(
                log_std_raw, min=self.log_std_bounds[0], max=self.log_std_bounds[1]
            )
            std = torch.exp(log_std)
        else:
            logits = logits_base
            self._last_per_limb_logits = None
            mu_raw = self.mu_net(z_t).view(*batch_shape, self.num_peaks, self.action_dim)
            mu = 5.0 * torch.tanh(mu_raw / 5.0)
            log_std = self.log_std_net(z_t).view(*batch_shape, self.num_peaks, self.action_dim)
            log_std = torch.clamp(
                log_std, min=self.log_std_bounds[0], max=self.log_std_bounds[1]
            )
            std = torch.exp(log_std)

        if temperature != 1.0 and temperature > 0.0:
            logits = logits / temperature
            std = torch.clamp(
                std * math.sqrt(temperature),
                min=math.exp(self.log_std_bounds[0]),
                max=math.exp(self.log_std_bounds[1]) * 2.0,
            )

        return logits, mu, std

    def select_composition(
        self,
        z_t: torch.Tensor,
        limb_kinematics: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        temperature: float = 1.0,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stochastically selects a whole-body position COMPOSITION (peak index k*)
        and samples all limbs jointly from that selected peak composition.
        """
        single = z_t.dim() == 1
        if single:
            z_t = z_t.unsqueeze(0)
        logits, mu, std = self.get_distribution_params(
            z_t, temperature=temperature, limb_kinematics=limb_kinematics
        )
        peak_probs = F.softmax(logits, dim=-1)
        if deterministic:
            selected_peak = torch.argmax(logits, dim=-1)
        else:
            selected_peak = D.Categorical(probs=peak_probs).sample()
        idx = selected_peak.unsqueeze(-1).unsqueeze(-1).expand(*selected_peak.shape, 1, self.action_dim)
        chosen_mu = torch.gather(mu, dim=-2, index=idx).squeeze(-2)
        chosen_std = torch.gather(std, dim=-2, index=idx).squeeze(-2)
        u = chosen_mu if deterministic else (chosen_mu + chosen_std * torch.randn_like(chosen_mu))
        action = torch.tanh(u)
        if action_mask is not None:
            action = action * action_mask
        if single:
            return action.squeeze(0), selected_peak.squeeze(0), peak_probs.squeeze(0)
        return action, selected_peak, peak_probs

    def get_limb_action(
        self,
        z_t: torch.Tensor,
        anchor: Tuple[float, float, float] | Sequence[float],
        yaw: float,
        pitch: float,
        num_joints: Optional[int] = None,
        deterministic: bool = False,
        peak_idx: Optional[int | torch.Tensor] = None,
        all_limbs_kinematics: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Queries movements for a specific limb given anchor (x,y,z) and angles (yaw, pitch)."""
        limb_weights, mu_raw, log_std_raw = self.limb_head.forward_single_limb(
            z_t,
            anchor=anchor,
            yaw=yaw,
            pitch=pitch,
            num_joints=num_joints,
            all_limbs_kinematics=all_limbs_kinematics,
            return_weights=True,
        )
        logits = self.logits_net(z_t) + limb_weights
        mu = 5.0 * torch.tanh(mu_raw / 5.0)
        std = torch.exp(
            torch.clamp(log_std_raw, min=self.log_std_bounds[0], max=self.log_std_bounds[1])
        )
        if peak_idx is not None:
            mode_idx = (
                peak_idx.to(device=z_t.device, dtype=torch.long)
                if torch.is_tensor(peak_idx)
                else torch.tensor(peak_idx, dtype=torch.long, device=z_t.device)
            )
        elif deterministic:
            mode_idx = torch.argmax(logits, dim=-1)
        else:
            probs = F.softmax(logits, dim=-1)
            mode_idx = D.Categorical(probs=probs).sample()
        if deterministic:
            if z_t.dim() == 1:
                u = mu[mode_idx]
            else:
                idx = mode_idx.unsqueeze(-1).unsqueeze(-1).expand(*mode_idx.shape, 1, mu.shape[-1])
                u = torch.gather(mu, dim=-2, index=idx).squeeze(-2)
        else:
            if z_t.dim() == 1:
                chosen_mu = mu[mode_idx]
                chosen_std = std[mode_idx]
            else:
                idx = mode_idx.unsqueeze(-1).unsqueeze(-1).expand(*mode_idx.shape, 1, mu.shape[-1])
                chosen_mu = torch.gather(mu, dim=-2, index=idx).squeeze(-2)
                chosen_std = torch.gather(std, dim=-2, index=idx).squeeze(-2)
            u = chosen_mu + chosen_std * torch.randn_like(chosen_mu)

        return torch.tanh(u)

    def forward(
        self,
        z_t: torch.Tensor,
        temperature: float = 1.0,
        limb_kinematics: Optional[torch.Tensor] = None,
    ) -> TanhMixtureSameFamily:
        """Returns the TanhMixtureSameFamily distribution for latent state z_t."""
        logits, mu, std = self.get_distribution_params(
            z_t, temperature=temperature, limb_kinematics=limb_kinematics
        )
        return TanhMixtureSameFamily(logits=logits, mu=mu, std=std)

    def _fast_log_prob_u(
        self,
        u: torch.Tensor,
        logits: torch.Tensor,
        mu: torch.Tensor,
        std: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Vectorized GMM log-density in pre-tanh space without Distribution object overhead.

        Args:
            u: (..., K_act, N)
            logits: (..., M)
            mu: (..., M, N)
            std: (..., M, N)
        Returns:
            log_p_u: (..., K_act)
        """
        # u_exp: (..., K_act, 1, N), mu_exp/std_exp: (..., 1, M, N)
        u_exp = u.unsqueeze(-2)
        mu_exp = mu.unsqueeze(-3)
        std_exp = std.unsqueeze(-3)
        log_comp_dim = -0.5 * (
            ((u_exp - mu_exp) / std_exp).pow(2)
            + 2.0 * torch.log(std_exp)
            + math.log(2.0 * math.pi)
        )
        if action_mask is not None:
            if action_mask.dim() == 1:
                mask_exp = action_mask.view(*([1] * (log_comp_dim.dim() - 1)), -1)
            else:
                extra_ones = [1] * (log_comp_dim.dim() - action_mask.dim())
                mask_exp = action_mask.view(
                    *action_mask.shape[:-1], *extra_ones, action_mask.shape[-1]
                )
            log_comp = torch.sum(log_comp_dim * mask_exp, dim=-1)
        else:
            log_comp = torch.sum(log_comp_dim, dim=-1)  # (..., K_act, M)
        log_mix = F.log_softmax(logits, dim=-1).unsqueeze(-2)  # (..., 1, M)
        return torch.logsumexp(log_mix + log_comp, dim=-1)  # (..., K_act)

    def sample_actions_joint_ready(
        self,
        z_t: torch.Tensor,
        k_act: int = 16,
        temperature: float = 1.0,
        action_mask: Optional[torch.Tensor] = None,
        limb_kinematics: Optional[torch.Tensor] = None,
        committed_peak: Optional[int] = None,
        mode_commitment_prob: float = 0.0,
        return_peaks: bool = False,
        deterministic_candidates: bool = False,
        include_peak_means: bool = True,
    ) -> Tuple[torch.Tensor, ...]:
        """Samples K_act candidate actions per limb from the 6 heads (angle, positive torque, stop)."""
        single = z_t.dim() == 1
        if single:
            z_t = z_t.unsqueeze(0)

        bsz = z_t.shape[0]
        device = z_t.device
        dtype = z_t.dtype

        params_targ = self.get_joint_ready_distribution_params(
            z_t, temperature=1.0, limb_kinematics=limb_kinematics
        )
        n_limbs = params_targ.angle_mu.shape[1]
        n_j = params_targ.angle_mu.shape[-1]
        m_a = params_targ.angle_logits.shape[-1]
        m_t = params_targ.torque_logits.shape[-1]

        if self._active_joint_ranges_rad is not None:
            j_ranges = self._active_joint_ranges_rad.to(device=device, dtype=dtype)
            if j_ranges.shape[0] < n_limbs:
                def_r = self._get_default_joint_ranges_rad(n_limbs, n_j, device, dtype)
                def_r[: j_ranges.shape[0]] = j_ranges[:, :n_j]
                j_ranges = def_r
            else:
                j_ranges = j_ranges[:n_limbs, :n_j]
        else:
            j_ranges = self._get_default_joint_ranges_rad(n_limbs, n_j, device, dtype)

        mid_r = 0.5 * (j_ranges[..., 0] + j_ranges[..., 1])
        half_r = torch.clamp(0.5 * (j_ranges[..., 1] - j_ranges[..., 0]), min=1e-6)

        kin_t_local: Optional[torch.Tensor] = None
        if limb_kinematics is not None:
            kin_t_local = (
                limb_kinematics.to(device=device, dtype=dtype)
                if torch.is_tensor(limb_kinematics)
                else torch.as_tensor(limb_kinematics, dtype=dtype, device=device)
            )

        if self._active_current_angles_rad is not None:
            cur_angles = self._active_current_angles_rad.to(device=device, dtype=dtype)
            if cur_angles.dim() == 2:
                cur_angles = cur_angles[:n_limbs, :n_j].unsqueeze(0).unsqueeze(0)
            elif cur_angles.dim() == 3:
                cur_angles = cur_angles[:, :n_limbs, :n_j].unsqueeze(1)
        elif kin_t_local is not None and kin_t_local.shape[-1] >= 19 and n_j <= 2:
            if kin_t_local.dim() == 2:
                rn = torch.clamp(kin_t_local[:n_limbs, 17 : 17 + n_j], -1.0, 1.0)
                cur_angles = (mid_r + rn * half_r).unsqueeze(0).unsqueeze(0)
            else:
                rn = torch.clamp(kin_t_local[:, :n_limbs, 17 : 17 + n_j], -1.0, 1.0)
                cur_angles = (mid_r.unsqueeze(0) + rn * half_r.unsqueeze(0)).unsqueeze(1)
        else:
            cur_angles = mid_r.unsqueeze(0).unsqueeze(0)

        cur_qvels: Optional[torch.Tensor] = None
        if self._active_current_qvels_rad is not None:
            cur_qvels = self._active_current_qvels_rad.to(device=device, dtype=dtype)
            if cur_qvels.dim() == 2:
                cur_qvels = cur_qvels[:n_limbs, :n_j].unsqueeze(0).unsqueeze(0)
            elif cur_qvels.dim() == 3:
                cur_qvels = cur_qvels[:, :n_limbs, :n_j].unsqueeze(1)
        elif kin_t_local is not None and kin_t_local.shape[-1] >= 22 and n_j <= 2:
            if kin_t_local.dim() == 2:
                qvn = torch.clamp(kin_t_local[:n_limbs, 20 : 20 + n_j], -0.999, 0.999)
                cur_qvels = (10.0 * torch.atanh(qvn)).unsqueeze(0).unsqueeze(0)
            else:
                qvn = torch.clamp(kin_t_local[:, :n_limbs, 20 : 20 + n_j], -0.999, 0.999)
                cur_qvels = (10.0 * torch.atanh(qvn)).unsqueeze(1)

        j_ranges_exp = j_ranges.unsqueeze(0).unsqueeze(0)  # (1, 1, n_limbs, n_j, 2)

        # Rank per-limb modes descending so slot 0 is ALWAYS each limb's own joint MAP (#1 angle, #1 torque)
        rank_a = torch.argsort(params_targ.angle_logits, dim=-1, descending=True)  # (B, n_limbs, m_a)
        rank_t = torch.argsort(params_targ.torque_logits, dim=-1, descending=True)  # (B, n_limbs, m_t)

        if deterministic_candidates:
            n_cand = m_t
            c_slots = torch.arange(n_cand, device=device, dtype=torch.long)
            ra_slot = c_slots % max(1, m_a)
            rt_slot = (c_slots // max(1, m_a)) % max(1, m_t)
            ka_det = rank_a[:, :, ra_slot]  # (B, n_limbs, n_cand)
            kt_det = rank_t[:, :, rt_slot]  # (B, n_limbs, n_cand)

            ka_det_exp = ka_det.unsqueeze(-1).expand(bsz, n_limbs, n_cand, n_j)
            kt_det_exp = kt_det.unsqueeze(-1).expand(bsz, n_limbs, n_cand, n_j)
            angle_mu_cand = torch.gather(params_targ.angle_mu, dim=2, index=ka_det_exp).permute(0, 2, 1, 3)
            torque_mu_cand = torch.gather(params_targ.torque_mu, dim=2, index=kt_det_exp).permute(0, 2, 1, 3)
            angle_norm = torch.tanh(angle_mu_cand)
            torque_pos = 0.5 * (torch.tanh(torque_mu_cand) + 1.0)
            stop_flags = (
                (torch.sigmoid(params_targ.stop_logits) > 0.5)
                .to(dtype=dtype)
                .unsqueeze(1)
                .expand(bsz, n_cand, n_limbs, n_j)
            )
            log_pa_det = torch.gather(F.log_softmax(params_targ.angle_logits, dim=-1), dim=2, index=ka_det)
            log_pt_det = torch.gather(F.log_softmax(params_targ.torque_logits, dim=-1), dim=2, index=kt_det)
            prior_weights = F.softmax((log_pa_det + log_pt_det).mean(dim=1), dim=-1)
            comp_indices = kt_det[:, 0, :]
        else:
            params_prop = (
                self.get_joint_ready_distribution_params(
                    z_t, temperature=temperature, limb_kinematics=limb_kinematics
                )
                if (temperature != 1.0 and temperature > 0.0)
                else params_targ
            )
            probs_a = F.softmax(params_prop.angle_logits, dim=-1)  # (B, n_limbs, M_a)
            probs_t = F.softmax(params_prop.torque_logits, dim=-1)  # (B, n_limbs, M_t)

            commit_active = (
                committed_peak is not None
                and float(mode_commitment_prob) > 0.0
                and m_t > 0
            )
            if commit_active:
                c_prob = float(min(max(float(mode_commitment_prob), 0.0), 0.95))
                cp_t = int(committed_peak) % m_t
                cp_a = int(committed_peak) % max(1, m_a)
                oh_t = F.one_hot(torch.tensor(cp_t, device=device, dtype=torch.long), num_classes=m_t).to(dtype=dtype).view(1, 1, m_t)
                oh_a = F.one_hot(torch.tensor(cp_a, device=device, dtype=torch.long), num_classes=m_a).to(dtype=dtype).view(1, 1, m_a)
                probs_t = (1.0 - c_prob) * probs_t + c_prob * oh_t
                probs_a = (1.0 - c_prob) * probs_a + c_prob * oh_a

            # Sample each limb from its per-limb mixture distribution
            ka_flat = torch.multinomial(
                probs_a.reshape(bsz * n_limbs, m_a), num_samples=k_act, replacement=True
            ).view(bsz, n_limbs, k_act)
            kt_flat = torch.multinomial(
                probs_t.reshape(bsz * n_limbs, m_t), num_samples=k_act, replacement=True
            ).view(bsz, n_limbs, k_act)

            if include_peak_means and k_act > m_t:
                c_slots = torch.arange(m_t, device=device, dtype=torch.long)
                anchor_a = rank_a[:, :, c_slots % max(1, m_a)]
                anchor_t = rank_t[:, :, (c_slots // max(1, m_a)) % max(1, m_t)]
                ka_flat = torch.cat([anchor_a, ka_flat[:, :, m_t:]], dim=-1)
                kt_flat = torch.cat([anchor_t, kt_flat[:, :, m_t:]], dim=-1)

            ka_exp = ka_flat.unsqueeze(-1).expand(bsz, n_limbs, k_act, n_j)
            kt_exp = kt_flat.unsqueeze(-1).expand(bsz, n_limbs, k_act, n_j)

            chosen_mu_a = torch.gather(params_prop.angle_mu, dim=2, index=ka_exp).permute(0, 2, 1, 3)
            chosen_std_a = torch.gather(params_prop.angle_std, dim=2, index=ka_exp).permute(0, 2, 1, 3)
            chosen_mu_t = torch.gather(params_prop.torque_mu, dim=2, index=kt_exp).permute(0, 2, 1, 3)
            chosen_std_t = torch.gather(params_prop.torque_std, dim=2, index=kt_exp).permute(0, 2, 1, 3)

            u_a = chosen_mu_a + chosen_std_a * torch.randn_like(chosen_mu_a)
            u_t = chosen_mu_t + chosen_std_t * torch.randn_like(chosen_mu_t)
            if include_peak_means and k_act > m_t:
                targ_mu_a = torch.gather(params_targ.angle_mu, dim=2, index=ka_exp[:, :, :m_t, :]).permute(0, 2, 1, 3)
                targ_mu_t = torch.gather(params_targ.torque_mu, dim=2, index=kt_exp[:, :, :m_t, :]).permute(0, 2, 1, 3)
                u_a[:, :m_t] = targ_mu_a
                u_t[:, :m_t] = targ_mu_t

            angle_norm = torch.tanh(u_a)  # (B, K_act, n_limbs, n_j) in (-1, 1)
            torque_pos = torch.clamp(0.5 * (torch.tanh(u_t) + 1.0), min=1e-6, max=1.0 - 1e-6)  # (B, K_act, n_limbs, n_j) in (0, 1)

            stop_probs = torch.sigmoid(params_prop.stop_logits).unsqueeze(1).expand(
                bsz, k_act, n_limbs, n_j
            )
            stop_flags = torch.bernoulli(stop_probs)
            if include_peak_means and k_act > m_t:
                targ_stop_p = torch.sigmoid(params_targ.stop_logits).unsqueeze(1).expand(bsz, m_t, n_limbs, n_j)
                stop_flags[:, :m_t] = (targ_stop_p > 0.5).to(dtype=dtype)

            # Policy-informed PUCT priors from target vs. proposal pre-squash GMM density
            def _eval_cand_pre_lp(
                p_obj: JointReadyDistributionParams, mix_a_in: torch.Tensor, mix_t_in: torch.Tensor
            ) -> torch.Tensor:
                ua_e = u_a.unsqueeze(-2)  # (B, K, L, 1, J)
                ut_e = u_t.unsqueeze(-2)
                ma_e = p_obj.angle_mu.unsqueeze(1)
                sa_e = p_obj.angle_std.unsqueeze(1)
                mt_e = p_obj.torque_mu.unsqueeze(1)
                st_e = p_obj.torque_std.unsqueeze(1)
                lca = -0.5 * (((ua_e - ma_e) / sa_e).pow(2) + 2.0 * torch.log(sa_e) + math.log(2.0 * math.pi)).sum(dim=-1)
                lct = -0.5 * (((ut_e - mt_e) / st_e).pow(2) + 2.0 * torch.log(st_e) + math.log(2.0 * math.pi)).sum(dim=-1)
                lpa = torch.logsumexp(mix_a_in.unsqueeze(1) + lca, dim=-1)  # (B, K, L)
                lpt = torch.logsumexp(mix_t_in.unsqueeze(1) + lct, dim=-1)
                lps = -F.binary_cross_entropy_with_logits(
                    p_obj.stop_logits.unsqueeze(1).expand_as(stop_flags), stop_flags, reduction="none"
                ).sum(dim=-1)
                per_limb = 0.5 * (lpa + lpt) + 0.25 * lps  # (B, K, L)
                if self._active_limb_resample_mask is not None and self._active_limb_resample_mask.numel() >= n_limbs:
                    rm = self._active_limb_resample_mask.to(device=device, dtype=dtype)[:n_limbs].view(1, 1, n_limbs)
                    denom = rm.sum().clamp_min(1.0)
                    return (per_limb * rm).sum(dim=-1) / denom
                return per_limb.mean(dim=-1)

            log_mix_a_targ = F.log_softmax(params_targ.angle_logits, dim=-1)
            log_mix_t_targ = F.log_softmax(params_targ.torque_logits, dim=-1)
            lp_targ_cand = _eval_cand_pre_lp(params_targ, log_mix_a_targ, log_mix_t_targ)

            if abs(temperature - 1.0) < 1e-6 and not commit_active:
                prior_weights = F.softmax(torch.clamp(0.25 * lp_targ_cand, -10.0, 10.0), dim=-1)
            else:
                log_mix_a_prop = torch.log(probs_a.clamp_min(1e-8))
                log_mix_t_prop = torch.log(probs_t.clamp_min(1e-8))
                lp_prop_cand = _eval_cand_pre_lp(params_prop, log_mix_a_prop, log_mix_t_prop)
                prior_weights = F.softmax(torch.clamp(lp_targ_cand - lp_prop_cand, -15.0, 15.0), dim=-1)

            comp_indices = kt_flat[:, 0, :]  # (B, K_act)

        # Preserve ongoing commands for any limb that has not finished its current angle movement
        if (
            self._active_limb_resample_mask is not None
            and self._active_ongoing_angle_norm is not None
            and self._active_ongoing_torque_pos is not None
            and self._active_ongoing_stop_flags is not None
        ):
            res_mask = self._active_limb_resample_mask.to(device=device, dtype=torch.bool)
            if res_mask.numel() >= n_limbs and not bool(res_mask[:n_limbs].all()):
                keep_mask = (~res_mask[:n_limbs]).view(1, 1, n_limbs, 1)
                ong_a = self._active_ongoing_angle_norm.to(device=device, dtype=dtype)[:n_limbs, :n_j].view(1, 1, n_limbs, n_j)
                ong_t = self._active_ongoing_torque_pos.to(device=device, dtype=dtype)[:n_limbs, :n_j].view(1, 1, n_limbs, n_j)
                ong_s = self._active_ongoing_stop_flags.to(device=device, dtype=dtype)[:n_limbs, :n_j].view(1, 1, n_limbs, n_j)
                angle_norm = torch.where(keep_mask, ong_a.expand_as(angle_norm), angle_norm)
                torque_pos = torch.where(keep_mask, ong_t.expand_as(torque_pos), torque_pos)
                stop_flags = torch.where(keep_mask, ong_s.expand_as(stop_flags), stop_flags)

        hinge_ready = None
        if self._active_hinge_ready_mask is not None:
            hinge_ready = (
                self._active_hinge_ready_mask.to(device=device, dtype=dtype)[:n_limbs, :n_j]
                .unsqueeze(0)
                .unsqueeze(0)
            )
            if self._active_limb_resample_mask is not None:
                res_m = self._active_limb_resample_mask.to(device=device, dtype=torch.bool)[:n_limbs].view(1, 1, n_limbs, 1)
                hinge_ready = torch.where(res_m, torch.zeros_like(hinge_ready), hinge_ready)

        motor_torques = MorphologicalLimbHead.compute_motor_torques(
            angle_norm=angle_norm,
            torque_pos=torque_pos,
            stop_flags=stop_flags,
            current_angles_rad=cur_angles,
            joint_ranges_rad=j_ranges_exp,
            hinge_ready_mask=hinge_ready,
            current_qvels_rad=cur_qvels,
            servo_kp_rad=math.radians(self.servo_kp_deg),
            servo_kd=self.servo_kd,
        )  # (B, K_cand, n_limbs, n_j)

        n_cand_out = motor_torques.shape[1]
        sampled = motor_torques.reshape(bsz, n_cand_out, n_limbs * n_j)
        if sampled.shape[-1] < self.action_dim:
            pad = torch.zeros(
                bsz, n_cand_out, self.action_dim - sampled.shape[-1], device=device, dtype=dtype
            )
            sampled = torch.cat([sampled, pad], dim=-1)
        elif sampled.shape[-1] > self.action_dim:
            sampled = sampled[..., : self.action_dim]

        if action_mask is not None:
            mask_b = (
                action_mask.unsqueeze(1)
                if action_mask.dim() == sampled.dim() - 1
                else action_mask
            )
            sampled = sampled * mask_b

        peaks_out = comp_indices.squeeze(0) if single else comp_indices
        self.last_sampled_peaks = peaks_out.detach()
        if single:
            self.last_sampled_joint_commands = (
                angle_norm.squeeze(0).detach(),
                torque_pos.squeeze(0).detach(),
                stop_flags.squeeze(0).detach(),
            )
            if return_peaks:
                return sampled.squeeze(0), prior_weights.squeeze(0), peaks_out
            return sampled.squeeze(0), prior_weights.squeeze(0)

        self.last_sampled_joint_commands = (
            angle_norm.detach(),
            torque_pos.detach(),
            stop_flags.detach(),
        )
        if return_peaks:
            return sampled, prior_weights, peaks_out
        return sampled, prior_weights

    def sample_actions(
        self,
        z_t: torch.Tensor,
        k_act: int = 16,
        temperature: float = 1.0,
        action_mask: Optional[torch.Tensor] = None,
        limb_kinematics: Optional[torch.Tensor] = None,
        committed_peak: Optional[int] = None,
        mode_commitment_prob: float = 0.0,
        return_peaks: bool = False,
        deterministic_candidates: bool = False,
        include_peak_means: bool = True,
    ) -> Tuple[torch.Tensor, ...]:
        """Samples K_act actions from beta(. | z_t) and returns (actions, prior_weights[, peak_indices]).

        When `deterministic_candidates=True`, returns the exact noise-free GMM mode centers
        `tanh(mu_targ)` with priors `softmax(logits_targ)` (eliminating sampling chatter in eval).
        When `deterministic_candidates=False` and `include_peak_means=True` with `k_act > num_peaks`,
        anchors the first `num_peaks` candidate slots to `tanh(mu_targ)` alongside stochastic samples.
        """
        if self.joint_ready_mode and self.marginal_control_mode and self.use_morphological_limbs:
            return self.sample_actions_marginal_control(
                z_t=z_t,
                k_act=k_act,
                temperature=temperature,
                action_mask=action_mask,
                limb_kinematics=limb_kinematics,
                committed_peak=committed_peak,
                mode_commitment_prob=mode_commitment_prob,
                return_peaks=return_peaks,
                deterministic_candidates=deterministic_candidates,
                include_peak_means=include_peak_means,
            )
        if self.joint_ready_mode and self.use_morphological_limbs:
            return self.sample_actions_joint_ready(
                z_t=z_t,
                k_act=k_act,
                temperature=temperature,
                action_mask=action_mask,
                limb_kinematics=limb_kinematics,
                committed_peak=committed_peak,
                mode_commitment_prob=mode_commitment_prob,
                return_peaks=return_peaks,
                deterministic_candidates=deterministic_candidates,
                include_peak_means=include_peak_means,
            )

        single = z_t.dim() == 1
        if single:
            z_t = z_t.unsqueeze(0)

        bsz = z_t.shape[0]
        logits_targ, mu_targ, std_targ = self.get_distribution_params(
            z_t, temperature=1.0, limb_kinematics=limb_kinematics
        )

        if deterministic_candidates:
            sampled = torch.tanh(mu_targ)
            if action_mask is not None:
                mask_b = (
                    action_mask.unsqueeze(1)
                    if action_mask.dim() == sampled.dim() - 1
                    else action_mask
                )
                sampled = sampled * mask_b
            prior_weights = F.softmax(logits_targ, dim=-1)
            comp_indices = (
                torch.arange(self.num_peaks, device=z_t.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, self.num_peaks)
            )
            peaks_out = comp_indices.squeeze(0) if single else comp_indices
            self.last_sampled_peaks = peaks_out.detach()
            if single:
                if return_peaks:
                    return sampled.squeeze(0), prior_weights.squeeze(0), peaks_out
                return sampled.squeeze(0), prior_weights.squeeze(0)
            if return_peaks:
                return sampled, prior_weights, peaks_out
            return sampled, prior_weights

        if temperature != 1.0 and temperature > 0.0:
            logits_prop = logits_targ / temperature
            std_prop = torch.clamp(
                std_targ * math.sqrt(temperature),
                min=math.exp(self.log_std_bounds[0]),
                max=math.exp(self.log_std_bounds[1]) * 2.0,
            )
            mu_prop = mu_targ
        else:
            logits_prop = logits_targ
            mu_prop = mu_targ
            std_prop = std_targ

        probs = F.softmax(logits_prop, dim=-1)  # (B, M)
        commit_active = (
            committed_peak is not None
            and float(mode_commitment_prob) > 0.0
            and 0 <= int(committed_peak) < self.num_peaks
        )
        if commit_active:
            c_prob = float(min(max(float(mode_commitment_prob), 0.0), 0.95))
            one_hot = (
                F.one_hot(
                    torch.tensor(int(committed_peak), device=probs.device, dtype=torch.long),
                    num_classes=self.num_peaks,
                )
                .to(dtype=probs.dtype)
                .unsqueeze(0)
            )
            probs_prop = (1.0 - c_prob) * probs + c_prob * one_hot
            probs_targ_eff = (1.0 - c_prob) * F.softmax(logits_targ, dim=-1) + c_prob * one_hot
            logits_prop_eff = torch.log(probs_prop.clamp_min(1e-8))
            logits_targ_eff = torch.log(probs_targ_eff.clamp_min(1e-8))
        else:
            probs_prop = probs
            logits_prop_eff = logits_prop
            logits_targ_eff = logits_targ

        anchor_modes = include_peak_means and k_act > self.num_peaks
        if anchor_modes:
            n_rand = k_act - self.num_peaks
            rand_indices = torch.multinomial(probs_prop, num_samples=n_rand, replacement=True)
            anchor_indices = (
                torch.arange(self.num_peaks, device=z_t.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, self.num_peaks)
            )
            comp_indices = torch.cat([anchor_indices, rand_indices], dim=-1)
            rand_exp = rand_indices.unsqueeze(-1).expand(bsz, n_rand, self.action_dim)
            rand_mu = torch.gather(mu_prop, dim=1, index=rand_exp)
            rand_std = torch.gather(std_prop, dim=1, index=rand_exp)
            u_rand = rand_mu + rand_std * torch.randn_like(rand_mu)
            u = torch.cat([mu_targ, u_rand], dim=1)
        else:
            comp_indices = torch.multinomial(probs_prop, num_samples=k_act, replacement=True)
            idx_exp = comp_indices.unsqueeze(-1).expand(bsz, k_act, self.action_dim)
            chosen_mu = torch.gather(mu_prop, dim=1, index=idx_exp)  # (B, K_act, N)
            chosen_std = torch.gather(std_prop, dim=1, index=idx_exp)  # (B, K_act, N)
            u = chosen_mu + chosen_std * torch.randn_like(chosen_mu)

        sampled = torch.tanh(u)
        if action_mask is not None:
            mask_b = (
                action_mask.unsqueeze(1)
                if action_mask.dim() == sampled.dim() - 1
                else action_mask
            )
            sampled = sampled * mask_b

        if abs(temperature - 1.0) < 1e-6:
            prior_weights = torch.full(
                (bsz, k_act),
                1.0 / float(k_act),
                device=z_t.device,
                dtype=z_t.dtype,
            )
        else:
            log_pi_u = self._fast_log_prob_u(
                u, logits_targ_eff, mu_targ, std_targ, action_mask=action_mask
            )
            log_beta_u = self._fast_log_prob_u(
                u, logits_prop_eff, mu_prop, std_prop, action_mask=action_mask
            )
            # Note: tanh Jacobian cancels out identically in the importance ratio pi(a)/beta(a)!
            log_ratio = torch.clamp(log_pi_u - log_beta_u, min=-20.0, max=20.0)
            prior_weights = F.softmax(log_ratio, dim=-1)

        peaks_out = comp_indices.squeeze(0) if single else comp_indices
        self.last_sampled_peaks = peaks_out.detach()

        if single:
            if return_peaks:
                return sampled.squeeze(0), prior_weights.squeeze(0), peaks_out
            return sampled.squeeze(0), prior_weights.squeeze(0)
        if return_peaks:
            return sampled, prior_weights, peaks_out
        return sampled, prior_weights

    def log_prob(
        self,
        z_t: torch.Tensor,
        actions: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        limb_kinematics: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluates exact log_prob(actions | z_t) supporting both (B, N) and (B, K_act, N)."""
        dist = self.forward(z_t, temperature=temperature, limb_kinematics=limb_kinematics)
        if actions.dim() == z_t.dim() + 1:
            # actions is (B, K_act, N), dist batch is (B,)
            a_trans = actions.transpose(0, 1)  # (K_act, B, N)
            lp = dist.log_prob(a_trans, action_mask=action_mask)  # (K_act, B)
            return lp.transpose(0, 1)  # (B, K_act)
        return dist.log_prob(actions, action_mask=action_mask)

    def _log_prob_pre_tanh_from_params(
        self,
        z_t_dim: int,
        actions: torch.Tensor,
        logits: torch.Tensor,
        mu: torch.Tensor,
        std: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        a_clamped = torch.clamp(actions, -1.0 + 1e-5, 1.0 - 1e-5)
        u = torch.atanh(a_clamped)
        if actions.dim() == z_t_dim:
            u = u.unsqueeze(-2)
            return self._fast_log_prob_u(u, logits, mu, std, action_mask=action_mask).squeeze(-1)
        return self._fast_log_prob_u(u, logits, mu, std, action_mask=action_mask)

    def log_prob_pre_tanh(
        self,
        z_t: torch.Tensor,
        actions: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        limb_kinematics: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluates pre-tanh GMM log_prob(atanh(actions) | z_t), omitting the constant tanh Jacobian."""
        logits, mu, std = self.get_distribution_params(
            z_t, temperature=temperature, limb_kinematics=limb_kinematics
        )
        return self._log_prob_pre_tanh_from_params(
            z_t.dim(), actions, logits, mu, std, action_mask=action_mask
        )

    def _compute_entropy_stats(
        self,
        logits: torch.Tensor,
        std: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        per_limb_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes (total_entropy, peak_entropy, mean_std) from GMM distribution parameters.

        Includes both global composite mixture-weight entropy and per-limb categorical peak
        entropy (when MorphologicalLimbHead is active) so neither the global head nor
        individual limb decoders collapse to a single mode early on.
        """
        peak_probs = F.softmax(logits, dim=-1)
        peak_log_probs = F.log_softmax(logits, dim=-1)
        global_peak_entropy = -(peak_probs * peak_log_probs).sum(dim=-1)

        eff_limb_logits = (
            per_limb_logits if per_limb_logits is not None else self._last_per_limb_logits
        )
        if eff_limb_logits is not None and eff_limb_logits.shape[:-1] == logits.shape:
            limb_probs = F.softmax(eff_limb_logits, dim=-2)
            limb_log_probs = F.log_softmax(eff_limb_logits, dim=-2)
            limb_peak_entropy = -(limb_probs * limb_log_probs).sum(dim=-2).mean(dim=-1)
            peak_entropy = 0.5 * (global_peak_entropy + limb_peak_entropy)
        else:
            peak_entropy = global_peak_entropy

        comp_gauss_ent = 0.5 * math.log(2.0 * math.pi * math.e) + torch.log(std)
        if action_mask is not None:
            if action_mask.dim() == 1:
                mask = action_mask.view(*([1] * (std.dim() - 1)), -1)
            else:
                extra_ones = [1] * (std.dim() - action_mask.dim())
                mask = action_mask.view(
                    *action_mask.shape[:-1], *extra_ones, action_mask.shape[-1]
                )
            denom = mask.sum(dim=-1).squeeze(-1).clamp_min(1.0)
            gauss_entropy = (peak_probs.unsqueeze(-1) * comp_gauss_ent * mask).sum(dim=(-2, -1)) / denom
            mean_std = (peak_probs.unsqueeze(-1) * std * mask).sum(dim=(-2, -1)) / denom
        else:
            gauss_entropy = (peak_probs.unsqueeze(-1) * comp_gauss_ent).sum(dim=-2).mean(dim=-1)
            mean_std = (peak_probs.unsqueeze(-1) * std).sum(dim=-2).mean(dim=-1)

        return peak_entropy + gauss_entropy, peak_entropy, mean_std

    def _compute_log_prob_and_entropy_joint_ready(
        self,
        z_t: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        limb_kinematics: Optional[torch.Tensor] = None,
        return_mu: bool = False,
        joint_commands: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Evaluates per-limb 6-head (2-peak angle, 4-peak positive torque, boolean stop) log_prob and entropy.

        When `joint_commands` of shape (B, K_act, n_limbs_cmd, n_j_cmd, 3) is supplied,
        evaluates exact GMM/Bernoulli log-likelihoods on the true (cmd_angle_norm, cmd_torque_pos, cmd_stop)
        joint commands rather than reconstructing targets from signed motor torques.
        """
        params = self.get_joint_ready_distribution_params(
            z_t, temperature=temperature, limb_kinematics=limb_kinematics
        )
        bsz = z_t.shape[0]
        n_limbs = params.angle_mu.shape[1]
        n_j = params.angle_mu.shape[-1]
        m_a = params.angle_logits.shape[-1]
        m_t = params.torque_logits.shape[-1]
        total_j = n_limbs * n_j

        # Prepare per-limb joint mask of shape (B, 1, n_limbs, n_j)
        mask_limbs: Optional[torch.Tensor] = None
        if action_mask is not None:
            m_in = action_mask.unsqueeze(0) if action_mask.dim() == 1 else action_mask
            if m_in.shape[-1] < total_j:
                m_pad = torch.zeros(
                    m_in.shape[0], total_j - m_in.shape[-1], device=z_t.device, dtype=z_t.dtype
                )
                m_in = torch.cat([m_in, m_pad], dim=-1)
            else:
                m_in = m_in[..., :total_j]
            mask_limbs = m_in.view(-1, 1, n_limbs, n_j)

        # Entropy statistics across per-limb angle GMM (2 peaks), torque GMM (4 peaks), and stop Bernoulli
        p_a = F.softmax(params.angle_logits, dim=-1)
        log_p_a = F.log_softmax(params.angle_logits, dim=-1)
        ent_peak_a = -(p_a * log_p_a).sum(dim=-1)  # (B, n_limbs)

        p_t = F.softmax(params.torque_logits, dim=-1)
        log_p_t = F.log_softmax(params.torque_logits, dim=-1)
        ent_peak_t = -(p_t * log_p_t).sum(dim=-1)  # (B, n_limbs)

        p_s = torch.sigmoid(params.stop_logits).clamp(1e-6, 1.0 - 1e-6)
        ent_stop = -(p_s * torch.log(p_s) + (1.0 - p_s) * torch.log(1.0 - p_s))  # (B, n_limbs, n_j)

        std_a_mix = (p_a.unsqueeze(-1) * params.angle_std).sum(dim=-2)  # (B, n_limbs, n_j)
        std_t_mix = (p_t.unsqueeze(-1) * params.torque_std).sum(dim=-2)  # (B, n_limbs, n_j)
        std_joint = 0.5 * (std_a_mix + std_t_mix)
        gauss_ent_joint = 0.5 * math.log(2.0 * math.pi * math.e) + torch.log(
            std_joint.clamp_min(1e-6)
        )

        if mask_limbs is not None:
            m_sq = mask_limbs.squeeze(1)  # (B_or_1, n_limbs, n_j)
            denom_j = m_sq.sum(dim=(-2, -1)).clamp_min(1.0)
            limb_valid = (m_sq.sum(dim=-1) > 0).to(dtype=z_t.dtype)
            denom_l = limb_valid.sum(dim=-1).clamp_min(1.0)
            peak_ent_t_mean = (ent_peak_t * limb_valid).sum(dim=-1) / denom_l
            peak_ent_a_mean = (ent_peak_a * limb_valid).sum(dim=-1) / denom_l
            mean_std = (std_joint * m_sq).sum(dim=(-2, -1)) / denom_j
            gauss_ent = (gauss_ent_joint * m_sq).sum(dim=(-2, -1)) / denom_j
            stop_ent_mean = (ent_stop * m_sq).sum(dim=(-2, -1)) / denom_j
        else:
            peak_ent_t_mean = ent_peak_t.mean(dim=-1)
            peak_ent_a_mean = ent_peak_a.mean(dim=-1)
            mean_std = std_joint.mean(dim=(-2, -1))
            gauss_ent = gauss_ent_joint.mean(dim=(-2, -1))
            stop_ent_mean = ent_stop.mean(dim=(-2, -1))

        # Scale angle peak entropy to [0, log(M_t)] scale so peak_entropy_floor_ratio aligns cleanly
        scale_a_to_t = math.log(max(2, m_t)) / max(math.log(max(2, m_a)), 1e-6)
        peak_ent = 0.5 * (peak_ent_t_mean + peak_ent_a_mean * scale_a_to_t)
        total_ent = peak_ent + gauss_ent + 0.25 * stop_ent_mean

        if actions is None and joint_commands is None:
            return total_ent, peak_ent, mean_std

        if joint_commands is not None:
            jc = joint_commands.to(device=z_t.device, dtype=z_t.dtype)
            squeeze_k = jc.dim() == 4
            if squeeze_k:
                jc = jc.unsqueeze(1)
            k_cand = jc.shape[1]
            if jc.shape[2] < n_limbs:
                pad_l = torch.zeros(
                    bsz, k_cand, n_limbs - jc.shape[2], jc.shape[3], 3,
                    device=z_t.device, dtype=z_t.dtype,
                )
                pad_l[..., 1] = 0.5
                jc = torch.cat([jc, pad_l], dim=2)
            else:
                jc = jc[:, :, :n_limbs]
            if jc.shape[3] < n_j:
                pad_j = torch.zeros(
                    bsz, k_cand, n_limbs, n_j - jc.shape[3], 3,
                    device=z_t.device, dtype=z_t.dtype,
                )
                pad_j[..., 1] = 0.5
                jc = torch.cat([jc, pad_j], dim=3)
            else:
                jc = jc[:, :, :, :n_j]

            target_angle_norm = jc[..., 0]
            target_torque_pos = jc[..., 1]
            is_stop = torch.clamp(jc[..., 2], 0.0, 1.0)
            active_cmd_weight = 1.0 - 0.85 * is_stop
        else:
            assert actions is not None
            squeeze_k = actions.dim() == z_t.dim()
            act_k = actions.unsqueeze(1) if squeeze_k else actions
            if act_k.shape[-1] < total_j:
                a_pad = torch.zeros(
                    *act_k.shape[:-1], total_j - act_k.shape[-1], device=z_t.device, dtype=z_t.dtype
                )
                act_k_use = torch.cat([act_k, a_pad], dim=-1)
            else:
                act_k_use = act_k[..., :total_j]
            a_limbs = act_k_use.view(bsz, -1, n_limbs, n_j)
            target_angle_norm = a_limbs
            target_torque_pos = a_limbs.abs().clamp_min(0.05)
            is_stop = (a_limbs.abs() < 1e-4).to(dtype=z_t.dtype)
            active_cmd_weight = torch.ones_like(is_stop)

        # 1) Stop boolean log-prob
        stop_logits_exp = params.stop_logits.unsqueeze(1).expand_as(is_stop)
        lp_stop_j = -F.binary_cross_entropy_with_logits(
            stop_logits_exp, is_stop, reduction="none"
        )
        if mask_limbs is not None:
            lp_stop_j = lp_stop_j * mask_limbs
        lp_stop_limb = lp_stop_j.sum(dim=-1)  # (B, K_act, n_limbs)

        eff_joint_mask = (
            (mask_limbs * active_cmd_weight).unsqueeze(-2)
            if mask_limbs is not None
            else active_cmd_weight.unsqueeze(-2)
        )

        # 2) Positive torque 4-peak GMM log-prob per limb (combining hip & knee)
        tau_pos = torch.clamp(target_torque_pos, 1e-4, 1.0 - 1e-4)
        u_t = torch.atanh(torch.clamp(2.0 * tau_pos - 1.0, -1.0 + 1e-5, 1.0 - 1e-5))
        u_t_exp = u_t.unsqueeze(-2)  # (B, K_act, n_limbs, 1, n_j)
        mu_t_exp = params.torque_mu.unsqueeze(1)  # (B, 1, n_limbs, M_t, n_j)
        std_t_exp = params.torque_std.unsqueeze(1)  # (B, 1, n_limbs, M_t, n_j)
        log_comp_t_j = -0.5 * (
            ((u_t_exp - mu_t_exp) / std_t_exp).pow(2)
            + 2.0 * torch.log(std_t_exp)
            + math.log(2.0 * math.pi)
        )
        log_comp_t = (log_comp_t_j * eff_joint_mask).sum(dim=-1)  # (B, K_act, n_limbs, M_t)
        log_mix_t = F.log_softmax(params.torque_logits, dim=-1).unsqueeze(1)
        lp_torque_limb = torch.logsumexp(log_mix_t + log_comp_t, dim=-1)  # (B, K_act, n_limbs)

        # 3) Target angle 2-peak GMM log-prob per limb (combining hip & knee)
        u_a = torch.atanh(torch.clamp(target_angle_norm, -1.0 + 1e-5, 1.0 - 1e-5))
        u_a_exp = u_a.unsqueeze(-2)  # (B, K_act, n_limbs, 1, n_j)
        mu_a_exp = params.angle_mu.unsqueeze(1)  # (B, 1, n_limbs, M_a, n_j)
        std_a_exp = params.angle_std.unsqueeze(1)  # (B, 1, n_limbs, M_a, n_j)
        log_comp_a_j = -0.5 * (
            ((u_a_exp - mu_a_exp) / std_a_exp).pow(2)
            + 2.0 * torch.log(std_a_exp)
            + math.log(2.0 * math.pi)
        )
        log_comp_a = (log_comp_a_j * eff_joint_mask).sum(dim=-1)  # (B, K_act, n_limbs, M_a)
        log_mix_a = F.log_softmax(params.angle_logits, dim=-1).unsqueeze(1)
        lp_angle_limb = torch.logsumexp(log_mix_a + log_comp_a, dim=-1)  # (B, K_act, n_limbs)

        lp = (0.5 * (lp_angle_limb + lp_torque_limb) + 0.25 * lp_stop_limb).sum(dim=-1)
        if squeeze_k:
            lp = lp.squeeze(1)

        if not return_mu:
            return lp, total_ent, peak_ent, mean_std

        # Assemble combined (B, M_t, action_dim) peak means for pairwise separation regularization
        a_idx = torch.arange(m_t, device=z_t.device, dtype=torch.long) % m_a
        angle_mu_exp = params.angle_mu[:, :, a_idx, :]  # (B, n_limbs, M_t, n_j)
        combined_mu = 0.5 * (params.torque_mu + angle_mu_exp)
        mu_flat = combined_mu.permute(0, 2, 1, 3).reshape(bsz, m_t, total_j)
        if mu_flat.shape[-1] < self.action_dim:
            pad = torch.zeros(
                bsz, m_t, self.action_dim - mu_flat.shape[-1], device=z_t.device, dtype=z_t.dtype
            )
            mu_flat = torch.cat([mu_flat, pad], dim=-1)
        elif mu_flat.shape[-1] > self.action_dim:
            mu_flat = mu_flat[..., : self.action_dim]
        return lp, total_ent, peak_ent, mean_std, mu_flat

    def compute_log_prob_pre_tanh_and_entropy(
        self,
        z_t: torch.Tensor,
        actions: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        limb_kinematics: Optional[torch.Tensor] = None,
        return_mu: bool = False,
        joint_commands: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Evaluates pre-tanh GMM log_prob together with entropy stats in a single actor forward pass."""
        self._last_marginal_reg = None
        if self.joint_ready_mode and self.marginal_control_mode and self.use_morphological_limbs:
            return self._compute_log_prob_and_entropy_marginal_control(
                z_t=z_t,
                actions=actions,
                action_mask=action_mask,
                temperature=temperature,
                limb_kinematics=limb_kinematics,
                return_mu=return_mu,
                joint_commands=joint_commands,
            )
        if self.joint_ready_mode and self.use_morphological_limbs:
            return self._compute_log_prob_and_entropy_joint_ready(
                z_t=z_t,
                actions=actions,
                action_mask=action_mask,
                temperature=temperature,
                limb_kinematics=limb_kinematics,
                return_mu=return_mu,
                joint_commands=joint_commands,
            )
        logits, mu, std = self.get_distribution_params(
            z_t, temperature=temperature, limb_kinematics=limb_kinematics
        )
        lp = self._log_prob_pre_tanh_from_params(
            z_t.dim(), actions, logits, mu, std, action_mask=action_mask
        )
        total_ent, peak_ent, mean_std = self._compute_entropy_stats(
            logits, std, action_mask=action_mask
        )
        if return_mu:
            return lp, total_ent, peak_ent, mean_std, mu
        return lp, total_ent, peak_ent, mean_std

    def entropy_proxy(
        self,
        z_t: torch.Tensor,
        limb_kinematics: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable entropy proxy combining peak mixture entropy and per-joint Gaussian entropy.

        Returns:
            total_entropy: (B,) peak_entropy + mean_per_joint_gaussian_entropy
            peak_entropy: (B,) Categorical entropy over GMM peaks
            mean_std: (B,) mixture-weighted mean action std across active joints
        """
        if self.joint_ready_mode and self.marginal_control_mode and self.use_morphological_limbs:
            return self._compute_log_prob_and_entropy_marginal_control(
                z_t=z_t,
                actions=None,
                action_mask=action_mask,
                temperature=1.0,
                limb_kinematics=limb_kinematics,
                return_mu=False,
            )
        if self.joint_ready_mode and self.use_morphological_limbs:
            return self._compute_log_prob_and_entropy_joint_ready(
                z_t=z_t,
                actions=None,
                action_mask=action_mask,
                temperature=1.0,
                limb_kinematics=limb_kinematics,
                return_mu=False,
            )
        logits, _, std = self.get_distribution_params(
            z_t, temperature=1.0, limb_kinematics=limb_kinematics
        )
        return self._compute_entropy_stats(logits, std, action_mask=action_mask)


def symlog_transform(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Invertible symmetric logarithmic scaling h(x) = sign(x)(sqrt(|x|+1) - 1 + eps*x)."""
    return torch.sign(x) * (torch.sqrt(torch.abs(x) + 1.0) - 1.0 + eps * torch.abs(x))


def symexp_inverse(y: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Exact inverse of symlog_transform h^{-1}(y)."""
    abs_y = torch.abs(y)
    inner = (torch.sqrt(1.0 + 4.0 * eps * (abs_y + 1.0 + eps)) - 1.0) / (2.0 * eps)
    return torch.sign(y) * (inner.pow(2) - 1.0)


class SupportCriticHead(nn.Module):
    """Critic Head operating directly on z_t via Categorical Support (601 bins) or Linear."""

    def __init__(
        self,
        latent_dim: int = 256,
        use_categorical: bool = True,
        support_min: int = -300,
        support_max: int = 300,
        num_bins: int = 601,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.use_categorical = use_categorical
        self.support_min = float(support_min)
        self.support_max = float(support_max)
        self.num_bins = num_bins

        if use_categorical:
            self.value_net = nn.Linear(latent_dim, num_bins)
            support = torch.linspace(self.support_min, self.support_max, num_bins)
            self.register_buffer("support", support)
        else:
            self.value_net = nn.Linear(latent_dim, 1)

    def forward_logits(self, z_t: torch.Tensor) -> torch.Tensor:
        """Returns raw logits of shape (..., num_bins) or scalar (..., 1)."""
        return self.value_net(z_t)

    def forward(self, z_t: torch.Tensor) -> torch.Tensor:
        """Computes scalar state value estimation v_t in R^(... x 1)."""
        out = self.value_net(z_t)
        if not self.use_categorical:
            return out
        probs = F.softmax(out, dim=-1)
        expected_scaled = torch.sum(probs * self.support, dim=-1, keepdim=True)
        return symexp_inverse(expected_scaled)

    def scalar_to_two_hot(self, target_scalars: torch.Tensor) -> torch.Tensor:
        """Projects scalar targets into two-hot categorical distributions over the support."""
        target = target_scalars.squeeze(-1) if target_scalars.dim() > 1 else target_scalars
        scaled = symlog_transform(target)
        scaled = torch.clamp(scaled, min=self.support_min, max=self.support_max)

        bin_width = (self.support_max - self.support_min) / float(self.num_bins - 1)
        pos = (scaled - self.support_min) / bin_width
        low_idx = torch.floor(pos).long().clamp(0, self.num_bins - 1)
        high_idx = (low_idx + 1).clamp(0, self.num_bins - 1)
        upper_weight = (pos - low_idx.float()).clamp(0.0, 1.0)
        lower_weight = 1.0 - upper_weight

        two_hot = torch.zeros(
            *target.shape, self.num_bins, device=target.device, dtype=target.dtype
        )
        two_hot.scatter_add_(-1, low_idx.unsqueeze(-1), lower_weight.unsqueeze(-1))
        two_hot.scatter_add_(-1, high_idx.unsqueeze(-1), upper_weight.unsqueeze(-1))
        return two_hot

    def compute_loss_per_sample(
        self, z_t: torch.Tensor, target_values: torch.Tensor
    ) -> torch.Tensor:
        """Computes per-sample categorical cross-entropy or squared-error loss."""
        if not self.use_categorical:
            pred = self.forward(z_t).view_as(target_values)
            return (pred - target_values).pow(2)

        logits = self.forward_logits(z_t)
        target_dist = self.scalar_to_two_hot(target_values)
        log_probs = F.log_softmax(logits, dim=-1)
        return -torch.sum(target_dist * log_probs, dim=-1)

    def compute_loss(self, z_t: torch.Tensor, target_values: torch.Tensor) -> torch.Tensor:
        """Computes categorical cross-entropy or MSE loss against target_values."""
        return self.compute_loss_per_sample(z_t, target_values).mean()

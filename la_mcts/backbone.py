"""Sub-State Tokenizer and Self-Attention Backbone for Latent-Action MCTS."""

from __future__ import annotations

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

LIMB_GEOM_DIM: int = 43


def encode_limb_kinematics(kinematics: torch.Tensor) -> torch.Tensor:
    """Projects (..., 27) current-geometry & dynamic limb kinematics (or legacy 5D/8D/11D/19D/20D)
    into a (..., 43) harmonic representation.
    """
    d_in = int(kinematics.shape[-1])
    x = kinematics[..., 0:1]
    y = kinematics[..., 1:2]
    z = kinematics[..., 2:3]
    a3 = kinematics[..., 3:4]
    a4 = kinematics[..., 4:5]

    # In >=19D current-geometry mode, all 8 angles (indices 3..10) are in [-1, 1] scaled by pi.
    # In legacy <=11D mode, index 3 (yaw) was in [0, 1] scaled by 2*pi.
    rad3 = (math.pi * a3) if d_in >= 19 else (2.0 * math.pi * a3)
    rad4 = math.pi * a4

    if d_in >= 8:
        a5 = kinematics[..., 5:6]
        a6 = kinematics[..., 6:7]
        a7 = kinematics[..., 7:8]
    else:
        a5 = torch.zeros_like(x)
        a6 = torch.zeros_like(x)
        a7 = torch.zeros_like(x)

    if d_in >= 11:
        a8 = kinematics[..., 8:9]
        a9 = kinematics[..., 9:10]
        a10 = kinematics[..., 10:11]
    else:
        a8 = torch.zeros_like(x)
        a9 = torch.zeros_like(x)
        a10 = torch.zeros_like(x)

    if d_in >= 27:
        tail_16d = kinematics[..., 11:27]
    elif d_in > 11:
        pad_w = 27 - d_in
        tail_16d = torch.cat(
            [
                kinematics[..., 11:d_in],
                torch.zeros(
                    *kinematics.shape[:-1],
                    pad_w,
                    dtype=kinematics.dtype,
                    device=kinematics.device,
                ),
            ],
            dim=-1,
        )
    else:
        tail_16d = torch.zeros(
            *kinematics.shape[:-1],
            16,
            dtype=kinematics.dtype,
            device=kinematics.device,
        )

    rad5 = math.pi * a5
    rad6 = math.pi * a6
    rad7 = math.pi * a7
    rad8 = math.pi * a8
    rad9 = math.pi * a9
    rad10 = math.pi * a10

    return torch.cat(
        [
            x, y, z,
            a3, torch.cos(rad3), torch.sin(rad3),
            a4, torch.cos(rad4), torch.sin(rad4),
            a5, torch.cos(rad5), torch.sin(rad5),
            a6, torch.cos(rad6), torch.sin(rad6),
            a7, torch.cos(rad7), torch.sin(rad7),
            a8, torch.cos(rad8), torch.sin(rad8),
            a9, torch.cos(rad9), torch.sin(rad9),
            a10, torch.cos(rad10), torch.sin(rad10),
            tail_16d,
        ],
        dim=-1,
    )


def min_max_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Smooth differentiable normalization mapping activations strictly into (0, 1)^d.

    Uses sigmoid(LayerNorm(x)) to avoid argmin/argmax gradient discontinuities and
    single-coordinate outlier sensitivity while preserving bounded [0, 1]^d latents.
    """
    normed = F.layer_norm(x, (x.shape[-1],), eps=eps)
    return torch.sigmoid(normed)


def combine_cumulative_rep(
    cur_rep: torch.Tensor,
    prev_cum_rep: Optional[torch.Tensor],
    alpha: float = 0.4,
    assume_nonzero: bool = False,
) -> torch.Tensor:
    """Combines cur_rep and prev_cum_rep via convex EMA: (1 - alpha) * cur_rep + alpha * prev_cum_rep.

    Preserves [0, 1]^d bounds and makes any vector an exact fixed point of blending with itself.
    """
    if prev_cum_rep is None or alpha <= 0.0:
        return cur_rep
    a = min(1.0, max(0.0, float(alpha)))
    combined = (1.0 - a) * cur_rep + a * prev_cum_rep
    if assume_nonzero:
        return combined
    has_prev = prev_cum_rep.abs().sum(dim=-1, keepdim=True) > 0
    return torch.where(has_prev, combined, cur_rep)


class SubStateTokenizer(nn.Module):
    """Tokenizes continuous observations into K_tok feature tokens with optional context."""

    def __init__(
        self,
        obs_dim: int = 27,
        k_tok: int = 8,
        d_model: int = 256,
        context_dim: int = 18,
        history_len: int = 8,
        max_action_dim: int = 8,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.k_tok = k_tok
        self.d_model = d_model
        self.context_dim = context_dim
        self.history_len = history_len
        self.max_action_dim = max_action_dim

        self.token_proj = nn.Linear(obs_dim, k_tok * d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, k_tok, d_model) * 0.02)

        # Context conditioning: either explicit normalized tweak vector w_e/1000 or history adapter
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.history_adapter = nn.Sequential(
            nn.Linear(history_len * (obs_dim + max_action_dim), d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.context_pos_embedding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.history_pos_embedding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.limb_proj = nn.Sequential(
            nn.Linear(LIMB_GEOM_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.limb_pos_embedding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def _align_obs_dim(self, obs: torch.Tensor) -> torch.Tensor:
        """Pads or truncates the last dimension of obs to match self.obs_dim."""
        cur_dim = obs.shape[-1]
        if cur_dim == self.obs_dim:
            return obs
        if cur_dim < self.obs_dim:
            pad = torch.zeros(
                *obs.shape[:-1], self.obs_dim - cur_dim, device=obs.device, dtype=obs.dtype
            )
            return torch.cat([obs, pad], dim=-1)
        return obs[..., : self.obs_dim]

    def _align_context_dim(self, ctx: torch.Tensor) -> torch.Tensor:
        """Pads or truncates the last dimension of ctx to match self.context_dim."""
        cur_dim = ctx.shape[-1]
        if cur_dim == self.context_dim:
            return ctx
        if cur_dim < self.context_dim:
            pad = torch.zeros(
                *ctx.shape[:-1], self.context_dim - cur_dim, device=ctx.device, dtype=ctx.dtype
            )
            return torch.cat([ctx, pad], dim=-1)
        return ctx[..., : self.context_dim]

    def _align_history_dim(self, hist: torch.Tensor) -> torch.Tensor:
        """Pads or truncates the flattened dimension of history to match expected input."""
        expected_dim = self.history_len * (self.obs_dim + self.max_action_dim)
        cur_dim = hist.shape[-1]
        if cur_dim == expected_dim:
            return hist
        if cur_dim < expected_dim:
            pad = torch.zeros(
                *hist.shape[:-1], expected_dim - cur_dim, device=hist.device, dtype=hist.dtype
            )
            return torch.cat([hist, pad], dim=-1)
        return hist[..., : expected_dim]

    def forward(
        self,
        obs: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        history: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Maps observation (B, D_s) -> token matrix X^{(0)} of shape (B, K_tok [+1/2], d_model)."""
        obs = self._align_obs_dim(obs)
        bsz = obs.shape[0]
        tokens = self.token_proj(obs).view(bsz, self.k_tok, self.d_model)
        tokens = tokens + self.pos_embedding

        if context is not None:
            if context.dim() == 1:
                context = context.unsqueeze(0).expand(bsz, -1)
            context = self._align_context_dim(context)
            ctx_tok = self.context_proj(context).unsqueeze(1) + self.context_pos_embedding
            tokens = torch.cat([tokens, ctx_tok], dim=1)

        if history is not None:
            if history.dim() == 3:
                history = history.reshape(bsz, -1)
            history = self._align_history_dim(history)
            hist_tok = self.history_adapter(history).unsqueeze(1) + self.history_pos_embedding
            tokens = torch.cat([tokens, hist_tok], dim=1)

        return tokens

    def encode_limb_tokens(
        self, bsz: int, limb_kinematics: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes per-limb kinematics into (B, N_limbs, d_model) tokens and (B, N_limbs) padding mask."""
        kin = limb_kinematics
        if kin.dim() == 2:
            kin = kin.unsqueeze(0).expand(bsz, -1, -1)
        elif kin.dim() >= 3:
            kin = kin.reshape(-1, kin.shape[-2], kin.shape[-1])
            if kin.shape[0] == 1 and bsz > 1:
                kin = kin.expand(bsz, -1, -1)
        row_nonzero = kin.abs().sum(dim=-1) > 1e-6
        sample_has_nonzero = row_nonzero.any(dim=-1, keepdim=True)
        limb_pad_mask = sample_has_nonzero & (~row_nonzero)
        geom = encode_limb_kinematics(kin)
        limb_toks = self.limb_proj(geom) + self.limb_pos_embedding
        return limb_toks, limb_pad_mask


class PreLNMHSABlock(nn.Module):
    """Single Pre-LayerNorm Multi-Head Self-Attention Encoder Block with 4x GELU FFN."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, ffn_expansion: int = 4) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.mhsa = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, batch_first=True
        )
        self.ln2 = nn.LayerNorm(d_model)
        hidden_dim = d_model * ffn_expansion
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(
        self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x_norm = self.ln1(x)
        attn_out, _ = self.mhsa(
            x_norm, x_norm, x_norm, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x


class SelfAttentionBackbone(nn.Module):
    """Transformer Self-Attention Backbone producing penultimate representation z_t in [0, 1]^d."""

    def __init__(
        self,
        obs_dim: int = 27,
        k_tok: int = 8,
        d_model: int = 256,
        n_heads: int = 4,
        l_enc: int = 3,
        latent_dim: int = 256,
        context_dim: int = 18,
        history_len: int = 8,
        max_action_dim: int = 8,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.k_tok = k_tok
        self.d_model = d_model
        self.n_heads = n_heads
        self.l_enc = l_enc
        self.latent_dim = latent_dim

        self.tokenizer = SubStateTokenizer(
            obs_dim=obs_dim,
            k_tok=k_tok,
            d_model=d_model,
            context_dim=context_dim,
            history_len=history_len,
            max_action_dim=max_action_dim,
        )
        self.blocks = nn.ModuleList(
            [PreLNMHSABlock(d_model=d_model, n_heads=n_heads) for _ in range(l_enc)]
        )
        self.pool_ln = nn.LayerNorm(d_model)
        self.attn_pool_Scorer = nn.Linear(d_model, 1)
        self.proj = nn.Linear(d_model, latent_dim)
        self.out_ln = nn.LayerNorm(latent_dim)

    def forward(
        self,
        obs: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        history: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
        limb_kinematics: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes normalized penultimate representation z_t in [0, 1]^(B x d)."""
        squeeze_out = False
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
            squeeze_out = True

        x = self.tokenizer(obs, context=context, history=history)
        eff_mask = token_mask
        if limb_kinematics is not None:
            limb_toks, limb_pad_mask = self.tokenizer.encode_limb_tokens(
                x.shape[0], limb_kinematics.to(device=obs.device, dtype=obs.dtype)
            )
            base_len = x.shape[1]
            x = torch.cat([x, limb_toks], dim=1)
            if eff_mask is not None:
                eff_mask = torch.cat([eff_mask, limb_pad_mask], dim=1)
            elif bool(limb_pad_mask.any()):
                base_mask = torch.zeros(
                    (x.shape[0], base_len), dtype=torch.bool, device=obs.device
                )
                eff_mask = torch.cat([base_mask, limb_pad_mask], dim=1)

        for block in self.blocks:
            x = block(x, key_padding_mask=eff_mask)

        x_norm = self.pool_ln(x)
        attn_logits = self.attn_pool_Scorer(x_norm)
        if eff_mask is not None:
            attn_logits = attn_logits.masked_fill(eff_mask.unsqueeze(-1), float("-inf"))
        attn_weights = F.softmax(attn_logits, dim=1)
        pooled = torch.sum(attn_weights * x_norm, dim=1)

        z_tilde = self.out_ln(self.proj(pooled))
        z_t = min_max_normalize(z_tilde, eps=1e-6)

        if squeeze_out:
            return z_t.squeeze(0)
        return z_t

    @torch.no_grad()
    def compute_prev_cumulative(
        self,
        context: Optional[torch.Tensor],
        history: Optional[torch.Tensor],
        alpha: float = 0.4,
        hist_limb_kinematics: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Computes prev_cum_rep from past observations in history without mutating episode state."""
        if history is None or alpha <= 0.0:
            return None

        hist_in = history.unsqueeze(0) if history.dim() == 1 else history
        if hist_in.dim() == 3:
            hist_in = hist_in.reshape(hist_in.shape[0], -1)
        bsz = hist_in.shape[0]
        hist_aligned = self.tokenizer._align_history_dim(hist_in)
        hist_len = self.tokenizer.history_len
        trans_dim = hist_aligned.shape[-1] // hist_len
        hist_3d = hist_aligned.view(bsz, hist_len, trans_dim)

        valid = hist_3d.abs().sum(dim=-1) > 0  # (B, H)
        if not bool(valid.any().item()):
            return None

        hist_obs = hist_3d[..., : self.obs_dim]  # (B, H, obs_dim)
        # Build shifted sub-histories for each historical slot h in 0..H-1
        sub_hists = torch.zeros(
            (bsz, hist_len, hist_len, trans_dim),
            device=hist_3d.device,
            dtype=hist_3d.dtype,
        )
        for h in range(1, hist_len):
            sub_hists[:, h, hist_len - h :, :] = hist_3d[:, :h, :]

        flat_obs = hist_obs.reshape(bsz * hist_len, self.obs_dim)
        flat_hist = sub_hists.reshape(bsz * hist_len, hist_len * trans_dim)
        flat_ctx = None
        if context is not None:
            ctx_in = context.unsqueeze(0) if context.dim() == 1 else context
            flat_ctx = ctx_in.unsqueeze(1).expand(bsz, hist_len, -1).reshape(bsz * hist_len, -1)

        flat_kin = None
        if hist_limb_kinematics is not None:
            hk = hist_limb_kinematics.to(device=hist_3d.device, dtype=hist_3d.dtype)
            if hk.dim() == 3:
                hk = hk.unsqueeze(0)
            if hk.dim() == 4 and hk.shape[1] == hist_len:
                if hk.shape[0] == 1 and bsz > 1:
                    hk = hk.expand(bsz, -1, -1, -1)
                flat_kin = hk.reshape(bsz * hist_len, hk.shape[2], hk.shape[3])

        z_hist = self.forward(
            flat_obs, context=flat_ctx, history=flat_hist, limb_kinematics=flat_kin
        ).view(bsz, hist_len, self.latent_dim)

        cum = torch.zeros((bsz, self.latent_dim), device=z_hist.device, dtype=z_hist.dtype)
        has_any = torch.zeros((bsz, 1), dtype=torch.bool, device=z_hist.device)
        for h in range(hist_len):
            slot_valid = valid[:, h : h + 1]
            z_h = z_hist[:, h, :]
            blended = combine_cumulative_rep(z_h, cum, alpha=alpha, assume_nonzero=True)
            next_cum = torch.where(has_any, blended, z_h)
            cum = torch.where(slot_valid, next_cum, cum)
            has_any = has_any | slot_valid

        return cum.squeeze(0) if history.dim() == 1 else cum

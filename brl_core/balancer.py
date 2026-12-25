"""DDPG Meta-Controller Balancer regulating Limits L_e, Budget B_e, and Costs C_e."""

from __future__ import annotations

from collections import deque
import copy
import math
from typing import Any, Deque, Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from config import BRLConfig


class BalancerReplayBuffer:
    """Replay Buffer and Rolling Statistics Tracker for the DDPG Balancer."""

    def __init__(
        self, capacity: int = 5000, num_params: int = 18, window_k_w: int = 20
    ) -> None:
        self.capacity = capacity
        self.num_params = num_params
        self.window_k_w = window_k_w

        self.transitions: Deque[Tuple[np.ndarray, np.ndarray, float, np.ndarray]] = (
            deque(maxlen=capacity)
        )
        self.recent_returns: Deque[float] = deque(maxlen=window_k_w)
        self.recent_tweaks: Deque[np.ndarray] = deque(maxlen=max(window_k_w, 50))
        self.recent_failures: Deque[float] = deque(maxlen=max(window_k_w, 50))

    def record_outcome(
        self, episode_return: float, tweak_vector: np.ndarray, failed: bool
    ) -> None:
        self.recent_returns.append(float(episode_return))
        self.recent_tweaks.append(np.asarray(tweak_vector, dtype=np.float32).copy())
        self.recent_failures.append(1.0 if failed else 0.0)

    def add_transition(
        self,
        state: np.ndarray,
        raw_action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
    ) -> None:
        self.transitions.append(
            (
                state.copy(),
                raw_action.copy(),
                float(reward),
                next_state.copy(),
            )
        )

    def get_return_stats(self) -> Tuple[float, float, float]:
        """Returns normalized (mean_return, std_return, trend_gradient) over K_w episodes."""
        if len(self.recent_returns) == 0:
            return 0.0, 0.0, 0.0
        arr = np.array(self.recent_returns, dtype=np.float64)
        mean_r = float(np.mean(arr)) / 6000.0
        std_r = float(np.std(arr)) / 6000.0
        if len(arr) >= 2:
            x = np.arange(len(arr), dtype=np.float64)
            x_mean = np.mean(x)
            cov = np.sum((x - x_mean) * (arr - np.mean(arr)))
            var = np.sum((x - x_mean) ** 2) + 1e-8
            trend = float(cov / var) / 1000.0
        else:
            trend = 0.0
        return mean_r, std_r, trend

    def get_failure_correlations(self) -> np.ndarray:
        """Computes empirical Pearson correlation rho_fail in [-1, 1]^P between w_i and failure."""
        n = min(len(self.recent_tweaks), len(self.recent_failures))
        if n < 3:
            return np.zeros(self.num_params, dtype=np.float32)

        tweaks_slice = list(self.recent_tweaks)[-n:]
        failures_slice = list(self.recent_failures)[-n:]
        w_mat = np.stack(tweaks_slice, axis=0).astype(np.float64)  # (n, P)
        f_vec = np.array(failures_slice, dtype=np.float64)  # (n,)
        f_std = np.std(f_vec)
        if f_std < 1e-8:
            return np.zeros(self.num_params, dtype=np.float32)

        f_centered = f_vec - np.mean(f_vec)
        w_centered = w_mat - np.mean(w_mat, axis=0, keepdims=True)
        w_std = np.std(w_mat, axis=0)

        corr = np.zeros(self.num_params, dtype=np.float32)
        valid = w_std > 1e-8
        if np.any(valid):
            cov = np.mean(w_centered[:, valid] * f_centered[:, np.newaxis], axis=0)
            corr_valid = cov / (w_std[valid] * f_std + 1e-8)
            corr[valid] = np.clip(corr_valid, -1.0, 1.0).astype(np.float32)
        return corr

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idxs = np.random.randint(0, len(self.transitions), size=batch_size)
        s_b, a_b, r_b, ns_b = [], [], [], []
        for i in idxs:
            s, a, r, ns = self.transitions[int(i)]
            s_b.append(s)
            a_b.append(a)
            r_b.append(r)
            ns_b.append(ns)
        return (
            torch.as_tensor(np.stack(s_b), dtype=torch.float32, device=device),
            torch.as_tensor(np.stack(a_b), dtype=torch.float32, device=device),
            torch.as_tensor(
                np.array(r_b, dtype=np.float32), dtype=torch.float32, device=device
            ).unsqueeze(-1),
            torch.as_tensor(np.stack(ns_b), dtype=torch.float32, device=device),
        )


class BalancerActorNet(nn.Module):
    """Deterministic 3-layer MLP with LayerNorm, ReLU, and Sigmoid head."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Sigmoid(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class TwinQCriticNet(nn.Module):
    """Twin Q-Critic network for TD3/DDPG meta-gradient stability."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        in_dim = state_dim + action_dim
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)


class DDPGBalancer(nn.Module):
    """Deterministic DDPG/TD3 Meta-Controller regulating (L_e, B_e, C_e)."""

    def __init__(
        self,
        config: Optional[BRLConfig] = None,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.cfg = config or BRLConfig()
        self.device = torch.device(device)
        self.P = self.cfg.num_params
        self.state_dim = 4 * self.P + 6
        self.action_dim = 2 * self.P + 1

        self.actor = BalancerActorNet(self.state_dim, self.action_dim).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.critic = TwinQCriticNet(self.state_dim, self.action_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)

        self.actor_optimizer = optim.Adam(
            self.actor.parameters(), lr=self.cfg.balancer_lr
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), lr=self.cfg.balancer_lr * 2.0
        )

        self.replay_buffer = BalancerReplayBuffer(
            capacity=5000, num_params=self.P, window_k_w=self.cfg.window_k_w
        )

        # Previous Balancer outputs initialized to warmup defaults
        self.last_limits = np.full(
            self.P, self.cfg.warmup_limit, dtype=np.float32
        )
        self.last_budget = float(self.cfg.warmup_budget)
        self.last_costs = np.ones(self.P, dtype=np.float32)
        self.last_tweak = np.zeros(self.P, dtype=np.float32)
        self.last_raw_action = self._encode_raw_action(
            self.last_limits, self.last_budget, self.last_costs
        )
        self._update_step = 0

    def _encode_raw_action(
        self, limits: np.ndarray, budget: float, costs: np.ndarray
    ) -> np.ndarray:
        a_l = np.clip(limits / self.cfg.param_max, 0.0, 1.0)
        a_b = np.array([np.clip(budget / self.cfg.budget_max, 0.0, 1.0)], dtype=np.float32)
        a_c = np.clip(
            (costs - self.cfg.cost_min) / (self.cfg.cost_max - self.cfg.cost_min),
            0.0,
            1.0,
        )
        return np.concatenate([a_l, a_b, a_c], axis=0).astype(np.float32)

    def _decode_raw_action(
        self, raw_action: np.ndarray
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        P = self.P
        limits = (self.cfg.param_max * raw_action[:P]).astype(np.float32)
        budget = float(self.cfg.budget_max * raw_action[P])
        costs = (
            self.cfg.cost_min
            + (self.cfg.cost_max - self.cfg.cost_min) * raw_action[P + 1 : 2 * P + 1]
        ).astype(np.float32)
        return limits, budget, costs

    def build_state(
        self,
        ema_win_rate: float,
        last_win: int,
        dominance_score: float,
    ) -> np.ndarray:
        """Constructs Balancer state s_e^bal in R^(4P + 6) across the 5 information groups."""
        mean_r, std_r, trend_r = self.replay_buffer.get_return_stats()
        rho_fail = self.replay_buffer.get_failure_correlations()

        group1 = np.array(
            [float(ema_win_rate), float(last_win), float(dominance_score)],
            dtype=np.float32,
        )
        # Group 2: risk-adjusted normalized return (mean - 0.25*std) and trend gradient (2 dims -> total 4P+6)
        group2 = np.array([mean_r - 0.25 * std_r, trend_r], dtype=np.float32)
        group3 = (self.last_tweak / self.cfg.param_max).astype(np.float32)
        group4 = rho_fail.astype(np.float32)
        group5 = np.concatenate(
            [
                (self.last_limits / self.cfg.param_max).astype(np.float32),
                np.array([self.last_budget / self.cfg.budget_max], dtype=np.float32),
                (self.last_costs / self.cfg.cost_max).astype(np.float32),
            ],
            axis=0,
        )
        state = np.concatenate([group1, group2, group3, group4, group5], axis=0)
        assert state.shape[0] == self.state_dim
        return state

    def select_constraints(
        self,
        state: np.ndarray,
        warmup: bool = False,
        deterministic: bool = False,
        exploration_progress: float = 0.0,
        ema_win_rate: Optional[float] = None,
    ) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        """Emits (L_e, B_e, C_e, raw_action) for episode e."""
        if warmup:
            limits = np.full(self.P, self.cfg.warmup_limit, dtype=np.float32)
            budget = float(self.cfg.warmup_budget)
            costs = np.ones(self.P, dtype=np.float32)
            raw_act = self._encode_raw_action(limits, budget, costs)
            self.last_limits = limits
            self.last_budget = budget
            self.last_costs = costs
            self.last_raw_action = raw_act
            return limits, budget, costs, raw_act

        with torch.no_grad():
            s_t = torch.as_tensor(
                state, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            raw_act = self.actor(s_t).squeeze(0).cpu().numpy()

        prog = float(np.clip(exploration_progress, 0.0, 1.0))
        noise_start = float(self.cfg.balancer_noise_std)
        noise_end = float(getattr(self.cfg, "balancer_noise_std_end", noise_start))
        eff_noise_std = noise_start + prog * (noise_end - noise_start)

        if not deterministic and eff_noise_std > 0.0:
            noise = np.random.normal(
                0.0, eff_noise_std, size=raw_act.shape
            ).astype(np.float32)
            raw_act = np.clip(raw_act + noise, 0.01, 0.99)

        limits, budget, costs = self._decode_raw_action(raw_act)
        if not deterministic:
            eff_win = float(state[0]) if ema_win_rate is None else float(ema_win_rate)
            eff_win = float(np.clip(eff_win, 0.0, 1.0))
            target_win = float(self.cfg.target_win_rate)
            struggle_thresh = max(0.05, target_win - 0.10)
            budget_max = float(self.cfg.budget_max)
            last_b = float(self.last_budget)

            # Option D2: progress-based cap tightened by a win-rate ceiling when below target
            prog_cap = min(
                budget_max,
                250.0 + prog * max(0.0, budget_max - 250.0),
            )
            if eff_win < target_win:
                win_ratio = eff_win / max(target_win, 1e-6)
                win_cap = max(
                    float(self.cfg.warmup_budget),
                    budget_max * (0.15 + 0.85 * (win_ratio ** 1.5)),
                )
                eff_budget_cap = min(prog_cap, win_cap)
            else:
                eff_budget_cap = prog_cap

            # Options A + B + C: 3-zone smooth win-rate-coupled budget controller
            if eff_win < struggle_thresh:
                # Struggling: actively ease budget downward proportional to severity
                ease_frac = (struggle_thresh - eff_win) / max(struggle_thresh, 1e-6)
                max_down_rate = 0.15
                min_budget = min(last_b, max(0.0, 0.25 * float(self.cfg.warmup_budget)))
                step_down_cap = max(min_budget, last_b * (1.0 - max_down_rate * ease_frac))
                budget = min(budget, step_down_cap)
            elif eff_win < target_win:
                # Below target (losing more than winning): hold / do not allow upward climbs
                budget = min(budget, last_b)
            else:
                # At or above target: allow smooth slew-limited upward ramp scaled by win excess
                win_excess = (eff_win - target_win) / max(1.0 - target_win, 1e-6)
                base_step = max(100.0, 0.15 * last_b)
                max_step_up = base_step * (0.20 + 1.80 * win_excess)
                budget = min(budget, last_b + max_step_up)

            budget = float(np.clip(budget, 0.0, eff_budget_cap))
            raw_act[self.P] = float(
                np.clip(budget / max(budget_max, 1e-6), 0.0, 1.0)
            )
        self.last_limits = limits
        self.last_budget = budget
        self.last_costs = costs
        self.last_raw_action = raw_act
        return limits, budget, costs, raw_act

    def compute_reward(
        self,
        ema_win_rate: float,
        dominance_score: float,
        w_e: np.ndarray,
        costs_e: np.ndarray,
    ) -> float:
        """Computes Balancer reward r_e^bal balancing equilibrium (W_bar -> 0.5) and progression."""
        rho_star = self.cfg.target_win_rate
        eq_term = -self.cfg.alpha_eq * ((ema_win_rate - rho_star) ** 2)
        inst_term = -self.cfg.alpha_inst * ((dominance_score - rho_star) ** 2)

        # Gaussian Zone of Proximal Development (ZPD) gate
        zpd_gate = float(
            np.exp(
                -((ema_win_rate - rho_star) ** 2)
                / (2.0 * (self.cfg.sigma_zpd**2))
            )
        )

        # Normalized difficulty and budget allocation Shannon entropy H(p_spend)
        mean_diff = float(np.mean(w_e / self.cfg.param_max))
        spend = costs_e * w_e
        total_spend = float(np.sum(spend)) + 1e-8
        p_spend = spend / total_spend
        entropy = float(
            -np.sum(p_spend * np.log(p_spend + 1e-8)) / np.log(float(self.P))
        )
        entropy = float(np.clip(entropy, 0.0, 1.0))

        prog_term = (
            self.cfg.alpha_prog
            * zpd_gate
            * (mean_diff + self.cfg.lambda_entropy * entropy)
        )
        return float(eq_term + inst_term + prog_term)

    def update(self, batch_size: int = 32, gamma: float = 0.95) -> Dict[str, float]:
        """Executes a DDPG/TD3 gradient step with soft target updates."""
        if len(self.replay_buffer.transitions) < 4:
            return {"balancer_q_loss": 0.0, "balancer_actor_loss": 0.0}

        bsz = min(batch_size, len(self.replay_buffer.transitions))
        states, actions, rewards, next_states = self.replay_buffer.sample(
            bsz, self.device
        )

        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            q1_next, q2_next = self.critic_target(next_states, next_actions)
            q_target = rewards + gamma * torch.min(q1_next, q2_next)

        q1, q2 = self.critic(states, actions)
        q_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        self.critic_optimizer.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=2.0)
        self.critic_optimizer.step()

        actor_loss_val = 0.0
        self._update_step += 1
        if self._update_step % 2 == 0 or len(self.replay_buffer.transitions) < 16:
            pred_actions = self.actor(states)
            q1_pred, _ = self.critic(states, pred_actions)

            # Cybernetic self-regulation guidance auxiliary loss ensuring immediate response
            # to win-rate imbalance even with small replay buffer sizes:
            # states[:, 0] is ema_win_rate; states[:, 5+P : 5+2*P] is rho_fail
            ema_w = states[:, 0:1]
            imbalance = ema_w - self.cfg.target_win_rate  # >0 if agent wins too much
            rho_fail = states[:, 5 + self.P : 5 + 2 * self.P]

            # When imbalance < 0 (env wins too much), reduce limits/budget and raise costs on failing params
            target_scale = torch.clamp(0.4 + 1.5 * imbalance, 0.02, 0.95)
            target_costs = torch.clamp(0.2 + 0.6 * F.relu(rho_fail), 0.05, 0.95)
            cyber_reg = (
                F.mse_loss(pred_actions[:, : self.P + 1], target_scale.expand(-1, self.P + 1))
                + F.mse_loss(pred_actions[:, self.P + 1 :], target_costs)
            )

            # Option F1: anneal cyber_reg weight from 2.5 (strong early prior) down to 0.35
            # as the replay buffer fills and the TD3 critic matures.
            n_trans = len(self.replay_buffer.transitions)
            reg_decay = min(1.0, max(0.0, float(n_trans - 32) / 500.0))
            cyber_weight = 2.5 + reg_decay * (0.35 - 2.5)
            actor_loss = -q1_pred.mean() + cyber_weight * cyber_reg
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=2.0)
            self.actor_optimizer.step()
            actor_loss_val = float(actor_loss.detach().item())

            # Soft update target networks
            tau = self.cfg.balancer_tau
            with torch.no_grad():
                for p, p_targ in zip(
                    self.actor.parameters(), self.actor_target.parameters()
                ):
                    p_targ.data.mul_(1.0 - tau).add_(tau * p.data)
                for p, p_targ in zip(
                    self.critic.parameters(), self.critic_target.parameters()
                ):
                    p_targ.data.mul_(1.0 - tau).add_(tau * p.data)

        return {
            "balancer_q_loss": float(q_loss.detach().item()),
            "balancer_actor_loss": actor_loss_val,
        }

    def load_compatible_state_dict(
        self,
        saved_sd: Dict[str, Any],
        saved_actor_opt_sd: Optional[Dict[str, Any]] = None,
        saved_critic_opt_sd: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Loads Balancer networks and optional Adam states across matching or changed num_params (e.g. 18 <-> 20)."""
        if not saved_sd:
            return
        p_old = (
            (int(saved_sd["actor.net.6.bias"].shape[0]) - 1) // 2
            if "actor.net.6.bias" in saved_sd
            else self.P
        )
        p_new = self.P
        if p_old == p_new:
            self.load_state_dict(saved_sd)
            if saved_actor_opt_sd is not None:
                self.actor_optimizer.load_state_dict(saved_actor_opt_sd)
            if saved_critic_opt_sd is not None:
                self.critic_optimizer.load_state_dict(saved_critic_opt_sd)
            return

        p_min = min(p_old, p_new)

        # Build structural index maps (old_idx, new_idx)
        state_pairs = [(i, i) for i in range(5)]  # group1 (3) + group2 (2)
        state_pairs += [(5 + i, 5 + i) for i in range(p_min)]  # last_tweak
        state_pairs += [(5 + p_old + i, 5 + p_new + i) for i in range(p_min)]  # rho_fail
        state_pairs += [(5 + 2 * p_old + i, 5 + 2 * p_new + i) for i in range(p_min)]  # last_limits
        state_pairs.append((5 + 3 * p_old, 5 + 3 * p_new))  # last_budget
        state_pairs += [(6 + 3 * p_old + i, 6 + 3 * p_new + i) for i in range(p_min)]  # last_costs

        action_pairs = [(i, i) for i in range(p_min)]  # a_L
        action_pairs.append((p_old, p_new))  # a_B
        action_pairs += [(p_old + 1 + i, p_new + 1 + i) for i in range(p_min)]  # a_C

        s_old_dim = 4 * p_old + 6
        s_new_dim = 4 * p_new + 6
        sa_pairs = list(state_pairs) + [(s_old_dim + oi, s_new_dim + ni) for oi, ni in action_pairs]

        old_s_idx = [oi for oi, _ in state_pairs]
        new_s_idx = [ni for _, ni in state_pairs]
        old_a_idx = [oi for oi, _ in action_pairs]
        new_a_idx = [ni for _, ni in action_pairs]
        old_sa_idx = [oi for oi, _ in sa_pairs]
        new_sa_idx = [ni for _, ni in sa_pairs]

        u_lim = float(np.clip(self.cfg.warmup_limit / max(self.cfg.param_max, 1e-6), 0.01, 0.99))
        logit_lim = math.log(u_lim / (1.0 - u_lim))
        u_cost = float(
            np.clip(
                (1.0 - self.cfg.cost_min) / max(self.cfg.cost_max - self.cfg.cost_min, 1e-6),
                0.01,
                0.99,
            )
        )
        logit_cost = math.log(u_cost / (1.0 - u_cost))

        def _remap_cols(old_2d: torch.Tensor, target_shape: torch.Size, o_idx: list[int], n_idx: list[int]) -> torch.Tensor:
            out = torch.zeros(target_shape, dtype=old_2d.dtype, device=old_2d.device)
            out[:, n_idx] = old_2d[:, o_idx]
            return out

        def _remap_action_rows(old_t: torch.Tensor, target_shape: torch.Size, is_bias_param: bool) -> torch.Tensor:
            out = torch.zeros(target_shape, dtype=old_t.dtype, device=old_t.device)
            if is_bias_param and p_new > p_old:
                out[p_old:p_new] = logit_lim
                out[p_new + 1 + p_old : 2 * p_new + 1] = logit_cost
            out[new_a_idx] = old_t[old_a_idx]
            return out

        actor_in_keys = {"actor.net.0.weight", "actor_target.net.0.weight"}
        actor_out_w_keys = {"actor.net.6.weight", "actor_target.net.6.weight"}
        actor_out_b_keys = {"actor.net.6.bias", "actor_target.net.6.bias"}
        critic_in_keys = {
            "critic.q1.0.weight",
            "critic.q2.0.weight",
            "critic_target.q1.0.weight",
            "critic_target.q2.0.weight",
        }

        cur_sd = self.state_dict()
        remapped_sd: Dict[str, Any] = {}
        for k, cur_v in cur_sd.items():
            if k not in saved_sd:
                remapped_sd[k] = cur_v
                continue
            sv = saved_sd[k]
            if sv.shape == cur_v.shape:
                remapped_sd[k] = sv
            elif k in actor_in_keys and sv.dim() == 2:
                remapped_sd[k] = _remap_cols(sv, cur_v.shape, old_s_idx, new_s_idx)
            elif k in critic_in_keys and sv.dim() == 2:
                remapped_sd[k] = _remap_cols(sv, cur_v.shape, old_sa_idx, new_sa_idx)
            elif k in actor_out_w_keys:
                remapped_sd[k] = _remap_action_rows(sv, cur_v.shape, is_bias_param=False)
            elif k in actor_out_b_keys:
                remapped_sd[k] = _remap_action_rows(sv, cur_v.shape, is_bias_param=True)
            else:
                remapped_sd[k] = cur_v
        self.load_state_dict(remapped_sd)

        def _load_remapped_opt(
            module: nn.Module,
            optimizer: optim.Optimizer,
            raw_opt_sd: Optional[Dict[str, Any]],
            prefix: str,
        ) -> None:
            if raw_opt_sd is None:
                return
            opt_sd = copy.deepcopy(raw_opt_sd)
            named_params = list(module.named_parameters())
            saved_keys = [
                k for g in opt_sd.get("param_groups", []) for k in g.get("params", [])
            ]
            if len(named_params) != len(saved_keys) or "state" not in opt_sd:
                return
            for (sub_name, param), key in zip(named_params, saved_keys):
                if key not in opt_sd["state"]:
                    continue
                full_name = f"{prefix}.{sub_name}"
                st = opt_sd["state"][key]
                ok = True
                for buf_name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if buf_name in st and torch.is_tensor(st[buf_name]):
                        buf = st[buf_name]
                        if buf.shape != param.shape:
                            if full_name in actor_in_keys and buf.dim() == 2:
                                st[buf_name] = _remap_cols(buf, param.shape, old_s_idx, new_s_idx)
                            elif full_name in critic_in_keys and buf.dim() == 2:
                                st[buf_name] = _remap_cols(buf, param.shape, old_sa_idx, new_sa_idx)
                            elif full_name in actor_out_w_keys or full_name in actor_out_b_keys:
                                st[buf_name] = _remap_action_rows(buf, param.shape, is_bias_param=False)
                            else:
                                ok = False
                                break
                if not ok:
                    opt_sd["state"].pop(key, None)
            optimizer.load_state_dict(opt_sd)

        _load_remapped_opt(self.actor, self.actor_optimizer, saved_actor_opt_sd, "actor")
        _load_remapped_opt(self.critic, self.critic_optimizer, saved_critic_opt_sd, "critic")

    def load_compatible_meta(self, bm: Dict[str, Any]) -> None:
        """Restores balancer_meta arrays safely across matching or changed num_params (e.g. 18 <-> 20)."""
        if not bm:
            return

        def _resize_vec(arr: Any, pad_val: float) -> np.ndarray:
            v = np.asarray(arr, dtype=np.float32).flatten()
            if v.shape[0] < self.P:
                v = np.pad(v, (0, self.P - v.shape[0]), mode="constant", constant_values=float(pad_val))
            return v[: self.P].astype(np.float32)

        if "last_limits" in bm:
            self.last_limits = _resize_vec(bm["last_limits"], self.cfg.warmup_limit)
        if "last_budget" in bm:
            self.last_budget = float(bm["last_budget"])
        if "last_costs" in bm:
            self.last_costs = _resize_vec(bm["last_costs"], 1.0)
        if "last_tweak" in bm:
            self.last_tweak = _resize_vec(bm["last_tweak"], 0.0)
        self.last_raw_action = self._encode_raw_action(
            self.last_limits, self.last_budget, self.last_costs
        )
        if "recent_returns" in bm:
            self.replay_buffer.recent_returns.extend(bm["recent_returns"])
        if "recent_failures" in bm:
            self.replay_buffer.recent_failures.extend(bm["recent_failures"])
        if "recent_tweaks" in bm:
            self.replay_buffer.recent_tweaks.extend(
                [_resize_vec(t, 0.0) for t in bm["recent_tweaks"]]
            )
        n_align = min(
            len(self.replay_buffer.recent_tweaks),
            len(self.replay_buffer.recent_failures),
        )
        if len(self.replay_buffer.recent_tweaks) != len(self.replay_buffer.recent_failures):
            aligned_tweaks = list(self.replay_buffer.recent_tweaks)[-n_align:]
            aligned_failures = list(self.replay_buffer.recent_failures)[-n_align:]
            self.replay_buffer.recent_tweaks.clear()
            self.replay_buffer.recent_failures.clear()
            self.replay_buffer.recent_tweaks.extend(aligned_tweaks)
            self.replay_buffer.recent_failures.extend(aligned_failures)

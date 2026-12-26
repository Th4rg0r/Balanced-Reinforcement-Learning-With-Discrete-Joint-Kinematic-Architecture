"""Central configuration dataclasses and YAML loader for LA-MCTS and BRL."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import warnings
import yaml


@dataclass
class LAMCTSConfig:
    """Configuration for Framework 1: Latent-Action MCTS."""

    obs_dim: int = 27
    max_action_dim: int = 8
    k_tok: int = 8
    d_model: int = 384
    n_heads: int = 6
    l_enc: int = 3
    latent_dim: int = 384
    joint_ready_mode: bool = True
    joint_ready_require_all_ankles: bool = True
    num_angle_peaks: int = 3
    num_torque_peaks: int = 6
    num_peaks: int = 6
    angle_tolerance_deg: float = 5.0
    servo_kp_deg: float = 15.0
    servo_kd: float = 0.02
    max_limb_action_steps: int = 18
    action_prob_drop_threshold: float = 0.10
    marginal_control_mode: bool = True
    control_cond_prob_threshold: float = 0.02
    mcts_step_horizon: int = 4
    critic_horizon_steps: int = 80
    log_std_bounds: Tuple[float, float] = (-2.0, -0.15)
    use_categorical_critic: bool = True
    support_min: int = -45
    support_max: int = 150
    num_bins: int = 241
    gamma: float = 0.99
    td_steps: int = 5
    target_tau: float = 0.005
    l_dyn: int = 3
    proj_dim: int = 512
    pred_dim: int = 384
    unroll_steps: int = 5
    lambda_rep: float = 2.0
    beta_mse: float = 1.0
    lambda_v: float = 1.0
    lambda_r: float = 1.0
    lambda_p: float = 1.0
    lambda_ent: float = 0.015
    c_reg: float = 1e-4
    n_sim: int = 64
    n_sim_eval: int = 128
    k_act: int = 24
    c_1: float = 1.35
    c_2: float = 19652.0
    root_tau_beta: float = 0.95
    inner_tau_beta: float = 0.75
    root_dirichlet_alpha: float = 0.30
    root_exploration_fraction: float = 0.08
    root_exploration_fraction_end: float = 0.02
    tau_act_train: float = 0.32
    tau_act_train_end: float = 0.06
    tau_act_eval: float = 0.05
    adaptive_exploration: bool = True
    min_policy_std_target: float = 0.17
    min_policy_std_target_end: float = 0.09
    exploration_boost_max: float = 1.25
    latent_noise_std: float = 0.02
    latent_noise_std_end: float = 0.0
    mode_hold_steps: int = 2
    mode_commitment_prob: float = 0.20
    lambda_peak_ent: float = 0.08
    lambda_peak_ent_end: float = 0.01
    peak_entropy_floor_ratio: float = 0.55
    lambda_peak_sep: float = 0.15
    lambda_peak_sep_end: float = 0.03
    min_peak_separation: float = 0.35
    lambda_torque_floor: float = 0.25
    torque_mu_floor: float = -0.4
    critic_warmup_steps: int = 3000
    lr: float = 0.0001
    batch_size: int = 128
    buffer_capacity: int = 100000
    context_dim: int = 18
    history_len: int = 6
    latent_ema_decay: float = 0.25
    reanalyze_ratio: float = 0.25
    # Agent gradient update every N env steps (0 = auto: max_steps // 2, the original behaviour)
    train_every_steps: int = 40
    # MuZero Reanalyze every N episodes (0 = disabled) and number of states per Reanalyze pass
    reanalyze_every: int = 2
    reanalyze_states: int = 8


@dataclass
class BRLConfig:
    """Configuration for Framework 2: Balanced Reinforcement Learning."""

    num_params: int = 18
    param_max: float = 1000.0
    budget_max: float = 4600.0
    cost_min: float = 0.1
    cost_max: float = 10.0
    target_win_rate: float = 0.50
    ema_beta_w: float = 0.05
    tau_s: float = 500.0
    initial_r_ref: float = 0.0
    benchmark_r_ref: float = 6169.54
    min_win_velocity: float = 0.15
    r_ref_target_mult: float = 1.02
    window_k_w: int = 20
    alpha_eq: float = 10.0
    alpha_inst: float = 2.0
    alpha_prog: float = 5.0
    sigma_zpd: float = 0.15
    lambda_entropy: float = 0.5
    balancer_lr: float = 1e-4
    balancer_tau: float = 0.005
    balancer_noise_std: float = 0.05
    balancer_noise_std_end: float = 0.01
    tweaker_lr: float = 3e-4
    beta_score: float = 1.0
    eta_viol: float = 2.0
    beta_ent: float = 0.01
    beta_ent_end: float = 0.002
    warmup_episodes: int = 300
    warmup_target_velocity: float = 0.0
    warmup_vel_window: int = 20
    warmup_target_survival_steps: float = 900.0
    brl_episodes: int = 10000
    total_episodes: int = 10000
    warmup_limit: float = 45.0
    warmup_budget: float = 110.0


@dataclass
class AntMorphConfig:
    """Configuration for Morphological Ant Environment (Ant-v5)."""

    env_id: str = "Ant-v5"
    use_contact_forces: bool = False
    max_episode_steps: int = 1000
    xml_rebuild_threshold: float = 1.0
    healthy_z_range: Tuple[float, float] = (0.2, 1.0)
    max_action_capacity: int = 12
    default_num_legs: int = 4
    action_ema_alpha: float = 1.0
    action_smoothness_coef: float = 0.0
    action_smoothness_end_step: int = 500000
    action_smoothness_log_shape: float = 10.0  # Deprecated/unused; kept for backward config compatibility
    forward_reward_weight: float = 3.5
    ctrl_cost_weight: float = 0.5
    benchmark_vel_ref: float = 0.20
    torque_return_ref: float = 1000.0
    exploration_return_ref: float = 2500.0
    forward_return_ref: float = 5000.0
    vel_std_threshold: float = 0.0
    vel_shift_factor: float = 3000.0
    upside_down_time_limit: float = 0.25
    upside_down_penalty: float = 0.0
    min_healthy_vel: float = 0.0
    stationary_penalty_coef: float = 0.0
    stationary_vel_window: int = 20
    pure_velocity_reward_mode: bool = False
    pure_raw_reward_mode: bool = True
    pure_vel_min_threshold: float = 0.0
    pure_vel_start_return_ref: float = 3000.0
    pure_vel_end_return_ref: float = 6000.0
    random_leg_count: bool = False
    train_num_legs_min: int = 3
    train_num_legs_max: int = 5
    random_leg_angles: bool = False
    leg_sector_margin: float = 0.08
    random_spawn_yaw: bool = False
    variable_leg_positions: bool = True
    leg_pos_max_shift_x_deg: float = 2.0
    leg_pos_max_shift_y_deg: float = 2.0

    @property
    def pure_raw_reward(self) -> bool:
        return self.pure_raw_reward_mode

    @pure_raw_reward.setter
    def pure_raw_reward(self, val: bool) -> None:
        self.pure_raw_reward_mode = bool(val)


@dataclass
class HumanoidMorphConfig:
    """Configuration for Morphological Humanoid Environment (Humanoid-v5)."""

    env_id: str = "Humanoid-v5"
    include_cfrc_ext: bool = True
    max_episode_steps: int = 1000
    healthy_z_range: Tuple[float, float] = (1.0, 2.0)
    max_action_capacity: int = 17


@dataclass
class DogMorphConfig:
    """Configuration for Morphological Quadruped Dog Environment (Unitree Go1)."""

    env_id: str = "UnitreeGo1-v0"
    max_episode_steps: int = 1000
    healthy_z_range: Tuple[float, float] = (0.18, 0.60)
    max_action_capacity: int = 12


@dataclass
class RunConfig:
    """Run protocol defaults for experiments/train_ant_brl.py (CLI flags override these).

    A value of 0 means "derive automatically" (see train_ant_brl.main).
    """

    seeds: int = 6
    seed_offset: int = 42
    episodes: int = 0  # 0 = brl.total_episodes
    max_steps: int = 0  # 0 = ant_morph.max_episode_steps
    device: str = "cuda"
    eval_interval: int = 50  # 0 = min(10, episodes)
    checkpoint_interval: int = 500  # 0 = only save best + final checkpoints
    parallel_seeds: int = 3
    gpu_mem_fraction: float = 0.0  # per-process CUDA memory cap (0 = no cap)
    arena_mode: bool = True
    arena_episodes_per_match: int = 1
    arena_start_episode: int = 50  # 1-based episode to start round-robin pairing (0 = wait for warmup end)


@dataclass
class SystemConfig:
    """Aggregated system configuration."""

    la_mcts: LAMCTSConfig = field(default_factory=LAMCTSConfig)
    brl: BRLConfig = field(default_factory=BRLConfig)
    ant_morph: AntMorphConfig = field(default_factory=AntMorphConfig)
    humanoid_morph: HumanoidMorphConfig = field(default_factory=HumanoidMorphConfig)
    dog_morph: DogMorphConfig = field(default_factory=DogMorphConfig)
    run: RunConfig = field(default_factory=RunConfig)


def _filter_known(cls: type, raw: Dict[str, Any], section: str) -> Dict[str, Any]:
    """Drops (with a warning) keys that the dataclass does not define."""
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        warnings.warn(f"Ignoring unknown config keys in [{section}]: {unknown}")
    return {k: v for k, v in raw.items() if k in known}


def config_from_dict(raw: Dict[str, Any]) -> SystemConfig:
    """Builds a SystemConfig from a (YAML-style) nested dictionary."""
    la_raw = _filter_known(LAMCTSConfig, dict(raw.get("la_mcts", {}) or {}), "la_mcts")
    if "log_std_bounds" in la_raw:
        la_raw["log_std_bounds"] = tuple(la_raw["log_std_bounds"])

    brl_raw = _filter_known(BRLConfig, dict(raw.get("brl", {}) or {}), "brl")

    ant_in = dict(raw.get("ant_morph", {}) or {})
    if "pure_raw_reward" in ant_in:
        alias_val = ant_in.pop("pure_raw_reward")
        ant_in.setdefault("pure_raw_reward_mode", alias_val)
    if "pure_velocity_mode" in ant_in:
        alias_vel = ant_in.pop("pure_velocity_mode")
        ant_in.setdefault("pure_velocity_reward_mode", alias_vel)
    ant_raw = _filter_known(AntMorphConfig, ant_in, "ant_morph")
    if "healthy_z_range" in ant_raw:
        ant_raw["healthy_z_range"] = tuple(ant_raw["healthy_z_range"])

    hum_raw = _filter_known(HumanoidMorphConfig, dict(raw.get("humanoid_morph", {}) or {}), "humanoid_morph")
    if "healthy_z_range" in hum_raw:
        hum_raw["healthy_z_range"] = tuple(hum_raw["healthy_z_range"])

    dog_raw = _filter_known(DogMorphConfig, dict(raw.get("dog_morph", {}) or {}), "dog_morph")
    if "healthy_z_range" in dog_raw:
        dog_raw["healthy_z_range"] = tuple(dog_raw["healthy_z_range"])

    run_raw = _filter_known(RunConfig, dict(raw.get("run", {}) or {}), "run")

    return SystemConfig(
        la_mcts=LAMCTSConfig(**la_raw),
        brl=BRLConfig(**brl_raw),
        ant_morph=AntMorphConfig(**ant_raw),
        humanoid_morph=HumanoidMorphConfig(**hum_raw),
        dog_morph=DogMorphConfig(**dog_raw),
        run=RunConfig(**run_raw),
    )


def config_to_dict(cfg: SystemConfig) -> Dict[str, Any]:
    """Converts a SystemConfig into a plain, YAML-serializable nested dictionary."""

    def _plain(v: Any) -> Any:
        if isinstance(v, tuple):
            return [_plain(x) for x in v]
        if isinstance(v, dict):
            return {k: _plain(x) for k, x in v.items()}
        if hasattr(v, "item"):  # numpy scalars
            return v.item()
        return v

    return {k: _plain(v) for k, v in asdict(cfg).items()}


def load_config(path: str | Path = "config/default_config.yaml") -> SystemConfig:
    """Loads SystemConfig from a YAML file. Raises FileNotFoundError if missing."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Config file not found: '{cfg_path}'. Please pass a valid YAML path (e.g. 'config/default_config.yaml')."
        )
    with cfg_path.open("r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f) or {}
    return config_from_dict(raw)


def save_config(
    cfg: SystemConfig, path: str | Path, header_comment: Optional[str] = None
) -> Path:
    """Writes a SystemConfig to YAML, optionally prefixed by a '#' comment header."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(config_to_dict(cfg), sort_keys=False, default_flow_style=None)
    header = ""
    if header_comment:
        header = "".join(f"# {line}".rstrip() + "\n" for line in header_comment.splitlines())
        header += "\n"
    out_path.write_text(header + body, encoding="utf-8")
    return out_path


def resolve_ant_brl_config(cfg: SystemConfig) -> SystemConfig:
    """Resolves BRL Tweaker/Balancer num_params for Ant variable_leg_positions while keeping Actor context_dim=18."""
    from dataclasses import replace

    p_cur = int(cfg.brl.num_params)
    if bool(getattr(cfg.ant_morph, "variable_leg_positions", False)):
        if p_cur == 18:
            return replace(cfg, brl=replace(cfg.brl, num_params=20))
        return cfg
    if p_cur == 20:
        return replace(cfg, brl=replace(cfg.brl, num_params=18))
    return cfg

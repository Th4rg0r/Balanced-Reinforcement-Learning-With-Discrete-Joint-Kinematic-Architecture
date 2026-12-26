"""End-to-End Training and Benchmark Verification Script for LA-MCTS + BRL on Ant-v5."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning, module="gymnasium.*")
import numpy as np
import torch

from ant_morph_env.wrapper import MorphologicalAntBRLWrapper
from brl_core.balancer import DDPGBalancer
from brl_core.orchestrator import BRLTrainingOrchestrator
from brl_core.tweaker import StochasticTweakerActorCritic
from config import SystemConfig, config_from_dict, config_to_dict, load_config, resolve_ant_brl_config
from la_mcts.agent import LatentActionMCTSAgent


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def format_time_duration(seconds: float) -> str:
    """Formats a duration in seconds to a compact, human-readable string."""
    if seconds < 0:
        return "0s"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m}m {s:02d}s"
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m"


def evaluate_benchmark_suite(
    agent: LatentActionMCTSAgent,
    env: MorphologicalAntBRLWrapper,
    max_steps: int = 200,
    verbose: bool = True,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluates the agent deterministically on Standard Ant (v5/v4) and the OOD Creature Suite."""
    std_name = (
        "Standard-Ant-v5"
        if getattr(env, "env_id", "Ant-v5").startswith("Ant-v5")
        else "Standard-Ant-v4"
    )
    suite_specs: Dict[str, Dict[str, Any]] = {
        std_name: {
            "tweak": np.zeros(12, dtype=np.float32),
            "num_legs": 4,
        },
        "Hexapod-Ant": {
            "tweak": np.array(
                [300, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 400], dtype=np.float32
            ),
            "num_legs": 6,
        },
    }

    saved_ctx = agent.current_context.copy() * 1000.0
    saved_mask = agent.current_action_mask.copy()
    saved_kin = (
        agent.current_limb_kinematics.copy()
        if agent.current_limb_kinematics is not None
        else None
    )
    saved_jr = getattr(agent, "_joint_ranges_rad", None)
    if saved_jr is not None:
        saved_jr = saved_jr.copy()

    results: Dict[str, Dict[str, float]] = {}
    try:
        for name, spec in suite_specs.items():
            obs, info = env.reset(
                options={
                    "tweak_vector": spec["tweak"],
                    "num_legs": spec["num_legs"],
                    "eval_mode": True,
                }
            )
            morph_mask = info.get(
                "morphology_mask",
                np.ones(agent.cfg.max_action_dim, dtype=np.float32),
            )
            agent.set_episode_context(
                tweak_vector=info.get("perceived_tweak_vector", spec["tweak"]),
                action_mask=morph_mask,
                limb_kinematics=info.get("limb_kinematics"),
                joint_ranges_rad=info.get("joint_ranges_rad"),
            )

            ep_return = 0.0
            steps = 0
            last_info = info
            while steps < max_steps:
                action = agent.select_action(
                    obs, deterministic=True, limb_kinematics=last_info.get("limb_kinematics")
                )
                obs, reward, terminated, truncated, last_info = env.step(action)
                if getattr(env, "pure_velocity_reward_mode", False) and "pure_vel_reward" in last_info:
                    ep_return += float(last_info["pure_vel_reward"])
                else:
                    ep_return += float(last_info.get("raw_env_reward", reward))
                steps += 1
                if terminated or truncated:
                    break

            brl_m = last_info.get("brl_metrics", {})
            results[name] = {
                "return": float(ep_return),
                "steps": float(steps),
                "x_velocity": float(brl_m.get("x_velocity", 0.0)),
                "total_distance": float(brl_m.get("total_distance", 0.0)),
            }
            dist_val = float(brl_m.get("total_distance", 0.0))
            vel_val = float(brl_m.get("x_velocity", 0.0))
            suite_line = (
                f"    * {name:<16}: Return = {ep_return:+7.2f} | Steps = {steps:4d}/{max_steps} | "
                f"Dist = {dist_val:+6.2f}m | Vel = {vel_val:+6.3f} m/s"
            )
            if verbose:
                print(suite_line, flush=True)
            if log_fn is not None:
                log_fn(suite_line)
    finally:
        agent.set_episode_context(
            tweak_vector=saved_ctx,
            action_mask=saved_mask,
            limb_kinematics=saved_kin,
            joint_ranges_rad=saved_jr,
        )

    return results


def count_agent_parameters(
    agent: LatentActionMCTSAgent,
    tweaker: StochasticTweakerActorCritic,
    balancer: DDPGBalancer,
) -> int:
    """Counts total trainable parameters across Agent, Tweaker, and Balancer."""
    modules = [
        agent.backbone,
        agent.actor_head,
        agent.critic_head,
        agent.rep_trainer,
        tweaker,
        balancer,
    ]
    return int(
        sum(
            p.numel()
            for m in modules
            for p in m.parameters()
            if p.requires_grad
        )
    )


def compute_composite_benchmark_score(
    bench_results: Dict[str, Dict[str, float]],
    objective_mode: str = "mixed",
) -> float:
    """Computes scalar benchmark score from evaluate_benchmark_suite output.

    Args:
        bench_results: Mapping from creature suite name to metrics dict.
        objective_mode: 'mixed' (0.5 * Standard-Ant + 0.5 * mean OOD),
                        'standard' (Standard-Ant only), or 'ood' (mean OOD only).
    """
    std_key = next(
        (k for k in ("Standard-Ant-v5", "Standard-Ant-v4", "Standard-Ant") if k in bench_results),
        "Standard-Ant-v5",
    )
    std_ret = float(bench_results.get(std_key, {}).get("return", 0.0))
    ood_keys = [
        k
        for k in bench_results.keys()
        if k not in ("Standard-Ant-v5", "Standard-Ant-v4", "Standard-Ant")
    ]
    ood_ret = (
        float(np.mean([bench_results[k]["return"] for k in ood_keys]))
        if ood_keys
        else std_ret
    )
    if objective_mode == "standard":
        return std_ret
    if objective_mode == "ood":
        return ood_ret
    return 0.5 * std_ret + 0.5 * ood_ret


def _atomic_replace_with_retry(
    src: Path,
    dst: Path,
    max_attempts: int = 12,
    initial_delay: float = 0.05,
) -> None:
    """Atomically replaces `dst` with `src`, retrying transient Windows file locks."""
    for attempt in range(max_attempts):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if attempt == max_attempts - 1:
                raise
            time.sleep(min(0.5, initial_delay * (2**attempt)))


def save_training_checkpoint(
    path: str | Path,
    seed: int,
    episode: int,
    total_env_steps: int,
    cfg: SystemConfig,
    agent: LatentActionMCTSAgent,
    tweaker: StochasticTweakerActorCritic,
    balancer: DDPGBalancer,
    orchestrator: BRLTrainingOrchestrator,
    benchmark_metrics: Optional[Dict[str, Dict[str, float]]] = None,
    composite_score: Optional[float] = None,
) -> Path:
    """Saves a complete, self-contained PyTorch checkpoint (.pt) for Agent, Tweaker, and Balancer."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "seed": int(seed),
        "episode": int(episode),
        "total_env_steps": int(total_env_steps),
        "config": config_to_dict(cfg),
        "agent_state_dict": agent.state_dict(),
        "tweaker_state_dict": tweaker.state_dict(),
        "tweaker_optimizer_state_dict": tweaker.optimizer.state_dict(),
        "balancer_state_dict": balancer.state_dict(),
        "balancer_actor_optimizer_state_dict": balancer.actor_optimizer.state_dict(),
        "balancer_critic_optimizer_state_dict": balancer.critic_optimizer.state_dict(),
        "balancer_meta": {
            "last_limits": balancer.last_limits.tolist(),
            "last_budget": float(balancer.last_budget),
            "last_costs": balancer.last_costs.tolist(),
            "last_tweak": balancer.last_tweak.tolist(),
            "recent_returns": list(balancer.replay_buffer.recent_returns),
            "recent_failures": list(balancer.replay_buffer.recent_failures),
            "recent_tweaks": [t.tolist() for t in balancer.replay_buffer.recent_tweaks],
        },
        "win_evaluator": {
            "ema_win_rate": float(orchestrator.win_evaluator.ema_win_rate),
            "r_ref": float(orchestrator.win_evaluator.r_ref),
            "episodes_evaluated": int(orchestrator.win_evaluator.episodes_evaluated),
        },
        "warmup_state": {
            "warmup_calibrated": bool(orchestrator._warmup_calibrated),
            "warmup_returns": [float(x) for x in orchestrator._warmup_returns],
            "warmup_survival_steps": [int(x) for x in orchestrator._warmup_survival_steps],
            "warmup_velocities": [float(x) for x in orchestrator._warmup_velocities],
        },
        "vel_curriculum": {
            "mode": "return",
            "target_return": float(getattr(orchestrator.env, "target_return", 0.0)),
            "current_return": float(getattr(orchestrator.env, "current_return", 0.0)),
            "recent_ep_returns": list(
                getattr(orchestrator.env, "_recent_ep_returns", [])
            ),
            "target_vel": float(getattr(orchestrator.env, "target_vel", 0.0)),
            "current_vel": float(getattr(orchestrator.env, "current_vel", 0.0)),
            "recent_ep_velocities": list(
                getattr(orchestrator.env, "_recent_ep_velocities", [])
            ),
        },
        "benchmark_metrics": benchmark_metrics or {},
        "composite_score": float(composite_score) if composite_score is not None else None,
    }
    tmp_path = ckpt_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    _atomic_replace_with_retry(tmp_path, ckpt_path)
    return ckpt_path


def save_progress_metadata(
    path: str | Path,
    metadata: Dict[str, Any],
) -> Path:
    """Saves atomic progress metadata JSON for crash recovery and status tracking."""
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    _atomic_replace_with_retry(tmp_path, target_path)
    return target_path


def load_progress_metadata(path: str | Path) -> Dict[str, Any]:
    """Loads saved progress metadata JSON if present."""
    target_path = Path(path)
    if not target_path.exists():
        return {}
    try:
        with target_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def load_training_checkpoint(
    path: str | Path,
    device: str = "cpu",
) -> Tuple[
    LatentActionMCTSAgent,
    StochasticTweakerActorCritic,
    DDPGBalancer,
    SystemConfig,
    Dict[str, Any],
]:
    """Loads a saved `.pt` checkpoint and returns instantiated `(agent, tweaker, balancer, cfg, payload)`."""
    ckpt_path = Path(path)
    payload: Dict[str, Any] = torch.load(
        ckpt_path, map_location=torch.device(device), weights_only=False
    )
    cfg = resolve_ant_brl_config(config_from_dict(payload.get("config", {})))
    la_cfg = replace(
        cfg.la_mcts,
        max_action_dim=cfg.ant_morph.max_action_capacity,
    )
    cfg = replace(cfg, la_mcts=la_cfg)

    agent = LatentActionMCTSAgent(config=cfg.la_mcts, device=device)
    tweaker = StochasticTweakerActorCritic(config=cfg.brl, device=device)
    balancer = DDPGBalancer(config=cfg.brl, device=device)

    if "agent_state_dict" in payload:
        agent.load_state_dict(payload["agent_state_dict"])
    agent.total_transitions_observed = max(
        getattr(agent, "total_transitions_observed", 0),
        int(payload.get("total_env_steps", 0)),
    )
    saved_diag = payload.get("agent_state_dict", {}).get("diagnostics", {})
    if "exploration_progress" in saved_diag:
        agent.set_exploration_progress(float(saved_diag["exploration_progress"]))
    elif "vel_curriculum" in payload:
        vc = payload["vel_curriculum"]
        cur_ret = max(0.0, float(vc.get("current_return", 0.0)))
        exp_ref = max(1e-6, float(getattr(cfg.ant_morph, "exploration_return_ref", 3000.0)))
        agent.set_exploration_progress(float(np.clip(cur_ret / exp_ref, 0.0, 1.0)))
    if "tweaker_state_dict" in payload:
        tweaker.load_compatible_state_dict(
            payload["tweaker_state_dict"],
            payload.get("tweaker_optimizer_state_dict"),
        )
    if "balancer_state_dict" in payload:
        balancer.load_compatible_state_dict(
            payload["balancer_state_dict"],
            payload.get("balancer_actor_optimizer_state_dict"),
            payload.get("balancer_critic_optimizer_state_dict"),
        )
    if "balancer_meta" in payload:
        balancer.load_compatible_meta(payload["balancer_meta"])
    return agent, tweaker, balancer, cfg, payload


def run_single_seed(
    seed: int,
    cfg: SystemConfig,
    episodes: int,
    max_steps: int,
    eval_interval: int,
    device: str = "cpu",
    seed_idx: int = 0,
    total_seeds: int = 1,
    verbose: bool = True,
    eval_callback: Optional[
        Callable[[int, Dict[str, Dict[str, float]], Dict[str, Any]], bool]
    ] = None,
    max_gpu_mem_gb: float = 0.0,
    checkpoint_dir: Optional[str | Path] = None,
    checkpoint_interval: int = 0,
    resume: bool = False,
    step_milestones: Optional[List[int]] = None,
    log_file: Optional[str | Path] = None,
    progress_jsonl_file: Optional[str | Path] = None,
    parallel_mode: bool = False,
) -> Dict[str, Any]:
    """Runs the 3-phase BRL + LA-MCTS training pipeline for a single random seed.

    If eval_callback is provided, it is invoked after each benchmark evaluation as
    `should_prune = eval_callback(ep, benchmark_evals[ep], telemetry)` and stops early
    when it returns True.
    """
    set_global_seed(seed)
    seed_start_time = time.time()

    log_path: Optional[Path] = Path(log_file) if log_file is not None else None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    jsonl_path: Optional[Path] = Path(progress_jsonl_file) if progress_jsonl_file is not None else None
    if jsonl_path is not None:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def log_line(msg: str, to_console: bool = True) -> None:
        if log_path is not None:
            try:
                with log_path.open("a", encoding="utf-8") as f:
                    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                    f.write(f"[{ts}] {msg}\n")
            except Exception:
                pass
        if to_console and verbose:
            sys.stdout.write(msg + "\n")
            sys.stdout.flush()

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        if cfg.run.gpu_mem_fraction > 0.0:
            try:
                torch.cuda.set_per_process_memory_fraction(
                    min(0.95, float(cfg.run.gpu_mem_fraction))
                )
            except Exception:
                pass

    if verbose and not parallel_mode:
        print("\n" + "=" * 80)
        print(f"  >>> SEED {seed_idx + 1}/{total_seeds} (Seed value: {seed}) | {episodes} Episodes on {device}")
        print("=" * 80, flush=True)

    # Use max_action_capacity = 12 so the agent seamlessly handles 3-, 4-, and 6-legged creatures
    cfg = resolve_ant_brl_config(cfg)
    la_cfg = replace(
        cfg.la_mcts,
        max_action_dim=cfg.ant_morph.max_action_capacity,
    )

    # Scale R_ref, benchmark_r_ref, and tau_s proportionally to max_steps
    nominal_max_steps = cfg.ant_morph.max_episode_steps
    step_scale = max_steps / float(nominal_max_steps) if nominal_max_steps > 0 else 1.0

    brl_cfg = cfg.brl
    if step_scale != 1.0:
        brl_cfg = replace(
            brl_cfg,
            initial_r_ref=max(10.0, cfg.brl.initial_r_ref * step_scale),
            benchmark_r_ref=max(50.0, cfg.brl.benchmark_r_ref * step_scale),
            tau_s=max(10.0, cfg.brl.tau_s * step_scale),
        )

    # Scale warmup and BRL phases proportionally if episodes is overridden
    if episodes < cfg.brl.total_episodes:
        ep_ratio = episodes / float(cfg.brl.total_episodes)
        scaled_warmup = max(2, int(round(cfg.brl.warmup_episodes * ep_ratio)))
        scaled_brl = max(scaled_warmup + 1, int(round(cfg.brl.brl_episodes * ep_ratio)))
        brl_cfg = replace(
            brl_cfg,
            warmup_episodes=scaled_warmup,
            brl_episodes=scaled_brl,
            total_episodes=episodes,
        )

    sys_cfg = replace(cfg, la_mcts=la_cfg, brl=brl_cfg)

    env = MorphologicalAntBRLWrapper(
        env_id=sys_cfg.ant_morph.env_id,
        use_contact_forces=sys_cfg.ant_morph.use_contact_forces,
        xml_rebuild_threshold=sys_cfg.ant_morph.xml_rebuild_threshold,
        max_action_capacity=sys_cfg.ant_morph.max_action_capacity,
        fixed_action_space=True,
        default_num_legs=sys_cfg.ant_morph.default_num_legs,
        healthy_z_range=sys_cfg.ant_morph.healthy_z_range,
        action_ema_alpha=sys_cfg.ant_morph.action_ema_alpha,
        action_smoothness_coef=sys_cfg.ant_morph.action_smoothness_coef,
        action_smoothness_end_step=sys_cfg.ant_morph.action_smoothness_end_step,
        action_smoothness_log_shape=sys_cfg.ant_morph.action_smoothness_log_shape,
        benchmark_vel_ref=sys_cfg.ant_morph.benchmark_vel_ref,
        torque_return_ref=sys_cfg.ant_morph.torque_return_ref,
        exploration_return_ref=sys_cfg.ant_morph.exploration_return_ref,
        vel_std_threshold=sys_cfg.ant_morph.vel_std_threshold,
        vel_shift_factor=sys_cfg.ant_morph.vel_shift_factor,
        upside_down_time_limit=sys_cfg.ant_morph.upside_down_time_limit,
        upside_down_penalty=sys_cfg.ant_morph.upside_down_penalty,
        min_healthy_vel=sys_cfg.ant_morph.min_healthy_vel,
        stationary_penalty_coef=sys_cfg.ant_morph.stationary_penalty_coef,
        stationary_vel_window=sys_cfg.ant_morph.stationary_vel_window,
        forward_reward_weight=sys_cfg.ant_morph.forward_reward_weight,
        ctrl_cost_weight=sys_cfg.ant_morph.ctrl_cost_weight,
        forward_return_ref=sys_cfg.ant_morph.forward_return_ref,
        pure_velocity_reward_mode=sys_cfg.ant_morph.pure_velocity_reward_mode,
        pure_raw_reward_mode=getattr(sys_cfg.ant_morph, "pure_raw_reward_mode", False),
        pure_vel_min_threshold=sys_cfg.ant_morph.pure_vel_min_threshold,
        pure_vel_start_return_ref=sys_cfg.ant_morph.pure_vel_start_return_ref,
        pure_vel_end_return_ref=sys_cfg.ant_morph.pure_vel_end_return_ref,
        random_leg_count=getattr(sys_cfg.ant_morph, "random_leg_count", True),
        train_num_legs_min=getattr(sys_cfg.ant_morph, "train_num_legs_min", 3),
        train_num_legs_max=getattr(sys_cfg.ant_morph, "train_num_legs_max", 5),
        random_leg_angles=getattr(sys_cfg.ant_morph, "random_leg_angles", True),
        leg_sector_margin=getattr(sys_cfg.ant_morph, "leg_sector_margin", 0.08),
        random_spawn_yaw=getattr(sys_cfg.ant_morph, "random_spawn_yaw", True),
        variable_leg_positions=getattr(sys_cfg.ant_morph, "variable_leg_positions", False),
        leg_pos_max_shift_x_deg=getattr(sys_cfg.ant_morph, "leg_pos_max_shift_x_deg", 2.0),
        leg_pos_max_shift_y_deg=getattr(sys_cfg.ant_morph, "leg_pos_max_shift_y_deg", 2.0),
    )

    agent = LatentActionMCTSAgent(config=sys_cfg.la_mcts, device=device)
    tweaker = StochasticTweakerActorCritic(config=sys_cfg.brl, device=device)
    balancer = DDPGBalancer(config=sys_cfg.brl, device=device)
    param_count = count_agent_parameters(agent, tweaker, balancer)

    orchestrator = BRLTrainingOrchestrator(
        env=env,
        agent=agent,
        tweaker=tweaker,
        balancer=balancer,
        config=sys_cfg,
    )

    seed_ckpt_dir: Optional[Path] = None
    if checkpoint_dir is not None:
        seed_ckpt_dir = Path(checkpoint_dir) / f"seed_{seed}"
        seed_ckpt_dir.mkdir(parents=True, exist_ok=True)

    episode_logs: List[Dict[str, Any]] = []
    benchmark_evals: Dict[int, Dict[str, Dict[str, float]]] = {}
    completed_episodes = 0
    total_env_steps = 0
    resume_count = 0
    is_resumed = False
    step_milestones_reached: set[int] = set()
    periodic_checkpoint_paths: List[str] = []
    milestone_checkpoint_paths: Dict[str, str] = {}
    best_composite_score = float("-inf")
    best_checkpoint_path: Optional[str] = None
    final_checkpoint_path: Optional[str] = None
    pruned = False
    mem_exceeded = False

    if resume and seed_ckpt_dir is not None:
        prog_f = seed_ckpt_dir / "progress.json"
        prev_prog = load_progress_metadata(prog_f)

        ckpt_to_resume: Optional[Path] = None
        latest_pt = seed_ckpt_dir / "latest_checkpoint.pt"
        if latest_pt.exists():
            ckpt_to_resume = latest_pt
        else:
            ep_ckpts = sorted(
                seed_ckpt_dir.glob("checkpoint_ep_*.pt"),
                key=lambda p: int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else -1,
            )
            if ep_ckpts:
                ckpt_to_resume = ep_ckpts[-1]
            elif (seed_ckpt_dir / "final_model.pt").exists():
                ckpt_to_resume = seed_ckpt_dir / "final_model.pt"
            elif (seed_ckpt_dir / "best_model.pt").exists():
                ckpt_to_resume = seed_ckpt_dir / "best_model.pt"

        if ckpt_to_resume is not None:
            is_resumed = True
            resume_count = int(prev_prog.get("resume_count", 0)) + 1
            step_milestones_reached = set(prev_prog.get("step_milestones_reached", []))

            _, _, _, _, payload = load_training_checkpoint(ckpt_to_resume, device=device)
            completed_episodes = int(payload.get("episode", 0))
            total_env_steps = int(payload.get("total_env_steps", 0))
            env.set_total_env_steps(total_env_steps)
            if payload.get("composite_score") is not None:
                best_composite_score = float(payload["composite_score"])
            if (seed_ckpt_dir / "best_model.pt").exists():
                best_checkpoint_path = str(seed_ckpt_dir / "best_model.pt")

            if "agent_state_dict" in payload:
                agent.load_state_dict(payload["agent_state_dict"])
            agent.total_transitions_observed = max(
                getattr(agent, "total_transitions_observed", 0),
                total_env_steps,
            )
            if "tweaker_state_dict" in payload:
                tweaker.load_compatible_state_dict(
                    payload["tweaker_state_dict"],
                    payload.get("tweaker_optimizer_state_dict"),
                )
            if "balancer_state_dict" in payload:
                balancer.load_compatible_state_dict(
                    payload["balancer_state_dict"],
                    payload.get("balancer_actor_optimizer_state_dict"),
                    payload.get("balancer_critic_optimizer_state_dict"),
                )

            if "win_evaluator" in payload:
                we_d = payload["win_evaluator"]
                orchestrator.win_evaluator.ema_win_rate = float(we_d.get("ema_win_rate", orchestrator.win_evaluator.ema_win_rate))
                orchestrator.win_evaluator.r_ref = float(we_d.get("r_ref", orchestrator.win_evaluator.r_ref))
                orchestrator.win_evaluator.episodes_evaluated = int(we_d.get("episodes_evaluated", orchestrator.win_evaluator.episodes_evaluated))

            if "warmup_state" in payload:
                ws_d = payload["warmup_state"]
                orchestrator._warmup_calibrated = bool(
                    ws_d.get("warmup_calibrated", orchestrator._warmup_calibrated)
                )
                if "warmup_returns" in ws_d:
                    orchestrator._warmup_returns = [float(x) for x in ws_d["warmup_returns"]]
                if "warmup_survival_steps" in ws_d:
                    orchestrator._warmup_survival_steps = [int(x) for x in ws_d["warmup_survival_steps"]]
                if "warmup_velocities" in ws_d:
                    orchestrator._warmup_velocities = [float(x) for x in ws_d["warmup_velocities"]]

            if "vel_curriculum" in payload:
                vc_d = payload["vel_curriculum"]
                if vc_d.get("mode") == "return" or "recent_ep_returns" in vc_d:
                    env.target_return = max(0.0, float(vc_d.get("target_return", env.target_return)))
                    env.current_return = max(0.0, float(vc_d.get("current_return", env.current_return)))
                    if "recent_ep_returns" in vc_d:
                        env._recent_ep_returns.clear()
                        for r_item in vc_d["recent_ep_returns"]:
                            env._recent_ep_returns.append(max(0.0, float(r_item)))
                elif "balancer_meta" in payload and "recent_returns" in payload["balancer_meta"]:
                    # Migrate legacy velocity checkpoint using saved recent_returns from balancer_meta
                    rec_rets = [max(0.0, float(r)) for r in payload["balancer_meta"]["recent_returns"]]
                    env._recent_ep_returns.clear()
                    for r_item in rec_rets[-20:]:
                        env._recent_ep_returns.append(r_item)
                    if len(env._recent_ep_returns) > 0:
                        mean_r = float(np.mean(env._recent_ep_returns))
                        env.target_return = max(0.0, mean_r)
                        env.current_return = max(0.0, mean_r)

            if "balancer_meta" in payload:
                balancer.load_compatible_meta(payload["balancer_meta"])

    start_ep = completed_episodes + 1
    if start_ep > episodes:
        skip_msg = (
            f"[Seed {seed} ({seed_idx + 1}/{total_seeds})] Already completed {completed_episodes}/{episodes} episodes "
            f"({total_env_steps:,} total env steps). Target reached; skipping."
        )
        log_line(skip_msg, to_console=True)
        env.close()
        final_pt = str(seed_ckpt_dir / "final_model.pt") if (seed_ckpt_dir and (seed_ckpt_dir / "final_model.pt").exists()) else None
        return {
            "seed": seed,
            "episodes": episode_logs,
            "benchmarks": benchmark_evals,
            "final_ema_win_rate": orchestrator.win_evaluator.ema_win_rate,
            "param_count": param_count,
            "peak_gpu_mem_mb": 0.0,
            "total_env_steps": total_env_steps,
            "total_wall_sec": 0.0,
            "sec_per_step": 0.0,
            "pruned": False,
            "mem_exceeded": False,
            "best_composite_score": (
                float(best_composite_score) if best_composite_score > float("-inf") else None
            ),
            "best_checkpoint_path": best_checkpoint_path,
            "final_checkpoint_path": final_pt,
            "periodic_checkpoint_paths": periodic_checkpoint_paths,
            "milestone_checkpoint_paths": milestone_checkpoint_paths,
            "completed_episodes": completed_episodes,
            "target_episodes": episodes,
            "is_resumed": True,
            "resume_count": resume_count,
            "skipped": True,
        }

    if is_resumed:
        resume_msg = (
            f">>> [Seed {seed} ({seed_idx + 1}/{total_seeds})] Resuming at Episode {start_ep}/{episodes} "
            f"({episodes - completed_episodes} remaining, {total_env_steps:,} steps already taken) [Resume #{resume_count}]"
        )
        log_line(resume_msg, to_console=True)

    def _save_current_progress(curr_ep: int, latest_path: Optional[str] = None) -> None:
        if seed_ckpt_dir is None:
            return
        meta = {
            "seed": int(seed),
            "completed_episodes": int(curr_ep),
            "target_episodes": int(episodes),
            "remaining_episodes": max(0, int(episodes - curr_ep)),
            "total_env_steps": int(total_env_steps),
            "is_resumed": bool(is_resumed),
            "resume_count": int(resume_count),
            "best_composite_score": (
                float(best_composite_score) if best_composite_score > float("-inf") else None
            ),
            "best_checkpoint_path": best_checkpoint_path,
            "latest_checkpoint_path": latest_path or (str(seed_ckpt_dir / "latest_checkpoint.pt") if (seed_ckpt_dir / "latest_checkpoint.pt").exists() else None),
            "step_milestones_reached": sorted(list(step_milestones_reached)),
            "last_ema_win_rate": float(orchestrator.win_evaluator.ema_win_rate),
            "last_r_ref": float(orchestrator.win_evaluator.r_ref),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        save_progress_metadata(seed_ckpt_dir / "progress.json", meta)

    train_every = (
        int(sys_cfg.la_mcts.train_every_steps)
        if int(sys_cfg.la_mcts.train_every_steps) > 0
        else max(1, max_steps // 2)
    )

    for ep in range(start_ep, episodes + 1):
        ep_start_time = time.time()

        def step_callback(cur_step: int, total_step_limit: int, cur_return: float) -> None:
            if (
                verbose
                and not parallel_mode
                and sys.stdout.isatty()
                and (cur_step == 1 or cur_step % 25 == 0 or cur_step == total_step_limit)
            ):
                print(
                    f"\r  -> [Seed {seed_idx + 1}/{total_seeds} | Ep {ep:3d}/{episodes}] "
                    f"Step {cur_step:4d}/{total_step_limit} | Return: {cur_return:+7.2f}...",
                    end="",
                    flush=True,
                )

        prev_env_steps = total_env_steps
        summary = orchestrator.run_episode(
            episode_idx=ep,
            max_steps=max_steps,
            train_agent_every=train_every,
            step_callback=step_callback if (verbose and not parallel_mode) else None,
        )
        episode_logs.append(summary)
        ep_steps = int(summary.get("steps", 0))
        total_env_steps += ep_steps

        ep_duration = time.time() - ep_start_time
        session_elapsed = max(1e-6, time.time() - seed_start_time)
        session_eps_done = ep - start_ep + 1
        avg_ep_duration = session_elapsed / session_eps_done
        remaining_eps = episodes - ep
        seed_eta = remaining_eps * avg_ep_duration

        if use_cuda and max_gpu_mem_gb > 0.0:
            peak_gb = torch.cuda.max_memory_allocated() / (1024.0**3)
            if peak_gb > max_gpu_mem_gb:
                mem_exceeded = True
                pruned = True
                break

        win_tag = "WIN " if summary["win_indicator"] else "LOSS"
        loss_val = summary.get("loss_total", 0.0)
        loss_str = f"{loss_val:5.2f}" if loss_val != 0.0 else "  N/A"
        budget_val = summary.get("budget", 0.0)
        tweak_val = summary.get("mean_tweak", 0.0)
        r_ref_val = summary.get("r_ref", 0.0)
        dist_val = float(summary.get("total_distance", 0.0))
        vel_val = float(summary.get("x_velocity", 0.0))

        if parallel_mode:
            line = (
                f"[Seed {seed:2d} ({seed_idx + 1}/{total_seeds}) | Ep {ep:4d}/{episodes} | {total_env_steps:7,d} steps] "
                f"Ret: {summary['episode_return']:+6.1f} | AgRet: {float(summary.get('agent_episode_return', 0.0)):+6.1f} | Dist: {dist_val:+5.2f}m | Vel: {vel_val:+5.2f} m/s | "
                f"WinRate: {summary['ema_win_rate']:4.1%} [{win_tag}] | "
                f"Loss: {loss_str} | EpTime: {format_time_duration(ep_duration)} | ETA: {format_time_duration(seed_eta)}"
            )
            log_line(line, to_console=True)
        elif verbose:
            line = (
                f"\r[Seed {seed_idx + 1}/{total_seeds} | Ep {ep:3d}/{episodes}] "
                f"Steps: {summary['steps']:3d}/{max_steps} | "
                f"Return: {summary['episode_return']:+6.1f} (R_ref: {r_ref_val:4.0f}) | "
                f"AgRet: {float(summary.get('agent_episode_return', 0.0)):+6.1f} | "
                f"Dist: {dist_val:+5.2f}m | Vel: {vel_val:+5.2f} m/s | "
                f"WinRate: {summary['ema_win_rate']:4.1%} [{win_tag}] | "
                f"Budget: {budget_val:5.0f} | "
                f"Tweak: {tweak_val:4.1f} | "
                f"Loss: {loss_str} | "
                f"EpTime: {format_time_duration(ep_duration)} | "
                f"SeedETA: {format_time_duration(seed_eta)}"
            )
            print(f"{line:<125}", flush=True)
            log_line(line.lstrip("\r"), to_console=False)

        # Check step milestones (e.g. crossing 1M, 3M, 10M environment steps)
        if step_milestones:
            for ms in step_milestones:
                if ms not in step_milestones_reached and prev_env_steps < ms <= total_env_steps:
                    step_milestones_reached.add(ms)
                    ms_label = f"{ms // 1_000_000}M" if ms >= 1_000_000 else f"{ms // 1_000}k" if ms >= 1000 else str(ms)
                    ms_banner = (
                        f"\n{'=' * 80}\n"
                        f">>> [Seed {seed} ({seed_idx + 1}/{total_seeds}) | Ep {ep}] "
                        f"REACHED STEP MILESTONE: {ms:,} Environment Steps ({ms_label})!\n"
                        f"{'=' * 80}"
                    )
                    log_line(ms_banner, to_console=True)
                    ms_bench = evaluate_benchmark_suite(
                        agent=agent,
                        env=env,
                        max_steps=max_steps,
                        verbose=(verbose and not parallel_mode),
                        log_fn=lambda s: log_line(s, to_console=False),
                    )
                    env.set_total_env_steps(total_env_steps)
                    ms_score = compute_composite_benchmark_score(ms_bench)
                    benchmark_evals[ep] = ms_bench
                    if seed_ckpt_dir is not None:
                        ms_ckpt = save_training_checkpoint(
                            path=seed_ckpt_dir / f"checkpoint_step_{ms_label}.pt",
                            seed=seed,
                            episode=ep,
                            total_env_steps=total_env_steps,
                            cfg=sys_cfg,
                            agent=agent,
                            tweaker=tweaker,
                            balancer=balancer,
                            orchestrator=orchestrator,
                            benchmark_metrics=ms_bench,
                            composite_score=ms_score,
                        )
                        milestone_checkpoint_paths[str(ms)] = str(ms_ckpt)
                        log_line(f"    [Checkpoint] Saved Step Milestone ({ms_label}) -> {ms_ckpt}", to_console=True)

        if ep % eval_interval == 0 or ep == episodes:
            if verbose and not parallel_mode:
                print(f"  --- [Benchmark Evaluation @ Episode {ep}/{episodes}] ---", flush=True)
            eval_suite = evaluate_benchmark_suite(
                agent=agent,
                env=env,
                max_steps=max_steps,
                verbose=(verbose and not parallel_mode),
                log_fn=lambda s: log_line(s, to_console=False),
            )
            env.set_total_env_steps(total_env_steps)
            benchmark_evals[ep] = eval_suite
            cur_comp_score = compute_composite_benchmark_score(eval_suite)
            is_new_best = False
            if seed_ckpt_dir is not None and cur_comp_score >= best_composite_score:
                best_composite_score = cur_comp_score
                is_new_best = True
                best_ckpt = save_training_checkpoint(
                    path=seed_ckpt_dir / "best_model.pt",
                    seed=seed,
                    episode=ep,
                    total_env_steps=total_env_steps,
                    cfg=sys_cfg,
                    agent=agent,
                    tweaker=tweaker,
                    balancer=balancer,
                    orchestrator=orchestrator,
                    benchmark_metrics=eval_suite,
                    composite_score=cur_comp_score,
                )
                best_checkpoint_path = str(best_ckpt)
                if verbose and not parallel_mode:
                    print(
                        f"    [Checkpoint] New best composite score ({cur_comp_score:+.2f}) -> {best_ckpt}",
                        flush=True,
                    )
            if verbose and not parallel_mode:
                print(f"  " + "-" * 50, flush=True)

            if parallel_mode:
                std_k = next((k for k in ("Standard-Ant-v5", "Standard-Ant-v4", "Standard-Ant") if k in eval_suite), "Standard-Ant-v5")
                std_r = eval_suite.get(std_k, {}).get("return", 0.0)
                ood_ks = [k for k in eval_suite.keys() if k != std_k]
                ood_r = float(np.mean([eval_suite[k]["return"] for k in ood_ks])) if ood_ks else std_r
                best_tag = " [★ NEW BEST]" if is_new_best else ""
                eval_line = (
                    f">>> [Seed {seed:2d} ({seed_idx + 1}/{total_seeds}) | Eval @ Ep {ep:4d} ({total_env_steps:7,d} steps)] "
                    f"Score: {cur_comp_score:+6.2f} | Std-Ant: {std_r:+6.1f} | OOD: {ood_r:+6.1f}{best_tag}"
                )
                log_line(eval_line, to_console=True)

            if eval_callback is not None:
                elapsed_now = max(1e-6, time.time() - seed_start_time)
                peak_mb_now = (
                    float(torch.cuda.max_memory_allocated() / (1024.0**2))
                    if use_cuda
                    else 0.0
                )
                telemetry = {
                    "episode": ep,
                    "total_env_steps": total_env_steps,
                    "elapsed_sec": elapsed_now,
                    "sec_per_step": elapsed_now / max(1, total_env_steps),
                    "param_count": param_count,
                    "peak_gpu_mem_mb": peak_mb_now,
                    "ema_win_rate": orchestrator.win_evaluator.ema_win_rate,
                }
                if eval_callback(ep, benchmark_evals[ep], telemetry):
                    pruned = True
                    break

        if (
            seed_ckpt_dir is not None
            and checkpoint_interval > 0
            and ep % checkpoint_interval == 0
            and ep < episodes
        ):
            latest_bench = benchmark_evals.get(ep)
            latest_comp = (
                compute_composite_benchmark_score(latest_bench)
                if latest_bench is not None
                else None
            )
            ep_ckpt = save_training_checkpoint(
                path=seed_ckpt_dir / f"checkpoint_ep_{ep:04d}.pt",
                seed=seed,
                episode=ep,
                total_env_steps=total_env_steps,
                cfg=sys_cfg,
                agent=agent,
                tweaker=tweaker,
                balancer=balancer,
                orchestrator=orchestrator,
                benchmark_metrics=latest_bench,
                composite_score=latest_comp,
            )
            periodic_checkpoint_paths.append(str(ep_ckpt))
            log_line(f"  [Checkpoint] Saved milestone checkpoint -> {ep_ckpt}", to_console=not parallel_mode)

        # Maintain latest_checkpoint.pt
        latest_ckpt_str: Optional[str] = None
        if seed_ckpt_dir is not None and (ep % eval_interval == 0 or ep % 50 == 0 or ep == episodes):
            lat_bench = benchmark_evals.get(ep)
            lat_comp = (
                compute_composite_benchmark_score(lat_bench)
                if lat_bench is not None
                else None
            )
            lat_ckpt = save_training_checkpoint(
                path=seed_ckpt_dir / "latest_checkpoint.pt",
                seed=seed,
                episode=ep,
                total_env_steps=total_env_steps,
                cfg=sys_cfg,
                agent=agent,
                tweaker=tweaker,
                balancer=balancer,
                orchestrator=orchestrator,
                benchmark_metrics=lat_bench,
                composite_score=lat_comp,
            )
            latest_ckpt_str = str(lat_ckpt)

        # Update progress metadata JSON
        _save_current_progress(curr_ep=ep, latest_path=latest_ckpt_str)

        # Append to JSONL
        if jsonl_path is not None:
            try:
                rec = {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                    "seed": seed,
                    "episode": ep,
                    "steps": ep_steps,
                    "total_env_steps": total_env_steps,
                    "return": float(summary.get("episode_return", 0.0)),
                    "agent_return": float(summary.get("agent_episode_return", 0.0)),
                    "total_distance": float(summary.get("total_distance", 0.0)),
                    "x_velocity": float(summary.get("x_velocity", 0.0)),
                    "ema_win_rate": float(summary.get("ema_win_rate", 0.0)),
                    "win": bool(summary.get("win_indicator", False)),
                    "is_warmup": bool(summary.get("is_warmup", False)),
                    "warmup_rolling_vel": float(summary.get("warmup_rolling_vel", 0.0)),
                    "r_ref": float(summary.get("r_ref", 0.0)),
                    "budget": float(summary.get("budget", 0.0)),
                    "loss_total": float(summary.get("loss_total", 0.0)),
                    "ep_duration": float(ep_duration),
                }
                with jsonl_path.open("a", encoding="utf-8") as jf:
                    jf.write(json.dumps(rec) + "\n")
            except Exception:
                pass

    if seed_ckpt_dir is not None:
        last_ep = ep if 'ep' in locals() else completed_episodes
        final_bench = benchmark_evals.get(last_ep)
        final_comp = (
            compute_composite_benchmark_score(final_bench)
            if final_bench is not None
            else None
        )
        final_ckpt = save_training_checkpoint(
            path=seed_ckpt_dir / "final_model.pt",
            seed=seed,
            episode=last_ep,
            total_env_steps=total_env_steps,
            cfg=sys_cfg,
            agent=agent,
            tweaker=tweaker,
            balancer=balancer,
            orchestrator=orchestrator,
            benchmark_metrics=final_bench,
            composite_score=final_comp,
        )
        final_checkpoint_path = str(final_ckpt)
        latest_ckpt = save_training_checkpoint(
            path=seed_ckpt_dir / "latest_checkpoint.pt",
            seed=seed,
            episode=last_ep,
            total_env_steps=total_env_steps,
            cfg=sys_cfg,
            agent=agent,
            tweaker=tweaker,
            balancer=balancer,
            orchestrator=orchestrator,
            benchmark_metrics=final_bench,
            composite_score=final_comp,
        )
        if best_checkpoint_path is None:
            best_ckpt = save_training_checkpoint(
                path=seed_ckpt_dir / "best_model.pt",
                seed=seed,
                episode=last_ep,
                total_env_steps=total_env_steps,
                cfg=sys_cfg,
                agent=agent,
                tweaker=tweaker,
                balancer=balancer,
                orchestrator=orchestrator,
                benchmark_metrics=final_bench,
                composite_score=final_comp,
            )
            best_checkpoint_path = str(best_ckpt)
        _save_current_progress(curr_ep=last_ep, latest_path=str(latest_ckpt))

    env.close()
    total_wall_sec = max(1e-6, time.time() - seed_start_time)
    peak_gpu_mem_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0**2))
        if use_cuda
        else 0.0
    )

    if verbose:
        total_seed_dur = format_time_duration(total_wall_sec)
        finish_msg = (
            f"\n>>> Seed {seed_idx + 1}/{total_seeds} (Seed {seed}) finished in {total_seed_dur}! "
            f"Final EMA Win Rate: {orchestrator.win_evaluator.ema_win_rate:.1%}"
        )
        log_line(finish_msg, to_console=True)
        if final_checkpoint_path is not None:
            log_line(f"    Final Model : {final_checkpoint_path}", to_console=True)
            log_line(f"    Best Model  : {best_checkpoint_path}\n", to_console=True)

    return {
        "seed": seed,
        "episodes": episode_logs,
        "benchmarks": benchmark_evals,
        "final_ema_win_rate": orchestrator.win_evaluator.ema_win_rate,
        "param_count": param_count,
        "peak_gpu_mem_mb": peak_gpu_mem_mb,
        "total_env_steps": total_env_steps,
        "total_wall_sec": total_wall_sec,
        "sec_per_step": total_wall_sec / max(1, total_env_steps),
        "pruned": pruned,
        "mem_exceeded": mem_exceeded,
        "best_composite_score": (
            float(best_composite_score) if best_composite_score > float("-inf") else None
        ),
        "best_checkpoint_path": best_checkpoint_path,
        "final_checkpoint_path": final_checkpoint_path,
        "periodic_checkpoint_paths": periodic_checkpoint_paths,
        "milestone_checkpoint_paths": milestone_checkpoint_paths,
        "completed_episodes": ep if 'ep' in locals() else completed_episodes,
        "target_episodes": episodes,
        "is_resumed": is_resumed,
        "resume_count": resume_count,
    }


def generate_arena_phase_schedule(
    seeds: List[int],
) -> List[List[Tuple[int, Optional[int]]]]:
    """Generates a complete 1-factorization round-robin Phase schedule over `seeds`.

    In each round, seeds are partitioned into disjoint `(actor_seed, disciple_seed)` pairs
    (for even N = 2K, K active actors and K 1-on-1 observing disciples run per round).
    Across a full Phase:
      - Every ordered pair `(actor_seed, disciple_seed)` with `actor_seed != disciple_seed`
        occurs exactly once (total N * (N - 1) directed pairings).
      - Every seed spends half the rounds as Active Actor and half as Disciple.
      - For N = 4 (e.g. [42, 43, 44, 45]), Round 1 pairs `[(42, 44), (43, 45)]`, Round 2
        reverses to `[(44, 42), (45, 43)]`, and 6 rounds complete the 12 directed pairings.
      - For odd N >= 3, a `None` sentinel is used in the circle rotation so the unpaired seed
        executes a solo actor episode `(seed, None)` in both orientations of that matching,
        keeping all seeds synchronized in episode count while covering all N*(N-1) directed pairs.
    """
    seed_list = [int(s) for s in seeds]
    n = len(seed_list)
    if n <= 1:
        return [[(seed_list[0], None)]] if n == 1 else []

    if n == 4:
        s0, s1, s2, s3 = seed_list
        undirected_matchings: List[List[Tuple[int, Optional[int]]]] = [
            [(s0, s2), (s1, s3)],
            [(s0, s3), (s1, s2)],
            [(s0, s1), (s2, s3)],
        ]
    else:
        items: List[Optional[int]] = list(seed_list)
        if n % 2 == 1:
            items.append(None)
        m = len(items)
        half = m // 2
        fixed = items[0]
        rot = items[1:]
        undirected_matchings = []
        for _ in range(m - 1):
            ring = [fixed] + rot
            matching: List[Tuple[int, Optional[int]]] = []
            for i in range(half):
                a = ring[i]
                b = ring[m - 1 - i]
                if a is None and b is not None:
                    matching.append((b, None))
                elif a is not None:
                    matching.append((a, b))
            undirected_matchings.append(matching)
            rot = [rot[-1]] + rot[:-1]

    phase_rounds: List[List[Tuple[int, Optional[int]]]] = []
    for matching in undirected_matchings:
        forward_round: List[Tuple[int, Optional[int]]] = []
        reverse_round: List[Tuple[int, Optional[int]]] = []
        for a, b in matching:
            forward_round.append((a, b))
            if b is not None:
                reverse_round.append((b, a))
            else:
                reverse_round.append((a, None))
        phase_rounds.append(forward_round)
        phase_rounds.append(reverse_round)

    return phase_rounds


def run_arena_training(
    seeds: List[int],
    cfg: SystemConfig,
    episodes: int,
    max_steps: int,
    eval_interval: int,
    device: str = "cpu",
    verbose: bool = True,
    checkpoint_dir: Optional[str | Path] = None,
    checkpoint_interval: int = 0,
    resume: bool = False,
    step_milestones: Optional[List[int]] = None,
    log_dir: Optional[str | Path] = None,
    arena_episodes_per_match: int = 1,
    delay_during_warmup: bool = True,
    arena_start_episode: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Runs multi-seed Arena Mode co-training across `seeds` in phase-permuted actor/disciple rounds."""
    total_seeds = len(seeds)
    if total_seeds == 0:
        return []
    set_global_seed(seeds[0])

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    cfg = resolve_ant_brl_config(cfg)
    la_cfg = replace(
        cfg.la_mcts,
        max_action_dim=cfg.ant_morph.max_action_capacity,
    )
    nominal_max_steps = cfg.ant_morph.max_episode_steps
    step_scale = max_steps / float(nominal_max_steps) if nominal_max_steps > 0 else 1.0
    brl_cfg = cfg.brl
    if step_scale != 1.0:
        brl_cfg = replace(
            brl_cfg,
            initial_r_ref=max(10.0, cfg.brl.initial_r_ref * step_scale),
            benchmark_r_ref=max(50.0, cfg.brl.benchmark_r_ref * step_scale),
            tau_s=max(10.0, cfg.brl.tau_s * step_scale),
        )
    if episodes < cfg.brl.total_episodes:
        ep_ratio = episodes / float(cfg.brl.total_episodes)
        scaled_warmup = max(2, int(round(cfg.brl.warmup_episodes * ep_ratio)))
        scaled_brl = max(scaled_warmup + 1, int(round(cfg.brl.brl_episodes * ep_ratio)))
        brl_cfg = replace(
            brl_cfg,
            warmup_episodes=scaled_warmup,
            brl_episodes=scaled_brl,
            total_episodes=episodes,
        )
    sys_cfg = replace(cfg, la_mcts=la_cfg, brl=brl_cfg)
    eff_arena_start = (
        max(0, int(arena_start_episode))
        if arena_start_episode is not None
        else max(0, int(getattr(cfg.run, "arena_start_episode", 0)))
    )
    train_every = (
        int(sys_cfg.la_mcts.train_every_steps)
        if int(sys_cfg.la_mcts.train_every_steps) > 0
        else max(1, max_steps // 2)
    )

    log_root = Path(log_dir) if log_dir is not None else None
    if log_root is not None:
        log_root.mkdir(parents=True, exist_ok=True)

    seed_states: Dict[int, Dict[str, Any]] = {}
    for s_idx, seed in enumerate(seeds):
        set_global_seed(seed)
        env = MorphologicalAntBRLWrapper(
            env_id=sys_cfg.ant_morph.env_id,
            use_contact_forces=sys_cfg.ant_morph.use_contact_forces,
            xml_rebuild_threshold=sys_cfg.ant_morph.xml_rebuild_threshold,
            max_action_capacity=sys_cfg.ant_morph.max_action_capacity,
            fixed_action_space=True,
            default_num_legs=sys_cfg.ant_morph.default_num_legs,
            healthy_z_range=sys_cfg.ant_morph.healthy_z_range,
            action_ema_alpha=sys_cfg.ant_morph.action_ema_alpha,
            action_smoothness_coef=sys_cfg.ant_morph.action_smoothness_coef,
            action_smoothness_end_step=sys_cfg.ant_morph.action_smoothness_end_step,
            action_smoothness_log_shape=sys_cfg.ant_morph.action_smoothness_log_shape,
            benchmark_vel_ref=sys_cfg.ant_morph.benchmark_vel_ref,
            torque_return_ref=sys_cfg.ant_morph.torque_return_ref,
            exploration_return_ref=sys_cfg.ant_morph.exploration_return_ref,
            vel_std_threshold=sys_cfg.ant_morph.vel_std_threshold,
            vel_shift_factor=sys_cfg.ant_morph.vel_shift_factor,
            upside_down_time_limit=sys_cfg.ant_morph.upside_down_time_limit,
            upside_down_penalty=sys_cfg.ant_morph.upside_down_penalty,
            min_healthy_vel=sys_cfg.ant_morph.min_healthy_vel,
            stationary_penalty_coef=sys_cfg.ant_morph.stationary_penalty_coef,
            stationary_vel_window=sys_cfg.ant_morph.stationary_vel_window,
            forward_reward_weight=sys_cfg.ant_morph.forward_reward_weight,
            ctrl_cost_weight=sys_cfg.ant_morph.ctrl_cost_weight,
            forward_return_ref=sys_cfg.ant_morph.forward_return_ref,
            pure_velocity_reward_mode=sys_cfg.ant_morph.pure_velocity_reward_mode,
            pure_raw_reward_mode=getattr(sys_cfg.ant_morph, "pure_raw_reward_mode", False),
            pure_vel_min_threshold=sys_cfg.ant_morph.pure_vel_min_threshold,
            pure_vel_start_return_ref=sys_cfg.ant_morph.pure_vel_start_return_ref,
            pure_vel_end_return_ref=sys_cfg.ant_morph.pure_vel_end_return_ref,
            random_leg_count=getattr(sys_cfg.ant_morph, "random_leg_count", True),
            train_num_legs_min=getattr(sys_cfg.ant_morph, "train_num_legs_min", 3),
            train_num_legs_max=getattr(sys_cfg.ant_morph, "train_num_legs_max", 5),
            random_leg_angles=getattr(sys_cfg.ant_morph, "random_leg_angles", True),
            leg_sector_margin=getattr(sys_cfg.ant_morph, "leg_sector_margin", 0.08),
            random_spawn_yaw=getattr(sys_cfg.ant_morph, "random_spawn_yaw", True),
            variable_leg_positions=getattr(sys_cfg.ant_morph, "variable_leg_positions", False),
            leg_pos_max_shift_x_deg=getattr(sys_cfg.ant_morph, "leg_pos_max_shift_x_deg", 2.0),
            leg_pos_max_shift_y_deg=getattr(sys_cfg.ant_morph, "leg_pos_max_shift_y_deg", 2.0),
        )
        agent = LatentActionMCTSAgent(config=sys_cfg.la_mcts, device=device)
        tweaker = StochasticTweakerActorCritic(config=sys_cfg.brl, device=device)
        balancer = DDPGBalancer(config=sys_cfg.brl, device=device)
        param_count = count_agent_parameters(agent, tweaker, balancer)
        orchestrator = BRLTrainingOrchestrator(
            env=env,
            agent=agent,
            tweaker=tweaker,
            balancer=balancer,
            config=sys_cfg,
        )
        seed_ckpt_dir: Optional[Path] = None
        if checkpoint_dir is not None:
            seed_ckpt_dir = Path(checkpoint_dir) / f"seed_{seed}"
            seed_ckpt_dir.mkdir(parents=True, exist_ok=True)

        log_path = (log_root / f"seed_{seed}.log") if log_root is not None else None
        jsonl_path = (log_root / f"seed_{seed}_progress.jsonl") if log_root is not None else None

        st: Dict[str, Any] = {
            "seed": seed,
            "seed_idx": s_idx,
            "env": env,
            "agent": agent,
            "tweaker": tweaker,
            "balancer": balancer,
            "orchestrator": orchestrator,
            "param_count": param_count,
            "seed_ckpt_dir": seed_ckpt_dir,
            "log_path": log_path,
            "jsonl_path": jsonl_path,
            "episode_logs": [],
            "benchmark_evals": {},
            "completed_episodes": 0,
            "total_env_steps": 0,
            "resume_count": 0,
            "is_resumed": False,
            "step_milestones_reached": set(),
            "periodic_checkpoint_paths": [],
            "milestone_checkpoint_paths": {},
            "best_composite_score": float("-inf"),
            "best_checkpoint_path": None,
            "final_checkpoint_path": None,
            "start_time": time.time(),
            "start_ep": 1,
        }

        if resume and seed_ckpt_dir is not None:
            prog_f = seed_ckpt_dir / "progress.json"
            prev_prog = load_progress_metadata(prog_f)
            ckpt_to_resume: Optional[Path] = None
            latest_pt = seed_ckpt_dir / "latest_checkpoint.pt"
            if latest_pt.exists():
                ckpt_to_resume = latest_pt
            else:
                ep_ckpts = sorted(
                    seed_ckpt_dir.glob("checkpoint_ep_*.pt"),
                    key=lambda p: int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else -1,
                )
                if ep_ckpts:
                    ckpt_to_resume = ep_ckpts[-1]
                elif (seed_ckpt_dir / "final_model.pt").exists():
                    ckpt_to_resume = seed_ckpt_dir / "final_model.pt"
                elif (seed_ckpt_dir / "best_model.pt").exists():
                    ckpt_to_resume = seed_ckpt_dir / "best_model.pt"

            if ckpt_to_resume is not None:
                st["is_resumed"] = True
                st["resume_count"] = int(prev_prog.get("resume_count", 0)) + 1
                st["step_milestones_reached"] = set(prev_prog.get("step_milestones_reached", []))
                _, _, _, _, payload = load_training_checkpoint(ckpt_to_resume, device=device)
                st["completed_episodes"] = int(payload.get("episode", 0))
                st["total_env_steps"] = int(payload.get("total_env_steps", 0))
                st["start_ep"] = st["completed_episodes"] + 1
                env.set_total_env_steps(st["total_env_steps"])
                if payload.get("composite_score") is not None:
                    st["best_composite_score"] = float(payload["composite_score"])
                if (seed_ckpt_dir / "best_model.pt").exists():
                    st["best_checkpoint_path"] = str(seed_ckpt_dir / "best_model.pt")
                if "agent_state_dict" in payload:
                    agent.load_state_dict(payload["agent_state_dict"])
                agent.total_transitions_observed = max(
                    getattr(agent, "total_transitions_observed", 0),
                    st["total_env_steps"],
                )
                if "tweaker_state_dict" in payload:
                    tweaker.load_compatible_state_dict(
                        payload["tweaker_state_dict"],
                        payload.get("tweaker_optimizer_state_dict"),
                    )
                if "balancer_state_dict" in payload:
                    balancer.load_compatible_state_dict(
                        payload["balancer_state_dict"],
                        payload.get("balancer_actor_optimizer_state_dict"),
                        payload.get("balancer_critic_optimizer_state_dict"),
                    )
                if "balancer_meta" in payload:
                    balancer.load_compatible_meta(payload["balancer_meta"])
                if "win_evaluator" in payload:
                    we_d = payload["win_evaluator"]
                    orchestrator.win_evaluator.ema_win_rate = float(
                        we_d.get("ema_win_rate", orchestrator.win_evaluator.ema_win_rate)
                    )
                    orchestrator.win_evaluator.r_ref = float(
                        we_d.get("r_ref", orchestrator.win_evaluator.r_ref)
                    )
                    orchestrator.win_evaluator.episodes_evaluated = int(
                        we_d.get("episodes_evaluated", orchestrator.win_evaluator.episodes_evaluated)
                    )
                if "warmup_state" in payload:
                    ws_d = payload["warmup_state"]
                    orchestrator._warmup_calibrated = bool(
                        ws_d.get("warmup_calibrated", orchestrator._warmup_calibrated)
                    )
                    if "warmup_returns" in ws_d:
                        orchestrator._warmup_returns = [float(x) for x in ws_d["warmup_returns"]]
                    if "warmup_survival_steps" in ws_d:
                        orchestrator._warmup_survival_steps = [int(x) for x in ws_d["warmup_survival_steps"]]
                    if "warmup_velocities" in ws_d:
                        orchestrator._warmup_velocities = [float(x) for x in ws_d["warmup_velocities"]]
                if "vel_curriculum" in payload:
                    vc_d = payload["vel_curriculum"]
                    if vc_d.get("mode") == "return" or "recent_ep_returns" in vc_d:
                        env.target_return = max(0.0, float(vc_d.get("target_return", env.target_return)))
                        env.current_return = max(0.0, float(vc_d.get("current_return", env.current_return)))
                        if "recent_ep_returns" in vc_d:
                            env._recent_ep_returns.clear()
                            for r_item in vc_d["recent_ep_returns"]:
                                env._recent_ep_returns.append(max(0.0, float(r_item)))

        seed_states[seed] = st

    def _log_seed(st: Dict[str, Any], msg: str, to_console: bool = True) -> None:
        lp: Optional[Path] = st["log_path"]
        if lp is not None:
            try:
                with lp.open("a", encoding="utf-8") as f:
                    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                    f.write(f"[{ts}] {msg}\n")
            except Exception:
                pass
        if to_console and verbose:
            sys.stdout.write(msg + "\n")
            sys.stdout.flush()

    def _record_seed_episode_post(
        st: Dict[str, Any],
        summary: Dict[str, Any],
        ep_duration: float,
        role_label: str,
        partner_seed: Optional[int],
        phase_idx: int,
        round_idx: int,
    ) -> None:
        seed = st["seed"]
        s_idx = st["seed_idx"]
        ep = int(st["completed_episodes"])
        prev_env_steps = int(st["total_env_steps"])
        ep_steps = int(summary.get("steps", 0))
        total_env_steps = prev_env_steps + ep_steps
        st["total_env_steps"] = total_env_steps
        st["episode_logs"].append(summary)

        session_elapsed = max(1e-6, time.time() - float(st["start_time"]))
        session_eps_done = max(1, ep - int(st["start_ep"]) + 1)
        avg_ep_duration = session_elapsed / session_eps_done
        seed_eta = max(0, episodes - ep) * avg_ep_duration

        win_tag = "WIN " if summary["win_indicator"] else "LOSS"
        loss_val = summary.get("loss_total", 0.0)
        loss_str = f"{loss_val:5.2f}" if loss_val != 0.0 else "  N/A"
        dist_val = float(summary.get("total_distance", 0.0))
        vel_val = float(summary.get("x_velocity", 0.0))
        n_legs = int(summary.get("num_legs", 4))
        yaw_deg = math.degrees(float(summary.get("spawn_yaw", 0.0)))

        line = (
            f"[Arena P{phase_idx}R{round_idx} | Seed {seed:2d} ({s_idx + 1}/{total_seeds}) {role_label:<18} | "
            f"Ep {ep:4d}/{episodes} | {total_env_steps:7,d} steps | {n_legs}L @{yaw_deg:3.0f}deg] "
            f"Ret: {summary['episode_return']:+6.1f} | AgRet: {float(summary.get('agent_episode_return', 0.0)):+6.1f} | "
            f"Dist: {dist_val:+5.2f}m | Vel: {vel_val:+5.2f} m/s | "
            f"WinRate: {summary['ema_win_rate']:4.1%} [{win_tag}] | "
            f"Loss: {loss_str} | EpTime: {format_time_duration(ep_duration)} | ETA: {format_time_duration(seed_eta)}"
        )
        _log_seed(st, line, to_console=True)

        seed_ckpt_dir: Optional[Path] = st["seed_ckpt_dir"]
        env: MorphologicalAntBRLWrapper = st["env"]
        agent: LatentActionMCTSAgent = st["agent"]
        tweaker: StochasticTweakerActorCritic = st["tweaker"]
        balancer: DDPGBalancer = st["balancer"]
        orchestrator: BRLTrainingOrchestrator = st["orchestrator"]

        if step_milestones:
            for ms in step_milestones:
                if ms not in st["step_milestones_reached"] and prev_env_steps < ms <= total_env_steps:
                    st["step_milestones_reached"].add(ms)
                    ms_label = (
                        f"{ms // 1_000_000}M"
                        if ms >= 1_000_000
                        else f"{ms // 1_000}k"
                        if ms >= 1000
                        else str(ms)
                    )
                    ms_bench = evaluate_benchmark_suite(
                        agent=agent,
                        env=env,
                        max_steps=max_steps,
                        verbose=False,
                        log_fn=lambda s: _log_seed(st, s, to_console=False),
                    )
                    env.set_total_env_steps(total_env_steps)
                    ms_score = compute_composite_benchmark_score(ms_bench)
                    st["benchmark_evals"][ep] = ms_bench
                    if seed_ckpt_dir is not None:
                        ms_ckpt = save_training_checkpoint(
                            path=seed_ckpt_dir / f"checkpoint_step_{ms_label}.pt",
                            seed=seed,
                            episode=ep,
                            total_env_steps=total_env_steps,
                            cfg=sys_cfg,
                            agent=agent,
                            tweaker=tweaker,
                            balancer=balancer,
                            orchestrator=orchestrator,
                            benchmark_metrics=ms_bench,
                            composite_score=ms_score,
                        )
                        st["milestone_checkpoint_paths"][str(ms)] = str(ms_ckpt)
                        _log_seed(
                            st,
                            f"    [Checkpoint] Saved Step Milestone ({ms_label}) -> {ms_ckpt}",
                            to_console=True,
                        )

        if ep % eval_interval == 0 or ep == episodes:
            eval_suite = evaluate_benchmark_suite(
                agent=agent,
                env=env,
                max_steps=max_steps,
                verbose=False,
                log_fn=lambda s: _log_seed(st, s, to_console=False),
            )
            env.set_total_env_steps(total_env_steps)
            st["benchmark_evals"][ep] = eval_suite
            cur_comp_score = compute_composite_benchmark_score(eval_suite)
            is_new_best = False
            if seed_ckpt_dir is not None and cur_comp_score >= float(st["best_composite_score"]):
                st["best_composite_score"] = cur_comp_score
                is_new_best = True
                best_ckpt = save_training_checkpoint(
                    path=seed_ckpt_dir / "best_model.pt",
                    seed=seed,
                    episode=ep,
                    total_env_steps=total_env_steps,
                    cfg=sys_cfg,
                    agent=agent,
                    tweaker=tweaker,
                    balancer=balancer,
                    orchestrator=orchestrator,
                    benchmark_metrics=eval_suite,
                    composite_score=cur_comp_score,
                )
                st["best_checkpoint_path"] = str(best_ckpt)
            std_k = next(
                (k for k in ("Standard-Ant-v5", "Standard-Ant-v4", "Standard-Ant") if k in eval_suite),
                "Standard-Ant-v5",
            )
            std_r = eval_suite.get(std_k, {}).get("return", 0.0)
            ood_ks = [k for k in eval_suite.keys() if k != std_k]
            ood_r = float(np.mean([eval_suite[k]["return"] for k in ood_ks])) if ood_ks else std_r
            best_tag = " [★ NEW BEST]" if is_new_best else ""
            eval_line = (
                f">>> [Seed {seed:2d} ({s_idx + 1}/{total_seeds}) | Eval @ Ep {ep:4d} ({total_env_steps:7,d} steps)] "
                f"Score: {cur_comp_score:+6.2f} | Std-Ant: {std_r:+6.1f} | OOD: {ood_r:+6.1f}{best_tag}"
            )
            _log_seed(st, eval_line, to_console=True)

        if (
            seed_ckpt_dir is not None
            and checkpoint_interval > 0
            and ep % checkpoint_interval == 0
            and ep < episodes
        ):
            latest_bench = st["benchmark_evals"].get(ep)
            latest_comp = (
                compute_composite_benchmark_score(latest_bench)
                if latest_bench is not None
                else None
            )
            ep_ckpt = save_training_checkpoint(
                path=seed_ckpt_dir / f"checkpoint_ep_{ep:04d}.pt",
                seed=seed,
                episode=ep,
                total_env_steps=total_env_steps,
                cfg=sys_cfg,
                agent=agent,
                tweaker=tweaker,
                balancer=balancer,
                orchestrator=orchestrator,
                benchmark_metrics=latest_bench,
                composite_score=latest_comp,
            )
            st["periodic_checkpoint_paths"].append(str(ep_ckpt))

        latest_ckpt_str: Optional[str] = None
        if seed_ckpt_dir is not None and (ep % eval_interval == 0 or ep % 50 == 0 or ep == episodes):
            lat_bench = st["benchmark_evals"].get(ep)
            lat_comp = (
                compute_composite_benchmark_score(lat_bench)
                if lat_bench is not None
                else None
            )
            lat_ckpt = save_training_checkpoint(
                path=seed_ckpt_dir / "latest_checkpoint.pt",
                seed=seed,
                episode=ep,
                total_env_steps=total_env_steps,
                cfg=sys_cfg,
                agent=agent,
                tweaker=tweaker,
                balancer=balancer,
                orchestrator=orchestrator,
                benchmark_metrics=lat_bench,
                composite_score=lat_comp,
            )
            latest_ckpt_str = str(lat_ckpt)

        if seed_ckpt_dir is not None:
            meta = {
                "seed": int(seed),
                "completed_episodes": int(ep),
                "target_episodes": int(episodes),
                "remaining_episodes": max(0, int(episodes - ep)),
                "total_env_steps": int(total_env_steps),
                "is_resumed": bool(st["is_resumed"]),
                "resume_count": int(st["resume_count"]),
                "best_composite_score": (
                    float(st["best_composite_score"])
                    if float(st["best_composite_score"]) > float("-inf")
                    else None
                ),
                "best_checkpoint_path": st["best_checkpoint_path"],
                "latest_checkpoint_path": latest_ckpt_str
                or (
                    str(seed_ckpt_dir / "latest_checkpoint.pt")
                    if (seed_ckpt_dir / "latest_checkpoint.pt").exists()
                    else None
                ),
                "step_milestones_reached": sorted(list(st["step_milestones_reached"])),
                "last_ema_win_rate": float(orchestrator.win_evaluator.ema_win_rate),
                "last_r_ref": float(orchestrator.win_evaluator.r_ref),
                "last_arena_role": summary.get("role", "actor"),
                "last_arena_partner_seed": partner_seed,
                "last_arena_phase": phase_idx,
                "last_arena_round": round_idx,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            save_progress_metadata(seed_ckpt_dir / "progress.json", meta)

        jp: Optional[Path] = st["jsonl_path"]
        if jp is not None:
            try:
                rec = {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                    "seed": seed,
                    "episode": ep,
                    "role": summary.get("role", "actor"),
                    "partner_seed": partner_seed,
                    "arena_phase": phase_idx,
                    "arena_round": round_idx,
                    "num_legs": n_legs,
                    "spawn_yaw": float(summary.get("spawn_yaw", 0.0)),
                    "steps": ep_steps,
                    "total_env_steps": total_env_steps,
                    "return": float(summary.get("episode_return", 0.0)),
                    "agent_return": float(summary.get("agent_episode_return", 0.0)),
                    "total_distance": dist_val,
                    "x_velocity": vel_val,
                    "ema_win_rate": float(summary.get("ema_win_rate", 0.0)),
                    "win": bool(summary.get("win_indicator", False)),
                    "is_warmup": bool(summary.get("is_warmup", False)),
                    "warmup_rolling_vel": float(summary.get("warmup_rolling_vel", 0.0)),
                    "r_ref": float(summary.get("r_ref", 0.0)),
                    "budget": float(summary.get("budget", 0.0)),
                    "loss_total": float(summary.get("loss_total", 0.0)),
                    "ep_duration": float(ep_duration),
                }
                with jp.open("a", encoding="utf-8") as jf:
                    jf.write(json.dumps(rec) + "\n")
            except Exception:
                pass

    phase_schedule = generate_arena_phase_schedule(seeds)
    eps_per_match = max(1, int(arena_episodes_per_match))
    phase_idx = 0

    while any(int(st["completed_episodes"]) < episodes for st in seed_states.values()):
        phase_idx += 1
        for round_idx, round_pairs in enumerate(phase_schedule, start=1):
            if all(int(st["completed_episodes"]) >= episodes for st in seed_states.values()):
                break
            for _ in range(eps_per_match):
                if all(int(st["completed_episodes"]) >= episodes for st in seed_states.values()):
                    break
                for actor_seed, disciple_seed in round_pairs:
                    actor_st = seed_states[actor_seed]
                    disc_st = seed_states[disciple_seed] if disciple_seed is not None else None

                    actor_needed = int(actor_st["completed_episodes"]) < episodes
                    disc_needed = (
                        disc_st is not None and int(disc_st["completed_episodes"]) < episodes
                    )
                    if not actor_needed and not disc_needed:
                        continue

                    if actor_needed and disc_needed and disc_st is not None:
                        next_actor_ep = int(actor_st["completed_episodes"]) + 1
                        next_disc_ep = int(disc_st["completed_episodes"]) + 1
                        if eff_arena_start > 0:
                            pair_in_warmup = bool(
                                next_actor_ep < eff_arena_start
                                or next_disc_ep < eff_arena_start
                            )
                        else:
                            pair_in_warmup = bool(
                                delay_during_warmup
                                and (
                                    actor_st["orchestrator"]._is_in_warmup(next_actor_ep, max_steps)
                                    or disc_st["orchestrator"]._is_in_warmup(next_disc_ep, max_steps)
                                )
                            )
                        if pair_in_warmup:
                            # Option D: keep seeds independent during warmup so an early single-leg
                            # local optimum cannot synchronize the entire Arena fleet via replay copy.
                            for solo_st, solo_ep in ((actor_st, next_actor_ep), (disc_st, next_disc_ep)):
                                solo_in_warmup = solo_st["orchestrator"]._is_in_warmup(solo_ep, max_steps)
                                ep_start_t = time.time()
                                solo_summary = solo_st["orchestrator"].run_episode(
                                    episode_idx=solo_ep,
                                    max_steps=max_steps,
                                    train_agent_every=train_every,
                                )
                                ep_dur = time.time() - ep_start_t
                                solo_summary["partner_seed"] = None
                                solo_summary["arena_phase"] = phase_idx
                                solo_summary["arena_round"] = round_idx
                                solo_st["completed_episodes"] = solo_ep
                                _record_seed_episode_post(
                                    solo_st,
                                    summary=solo_summary,
                                    ep_duration=ep_dur,
                                    role_label=(
                                        "[ACTOR (Warmup Solo)]"
                                        if solo_in_warmup
                                        else "[ACTOR (Solo)]"
                                    ),
                                    partner_seed=None,
                                    phase_idx=phase_idx,
                                    round_idx=round_idx,
                                )
                            continue
                        ep_start_t = time.time()
                        summary = actor_st["orchestrator"].run_episode(
                            episode_idx=next_actor_ep,
                            max_steps=max_steps,
                            train_agent_every=train_every,
                            disciple_orchestrator=disc_st["orchestrator"],
                            disciple_episode_idx=next_disc_ep,
                        )
                        ep_dur = time.time() - ep_start_t
                        disc_summary = summary.pop("disciple_summary", None)
                        summary["partner_seed"] = disciple_seed
                        summary["arena_phase"] = phase_idx
                        summary["arena_round"] = round_idx

                        actor_st["completed_episodes"] = next_actor_ep
                        _record_seed_episode_post(
                            actor_st,
                            summary=summary,
                            ep_duration=ep_dur,
                            role_label=f"[ACTOR->Disc {disciple_seed}]",
                            partner_seed=disciple_seed,
                            phase_idx=phase_idx,
                            round_idx=round_idx,
                        )

                        if disc_summary is not None:
                            disc_summary["partner_seed"] = actor_seed
                            disc_summary["arena_phase"] = phase_idx
                            disc_summary["arena_round"] = round_idx
                            disc_st["completed_episodes"] = next_disc_ep
                            _record_seed_episode_post(
                                disc_st,
                                summary=disc_summary,
                                ep_duration=ep_dur,
                                role_label=f"[DISC<-Actor {actor_seed}]",
                                partner_seed=actor_seed,
                                phase_idx=phase_idx,
                                round_idx=round_idx,
                            )
                    elif actor_needed:
                        ep_start_t = time.time()
                        next_actor_ep = int(actor_st["completed_episodes"]) + 1
                        summary = actor_st["orchestrator"].run_episode(
                            episode_idx=next_actor_ep,
                            max_steps=max_steps,
                            train_agent_every=train_every,
                        )
                        ep_dur = time.time() - ep_start_t
                        summary["partner_seed"] = None
                        summary["arena_phase"] = phase_idx
                        summary["arena_round"] = round_idx
                        actor_st["completed_episodes"] = next_actor_ep
                        _record_seed_episode_post(
                            actor_st,
                            summary=summary,
                            ep_duration=ep_dur,
                            role_label="[ACTOR (Solo)]",
                            partner_seed=None,
                            phase_idx=phase_idx,
                            round_idx=round_idx,
                        )
                    elif disc_needed and disc_st is not None:
                        # Actor already finished target episodes, but Disciple still needs episodes
                        ep_start_t = time.time()
                        next_disc_ep = int(disc_st["completed_episodes"]) + 1
                        summary = actor_st["orchestrator"].run_episode(
                            episode_idx=max(1, int(actor_st["completed_episodes"])),
                            max_steps=max_steps,
                            train_agent_every=train_every,
                            disciple_orchestrator=disc_st["orchestrator"],
                            disciple_episode_idx=next_disc_ep,
                        )
                        ep_dur = time.time() - ep_start_t
                        disc_summary = summary.pop("disciple_summary", summary)
                        disc_summary["partner_seed"] = actor_seed
                        disc_summary["arena_phase"] = phase_idx
                        disc_summary["arena_round"] = round_idx
                        disc_st["completed_episodes"] = next_disc_ep
                        _record_seed_episode_post(
                            disc_st,
                            summary=disc_summary,
                            ep_duration=ep_dur,
                            role_label=f"[DISC<-Actor {actor_seed}]",
                            partner_seed=actor_seed,
                            phase_idx=phase_idx,
                            round_idx=round_idx,
                        )

    results: List[Dict[str, Any]] = []
    peak_gpu_mem_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0**2)) if use_cuda else 0.0
    )
    for seed in seeds:
        st = seed_states[seed]
        seed_ckpt_dir = st["seed_ckpt_dir"]
        last_ep = int(st["completed_episodes"])
        total_env_steps = int(st["total_env_steps"])
        skipped = bool(st["is_resumed"] and int(st["start_ep"]) > episodes)
        if seed_ckpt_dir is not None and not skipped:
            final_bench = st["benchmark_evals"].get(last_ep)
            final_comp = (
                compute_composite_benchmark_score(final_bench)
                if final_bench is not None
                else None
            )
            final_ckpt = save_training_checkpoint(
                path=seed_ckpt_dir / "final_model.pt",
                seed=seed,
                episode=last_ep,
                total_env_steps=total_env_steps,
                cfg=sys_cfg,
                agent=st["agent"],
                tweaker=st["tweaker"],
                balancer=st["balancer"],
                orchestrator=st["orchestrator"],
                benchmark_metrics=final_bench,
                composite_score=final_comp,
            )
            st["final_checkpoint_path"] = str(final_ckpt)
            latest_ckpt = save_training_checkpoint(
                path=seed_ckpt_dir / "latest_checkpoint.pt",
                seed=seed,
                episode=last_ep,
                total_env_steps=total_env_steps,
                cfg=sys_cfg,
                agent=st["agent"],
                tweaker=st["tweaker"],
                balancer=st["balancer"],
                orchestrator=st["orchestrator"],
                benchmark_metrics=final_bench,
                composite_score=final_comp,
            )
            if st["best_checkpoint_path"] is None:
                best_ckpt = save_training_checkpoint(
                    path=seed_ckpt_dir / "best_model.pt",
                    seed=seed,
                    episode=last_ep,
                    total_env_steps=total_env_steps,
                    cfg=sys_cfg,
                    agent=st["agent"],
                    tweaker=st["tweaker"],
                    balancer=st["balancer"],
                    orchestrator=st["orchestrator"],
                    benchmark_metrics=final_bench,
                    composite_score=final_comp,
                )
                st["best_checkpoint_path"] = str(best_ckpt)
            meta = {
                "seed": int(seed),
                "completed_episodes": int(last_ep),
                "target_episodes": int(episodes),
                "remaining_episodes": max(0, int(episodes - last_ep)),
                "total_env_steps": int(total_env_steps),
                "is_resumed": bool(st["is_resumed"]),
                "resume_count": int(st["resume_count"]),
                "best_composite_score": (
                    float(st["best_composite_score"])
                    if float(st["best_composite_score"]) > float("-inf")
                    else None
                ),
                "best_checkpoint_path": st["best_checkpoint_path"],
                "latest_checkpoint_path": str(latest_ckpt),
                "step_milestones_reached": sorted(list(st["step_milestones_reached"])),
                "last_ema_win_rate": float(st["orchestrator"].win_evaluator.ema_win_rate),
                "last_r_ref": float(st["orchestrator"].win_evaluator.r_ref),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            save_progress_metadata(seed_ckpt_dir / "progress.json", meta)
        elif seed_ckpt_dir is not None and (seed_ckpt_dir / "final_model.pt").exists():
            st["final_checkpoint_path"] = str(seed_ckpt_dir / "final_model.pt")

        st["env"].close()
        total_wall_sec = max(1e-6, time.time() - float(st["start_time"]))
        results.append(
            {
                "seed": seed,
                "episodes": st["episode_logs"],
                "benchmarks": st["benchmark_evals"],
                "final_ema_win_rate": st["orchestrator"].win_evaluator.ema_win_rate,
                "param_count": st["param_count"],
                "peak_gpu_mem_mb": peak_gpu_mem_mb,
                "total_env_steps": total_env_steps,
                "total_wall_sec": 0.0 if skipped else total_wall_sec,
                "sec_per_step": 0.0 if skipped else total_wall_sec / max(1, total_env_steps),
                "pruned": False,
                "mem_exceeded": False,
                "best_composite_score": (
                    float(st["best_composite_score"])
                    if float(st["best_composite_score"]) > float("-inf")
                    else None
                ),
                "best_checkpoint_path": st["best_checkpoint_path"],
                "final_checkpoint_path": st["final_checkpoint_path"],
                "periodic_checkpoint_paths": st["periodic_checkpoint_paths"],
                "milestone_checkpoint_paths": st["milestone_checkpoint_paths"],
                "completed_episodes": last_ep,
                "target_episodes": episodes,
                "is_resumed": bool(st["is_resumed"]),
                "resume_count": int(st["resume_count"]),
                "skipped": skipped,
                "arena_mode": True,
            }
        )

    return results


def _parallel_seed_worker(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Top-level helper for ProcessPoolExecutor parallel seed execution."""
    import os
    import traceback

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    seed = kwargs.get("seed", "?")
    try:
        return run_single_seed(**kwargs)
    except Exception as exc:
        tb = traceback.format_exc()
        err_msg = f"\n[FATAL ERROR in Worker for Seed {seed}]: {exc}\n{tb}\n"
        sys.stderr.write(err_msg)
        sys.stderr.flush()
        log_file = kwargs.get("log_file")
        if log_file:
            try:
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(err_msg)
            except Exception:
                pass
        raise


def main(argv: List[str] | None = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Train and verify LA-MCTS + BRL on Morphological Ant-v5."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default_config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="Number of random seeds to run (defaults to config run.seeds or 3).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Override number of episodes per seed.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override max steps per episode.",
    )
    parser.add_argument(
        "--n-sim",
        type=int,
        default=None,
        help="Override MCTS simulation count per step.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device (cpu or cuda; defaults to config run.device).",
    )
    parser.add_argument(
        "--parallel-seeds",
        type=int,
        default=None,
        help="Number of seeds to execute concurrently (defaults to config run.parallel_seeds).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to write checkpoint and summary JSON.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=None,
        help="Episode interval for periodic milestone checkpoints (defaults to config run.checkpoint_interval).",
    )
    parser.add_argument(
        "--no-save-checkpoints",
        action="store_true",
        help="Disable saving PyTorch model checkpoints (.pt) to disk.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from latest checkpoint in output-dir/checkpoints/seed_<seed>/.",
    )
    parser.add_argument(
        "--step-milestones",
        type=str,
        default="1000000,3000000,10000000",
        help="Comma-separated cumulative step milestones (e.g. '1000000,3000000,10000000') to trigger evaluation and save dedicated checkpoints.",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=None,
        help="Directory to write per-seed log and progress files (defaults to output-dir/logs).",
    )
    parser.add_argument(
        "--arena-mode",
        dest="arena_mode",
        action="store_true",
        default=None,
        help="Enable multi-seed Arena Mode co-training (active actors + 1-on-1 offline actor-critic disciples).",
    )
    parser.add_argument(
        "--no-arena-mode",
        dest="arena_mode",
        action="store_false",
        help="Disable multi-seed Arena Mode co-training.",
    )
    parser.add_argument(
        "--arena-episodes-per-match",
        type=int,
        default=None,
        help="Number of episodes per actor/disciple round pairing before rotating within the phase.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.n_sim is not None:
        cfg = replace(
            cfg,
            la_mcts=replace(cfg.la_mcts, n_sim=args.n_sim, n_sim_eval=args.n_sim),
        )

    num_seeds = (
        args.seeds
        if args.seeds is not None
        else (cfg.run.seeds if cfg.run.seeds > 0 else 3)
    )
    seed_offset = cfg.run.seed_offset if cfg.run.seed_offset > 0 else 42
    num_episodes = (
        args.episodes
        if args.episodes is not None
        else (
            cfg.run.episodes
            if cfg.run.episodes > 0
            else cfg.brl.total_episodes
        )
    )
    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else (
            cfg.run.max_steps
            if cfg.run.max_steps > 0
            else cfg.ant_morph.max_episode_steps
        )
    )
    device = args.device if args.device is not None else (cfg.run.device or "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    parallel_seeds = (
        args.parallel_seeds
        if args.parallel_seeds is not None
        else max(1, int(cfg.run.parallel_seeds))
    )
    eval_interval = (
        cfg.run.eval_interval
        if cfg.run.eval_interval > 0 and args.episodes is None
        else max(1, min(10, num_episodes))
    )
    checkpoint_interval = (
        args.checkpoint_interval
        if args.checkpoint_interval is not None
        else int(cfg.run.checkpoint_interval)
    )
    out_dir = Path(args.output_dir)
    ckpt_root_dir: Optional[Path] = (
        None if args.no_save_checkpoints else (out_dir / "checkpoints")
    )

    log_dir = Path(args.log_dir) if args.log_dir is not None else (out_dir / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    step_milestones: List[int] = []
    if args.step_milestones:
        for s in args.step_milestones.split(","):
            s = s.strip()
            if s:
                try:
                    step_milestones.append(int(s))
                except ValueError:
                    pass
    step_milestones.sort()
    arena_mode = (
        bool(args.arena_mode)
        if args.arena_mode is not None
        else bool(getattr(cfg.run, "arena_mode", True))
    )
    arena_episodes_per_match = (
        max(1, int(args.arena_episodes_per_match))
        if args.arena_episodes_per_match is not None
        else max(1, int(getattr(cfg.run, "arena_episodes_per_match", 1)))
    )

    global_start_time = time.time()
    print("=" * 80)
    print("  LA-MCTS + BRL Training Pipeline")
    print(f"  Config        : {args.config}")
    print(f"  Device        : {device}")
    print(f"  Seeds         : {num_seeds} ({seed_offset} .. {seed_offset + num_seeds - 1}) [parallel={parallel_seeds}]")
    print(
        f"  Arena Mode    : {'Enabled' if (arena_mode and num_seeds >= 2) else 'Disabled'}"
        + (f" ({arena_episodes_per_match} ep/round pairing)" if (arena_mode and num_seeds >= 2) else "")
    )
    print(f"  Episodes/Seed : {num_episodes}")
    print(f"  Max Steps/Ep  : {max_steps}")
    print(f"  MCTS Sims/Step: {cfg.la_mcts.n_sim}")
    print(f"  Eval Interval : Every {eval_interval} episodes")
    print(f"  Resume Mode   : {'Enabled (--resume)' if args.resume else 'Disabled (Fresh Run)'}")
    if step_milestones:
        ms_str = ", ".join(f"{m:,}" for m in step_milestones)
        print(f"  Step Milestones: {ms_str}")
    if ckpt_root_dir is not None:
        ckpt_int_str = (
            f"Every {checkpoint_interval} episodes + Latest + Best + Final"
            if checkpoint_interval > 0
            else "Latest + Best + Final per seed"
        )
        print(f"  Checkpoints   : {ckpt_root_dir} ({ckpt_int_str})")
    else:
        print("  Checkpoints   : Disabled (--no-save-checkpoints)")
    print(f"  Output Dir    : {args.output_dir}")
    print(f"  Logs Dir      : {log_dir}")
    print("=" * 80, flush=True)

    all_seed_results: List[Dict[str, Any]] = []
    if arena_mode and num_seeds >= 2:
        seed_list = [seed_offset + s_idx for s_idx in range(num_seeds)]
        all_seed_results = run_arena_training(
            seeds=seed_list,
            cfg=cfg,
            episodes=num_episodes,
            max_steps=max_steps,
            eval_interval=eval_interval,
            device=device,
            verbose=True,
            checkpoint_dir=ckpt_root_dir,
            checkpoint_interval=checkpoint_interval,
            resume=args.resume,
            step_milestones=step_milestones,
            log_dir=log_dir,
            arena_episodes_per_match=arena_episodes_per_match,
        )
    elif parallel_seeds <= 1 or num_seeds <= 1:
        for s_idx in range(num_seeds):
            seed_val = seed_offset + s_idx
            res = run_single_seed(
                seed=seed_val,
                cfg=cfg,
                episodes=num_episodes,
                max_steps=max_steps,
                eval_interval=eval_interval,
                device=device,
                seed_idx=s_idx,
                total_seeds=num_seeds,
                verbose=True,
                parallel_mode=False,
                checkpoint_dir=ckpt_root_dir,
                checkpoint_interval=checkpoint_interval,
                resume=args.resume,
                step_milestones=step_milestones,
                log_file=str(log_dir / f"seed_{seed_val}.log"),
                progress_jsonl_file=str(log_dir / f"seed_{seed_val}_progress.jsonl"),
            )
            all_seed_results.append(res)
    else:
        worker_jobs = [
            {
                "seed": seed_offset + s_idx,
                "cfg": cfg,
                "episodes": num_episodes,
                "max_steps": max_steps,
                "eval_interval": eval_interval,
                "device": device,
                "seed_idx": s_idx,
                "total_seeds": num_seeds,
                "verbose": True,
                "parallel_mode": True,
                "checkpoint_dir": ckpt_root_dir,
                "checkpoint_interval": checkpoint_interval,
                "resume": args.resume,
                "step_milestones": step_milestones,
                "log_file": str(log_dir / f"seed_{seed_offset + s_idx}.log"),
                "progress_jsonl_file": str(log_dir / f"seed_{seed_offset + s_idx}_progress.jsonl"),
            }
            for s_idx in range(num_seeds)
        ]
        results_by_idx: Dict[int, Dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=min(parallel_seeds, num_seeds)) as pool:
            fut_to_idx = {
                pool.submit(_parallel_seed_worker, job): job["seed_idx"]
                for job in worker_jobs
            }
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                results_by_idx[idx] = fut.result()
        all_seed_results = [results_by_idx[i] for i in range(num_seeds)]

    out_dir.mkdir(parents=True, exist_ok=True)

    best_overall_ckpt_path: Optional[str] = None
    final_overall_ckpt_path: Optional[str] = None
    if ckpt_root_dir is not None and all_seed_results:
        scored_seeds = [
            r
            for r in all_seed_results
            if r.get("best_checkpoint_path") is not None
        ]
        if scored_seeds:
            best_seed_res = max(
                scored_seeds,
                key=lambda r: (
                    float(r["best_composite_score"])
                    if r.get("best_composite_score") is not None
                    else float("-inf")
                ),
            )
            src_best = Path(str(best_seed_res["best_checkpoint_path"]))
            if src_best.exists():
                dst_best = out_dir / "best_overall_model.pt"
                shutil.copy2(src_best, dst_best)
                best_overall_ckpt_path = str(dst_best)

            src_final = (
                Path(str(best_seed_res["final_checkpoint_path"]))
                if best_seed_res.get("final_checkpoint_path")
                else None
            )
            if src_final is not None and src_final.exists():
                dst_final = out_dir / "final_model.pt"
                shutil.copy2(src_final, dst_final)
                final_overall_ckpt_path = str(dst_final)

    summary_path = out_dir / "benchmark_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(all_seed_results, f, indent=2)

    status_path = out_dir / "training_status.json"
    status_summary = {
        "num_seeds": num_seeds,
        "target_episodes_per_seed": num_episodes,
        "total_env_steps": sum(int(r.get("total_env_steps", 0)) for r in all_seed_results),
        "seeds": {
            int(r["seed"]): {
                "completed_episodes": int(r.get("completed_episodes", len(r.get("episodes", [])))),
                "total_env_steps": int(r.get("total_env_steps", 0)),
                "best_composite_score": r.get("best_composite_score"),
                "final_ema_win_rate": r.get("final_ema_win_rate"),
                "is_resumed": r.get("is_resumed", False),
                "resume_count": r.get("resume_count", 0),
            }
            for r in all_seed_results
        },
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with status_path.open("w", encoding="utf-8") as sf:
        json.dump(status_summary, sf, indent=2)

    total_time_str = format_time_duration(time.time() - global_start_time)
    print("=" * 80)
    print(f"  All {num_seeds} seeds completed in {total_time_str}!")
    print(f"  Summary saved to     : {summary_path}")
    print(f"  Status saved to      : {status_path}")
    if best_overall_ckpt_path is not None:
        print(f"  Best Overall Model   : {best_overall_ckpt_path}")
    if final_overall_ckpt_path is not None:
        print(f"  Final Overall Model  : {final_overall_ckpt_path}")
    if ckpt_root_dir is not None:
        print(f"  Per-Seed Checkpoints : {ckpt_root_dir}/seed_<N>/{{latest_checkpoint.pt, best_model.pt, final_model.pt}}")
    print(f"  Per-Seed Logs        : {log_dir}/seed_<N>.log")
    print("=" * 80, flush=True)

    return {
        "seeds": all_seed_results,
        "summary_path": str(summary_path),
        "status_path": str(status_path),
        "best_overall_checkpoint_path": best_overall_ckpt_path,
        "final_overall_checkpoint_path": final_overall_ckpt_path,
    }


if __name__ == "__main__":
    main()

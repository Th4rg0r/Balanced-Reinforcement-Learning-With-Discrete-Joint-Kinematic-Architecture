# Phase Command Overview

Quick reference for choosing the right `/phase-<N>` command. For deep architecture details, see [overview.md](./overview.md).

| Command | Area / Scope | Use When You Want To… |
| :--- | :--- | :--- |
| `/phase-0` | Foundation / Config / Packaging | Change shared config dataclasses, `config/default_config.yaml`, `resolve_ant_brl_config`, packaging metadata, or top-level docs |
| `/phase-1` | BRL Core (`brl_core/`) | Modify `DDPGBalancer`, `StochasticTweakerActorCritic`, `DifferentiableKnapsackProjection`, `PerceptionDistortionFilter`, `BRLTrainingOrchestrator`, or `interfaces.py` |
| `/phase-2` | LA-MCTS & Limb Heads (`la_mcts/`) | Update `SelfAttentionBackbone`, `MorphologicalLimbHead`, GMM/servo heads, categorical critic, SimSiam dynamics, `SampledContinuousMCTS`, replay, or `LatentActionMCTSAgent` |
| `/phase-3` | Morphological Envs (`*_morph_env/`) | Change procedural Ant/Spider XML generation, Unitree Go1 or Humanoid-v5 wrappers, reward modes, BRL tweak mappings, or 27D limb kinematics |
| `/phase-4` | Training Runners & HPO (`experiments/`) | Adjust `train_{ant,dog,humanoid}_brl.py`, Arena Master→Disciple loops, checkpointing, JSONL utilities, or Optuna/CMA-ES HPO (`experiments/hpo/`) |
| `/phase-5` | Visualization & Web Viewers | Modify `video_recorder.py`, `render_*_videos.py`, `plot_progress.py`, `serve_charts.py`, or the live MP4 viewer `spider_viewer.py` |
| `/phase-6` | Run Observation & Evaluation | Inspect active or past runs (`outputs/`, `videos/`), compare before/after change impact on performance, and update `docs/working/phase6.md` (read-only on run artifacts) |

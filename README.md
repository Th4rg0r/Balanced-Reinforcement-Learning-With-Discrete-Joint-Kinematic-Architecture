# Balanced Reinforcement Learning (BRL) & Universal Limb-Geometry Control

**Architectural Ideas for Self-Regulated Adversarial Training and Zero-Shot Multi-Leg Locomotion**

**Author & Principal Architect:** **Peter Szakony** — **Resilient Coder PS e.U.** (Austria)  
**Contact:** `peter.szakony@hotmail.com` | **License:** Apache 2.0

> [!NOTE]
> **Project Scope & Status:**  
> This README gives an accessible overview of the **architectural ideas and design decisions** introduced in this project—*what* was built, *why* each decision was made, and *why* the combination is promising. Active multi-seed training and ablation runs are ongoing. 

> For insight into the ongoing run, please visit https://web.resilient-coder.dev/ant-experiment/

---

## Why This Project Exists

Modern RL controllers can learn fast gaits on a fixed simulated robot in clean conditions, yet typically break down in two practical situations:

1. **Unstable Adversarial Curricula:** In 2-player self-play, an unconstrained adversary quickly makes physics impossible before the robot can walk. Workarounds like PAIRED require training a *second full solver agent* just to estimate solvability.
2. **Rigid Body Assumptions:** Wiring network outputs to fixed joint indices causes policies to fail when legs are added, removed, or remounted—unless pretrained across dozens or hundreds of robot bodies (e.g., MetaMorph on `Unimal-100`).

This project explores a compact set of architectural ideas by **Peter Szakony (Resilient Coder PS e.U.)** to solve both problems from **single-morphology training**, using **100% raw `Ant-v5` benchmark rewards** from episode 1 (no reward shaping).

---

## Core Architectural Decisions

### 1. Balanced Reinforcement Learning (BRL): A 3-Player "Market" Instead of a 2-Player Fight

```mermaid
flowchart LR
    Judge["The Balancer ('The Judge'): Budget, Caps & Prices"] -->|"Market Rules"| Knapsack["Differentiable Knapsack Budget Layer"]
    Opponent["The Tweaker ('The Opponent'): Physics, Leg-Mount & Sensor Disturbances"] -->|"Raw Challenge"| Knapsack
    Knapsack -->|"Fair, Solvable World"| World["Environment + Sensor Filter"]
    Solver["The Agent ('The Solver'): Plans & Controls Limbs"] <-->|"Actions & State"| World
    World -->|"Win/Loss & Failure Causes"| Judge
```

Rather than pitting a learner against an unconstrained adversary—or doubling compute with a second solver—curriculum generation is split into two roles alongside the **Agent**: a **Tweaker** proposing physical, leg-mount, and sensor disturbances, and a **Balancer** ("cybernetic judge") regulating it through a **Differentiable Bounded Knapsack** budget layer. Acting like a market regulator, the Balancer raises the price of disturbances that correlate with failure and tunes the total budget to hold the Agent near a **50% Win/Loss learning sweet spot**, gated by a survival warmup and paired with a **Perception Distortion Filter** (bias, drift, noise, latency).

---

### 2. Geometry-Driven Limb Networks: Distinguishing Legs by Physics, Not Motor IDs

```mermaid
flowchart LR
    State["Torso State + All Active Limb Tokens"] --> Net1["Network 1: Limb-Aware Backbone (Global State & Value)"]
    Net1 --> Net2["Network 2: Shared Limb Transformer (MorphologicalLimbHead)"]
    Kin["Per-Limb Live Kinematics (Geometry, Clearance, Velocity, Contact, Jacobians)"] --> Net2
    Net2 --> Cmd["Coordinated Whole-Body Commands (Target Angles, Efforts, Stop)"]
```

Whole-body state understanding (**Network 1**) is decoupled from per-limb motor control (**Network 2**, `MorphologicalLimbHead`), with every active leg represented as a token of its **live physical kinematics** rather than a fixed joint index. Because both networks reason over physical leg properties—3D attachment and segment orientation, foot-tip clearance, joint velocity, ground contact, and world-frame kinematic Jacobians (how each joint moves the foot tip)—a single policy trained on a 4-legged robot transfers zero-shot to 3-legged Tripods and 6-legged Hexapods without multi-body pretraining.

---

### 3. Goal-Directed Servo Control & Confidence-Based Re-Planning

Instead of outputting raw per-frame torques, Network 2 commands **target joint angles**, **positive effort limits (`torque`)**, and an optional **free-coast `stop`**, executed by a smooth proportional-damped servo that eliminates 50 ms torque chatter and prevents stance legs from collapsing under gravity. On every step, Network 2 evaluates its own action probability for the ongoing movement: while confidence remains high, the leg **continues smoothly without triggering MCTS**, and the instant posture changes enough that confidence drops (or the target is reached), MCTS replans immediately.

---

### 4. Whole-Body Multi-Modal Latent Lookahead

The planner builds on **MuZero / Sampled MuZero**, **EfficientZero** (SimSiam latent consistency), and **DreamerV3 / TD-MPC2** (symlog categorical critics), extended with **multi-step latent transitions**—each MCTS layer looks ahead multiple environment steps (e.g., 5 steps) at once so shallow trees plan across meaningful gait phases rather than single 50 ms frames. To avoid unimodal averaging and preserve inter-leg phase coordination, Network 2 outputs a **whole-body multi-peak mixture policy** (e.g., 6 shared peaks) over all joints/ankles simultaneously, so every sample draws a **coordinated combination of all ankles together** and lets MCTS evaluate genuinely distinct whole-body gaits under changing terrain, payloads, or leg counts.

---

### 5. Master → Disciple Arena Co-Training (`arena_mode`)

Multiple seeds (e.g., 6 seeds) train together in a rotating round-robin **Master (Active Actor) → Disciple** tournament where roles swap every match. Only the **Master** pays the MCTS simulation cost to act in the environment, while the **Disciple** learns off-policy from the exact same transitions at zero extra rollout cost—cross-pollinating gait discoveries across the entire population.

---

## Comparison with Related Approaches

| Challenge | Conventional / Prior Approach | Bottleneck in Practice | Idea Used in This Project |
| :--- | :--- | :--- | :--- |
| **Adversarial Curriculum** | **RARL** (2-player minimax) / **PAIRED** (2nd solver) | Adversaries overpower the learner, or require training a second full solver. | **3-Agent BRL + Differentiable Knapsack:** A lightweight Judge prices weak-spot exploits and caps difficulty around a 50% win rate. |
| **Changing Leg Count / Body Shape** | **MetaMorph / NerveNet** (multi-robot pretraining) | Requires pretraining across dozens to ~100 robot topologies. | **Geometry + Jacobian Limb Tokens:** Trains on **one** 4-legged robot and transfers zero-shot to 3-leg Tripod & 6-leg Hexapod bodies. |
| **Action Execution & Planning** | Raw per-step torques **or** fixed multi-step timers | Raw torques chatter; fixed timers react late; independent per-leg sampling breaks coordination. | **Whole-Body Multi-Peak Servo + Confidence-Gated MCTS:** Jointly samples coordinated ankle combinations and skips MCTS while Network 2 stays confident. |
| **Population Training** | Independent parallel random seeds | Every seed pays full MCTS cost in isolation. | **Master → Disciple Arena:** Rotating 1-on-1 transition sharing cross-pollinates gaits with zero extra MCTS rollouts. |

---

## Repository Map & Quickstart

```text
├── ant_morph_env/        # Procedural 3–6 leg MuJoCo generator & BRL Ant/Spider wrapper
├── dog_morph_env/        # Unitree Go1 quadruped BRL wrapper
├── humanoid_morph_env/   # Humanoid-v5 BRL wrapper
├── brl_core/             # Balanced RL: Balancer, Tweaker, Knapsack layer, Perception filter, Arena orchestrator
├── la_mcts/              # Limb-aware Backbone (Network 1), MorphologicalLimbHead (Network 2), Latent Dynamics & Sampled MCTS
├── config/               # Dataclass defaults and config/default_config.yaml
└── experiments/          # Multi-seed Arena training, benchmark suite, progress plots & live viewer tools
```

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Start multi-seed Arena BRL training with periodic zero-shot evaluation (Standard-Ant & Hexapod-Ant)
.\.venv\Scripts\python.exe experiments/train_ant_brl.py

# Run automated verification suite
.\.venv\Scripts\python.exe -m pytest tests/test_ant_wrapper.py tests/test_perception_brl.py tests/test_morphological_limb_head.py tests/test_la_mcts.py tests/test_end_to_end.py -v
```

---

## Authorship, Intellectual Property & Attribution

* **Author & Principal Architect:** **Peter Szakony** — **Resilient Coder PS e.U.** (Austria) | `peter.szakony@hotmail.com`
* **Original Architectural Contributions (IP):**
  * **Balanced Reinforcement Learning (BRL):** Cybernetic 3-agent (`Agent`–`Tweaker`–`Balancer`) curriculum regulation with failure-correlation pricing, survival warmup, and Differentiable Bounded Knapsack budget projection.
  * **Universal Geometry- & Jacobian-Driven Limb Control (`MorphologicalLimbHead`):** Decoupled Network-1 / Network-2 architecture using live per-limb kinematics and world-frame action-effect Jacobians for single-to-multi-topology zero-shot transfer.
  * **Whole-Body Multi-Peak Servo Control & Confidence-Gated Re-Planning:** Joint whole-body ankle sampling over `(angle, torque, stop)` commands with proportional gravity holding and per-step Network-2 confidence gating.
  * **Master → Disciple Arena Co-Evolution:** Rotating round-robin pairing for zero-MCTS-overhead off-policy experience sharing across seeds.
* **Foundational Algorithms Credited:** Continuous latent tree search builds upon **MuZero** (Schrittwieser et al., 2020), **Sampled MuZero** (Hubert et al., 2021), **EfficientZero** (Ye et al., 2021), and **DreamerV3 / TD-MPC2** (Hafner et al., 2023; Hansen et al., 2024).

```bibtex
@article{szakony2026brl_morpho,
  title={Balanced Reinforcement Learning and Universal Kinematic Limb-Attachment Networks: Cybernetic Adversarial Curriculum and Single-to-Multi-Topology Zero-Shot Locomotion},
  author={Szakony, Peter},
  journal={Working Preprint / Research in Progress},
  year={2026},
  note={Resilient Coder PS e.U., Austria. Email: peter.szakony@hotmail.com}
}
```

---

## Proof of Concept & Ongoing Results

An active 6-seed Arena run—trained **exclusively on a 4-legged Ant** with **100% unmodified raw `Ant-v5` rewards** (no reward shaping and no multi-body pretraining)—has already validated the core architectural concept at **~1.25M environment steps (Episode 1800)**:

* **Zero-Shot 4-Leg → 6-Leg Transfer:** Without ever seeing a 6-legged body during training, the 6-seed population reached a **`+1544.0`** mean return on the zero-shot **Hexapod-Ant** (with 4 of 6 seeds above `+1500` and a single-seed peak of **`+2166.8`**), lifting the combined 6-seed evaluation mean to **`+1348.5`** with zero early-flip crashes across all 6 seeds.
* **Single-Morphology Locomotion & Speed:** On the standard 4-legged **Ant-v5**, evaluation has reached a **`+1317.8`** 6-seed mean (single-seed eval peaks up to **`+1698.6`** and **`+1609.0`**), while live training speeds have climbed steadily to **`+0.79 m/s`** across the population with single-episode training returns breaking **`2023.1`**.

**Next Milestone:** Training is actively continuing with the target of bringing the **6-seed mean into the `2000–2500+` range** on both Standard Ant and zero-shot Hexapod, followed by controlled ablations and baseline comparisons to move from a validated proof of concept to a publishable scientific contribution. Live metrics are tracked at https://web.resilient-coder.dev/ant-experiment/.

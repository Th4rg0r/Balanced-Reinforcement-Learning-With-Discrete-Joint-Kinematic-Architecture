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

* **The Decision:** Split curriculum generation into two roles alongside the **Agent**: a **Tweaker** (adversary proposing physical, leg-mount, and sensor disturbances) and a **Balancer** ("cybernetic judge" regulating the Tweaker via a **Differentiable Bounded Knapsack** budget layer).
* **Why It Is Promising:** Instead of doubling compute with a second solver, the Balancer acts as a market regulator—raising the price of disturbances that correlate with failure and tuning the total budget to keep the Agent near a **50% Win/Loss learning sweet spot**, gated by a survival warmup and paired with a **Perception Distortion Filter** (bias, drift, noise, latency).

---

### 2. Geometry-Driven Limb Networks: Distinguishing Legs by Physics, Not Motor IDs

```mermaid
flowchart LR
    State["Torso State + All Active Limb Tokens"] --> Net1["Network 1: Limb-Aware Backbone (Global State & Value)"]
    Net1 --> Net2["Network 2: Shared Limb Transformer (MorphologicalLimbHead)"]
    Kin["Per-Limb Live Kinematics (Geometry, Clearance, Velocity, Contact, Jacobians)"] --> Net2
    Net2 --> Cmd["Coordinated Whole-Body Commands (Target Angles, Efforts, Stop)"]
```

* **The Decision:** Decouple whole-body state representation (**Network 1**) from per-limb motor control (**Network 2**, `MorphologicalLimbHead`), feeding every active leg as a token described by its **live physical kinematics** rather than a fixed joint index.
* **Why It Is Promising:** Because both networks reason over physical leg tokens—3D attachment & segment orientation, foot-tip clearance, joint velocity, ground contact, and world-frame kinematic Jacobians (how each joint moves the foot tip)—a single policy trained on a 4-legged robot transfers zero-shot to 3-legged Tripods and 6-legged Hexapods without multi-body pretraining.

---

### 3. Goal-Directed Servo Control & Confidence-Based Re-Planning

* **The Decision:** Network 2 commands **target joint angles**, **positive effort limits (`torque`)**, and an optional **free-coast `stop`**, executed by a smooth proportional-damped servo and checked on every step using Network 2's own action probability.
* **Why It Is Promising:** Target-angle servoing eliminates 50 ms raw-torque chatter and prevents stance legs from collapsing under gravity. On each step, if Network 2 still assigns high probability to the ongoing movement, the leg **continues smoothly without triggering MCTS**; the instant posture changes enough that confidence drops (or the target is reached), MCTS replans immediately.

---

### 4. Whole-Body Multi-Modal Latent Lookahead

* **The Decision:** Build on **MuZero / Sampled MuZero**, **EfficientZero** (SimSiam latent consistency), and **DreamerV3 / TD-MPC2** (symlog categorical critics), paired with **multi-step latent transitions** (each MCTS layer looks ahead multiple environment steps—e.g., 5 steps—rather than a single step) and a **whole-body multi-peak mixture policy** in Network 2: a shared mixture over all joints/ankles simultaneously (e.g., 6 whole-body peaks), so each sample draws a **coordinated combination of all ankles together** rather than sampling legs independently.
* **Why It Is Promising:** Multi-step jumps per MCTS layer let shallow trees plan across meaningful gait phases instead of single 50 ms frames. Meanwhile, unimodal Gaussians average distinct gaits into the middle and independent per-leg sampling breaks inter-leg phase coordination—jointly sampling whole-body ankle combinations lets lookahead evaluate genuinely distinct, coordinated gaits under changing terrain, payloads, or leg counts.

---

### 5. Master → Disciple Arena Co-Training (`arena_mode`)

* **The Decision:** Pair multiple seeds (e.g., 6 seeds) in a rotating round-robin **Master (Active Actor) → Disciple** tournament where roles swap every match.
* **Why It Is Promising:** Only the **Master** pays the MCTS simulation cost to act in the environment, while the **Disciple** learns off-policy from the exact same transitions at zero extra rollout cost—cross-pollinating gait discoveries across all seeds.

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

# Balanced Reinforcement Learning (BRL) & Universal Limb-Geometry Control

**Architectural Ideas for Self-Regulated Adversarial Training and Zero-Shot Multi-Leg Locomotion**

**Author & Principal Architect:** **Peter Szakony** — **Resilient Coder PS e.U.** (Austria)  
**Contact:** `peter.szakony@hotmail.com` | **License:** Apache 2.0 | **Detailed Literature & Diagnostic Audit:** [`evaluation.md`](evaluation.md) | **Draft Paper:** [`paper/main.tex`](paper/main.tex)

> [!NOTE]
> **Project Scope & Status:**  
> This README gives an accessible overview of the **architectural ideas and design decisions** introduced in this project—*what* was built, *why* each decision was made, and *why* the combination is promising. Active multi-seed training and ablation runs are ongoing. For an in-depth academic comparison and control-loop audit, see [`evaluation.md`](evaluation.md).

---

## Why This Project Exists

Modern reinforcement learning (RL) controllers can learn fast gaits on a fixed simulated robot in clean conditions, yet usually break down in two practical situations:

1. **Unstable Adversarial Curriculum Training:** If you pit a learner against an adversarial environment ("2-player self-play"), an unconstrained adversary quickly makes physics impossible—like zero friction or extreme forces—before the robot can even walk. Existing workarounds (such as PAIRED) require training a *second full solver agent* in parallel just to estimate whether a task is still solvable.
2. **Rigid Body Assumptions:** Most controllers wire their neural network outputs directly to a fixed list of joints. If a 4-legged robot loses a leg in the field (3-legged Tripod) or the controller is moved onto a 6-legged Hexapod, the policy fails unless it was pretrained across dozens or hundreds of different robot bodies beforehand (such as MetaMorph on `Unimal-100`).

This project explores a set of architectural decisions designed by **Peter Szakony (Resilient Coder PS e.U.)** to solve both problems from **single-morphology training**.

---

## Core Architectural Decisions & Why They Were Made

### 1. Balanced Reinforcement Learning (BRL): A 3-Player "Market" Instead of a 2-Player Fight

```mermaid
flowchart LR
    Judge["The Balancer ('The Judge'): Budget, Caps & Prices"] -->|"Market Rules"| Knapsack["Differentiable Knapsack Budget Layer"]
    Opponent["The Tweaker ('The Opponent'): 18D Disturbances"] -->|"Raw Challenge"| Knapsack
    Knapsack -->|"Fair, Solvable World"| World["Environment + Sensor Filter"]
    Solver["The Agent ('The Solver'): Plans & Controls Limbs"] <-->|"Actions & State"| World
    World -->|"Win/Loss & Failure Causes"| Judge
```

* **The Decision:** Split environment curriculum generation into **two separate roles** alongside the **Agent**: a **Tweaker** (adversary proposing 18 physical, morphological, and sensor disturbances) and a **Balancer** ("cybernetic judge" regulating the Tweaker through a **Differentiable Bounded Knapsack** budget layer).
* **Why It Was Made:** A raw adversary wins trivially by maxing out the single perturbation that breaks the robot. Training a second full robot controller just to measure task difficulty doubles compute cost.
* **Why It Is Promising:** The Balancer acts like a market regulator. It tracks which specific disturbances correlate with robot failure and **raises the price** of exploiting weak spots while adjusting the total disturbance budget to keep the Agent near a **50% Win/Loss learning sweet spot** (Zone of Proximal Development). Combined with a **dual-condition survival warmup** (waiting until the robot reliably survives full episodes before ramping difficulty) and a **Perception Distortion Filter** (modeling encoder bias, IMU drift, noise, quantization, and latency), the curriculum stays challenging without collapsing training.

---

### 2. Geometry-Driven Limb Networks: Distinguishing Legs by Physics, Not Motor IDs

```mermaid
flowchart LR
    State["Torso State + All Active Limb Tokens"] --> Net1["Network 1: Limb-Aware Backbone (Global State & Value)"]
    Net1 --> Net2["Network 2: Shared Limb Transformer (MorphologicalLimbHead)"]
    Kin["Per-Limb 27D Live Kinematics (Geometry, Clearance, Velocity, Contact, Jacobians)"] --> Net2
    Net2 --> Cmd["Movement Commands (Target Angle, Effort, Free-Coast Stop)"]
```

* **The Decision:** Separate whole-body state understanding (**Network 1**) from per-limb motor control (**Network 2**, `MorphologicalLimbHead`), and describe every leg using a **27D live physical kinematics vector** (expanded into a 43D harmonic embedding) rather than a fixed joint index.
* **Why It Was Made:**
  * If a shared limb network only sees joint numbers, it cannot generalize when a leg is amputated, added, or mounted at a new angle.
  * **Consistent, Non-Mirrored Limb-Local Actuation:** Looking outward from hip to foot along *any* leg, commands are never mirrored between left and right sides: `+hip` always turns the joint **left** (counter-clockwise from above) and `+ankle` always bends the joint **downward**. Because commands are consistent in each leg's own frame rather than bilaterally mirrored, turning a *left-side* leg to its own left pushes backward in world space (driving the spider forward in stance) while turning a *right-side* leg to its own left swings forward—and rotating the spider changes which legs face the movement goal.
  * Truncating observations to 4 legs also makes standard backbones blind to legs 5 and 6 on hexapods.
* **Why It Is Promising:** Every leg—whether on a 3-legged Tripod, 4-legged Spider/Ant, or 6-legged Hexapod—is fed as a token into **both** Network 1 and Network 2 with all the physical context needed to find a coordinated gait:
  * **3D Attachment & True Segment Pointing:** Where the leg connects to the torso and where both the upper limb and ankle point in torso and world space (independent of XML bind pose), plus actual segment lengths.
  * **Universal Foot-Tip Clearance:** Vertical distance from a virtual horizontal plane at the lowest foot tip to each foot tip, normalized by a fixed standard ankle length so the lowest supporting foot is always `0`.
  * **Live Motion & Ground Contact:** Joint angular velocities and active ground contact so the network distinguishes weight-bearing stance legs from swinging airborne legs.
  * **World-Frame Action-Effect Directions (Kinematic Jacobians):** How `+hip` and `+ankle` rotations move the foot tip in world forward/right/up coordinates—giving the shared limb network immediate physical symmetry across left/right, front/back, and rotated postures without training on 100 robot bodies.

---

### 3. Goal-Directed Movements, Smooth Stance Holding & Confidence-Based Re-Planning

* **The Decision:** Have Network 2 command **structured joint movements**—a bijective **target angle** across each joint's physical `[min, max]` range, a **positive effort limit (`torque`)**, and an optional **free-coast `stop`**—driven by a smooth proportional-damped servo and re-evaluated dynamically on every step via Network 2's own action probability.
* **Why It Was Made:**
  1. **Avoiding 50 ms Torque Chatter:** Choosing raw uncorrelated torques every frame causes violent jitter on normal ground friction.
  2. **Preventing Limp Stance Collapse:** Simulated robot hinges often have zero passive spring stiffness; cutting motor torque to `0` the instant a supporting ankle reaches its target angle causes the leg to go limp under gravity. Smooth proportional holding resists sag on stance legs while `stop` still allows intentional zero-torque coasting.
  3. **Replacing Blind Timers with Dynamic Re-Planning:** A fixed multi-step action timer reacts too slowly if the robot slips, whereas running full Monte Carlo Tree Search (MCTS) on every single frame wastes compute while a leg swing is still progressing cleanly.
* **Why It Is Promising:** On **every step**, the updated limb kinematics pass through Network 2 to check the probability that Network 2 would still choose the ongoing target angle and torque. If both remain within a configurable confidence margin (default `10%` drop threshold), the leg **continues smoothly toward its target angle without running an MCTS rollout**. The moment posture changes enough that either angle or torque probability drops—or the target angle is reached—MCTS fires immediately to plan a new movement. Crucially, Network 2 is trained directly on the MCTS-evaluated `(target angle, torque, stop)` commands rather than collapsed motor signals.

---

### 4. Multi-Modal Latent Lookahead (Adapting Sampled MuZero to Legged Gaits)

* **Literature Positioning:** The planning engine in `la_mcts/` builds directly on established model-based RL foundations—**MuZero**, **Sampled MuZero**, **EfficientZero** (SimSiam latent consistency without pixel/state reconstruction), and **DreamerV3 / TD-MPC2** (symlog categorical value critics)—and is distinct from the black-box optimizer *LA-MCTS* (Wang et al., 2020).
* **The Decision & Why It Was Made:** Standard continuous planners propose actions from a single unimodal Gaussian, which averages distinct gait options into the middle. We pair Sampled PUCT lookahead and FiLM-conditioned `[0, 1]` latent dynamics with a **multi-peak compositional mixture policy** (2 target-angle modes and 4 effort modes per limb, ranked per limb so candidate `0` always represents each leg's best coordinated mode) and policy-informed MCTS priors. This lets lookahead search test genuinely distinct whole-body gait options when friction, payload, or leg count changes.

---

### 5. Master → Disciple Arena Co-Training (`arena_mode`)

* **The Decision:** Organize multi-seed training (e.g., 6 seeds) into a round-robin **Master (Active Actor) → Disciple** tournament where paired seeds swap roles every match.
* **Why It Was Made:** MCTS simulation is the main compute cost per environment step, and isolated seeds cannot benefit when another seed discovers a better gait.
* **Why It Is Promising:** In each match, only the **Master** pays the MCTS search cost to act in the environment. The **Disciple** observes the exact same transitions and joint commands 1-on-1 at zero extra MCTS rollout cost, updating off-policy and cross-pollinating gait discoveries across all directed seed pairs—nearly doubling learning updates per simulated physics step.

---

### 6. Progressive Velocity-to-Benchmark Reward Shaping

* **The Decision:** Train initially on clean signed forward velocity, then smoothly blend into the full standard `Ant-v5` benchmark reward (which includes quadratic torque penalties and survival bonuses) as episode returns climb, while keeping evaluation 100% unmodified `Ant-v5`.
* **Why It Was Made:** As diagnosed in [`evaluation.md`](evaluation.md), heavy early torque penalties combined with per-step survival bonuses create a *"survival paradox"*: standing still or falling early can score higher than energetic early walking attempts, stalling both the policy and the Win/Loss curriculum judge.
* **Why It Is Promising:** Gives the spider an unmistakable reason to move forward from the very first episode, then naturally tightens energy efficiency once forward locomotion is established.

---

## Comparison with Related Approaches (Summary from [`evaluation.md`](evaluation.md))

| Challenge | Conventional / Prior Approach | Bottleneck in Practice | Idea Used in This Project |
| :--- | :--- | :--- | :--- |
| **Adversarial Curriculum** | **RARL** (2-player minimax) / **PAIRED** (regret via 2nd solver) | RARL adversaries easily overpower the learner; PAIRED trains a second full solver agent. | **3-Agent BRL + Differentiable Knapsack:** A lightweight Judge prices weak-spot exploits and caps total difficulty budget around a 50% win rate. |
| **Changing Leg Count / Body Shape** | **MetaMorph / NerveNet** (multi-robot graph/token pretraining) | Requires simultaneous pretraining across dozens to ~100 robot topologies. | **27D Geometry + Action-Effect Limb Queries:** Trains on **one** 4-legged robot and transfers zero-shot to 3-leg Tripod & 6-leg Hexapod bodies. |
| **Action Execution & Planning** | Every-step raw torque jitter **or** fixed multi-step timers | Raw torques chatter and waste energy; fixed timers react late; zeroing torque collapses stance legs. | **Target-Angle Servo + Probability-Drop MCTS Skipping:** Smooth gravity-holding servo that skips MCTS while Network 2 stays confident and replans instantly on surprises. |
| **Population Training** | Independent parallel random seeds | Every seed pays full MCTS cost in isolation. | **Master → Disciple Arena:** 1-on-1 transition sharing in rotating pairs cross-pollinates gaits without extra MCTS rollouts. |

---

## Repository Map & Quickstart

```text
├── ant_morph_env/        # Procedural 3–6 leg MuJoCo generator & 18D BRL Ant/Spider wrapper (27D limb kinematics)
├── dog_morph_env/        # Unitree Go1 quadruped BRL wrapper
├── humanoid_morph_env/   # Humanoid-v5 BRL wrapper
├── brl_core/             # Balanced RL: Balancer ("Judge"), Tweaker ("Opponent"), Knapsack layer, Perception filter, Arena orchestrator
├── la_mcts/              # Limb-aware Backbone (Network 1), MorphologicalLimbHead (Network 2), FiLM Dynamics & Sampled MCTS
├── config/               # Dataclass defaults and config/default_config.yaml
├── experiments/          # Multi-seed Arena training, benchmark suite, progress plots & video/live viewer tools
├── evaluation.md         # Literature comparison and forensic control-loop audit
└── paper/                # Working preprint manuscript
```

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Start multi-seed Arena BRL training with periodic zero-shot evaluation (Standard, Tripod, Spider, Heavy-Ice, Hexapod)
.\.venv\Scripts\python.exe experiments/train_ant_brl.py

# Run automated verification suite
.\.venv\Scripts\python.exe -m pytest tests/test_ant_wrapper.py tests/test_perception_brl.py tests/test_morphological_limb_head.py tests/test_la_mcts.py tests/test_end_to_end.py -v
```

---

## Authorship, Intellectual Property & Attribution

* **Author & Principal Architect:** **Peter Szakony** — **Resilient Coder PS e.U.** (Austria) | `peter.szakony@hotmail.com`
* **Original Architectural Contributions (IP):**
  * **Balanced Reinforcement Learning (BRL):** Cybernetic 3-agent (`Agent`–`Tweaker`–`Balancer`) curriculum regulation with failure-correlation pricing, dual-condition survival warmup, and Differentiable Bounded Knapsack budget projection.
  * **Universal Geometry- & Jacobian-Driven Limb Control (`MorphologicalLimbHead`):** Decoupled Network-1 / Network-2 architecture using live 27D per-limb geometry, normalized foot-tip clearance, ground contact, and world-frame joint action-effect Jacobians for single-to-multi-topology zero-shot transfer.
  * **Dynamic Probability-Drop Movement Re-Planning & Smooth Stance Servoing:** Goal-directed `(angle, torque, stop)` limb actuation with proportional gravity holding and per-step Network-2 confidence gating to skip redundant MCTS rollouts.
  * **Master → Disciple Arena Co-Evolution:** Rotating 1-factorization round-robin pairing for zero-MCTS-overhead off-policy experience sharing across seeds.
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

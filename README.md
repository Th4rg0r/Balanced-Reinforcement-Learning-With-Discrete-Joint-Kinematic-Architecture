# Balanced Reinforcement Learning (BRL) & Universal Limb-Geometry Control

**Architectural Ideas for Self-Regulated Adversarial Training and Zero-Shot Multi-Leg Locomotion**

**Author & Principal Architect:** **Peter Szakony** — **Resilient Coder PS e.U.** (Austria)  
**Contact:** `peter.szakony@hotmail.com` | **License:** Apache 2.0

> [!NOTE]
> **Project Scope & Status:**  
> This README gives a simple, high-level overview of the **architectural ideas and design decisions** behind this project—*what* was built, *why* each decision matters, and what we learned from recent training runs. Active multi-seed experiments are ongoing.
>
> Live progress for the current run: https://web.resilient-coder.dev/ant-experiment/

---

## Why This Project Exists

Modern RL controllers can learn fast gaits on a fixed simulated robot in clean conditions, yet typically break down in two practical situations:

1. **Unstable Adversarial Curricula:** In 2-player self-play, an unconstrained adversary quickly makes physics impossible before the robot can walk. Workarounds like PAIRED require training a *second full solver agent* just to estimate solvability.
2. **Rigid Body Assumptions:** Wiring network outputs to fixed joint indices causes policies to fail when legs are added, removed, or remounted—unless pretrained across dozens or hundreds of robot bodies (e.g., MetaMorph on `Unimal-100`).

This project explores a compact set of architectural ideas to solve both problems from **single-morphology training**, using **unmodified `Ant-v5` benchmark rewards** from episode 1 (no reward shaping).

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

Instead of pitting a learner against an unconstrained adversary—or doubling compute with a second solver—curriculum generation is split into two roles alongside the **Agent**: a **Tweaker** proposing physical, leg-mount, and sensor disturbances, and a **Balancer** regulating it through a **Differentiable Bounded Knapsack** budget layer. Acting like a market regulator, the Balancer raises the price of disturbances that correlate with failure and tunes the total budget to hold the Agent near a **50% Win/Loss learning sweet spot**, gated by a warmup phase and paired with a **Perception Distortion Filter**.

---

### 2. Geometry-Driven Limb Networks: Distinguishing Legs by Physics, Not Motor IDs

```mermaid
flowchart LR
    State["Torso State + All Active Limb Tokens"] --> Net1["Network 1: Limb-Aware Backbone (Global State & Value)"]
    Net1 --> Net2["Network 2: Shared Limb Transformer (MorphologicalLimbHead)"]
    Kin["Per-Limb Live Kinematics (Geometry, Clearance, Velocity, Contact, Jacobians)"] --> Net2
    Net2 --> Cmd["Coordinated Whole-Body Commands (Target Angles, Efforts, Stop)"]
```

Whole-body state understanding (**Network 1**) is decoupled from per-limb motor control (**Network 2**, `MorphologicalLimbHead`), with every active leg represented as a token of its **live physical kinematics** rather than a fixed joint index. Because both networks reason over physical leg properties—attachment geometry, foot-tip clearance, velocity, contact, and world-frame kinematic Jacobians (how each joint moves the foot tip)—a single policy trained on a 4-legged robot can transfer zero-shot to 3-legged Tripods and 6-legged Hexapods without multi-body pretraining.

---

### 3. Goal-Directed Servo Control & Confidence-Based Re-Planning

Instead of outputting raw per-frame torques, Network 2 commands **target joint angles**, **effort limits**, and an optional **free-coast `stop`**, executed by a smooth damped servo that avoids torque chatter and helps stance legs hold against gravity. On each step, Network 2 checks how confident it still is in the ongoing movement: while confidence stays high, the leg **continues smoothly without triggering MCTS**, and as soon as posture shifts enough that confidence drops (or the target is reached), MCTS replans immediately.

---

### 4. Whole-Body Multi-Modal Latent Lookahead

The planner builds on **MuZero / Sampled MuZero**, **EfficientZero**, and **DreamerV3 / TD-MPC2**, extended with **multi-step latent transitions** so shallow trees plan across meaningful gait phases rather than single frames. To preserve inter-leg coordination and avoid averaging distinct gaits together, Network 2 outputs a **whole-body multi-peak mixture policy** over all joints at once—so every sample proposes a **coordinated full-body move** for MCTS to evaluate.

---

### 5. Master → Disciple Arena Co-Training

Multiple seeds train together in a rotating round-robin **Master → Disciple** tournament. Only the **Master** pays the MCTS simulation cost to act in the environment, while the **Disciple** learns off-policy from the exact same transitions at zero extra rollout cost—sharing gait discoveries across the entire population.

---

## Comparison with Related Approaches

| Challenge | Conventional / Prior Approach | Bottleneck in Practice | Idea Used in This Project |
| :--- | :--- | :--- | :--- |
| **Adversarial Curriculum** | **RARL** (2-player minimax) / **PAIRED** (2nd solver) | Adversaries overpower the learner, or require training a second full solver. | **3-Agent BRL + Differentiable Knapsack:** A lightweight Judge prices weak-spot exploits and keeps difficulty near a 50% win rate. |
| **Changing Leg Count / Body Shape** | **MetaMorph / NerveNet** (multi-robot pretraining) | Requires pretraining across dozens to ~100 robot topologies. | **Geometry + Jacobian Limb Tokens:** Trains on **one** 4-legged robot and transfers zero-shot to 3-leg Tripod & 6-leg Hexapod bodies. |
| **Action Execution & Planning** | Raw per-step torques **or** fixed multi-step timers | Raw torques chatter; fixed timers react late; independent per-leg sampling breaks coordination. | **Whole-Body Multi-Peak Servo + Confidence-Gated MCTS:** Jointly samples coordinated moves and skips MCTS while confidence stays high. |
| **Population Training** | Independent parallel random seeds | Every seed pays full MCTS cost in isolation. | **Master → Disciple Arena:** Rotating transition sharing cross-pollinates gaits with zero extra MCTS rollouts. |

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

# Start multi-seed Arena BRL training with periodic zero-shot evaluation
.\.venv\Scripts\python.exe experiments/train_ant_brl.py

# Run automated verification suite
.\.venv\Scripts\python.exe -m pytest tests/test_ant_wrapper.py tests/test_perception_brl.py tests/test_morphological_limb_head.py tests/test_la_mcts.py tests/test_end_to_end.py -v
```

---

## Authorship, Intellectual Property & Attribution

* **Author & Principal Architect:** **Peter Szakony** — **Resilient Coder PS e.U.** (Austria) | `peter.szakony@hotmail.com`
* **Original Architectural Contributions (IP):**
  * **Balanced Reinforcement Learning (BRL):** 3-agent (`Agent`–`Tweaker`–`Balancer`) curriculum regulation with failure-correlation pricing, warmup gating, and Differentiable Bounded Knapsack budget projection.
  * **Universal Geometry- & Jacobian-Driven Limb Control (`MorphologicalLimbHead`):** Decoupled Network-1 / Network-2 architecture using live per-limb kinematics and world-frame action-effect Jacobians for single-to-multi-topology zero-shot transfer.
  * **Whole-Body Multi-Peak Servo Control & Confidence-Gated Re-Planning:** Joint whole-body sampling over `(angle, torque, stop)` commands with damped gravity holding and per-step confidence gating.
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

## Case Study: Lessons from the Last Four Runs

The four most recent 6-seed Arena runs (all trained on a 4-legged Ant with raw `Ant-v5` rewards) show how each bug fix and math cleanup reshaped behavior. Because the runs ended at very different lengths, episode and step counts are listed alongside each result.

| Run | Status / Length | Best Eval Score (med / max) | Recent Actor Median (`tail-20`) | Main Takeaway |
| :--- | :--- | :---: | :--- | :--- |
| **`10_12_10`** | Stopped (`4,391–4,392` eps, `1.92M–2.13M` steps) | `1513.0 / 1737.5` | `1.041 m/s`, **`226` steps** | Very fast, but flipped early without enough penalty. |
| **`20_12_10`** | Stopped (`794` eps, `649k–684k` steps) | `1596.4 / 1670.9` | `0.778 m/s`, **`1000` steps**, ret `1643.0` | Strong & balanced, but got stuck relying on one leg. |
| **`25_12_12`** | Stopped early (`147–148` eps, `76.6k–112.3k` steps) | `1007.0 / 1043.8` | `0.033 m/s`, **`1000` steps**, ret `998.2` | First run after per-limb & balancer fixes; solid survival before stopping early. |
| **`26_12_20`** | **Active** (`368–369` eps, `292k–318k` steps, post-warmup) | `1118.0 / 1331.0` | `0.219 m/s` (`280k–320k` med), **`81.8%` 1k-step**, peak `0.547 m/s` | Cleanest math so far; exited warmup cleanly and hit `0.40`/`0.50 m/s` much earlier than `20_12_10`. |

### 1. `10_12_10` — Fast, but Unstable at the End
This run reached the highest raw speeds (`1.041 m/s` median across the last 20 actor episodes per seed) and strong peak eval scores (`1737.5`). However, late-run stability collapsed: median survival fell to `226` steps (mean `283.9`), `ema_win_rate` dropped to `0.008`, and `r_ref` fell back to `0.0`.

* **What went wrong:** The environment allowed the robot to stay flipped upside down for **2.0 seconds** before ending the episode. Quick, reckless bursts that ended in a flip went largely unpenalized, so the policy stopped improving stability.
* **Fix applied:** Tightened `upside_down_time_limit` from `2.0s` to `0.5s` (`eb363ac`).

### 2. `20_12_10` — Very Strong, but Stuck in a Local Optimum
After tightening flip termination and retuning the model/MCTS (`8998297`), `20_12_10` became our strongest balanced baseline: `1000`-step median survival, `0.778 m/s` median speed (`35.45 m` distance), `1643.0` median return, and an `ema_win_rate` of `0.493`—right at the 50% BRL sweet spot.

* **What went wrong (qualitative observation):** Although results were strong, the gait leaned heavily on **a single leg**—a classic local optimum that limited how much further performance and symmetry could grow.

### 3. `25_12_12` — Early Check After Per-Limb & Balancer Fixes
Following the per-limb math fix (`9690755`) and balancer fixes (`f5da5e4`), `25_12_12` quickly locked in `1000`-step survival and `~1000` return across all 6 seeds. It was stopped after only `147–148` episodes (still in early warmup, `0.033 m/s`), so it served mainly as a sanity check before the torque tweak (`2e18a52`) and the bigger math cleanup below.

### 4. `26_12_20` (Current Active Run) — Why It Looks Promising
Before launching `26_12_20`, several subtle mathematical ambiguities were cleaned up (`c0a6a20`). In plain terms:

1. **Smoother latent scaling:** Replaced sharp `min/max` scaling with `sigmoid(LayerNorm)`, so a single extreme value can't destabilize the rest of the vector or cause sudden gradient jumps.
2. **True running-average memory:** Combined current and past latent states with a standard weighted average (`(1 - α) * new + α * old`) instead of re-normalizing the sum, keeping memory consistent over time.
3. **Teaching the planner about falls:** Added a `done` prediction to the latent world model so MCTS stops counting fake future rewards after a simulated flip or termination.
4. **Sharper value critic:** Narrowed the critic's value range from `[-45, 150]` to `[-15, 35]` using the same 241 bins—giving the network much finer resolution where normal per-step rewards actually live.
5. **Balanced per-limb variance:** Cleaned up how per-limb angle and torque spread are combined across mixture peaks (building on `9690755`) so the policy explores evenly across legs instead of collapsing onto one.

**Latest progress (`ep 368–369`, post-warmup):** With zero NaNs or warnings across all 6 seeds, `26_12_20` exited warmup cleanly (`ep 301–311`) with BRL holding near equilibrium (`ema_win_rate` `0.408–0.598`). Sustained `1000`-step velocity broke out to **`0.251 m/s` median** in `ep 346–360` and reached **`0.547 m/s`** (`s47 ep 352`, `27.3 m`, return `1452.1`)—hitting `0.40 m/s` ~54k steps earlier and `0.50 m/s` ~85k steps earlier than `20_12_10`. At `Eval @ Ep 350`, scores reached `1118.0` median / `1331.0` max (`4/6` new bests, faster than `20_12_10` on `hexapod_6leg`, `harsh_random`, and `spider_longleg` video rollouts), though `1000`-step survival and OOD return still trail `20_12_10` slightly.

Live metrics are tracked at https://web.resilient-coder.dev/ant-experiment/.

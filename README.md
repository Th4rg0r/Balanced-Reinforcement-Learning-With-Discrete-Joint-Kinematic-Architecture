# Balanced Reinforcement Learning (BRL) & Discrete Joint Kinematic Architecture for Zero-Shot Morphological Locomotion

**Cybernetic 3-Agent Self-Play Curriculum, Differentiable Knapsack Perturbation Control, and Universal Limb-Attachment Transformers with Sampled Latent MCTS**

**Principal Architect & Researcher:** **Peter Szakony** — **Resilient Coder PS e.U.** (Austria)  
**Contact:** `peter.szakony@hotmail.com` | **License:** Apache 2.0 | **Paper:** [Working Preprint Draft (`paper/main.tex`)](paper/main.tex) | **Scientific Review:** [`evaluation.md`](evaluation.md)

> [!IMPORTANT]
> **Research Status — Active Investigation & Configuration Tuning in Progress:**  
> This repository and accompanying manuscript present an **active research investigation**. The theoretical architectures—**Balanced Reinforcement Learning (BRL)** and the **Discrete Joint / Universal Kinematic Limb-Attachment Network (`MorphologicalLimbHead`)**—are fully implemented and verified via automated test suites, and preliminary multi-seed runs confirm the feasibility of zero-shot discrete topology transfer (4 legs $\to$ 3 legs and 6 legs). Hyperparameter calibration, reward-reference scaling, and torque-smoothing configurations for long-horizon gait efficiency are **actively under development** (see [Section 5](#5-preliminary-proof-of-concept-diagnostics--ongoing-configuration-research)).

---

## TL;DR

* **The Research Problem:** Contemporary Reinforcement Learning (RL) controllers achieve high performance on fixed body morphologies under nominal training conditions, but typically fail when confronted with out-of-distribution physical disturbances, degraded sensor perception, or sudden structural changes to the robot's discrete joint/limb topology (such as limb amputation or adding extra limbs) unless pre-trained across dozens or hundreds of distinct robot geometries.
* **Core Architectural Contributions (by Peter Szakony, Resilient Coder PS e.U.):**
  1. **Balanced Reinforcement Learning (BRL) — Cybernetic 3-Agent Curriculum with Differentiable Knapsack Allocation:** Extends adversarial RL from unstable 2-player minimax games (**RARL**) or dual-solver regret estimation (**PAIRED**) into a microeconomic 3-agent regulatory loop:
     * **The Agent (Solver):** The primary continuous control learner.
     * **The "Tweaker" (Adversary):** A constrained stochastic Beta-PPO agent that perturbs 18 physical, morphological, and perceptual environment parameters to challenge the Agent.
     * **The "Balancer" (Cybernetic Judge):** A DDPG/TD3 meta-controller with Twin Q-Critics that dynamically regulates per-parameter upper limits $L_e$, failure-correlated unit costs $C_e$ (weighted by empirical Pearson failure correlation $\boldsymbol{\rho}_{\text{fail}}$), and total perturbation budget $B_e$ via an exact **Differentiable Bounded Knapsack Projection** (`DifferentiableKnapsackProjection`) to maintain a balanced $\approx 50\%$ Win/Loss Zone of Proximal Development (ZPD).
  2. **Discrete Joint / Universal Kinematic Limb-Attachment Architecture (`MorphologicalLimbHead`):** Decouples the creature's morphology-agnostic global torso representation $z_t \in [0, 1]^{256}$ from discrete limb/joint actuation. Each limb $i$ is represented by a **19D current-geometry kinematic vector**—encoding its **3D torso-relative attachment anchor** $(\text{fwd}_i, \text{right}_i, \text{up}_i)$, **instantaneous torso-relative and world-relative yaw/down-pitch angles** for **both** the 1st segment (upper limb) and 2nd segment (ankle) completely independent of default XML mount orientation, **limb and ankle segment lengths** $(L_{1,i}, L_{2,i})$, **world-forward & torso-center relative horizontal position**, and **equivalent command & min-max range joint angles**—projected into a **35D harmonic geometric embedding**. A **Peak-Conditioned Compositional Transformer Encoder-Decoder** attends across the global torso token and all active limbs to output coordinated multi-limb actuation distributions (supporting both **Joint-Ready 6-Head target-angle / positive-torque / boolean-stop control** and legacy direct-torque GMM modes)—enabling **single-to-multi-topology zero-shot transfer** (training exclusively on a 4-legged Quadruped $\to$ zero-shot control of a 3-legged Tripod and 6-legged Hexapod).
  3. **Master (Active Actor) $\to$ Disciple Arena Co-Evolution (`arena_mode`):** Organizes multi-seed populations (e.g., $N=6$ seeds) into a **1-factorization round-robin tournament** (`generate_arena_phase_schedule`) of directed 1-on-1 `(Master / Active Actor, Disciple)` pairings. In each match, the **Master** interacts with the environment via Sampled Continuous MCTS and trains on-policy, while the **Disciple** observes every transition 1-on-1 under the same perceived context and limb kinematics and updates its networks off-policy (`train_step` + MuZero Reanalyze) without paying duplicate MCTS rollout compute—doubling sample efficiency per environment step and cross-pollinating gait discoveries across all $N(N-1)$ directed seed pairs.
* **Planning Backbone & Literature Positioning (`la_mcts/`):**
  * Rather than claiming continuous latent Monte Carlo Tree Search itself as a new invention, our planning solver builds directly upon **MuZero** (Schrittwieser et al., 2020), **Sampled MuZero** (Hubert et al., 2021), **EfficientZero** (Ye et al., 2021, for SimSiam temporal consistency), and **DreamerV3 / TD-MPC2** (Hafner et al., 2023; Hansen et al., 2024, for Symlog two-hot value support). We extend Sampled MuZero specifically for multimodal morphological control via a **Multi-Peak Compositional Tanh-GMM Actor Head** ($M=4$ modes), **Action-Conditioned FiLM Residual Dynamics**, and **$[0, 1]^{256}$ Row-Wise Min-Max Latent Normalization**.
  * *Terminology Disambiguation:* The package name `la_mcts/` denotes *Latent-State Continuous MCTS with Compositional GMM* and is distinct from the black-box optimization algorithm *LA-MCTS* (*Latent Action MCTS* via SVM space partitioning) by Wang et al. (NeurIPS 2020).

---

## 1. Introduction & Scientific Positioning

When AlphaGo (Silver et al., 2016, 2017) and MuZero (Schrittwieser et al., 2020) demonstrated superhuman mastery in board and video games, two mechanisms were central to their resilience: **self-play curriculum co-evolution** (where the environment/opponent scales continuously with the learner's capability) and **lookahead planning in a learned latent representation**.

Since 2020, substantial progress has been made in adapting latent planning, adversarial environment design, and multi-morphology control to continuous robotics:
* **Latent Planning in Continuous Action Spaces:** **Sampled MuZero** (Hubert et al., ICML 2021) extended MuZero to continuous high-dimensional control via importance-weighted Sampled PUCT over action proposals $\beta(\cdot \mid z)$, while **EfficientZero** (Ye et al., NeurIPS 2021) introduced SimSiam self-supervised latent consistency across multi-step unrolls without observation reconstruction, and **DreamerV3** (Hafner et al., 2023) / **TD-MPC2** (Hansen et al., ICLR 2024) established symlog two-hot categorical value critics.
* **Adversarial Curriculum & Unsupervised Environment Design (UED):** **RARL** (Pinto et al., ICML 2017) formulated physical disturbance rejection as a 2-player zero-sum game, **ADR** (OpenAI, 2019) shifted domain randomization bounds via heuristic thresholds, and **PAIRED** (Dennis et al., NeurIPS 2020) introduced a third entity (an *Antagonist* solver) so an environment *Teacher* could maximize regret between Antagonist and Protagonist.
* **Morphology-Agnostic Locomotion:** Graph Neural Networks (**NerveNet**, Wang et al., ICLR 2018; **SMP**, Huang et al., ICML 2020) and Transformer controllers (**Amorpheus**, Kurin et al., ICLR 2021; **MetaMorph**, Gupta et al., ICLR 2022) replaced fixed-dimension MLPs with kinematic graph or depth-first-search (DFS) joint token sequences.

### Where Existing Methods Fall Short—and Why Our Two Core Ideas Are Promising

Despite these advances, two fundamental bottlenecks remain in robust morphological robotics:

1. **The Regret-Estimation & Unconstrained Adversary Bottleneck in Adversarial RL:**  
   In 2-player **RARL**, an unconstrained adversary can trivially overpower the learner (e.g., setting ground friction to zero or applying extreme forces before a gait is learned), collapsing training. **PAIRED** avoids unsolvable environments only by training a *second full solver agent* (the Antagonist) in parallel to estimate regret, doubling solver compute and still struggling when both protagonist and antagonist fail simultaneously on high-dimensional continuous physics spaces.
2. **The Multi-Topology Pretraining Requirement in Universal Morphology Controllers:**  
   Transformer approaches like **MetaMorph** achieve zero-shot generalization to unseen robots only after **large-scale multi-morphology pretraining across ~100 distinct robot topologies (`Unimal-100`)**. In many real-world engineering scenarios, a team only has access to a *single* nominal robot topology during training (e.g., a 4-legged quadruped), yet needs the learned controller to survive sudden structural changes **zero-shot**—such as losing a leg in the field (3-legged Tripod) or redeploying the brain onto a 6-legged Hexapod chassis—without pretraining on a fleet of 100 body designs or running a 40-second online Bayesian behavior search (**Cully et al.**, Nature 2015).

This project addresses these two bottlenecks directly through **Balanced Reinforcement Learning (BRL)** and the **Discrete Joint / Universal Kinematic Limb-Attachment Architecture (`MorphologicalLimbHead`)**, coupled with a **Compositional Multi-Peak Sampled MuZero** solver.

| Research Dimension | Prior State of the Art | Key Limitation in Prior Work | Architectural Contribution & Validity in This Work |
| :--- | :--- | :--- | :--- |
| **Adversarial Self-Play & Curriculum** | **RARL** (Pinto et al., 2017); **ADR** (OpenAI, 2019); **PAIRED** (Dennis et al., 2020) | RARL adversaries easily overpower the learner; PAIRED requires training a second full Antagonist solver to estimate regret. | **Balanced Reinforcement Learning (BRL):** Replaces the second solver with a microeconomic **TD3 Balancer ("Judge")** that prices each perturbation dimension via empirical Pearson failure correlation $\boldsymbol{\rho}_{\text{fail}}$ and constrains the **Beta-PPO Tweaker** through an exact **Differentiable Bounded Knapsack Projection** (KKT bisection + implicit hyperplane differentiation). |
| **Zero-Shot Discrete Morphology Transfer** | **NerveNet** (Wang et al., 2018); **Amorpheus** (Kurin et al., 2021); **MetaMorph** (Gupta et al., 2022) | MetaMorph requires pretraining across ~100 distinct robot topologies (`Unimal-100`) to generalize to unseen discrete body graphs. | **Discrete Joint / Universal Limb-Attachment Head (`MorphologicalLimbHead`):** Decouples the global torso latent $z_t \in [0,1]^{256}$ from per-limb **19D $\to$ 35D harmonic current-geometry queries** (torso-relative 3D anchor, current torso- & world-relative limb and ankle angles ignoring default stick, limb & ankle lengths, world horizontal position, and equivalent command angles) inside a **Peak-Conditioned Compositional Transformer**, enabling **Single-Topology (4-leg) $\to$ Multi-Topology (3-leg Tripod & 6-leg Hexapod) Zero-Shot Transfer**. |
| **Continuous Latent Tree Search** | **Sampled MuZero** (Hubert et al., 2021); **EfficientZero** (Ye et al., 2021); **DreamerV3 / TD-MPC2** (2023/2024) | Standard unimodal Gaussian actors struggle to represent distinct gait modes when morphology or surface friction changes abruptly. | **Compositional Multi-Peak Extension of Sampled MuZero:** Integrates Sampled PUCT, SimSiam unroll consistency, and Symlog support critics with a **$M=4$-Peak Compositional Tanh-GMM Actor**, **FiLM-modulated residual dynamics**, and **$[0,1]^{256}$ Min-Max latent normalization**. |

---

## 2. Balanced Reinforcement Learning (BRL): Cybernetic 3-Agent Curriculum

### Why Microeconomic Knapsack Regulation Is Promising
To adapt self-play curriculum evolution to non-symmetric physical environments without training a duplicate solver agent, **Balanced Reinforcement Learning (BRL)** formulates environment curriculum design as a regulated microeconomic market between three interacting RL entities:

```mermaid
flowchart LR
    B["3. The Balancer ('The Judge')\nDDPG / TD3 Meta-Controller"] -->|"Upper Limits L_e, Failure-Weighted\nCosts C_e, Total Budget B_e"| K["Differentiable KKT\nKnapsack Projection"]
    T["2. The Tweaker ('The Opponent')\nStochastic Beta-PPO Adversary"] -->|"Raw Proposals w_raw"| K
    K -->|"Feasible 18D Perturbation\nVector w_e"| E["Dynamic Environment E(w_e)\n(Morphology, Ice, Wind, Noise)"]
    A["1. The Agent ('The Solver')\nSampled Latent MCTS + Limb Head"] -->|"Smoothed Continuous\nTorques a_t"| E
    E -->|"Distorted Obs, Reward"| A
    E -->|"Win / Loss Outcome,\nFailure Correlations rho_fail"| B
    E -->|"Adversarial Utility"| T
```

1. **The Agent (The Solver):** Any continuous RL controller (here, our Sampled Latent MCTS solver with the Universal Limb-Attachment Head).
2. **The "Tweaker" (The Constrained Adversary):** A stochastic Proximal Policy Optimization (PPO) agent with a bounded $\text{Beta}(\alpha, \beta)$ policy over $P = 18$ physical, morphological, and perceptual perturbation dimensions (limb length scaling, limb amputation, payload mass, icy friction, joint damping, actuator weakening, turbulent 3D wind gusts, terrain heightfields, sensor noise, dropout, and latency). Its objective is to discover coordinated environmental perturbations that challenge the Agent.
3. **The "Balancer" (The Cybernetic Judge):** A DDPG/TD3 meta-controller with Twin Q-Critics whose objective is to lock the Agent–Tweaker Win/Loss ratio at a target Nash equilibrium ($\rho^* = 0.50$, Zone of Proximal Development). Rather than directly choosing physics parameters, the Balancer sets the **rules of the market** for episode $e$:
   * **Per-parameter upper limits** $L_e \in \mathbb{R}_+^P$ (how severely any single physical/perceptual property may be degraded),
   * **Per-parameter worsening costs** $C_e \in \mathbb{R}_+^P$ (how expensive each perturbation dimension is to exploit), and
   * **Total perturbation budget** $B_e \in \mathbb{R}_+$ (the total "worsening points" available to the Tweaker).

### Theoretical Validity: Failure-Sensitivity Pricing & Exact Differentiable Knapsack Projection
Two mathematical mechanisms give BRL its theoretical strength:
* **Targeted Anti-Exploit Pricing via $\boldsymbol{\rho}_{\text{fail}}$:** The Balancer continuously tracks the empirical Pearson correlation $\boldsymbol{\rho}_{\text{fail}} \in [-1, 1]^P$ between each perturbation dimension $w_{e,i}$ and Agent failure. Whenever the Tweaker discovers a single lethal parameter that breaks the Agent, $\rho_{\text{fail},i}$ rises; the Balancer's cybernetic auxiliary loss immediately increases the price $C_{e,i}$ and tightens the cap $L_{e,i}$ on that vulnerability while rewarding high Shannon entropy $\mathcal{H}(p_{\text{spend}})$ across the Tweaker's budget allocation. This prevents degenerate single-parameter exploits and forces multi-dimensional robustness.
* **Exact Differentiable Bounded Knapsack Layer (`brl_core/knapsack_proj.py`):** Every raw perturbation vector $w_{\text{raw}}$ proposed by the Tweaker is projected onto the Balancer's feasible polytope by solving the continuous quadratic program:
  $$w_e = \arg\min_{w \in \mathbb{R}^P} \frac{1}{2}\|w - w_{\text{raw}}\|_2^2 \quad \text{subject to} \quad 0 \le w_i \le L_{e,i}, \quad \sum_{i=1}^P C_{e,i}\, w_i \le B_e$$
  In `forward()`, the exact Karush-Kuhn-Tucker (KKT) Lagrange multiplier $\lambda^* \ge 0$ is found via 25 vectorized bisection steps (`1e-7` precision). In `backward()`, exact analytical gradients are propagated through the active hyperplane $\mathcal{I}_{\text{act}} = \{i : 0 < w_{e,i} < L_{e,i}\}$ via implicit differentiation:
  $$\frac{\partial \mathcal{L}}{\partial w_{\text{raw},i}} = \mathbb{I}(i \in \mathcal{I}_{\text{act}})\!\left(g_i - \frac{\sum_{j \in \mathcal{I}_{\text{act}}} C_{e,j}\, g_j}{\sum_{j \in \mathcal{I}_{\text{act}}} C_{e,j}^2 + \epsilon}\, C_{e,i}\right)$$
  While concurrent 2026 research explores discrete 0/1 knapsack relaxations via dynamic programming (Vivier-Ardisson et al., 2026), BRL embeds a continuous bounded quadratic knapsack operator directly inside a 3-agent adversarial RL curriculum.

### Master (Active Actor) $\to$ Disciple Arena Co-Evolution (`arena_mode`)
To maximize sample efficiency and cross-pollinate behavioral discoveries across a multi-seed population without doubling MuJoCo physics and MCTS tree-search compute, the training orchestrator (`BRLTrainingOrchestrator.run_episode` in `brl_core/orchestrator.py` and `run_arena_training` in `experiments/train_ant_brl.py`) implements a **Master (Active Actor) $\to$ Disciple Arena**:

```mermaid
flowchart LR
    subgraph Match["1-on-1 Directed Arena Match (Master Seed A -> Disciple Seed B)"]
        M["Master / Active Actor (Seed A)\nBalancer + Tweaker + MCTS Search"] -->|"1. Generates w_e & Executes\nMCTS Action a_t"| Env["MuJoCo Environment E(w_e)\n19D Limb Kinematics"]
        Env -->|"2. Transition (s_t, a_t, r_t, s_{t+1}, k_t)\nOn-Policy Rollout"| M
        Env -->|"3. 1-on-1 Live Observation\n(Zero MCTS Search Overhead)"| D["Disciple (Seed B)\nOff-Policy Unroll & Reanalyze"]
        M -.->|"4. Next Round Reversal:\nSeed B becomes Master -> Seed A becomes Disciple"| D
    end
```

* **Complete 1-Factorization Round-Robin Schedule (`generate_arena_phase_schedule`):** For $N$ seeds (e.g., $N = 6$ seeds `42..47`), each Phase is partitioned into $2(N - 1) = 10$ rounds of $N / 2 = 3$ concurrent disjoint `(Master, Disciple)` pairs. Every forward pairing `[(A, B), ...]` is immediately followed by its role-reversed round `[(B, A), ...]`, ensuring that across a single Phase all $N(N - 1) = 30$ directed pairings occur exactly once and every seed spends 50% of rounds as **Master (Active Actor)** and 50% as **Disciple**.
* **1-on-1 Transition Sharing & Zero-MCTS Disciple Updates:** At the start of a match episode, both Master and Disciple receive the same episode context (`set_episode_context(tweak_vector, action_mask, limb_kinematics, joint_ranges_rad)`). At every environment step $t$, only the Master executes the $N_{\text{sim}}$-simulation MCTS lookahead to select $a_t$, while the Disciple observes the resulting transition `(obs, action, reward, next_obs, terminated, truncated, info)` 1-on-1 into its replay buffer and runs synchronized off-policy Actor-Critic unroll updates (`train_step` every `train_every_steps`) and periodic MuZero Reanalyze (`reanalyze_batch`).
* **Synchronized Curriculum & Duel Tracking:** Both Master and Disciple update their respective dual-condition warmup trackers (`_warmup_survival_steps`, `_warmup_returns`), `WinEvaluator` reference returns, and `BalancerReplayBuffer` outcome statistics from the shared episode, allowing every seed to learn directly from both its own MCTS exploration and the locomotion strategies discovered by every other seed in the population.

---

## 3. Discrete Joint / Universal Kinematic Limb-Attachment Architecture (`MorphologicalLimbHead`)

### Why Geometric Anchor Querying Enables Single-to-Multi-Topology Zero-Shot Transfer
Standard RL policies bind their output layer to a fixed vector of joint torques $\mathbb{R}^{d_a}$, breaking immediately if a limb is removed or added. Prior universal controllers such as **MetaMorph** (Gupta et al., ICLR 2022) tokenize the kinematic tree in a fixed depth-first-search (DFS) order and require pretraining across ~100 distinct robot topologies (`Unimal-100`) so the Transformer can interpolate across body graphs.

Our **Discrete Joint / Universal Kinematic Limb-Attachment Architecture (`la_mcts/gmm_heads.py`)** takes a fundamentally more sample-efficient geometric approach:
1. **Morphology-Agnostic Global Torso Latent ($z_t$):** The main Pre-LN Transformer backbone encodes the creature's overall dynamic state into a normalized latent vector $z_t \in [0, 1]^{256}$ without hardcoding the number of downstream limbs.
2. **19D Current-Geometry Per-Limb Kinematics $\to$ 35D Harmonic Geometric Embedding ($\mathbf{k}_i$):** Each discrete limb $i \in \{1, \dots, N_{\text{limbs}}\}$ is queried purely by its **current physical geometry in 3D space**—completely ignoring the XML's default mount/stick orientation—via a 19D vector computed from the instantaneous 3D segment vectors of the 1st segment (upper limb: $\mathbf{v}_{1,i}^{\text{world}} = \text{xpos}[\text{foot}_i] - \text{xpos}[\text{aux}_i]$) and 2nd segment (ankle: $\mathbf{v}_{2,i}^{\text{world}} = 2(\text{xipos}[\text{foot}_i] - \text{xpos}[\text{foot}_i])$):
   * **Torso-Relative 3D Anchor (`0..2`):** $[\text{anchor\_fwd}_i, \text{anchor\_right}_i, \text{anchor\_up}_i]$ relative to the torso center (`+fwd` = front of torso, `-fwd` = behind torso; `+right` = right of torso, `-right` = left of torso; `+up` = above torso center).
   * **Current Torso-Relative & World-Relative Limb and Ankle Angles (`3..10`):** 8 normalized angles in $[-1, 1]$ ($\text{rad} / \pi$)—`[limb_torso_yaw, limb_torso_pitch, ankle_torso_yaw, ankle_torso_pitch, limb_world_yaw, limb_world_pitch, ankle_world_yaw, ankle_world_pitch]`—where `0° (0.0)` = exact front/world-forward or exact horizontal, `+90° (+0.5)` = right or exact vertical down, `-90° (-0.5)` = left or exact vertical up, and `±180° (±1.0)` = back/world-backward. Inside `encode_kinematics()`, each of the 8 angles $a_k$ is harmonically expanded as $[a_k, \cos(\pi a_k), \sin(\pi a_k)]$ ($8 \times 3 = 24\text{D}$).
   * **Limb & Ankle Lengths (`11..12`):** Physical lengths $[L_{1,i}, L_{2,i}] = [\|\mathbf{v}_{1,i}^{\text{world}}\|_2, \|\mathbf{v}_{2,i}^{\text{world}}\|_2]$ in meters.
   * **World-Forward & Torso-Center Horizontal Position (`13..14`):** $[\text{world\_pos\_fwd}_i, \text{world\_pos\_right}_i] \in [-1, 1]$ (`+1` forward = leg is currently directly in front of the torso along world $+X$, `-1` = behind along world $-X$; `+1` side = right of torso along world $-Y$, `-1` = left along world $+Y$).
   * **Equivalent Command Angles & Min-Max Range Angles (`15..18`):** $[\text{cmd\_hip\_norm}_i, \text{cmd\_ankle\_norm}_i] \in [-1, 1]$ (the exact 2nd-network output angle needed to command the hip and ankle to their current positions: $(q - \text{mid}_{\text{rad}}) / (\pi/2)$) and $[\text{range\_hip\_norm}_i, \text{range\_ankle\_norm}_i] \in [-1, 1]$ (current joint angle relative to physical $[r_{\min}, r_{\max}]$ movement limits).
3. **Inter-Limb Spatial Self-Attention & Peak-Conditioned Joint-Ready Compositional Decoding:**
   ```mermaid
   flowchart LR
       Z["Global Torso Latent\nz_t in [0, 1]^256"] --> Enc["Pre-LN Transformer Encoder\n(Global + All Active Limb Tokens)"]
       K["Per-Limb 19D -> 35D Harmonic Queries\nk_1 ... k_{N_limbs}\n(3D Anchor, Limb/Ankle Torso & World Angles,\nLengths, World Pos, Command & Range Angles)"] --> Enc
       Enc -->|"Coordinated Body\nMemory"| Dec["Pre-LN Transformer Decoder"]
       P["Angle (M_a=2) & Torque (M_t=4)\nPeakPositionalEncodings"] --> Q["Mode-Limb Composition Queries"]
       K --> Q
       Q --> Dec
       Dec --> Out["6 Per-Limb Joint-Ready Heads:\n2-Peak Target Angles, 4-Peak Positive Torques,\nand Per-Hinge Boolean Stop Flags"]
   ```
   * **Encoder (Cross-Limb Coordination):** Projects $z_t$ and all currently present 35D limb embeddings $\{\mathbf{k}_1, \dots, \mathbf{k}_{N_{\text{limbs}}}\}$ into a shared token space ($d_{\text{limb}} = 128$) with permutation-invariant role embeddings (`global_type_emb`, `limb_type_emb`) and runs Pre-LN Multi-Head Self-Attention. Thus, every limb is aware of whether a neighboring leg has been amputated (`Tripod-Ant`, $N_{\text{limbs}}=3$) or whether additional middle legs are present (`Hexapod-Ant`, $N_{\text{limbs}}=6$).
   * **Decoder (Joint-Ready Target-Angle, Positive-Torque & Stop Heads via `PeakPositionalEncoding`):** Fuses each limb embedding with **Peak Positional Encodings** for target-angle modes ($M_a = 2$) and positive-torque modes ($M_t = 4$). In `joint_ready_mode`, the decoder predicts per-limb target angles in $[-1, 1]$ (mapped to $\text{mid}_{\text{rad}} + a_{\text{norm}} \cdot \frac{\pi}{2}$ and clamped to $[r_{\min}, r_{\max}]$), positive torque magnitudes in $(0, 1)$, and boolean stop flags (`stop_logits`). Each limb executes its commanded target angle across up to `max_limb_action_steps` steps until both hinges arrive within `angle_tolerance_deg` (or trigger stop).
   * **Coherent Gait Mode Selection (`select_composition`):** Rather than sampling independent noise at each joint on every frame, mode-conditioned decoding coordinates whole-body multi-limb movements across all $N_{\text{limbs}}$ limbs.

Because the limb network is queried purely by continuous 3D attachment coordinates and orientation angles—and while BRL's Tweaker continuously varies leg lengths, masses, and asymmetric joint properties during 4-legged training—the learned function $f_\phi(z_t, \{\mathbf{k}_i\})$ generalizes **zero-shot** to new discrete limb placements and limb counts without multi-robot pretraining.

---

## 4. Continuous Latent MCTS Solver: Extensions to Sampled MuZero (`la_mcts/`)

To plan over short horizons under novel physical disturbances without compounding observation-reconstruction errors, our solver builds on **Sampled MuZero** (Hubert et al., 2021) and **EfficientZero** (Ye et al., 2021):
$$\text{Latent } z_t \times \text{Action } a_t \xrightarrow{\text{FiLM Residual Dynamics } g_\psi} \text{Latent } \hat{z}_{t+1} \xrightarrow{\text{MorphologicalLimbHead}} \text{Action } a_{t+1}$$

We explicitly credit the foundational components from prior literature and distinguish our specific architectural extensions:
* **Established Foundations Used:**
  * **Sampled Continuous PUCT & MuZero Reanalyze** (Hubert et al., ICML 2021; Schrittwieser et al., Nature 2020): Expands $N_{\text{sim}} = 32$ simulations ($64$ in evaluation) by sampling $K_{\text{act}} = 16$ continuous actions from a temperature-scaled proposal distribution $\beta(\cdot \mid z)$ with importance-ratio prior weights and $K=5$-step unroll training.
  * **SimSiam Self-Supervised Temporal Consistency** (Chen & He, CVPR 2021; Ye et al., NeurIPS 2021): Prevents representation collapse across $K=5$ latent unroll steps using a projector/predictor head with stop-gradient cosine + MSE alignment.
  * **Symlog Two-Hot Categorical Support Critic (`SupportCriticHead`)** (Hafner et al., 2023; Hansen et al., 2024): Represents scalar values across $301$ discrete bins over $[-150, 150]$ under the invertible `symlog` transform.
* **Our Solver Adaptations for Multimodal Morphological Control:**
  1. **Multi-Peak Compositional Tanh-GMM Policy Prior ($M=4$ Peaks):** Replaces unimodal Gaussian proposals with the $M=4$ Peak-Conditioned Compositional Limb Transformer, enabling MCTS branches to explore distinct whole-body gait modes when encountering ice, payload changes, or limb loss, trained with pre-tanh per-dimension log-density normalization and analytical entropy regularization.
  2. **Action-Conditioned FiLM Residual Latent Dynamics (`FiLMResidualBlock`):** Modulates each of the $L_{\text{dyn}} = 3$ latent residual blocks via Feature-wise Linear Modulation $(1 + \boldsymbol{\gamma}(a_t)) \odot \text{LN}(h) + \boldsymbol{\beta}(a_t)$ so continuous torque vectors directly condition latent state transitions.
  3. **Row-Wise Min-Max Unit-Hypercube Normalization ($z_t \in [0, 1]^{256}$):** Both the Transformer backbone and every unrolled latent dynamics step apply differentiable row-wise Min-Max normalization into $[0, 1]^{256}$, bounding latent drift across tree depths.

---

## 5. Preliminary Proof-of-Concept, Diagnostics & Ongoing Configuration Research

During training on MuJoCo `Ant-v5`, the agent interacts **exclusively with the 4-legged topology** under 18D BRL perturbations, and is evaluated **zero-shot** every 10 episodes across five regimes over a $1,000$-step horizon ($50.0\,\text{s}$ simulated time at $\Delta t = 0.05\,\text{s}$): `Standard-Ant-v5` (4 legs), `Tripod-Ant` (3 legs, amputated limb), `Spider-Ant` (4 elongated legs), `Heavy-Ice-Ant` ($0.2\times$ friction + $1.5\times$ mass), and `Hexapod-Ant` (6 legs, 12 actuators). Additional morphological wrappers are provided in `dog_morph_env/` (Unitree Go1) and `humanoid_morph_env/` (Humanoid-v5).

### 5.1 Initial Proof-of-Concept Observations (@ ~708,000 Steps, Prior Configuration)

In our initial multi-seed exploration run (recorded up to ~708,000 environment steps across Seeds 42, 43, and 44 before our latest control-loop stabilization updates), we observed the following zero-shot milestones:

| Evaluation Regime (Zero-Shot) | Body Topology (Legs / Actuators) | Best Forward Distance @ Full 1,000/1,000 Steps | Corresponding 1,000-Step Mean Speed ($\bar{v}_x = \Delta x / 50\,\text{s}$) | Max Short-Horizon / Impulse Speed ($v_{x,\max}$) | Full 1,000-Step Survivals (Across 3 Seeds) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard-Ant-v5** | 4 Legs / 8 Act. (Baseline) | `+8.91 m` (S44) | `0.178 m/s` | `+1.989 m/s` (S42) | **145 episodes** |
| **Tripod-Ant (OOD)** | **3 Legs / 6 Act. (Amputated)** | **`+9.21 m`** (S43) | `0.184 m/s` | `+1.517 m/s` (S44) | **221 episodes** |
| **Spider-Ant (OOD)** | **4 Elongated Legs / 8 Act.** | **`+20.62 m`** (S43) *(Peak `+21.15 m` S42)* | `0.412 m/s` | `+1.979 m/s` (S44) | **145 episodes** |
| **Heavy-Ice-Ant (OOD)** | **4 Legs / 0.2x Ice + 1.5x Mass** | **`+23.06 m`** (S44) | `0.461 m/s` | `+0.977 m/s` (S44) | **310 episodes** (72.3%) |
| **Hexapod-Ant (OOD)** | **6 Legs / 12 Act. (Unseen Body)** | **`+12.00 m`** (S44) | `0.240 m/s` | `+2.587 m/s` (S44) | **189 episodes** |

**What these preliminary results validate:**
* **Feasibility of Single-to-Multi-Topology Zero-Shot Transfer:** Without a single training step on 3-legged or 6-legged creatures, the `MorphologicalLimbHead` maintained dynamic torso balance over the full 1,000-step (50-second) horizon **189 times on the 6-legged Hexapod** (traveling up to $+12.00\,\text{m}$) and **221 times on the 3-legged Tripod** (traveling up to $+9.21\,\text{m}$).
* **High Disturbance Survival on Ice & Payload:** On `Heavy-Ice-Ant` ($0.2\times$ sliding friction, $1.5\times$ torso mass), the policy survived all 1,000 steps in **72.3% of evaluation episodes** ($310 / 429$) and reached $+23.06\,\text{m}$.

### 5.2 Forensic Diagnostics & Why Configuration Research Is Still Ongoing (`evaluation.md`)

As documented in our scientific audit ([`evaluation.md`](evaluation.md)), while the preliminary runs prove that zero-shot topological transfer and posture stabilization work structurally, **average forward locomotion speed ($\bar{v}_x \approx 0.18\text{–}0.46\,\text{m/s}$) remained roughly an order of magnitude below converged single-morphology MuJoCo `Ant-v5` baselines** (such as SAC, TD3, or TD-MPC2, which achieve $3.0\text{–}4.0\,\text{m/s}$ or $150\text{–}200\,\text{m}$ over 1,000 steps on undisturbed terrain).

Our forensic log analysis identified three interacting control-loop pathologies responsible for this gap, which are the focus of our ongoing configuration research:

1. **The Reward-Survival ("Endurance") Paradox & Win-Rate Calibration:**  
   In `Ant-v5`, each step incurs a quadratic torque cost ($-0.5 \sum_i a_i^2$). Under high initial policy exploration variance, surviving all 1,000 steps accumulated heavy negative torque penalties (total returns of $-1,500$ to $-2,300$), whereas falling over after 20 steps terminated the episode with a near-zero return ($\approx -30$). Because the rolling reference return `r_ref` averaged short falls and 1,000-step survivals ($\approx -700$), 1,000-step survivors scored below `r_ref` while 20-step falls failed the survival/distance criteria—causing the Agent's registered win rate $\bar{W}_e$ to decay toward $0\%$.
2. **Balancer Warmup-to-Active Budget Scaling:**  
   When the Balancer activated after the initial warmup phase, mismatch between the fixed warmup budget and the uncalibrated upper budget scale caused $B_e$ to jump sharply, rendering the Knapsack constraint slack instead of lowering difficulty when $\bar{W}_e < 0.50$.
3. **High-Frequency Torque Chattering & The "Ice Paradox":**  
   Unfiltered MCTS/GMM action sampling produced high-frequency torque switches between steps. On normal friction (`Standard-Ant-v5`), abrupt foot torques caught on the ground and tipped the light torso, whereas on `Heavy-Ice-Ant` ($0.2\times$ friction + $1.5\times$ mass), the feet slid smoothly without building a tipping moment and the heavier torso increased rotational inertia—explaining why `Heavy-Ice-Ant` achieved $2.6\times$ the distance of `Standard-Ant-v5` ($23.06\,\text{m}$ vs. $8.91\,\text{m}$), and why high peak speeds ($>2.0\,\text{m/s}$) occurred primarily as short-horizon lunges rather than sustained 1,000-step gaits.

### 5.3 Active Configuration & Code Refinements Currently in Testing

To resolve these three diagnostics and transition from *posture survival* to *high-velocity coordinated locomotion*, the following refinements have been implemented and are currently running in multi-seed validation:
* **19D Current-Geometry Per-Limb Kinematics & Joint-Ready Multi-Step Actuation (`ant_morph_env/wrapper.py`, `la_mcts/gmm_heads.py`, `la_mcts/agent.py`):** Replaces static body-quaternion angle differences with 19D current-geometry limb vectors (3D torso-relative anchor, torso-relative & world-relative yaw/down-pitch for both the upper limb and ankle ignoring default mount stick, segment lengths, world-forward horizontal position, and equivalent command & min-max range angles) expanded into a 35D harmonic query for the 6-head Joint-Ready Transformer (`num_angle_peaks = 2`, `num_torque_peaks = 4`, boolean stop flags, `angle_tolerance_deg = 5.0°`, `max_limb_action_steps = 12`).
* **Pure-Velocity Reward Curriculum & Crash / Anti-Flip Termination (`ant_morph_env/wrapper.py`, `config/default_config.yaml`):** In training (`pure_velocity_reward_mode = true`), the agent receives signed forward progression reward ($w_{\text{fwd}} v_x$) that blends linearly into the full raw `Ant-v5` benchmark reward as the rolling 20-episode full-survival raw return progresses from `1000.0` to `3000.0`. Both environment crashes (`terminated = true` when torso height exits `healthy_z_range`) and inverted-torso flips (`upside_down_time_limit = 0.5`, `upside_down_penalty = 50.0`) apply the exact same training termination penalty in both pure-velocity and normal modes, while `eval_mode = true` remains 100% standard `Ant-v5` benchmark-conforming.
* **Dual-Condition BRL Warmup & Reference Calibration (`brl_core/orchestrator.py`):** The BRL warmup phase (`warmup_limit = 30.0`, `warmup_budget = 90.0`) only ends when **both** the configured episode count (`warmup_episodes`, e.g., `80` or `150`) has been reached **and** the running 20-episode survival mean has hit the full `1,000`-step horizon (**whichever comes latest**). Upon exiting warmup, `ema_win_rate` resets to `0.50` and `r_ref` calibrates to the median of the last 20 warmup episode returns.
* **Planned Ablation Suite for Final Publication:** Once the current hyperparameter configuration converges across seeds, we will execute the three benchmark ablations outlined in [`evaluation.md`](evaluation.md) (reporting mean $\pm$ std and IQM with 95% confidence intervals per Agarwal et al., NeurIPS 2021):
  1. *Curriculum Ablation:* Full 3-Agent BRL vs. 2-Player RARL (fixed budget) vs. Uniform Domain Randomization (UDR) vs. Nominal Training ($\boldsymbol{w}_e = \boldsymbol{0}$).
  2. *Planning Ablation:* Sampled Latent MCTS ($N_{\text{sim}} = 32$) vs. Direct Compositional GMM Policy Prior ($N_{\text{sim}} = 0$).
  3. *Morphological Representation Ablation:* 19D $\to$ 35D Harmonic Current-Geometry + Peak-Conditioned Joint-Ready Transformer (`MorphologicalLimbHead`) vs. Zero-Padded Flat MLP and DFS Joint-Token Transformer baselines on zero-shot `Tripod-Ant` and `Hexapod-Ant`.

---

## 6. Complete Technical & Reproducibility Specification

### A. Primary Solver Agent (`la_mcts/`)
1. **Sub-State Tokenizer & Pre-LN Multi-Head Self-Attention Backbone (`la_mcts/backbone.py`):**
   * Projects observation $s_t \in \mathbb{R}^{D_s}$ into $K_{\text{tok}} = 8$ tokens ($d_{\text{model}} = 256$) plus two conditioning tokens via 2-layer SiLU MLPs: normalized context $w_e / 1000 \in \mathbb{R}^{18}$ and rolling transition history ($H = 6$).
   * Processed by $L_{\text{enc}} = 2$ Pre-LN MHSA layers (`n_heads = 4`, $4\times$ GELU FFN), attention pooling, linear projection to $d = 256$, LayerNorm, and **row-wise Min-Max normalization** into $z_t \in [0, 1]^{256}$.
2. **Peak-Conditioned Compositional Limb Transformer & Joint-Ready Multi-Peak Actor (`la_mcts/gmm_heads.py`):**
   * `MorphologicalLimbHead` encodes each limb's **19D current-geometry state** (3D torso-relative anchor, 8 torso-relative and world-relative yaw/down-pitch angles for the upper limb and ankle, 2 segment lengths, 2 world-forward horizontal coordinates, 2 equivalent command angles, and 2 min-max range-normalized angles) into a **35D harmonic vector**, runs a Pre-LN Transformer Encoder ($d_{\text{limb}} = 128$, `n_heads = 4`) over $[z_t, \mathbf{k}_1, \dots, \mathbf{k}_{N_{\text{limbs}}}]$, and decodes per-limb distributions via `PeakPositionalEncoding`.
   * In `joint_ready_mode`, predicts 6 per-limb heads: a 2-peak target-angle GMM ($M_a = 2$), a 4-peak positive-torque GMM ($M_t = 4$), and per-hinge boolean stop logits (`log_std_bounds = [-1.8, 0.25]`, `lambda_ent = 0.03`).
3. **Categorical Support Critic Head (`SupportCriticHead`):**
   * Predicts state values $V(z_t)$ over $301$ discrete bins spanning $[-150, 150]$ under an invertible `symlog` transform trained with two-hot cross-entropy loss.
4. **Action-Conditioned FiLM Residual Dynamics & SimSiam Consistency (`la_mcts/rep_trainer.py`):**
   * Latent transition model $g_\psi(z_t, a_t) \rightarrow (\hat{z}_{t+1}, \hat{r}_t)$ with $L_{\text{dyn}} = 3$ FiLM-modulated residual blocks, $[0, 1]^{256}$ Min-Max normalization, and a SimSiam Projector/Predictor head across $K = 5$ unroll steps.
5. **Sampled Continuous PUCT MCTS & MuZero Reanalyze (`la_mcts/sampled_mcts.py`, `la_mcts/agent.py`):**
   * Expands $N_{\text{sim}} = 32$ simulations per training step ($N_{\text{sim,eval}} = 64$, virtual-loss batch size $16$), sampling $K_{\text{act}} = 8$ continuous actions per node (`root_tau_beta = 1.0`, `inner_tau_beta = 0.8`, Dirichlet $\alpha = 0.35$). Optimized with AdamW ($\text{lr} = 2 \times 10^{-4}$, 5-step TD targets, $\gamma = 0.99$, periodic MuZero Reanalyze).

### B. Adversarial Tweaker (`brl_core/tweaker.py`, `brl_core/knapsack_proj.py`)
* **Constrained Stochastic Beta Actor-Critic (PPO):** Observes $s_e^{\text{twk}} \in \mathbb{R}^{3P+5}$ ($P = 18$), outputs $\text{Beta}(\alpha, \beta)$ concentration parameters via a 2-layer LayerNorm-SiLU MLP (256 units), and projects raw perturbations through `DifferentiableKnapsackProjection` (25 vectorized KKT bisection steps in `forward()` and analytical implicit hyperplane gradients in `backward()`).

### C. Cybernetic Judge: The Balancer & Dual-Condition Warmup (`brl_core/balancer.py`, `brl_core/orchestrator.py`)
* **DDPG/TD3 Meta-Controller with Twin Q-Critics:** Observes $s_e^{\text{bal}} \in \mathbb{R}^{4P+6}$ (including EMA win rate $\bar{W}_e$ and Pearson failure correlations $\boldsymbol{\rho}_{\text{fail}}$), outputs $(L_e, B_e, C_e) \in \mathbb{R}^{2P+1}$, and optimizes a Zone of Proximal Development (ZPD) reward centered at $\rho^* = 0.50$ alongside a cybernetic self-regulation auxiliary loss. Warmup remains active until both `episode_idx > warmup_episodes` and the running 20-episode survival mean reaches `1,000` steps (whichever comes latest).

### D. Master (Active Actor) $\to$ Disciple Arena Co-Training (`brl_core/orchestrator.py`, `experiments/train_ant_brl.py`)
* **1-Factorization Directed Round-Robin (`arena_mode = true`, `arena_episodes_per_match = 1`):** Pairs $N$ seeds into $N/2$ concurrent `(Master, Disciple)` matches per round across $2(N-1)$ rounds per Phase (`generate_arena_phase_schedule`). The Master drives environment interaction via MCTS (`role = "actor"`), while the Disciple (`disciple_orchestrator`, `role = "disciple"`) ingests every transition 1-on-1 for off-policy $K$-step unroll training and MuZero Reanalyze before roles reverse in the following round.

---

## 7. Repository Structure & Quickstart

```text
├── ant_morph_env/          # Procedural MuJoCo XML generator (3, 4, 6 legs), Action-EMA & 18D BRL wrapper
├── dog_morph_env/          # Unitree Go1 quadruped morphological & adversarial BRL environment
├── humanoid_morph_env/     # Humanoid-v5 morphological & adversarial BRL environment
├── brl_core/               # Balanced Reinforcement Learning (BRL) core:
│   ├── balancer.py         #   DDPG/TD3 Meta-Controller ("The Judge")
│   ├── tweaker.py          #   Stochastic Beta-PPO Adversary ("The Opponent")
│   ├── knapsack_proj.py    #   Differentiable KKT Bounded Knapsack Projection Layer
│   ├── perception.py       #   Sensor noise, dropout, latency & morphological distortion filter
│   └── orchestrator.py     #   Co-evolutionary 3-agent training loop
├── la_mcts/                # Sampled Latent MCTS & Morphological Limb Architecture:
│   ├── backbone.py         #   Sub-State Tokenizer & Pre-LN Multi-Head Self-Attention Backbone
│   ├── gmm_heads.py        #   Peak-Conditioned MorphologicalLimbHead, Multi-Peak Tanh-GMM & SupportCriticHead
│   ├── rep_trainer.py      #   Action-Conditioned FiLM Latent Dynamics & SimSiam Consistency Head
│   ├── sampled_mcts.py     #   Sampled Continuous PUCT MCTS Engine with virtual-loss batching
│   └── agent.py            #   Trajectory Replay Buffer, K-step Unroll Trainer & MuZero Reanalyze
├── config/                 # Configuration dataclasses (__init__.py) and default_config.yaml
├── experiments/            # Training, evaluation, plotting & MuJoCo video rendering scripts
├── paper/                  # LaTeX manuscript (main.tex) and BibTeX references (references.bib)
└── evaluation.md           # Scientific validity audit, literature comparison & control-loop diagnostics
```

### Running Training & Evaluation

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Launch multi-seed BRL + Morphological Limb training with zero-shot evaluation
.\.venv\Scripts\python.exe experiments/train_ant_brl.py

# 3. Generate multi-seed progress & morphological benchmark charts
.\.venv\Scripts\python.exe experiments/plot_progress.py

# 4. Render evaluation videos across all 5 morphologies
.\.venv\Scripts\python.exe experiments/render_validation_videos.py
```

---

## 8. Authorship, Attribution & Disclosure

* **Principal Architect & Author:** **Peter Szakony**  
* **Company / Affiliation:** **Resilient Coder PS e.U.** (Registered Company in Austria)  
* **Email:** `peter.szakony@hotmail.com`  
* **Intellectual Contribution & Literature Attribution:**  
  The core architectural concepts investigated in this project—specifically **Balanced Reinforcement Learning (BRL)** (the cybernetic Agent–Tweaker–Balancer triad with failure-correlated pricing, dual-condition survival warmup, and Differentiable Bounded Knapsack Projection) and the **Discrete Joint / Universal Kinematic Limb-Attachment Architecture (`MorphologicalLimbHead`)** (with 19D $\to$ 35D harmonic current-geometry limb/ankle queries and Peak-Conditioned Joint-Ready Compositional Transformer decoding for single-to-multi-topology zero-shot transfer)—were conceived and architected by **Peter Szakony (Resilient Coder PS e.U.)**. The continuous latent tree search solver builds upon foundational published algorithms including **MuZero** (Schrittwieser et al., 2020), **Sampled MuZero** (Hubert et al., 2021), **EfficientZero** (Ye et al., 2021), and **DreamerV3** (Hafner et al., 2023). AI coding and research tools were used to implement the simulation codebase, automated test suites, forensic log diagnostics, and manuscript formatting.

---

## 9. Citation

If you reference **Balanced Reinforcement Learning (BRL)** or the **Universal Kinematic Limb-Attachment Representation (`MorphologicalLimbHead`)** in your research or engineering work, please cite:

```bibtex
@article{szakony2026brl_morpho,
  title={Balanced Reinforcement Learning and Universal Kinematic Limb-Attachment Networks: Cybernetic Adversarial Curriculum and Single-to-Multi-Topology Zero-Shot Locomotion},
  author={Szakony, Peter},
  journal={Working Preprint / Research in Progress},
  year={2026},
  note={Resilient Coder PS e.U., Austria. Email: peter.szakony@hotmail.com}
}
```

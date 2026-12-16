# Blitz Contest — AI Models & Research Approaches

A guide to choosing AI training paradigms, negotiation mechanisms, and rating systems for studying **Blitz Contest** as a personal learning project.

---

## 1. Game-Theoretic Profile of Blitz Contest

Before choosing a model, it helps to classify the exact type of game we are solving (based on `script.js`):

- **4-Player Free-For-All (General-Sum):** Until only 2 players remain, helping yourself isn't strictly equal to hurting one specific opponent. Kingmaking, deterrence, and *implicit alliances* (e.g., two weaker players targeting the leader) naturally emerge.
- **Simultaneous Moves (Imperfect Information within a Turn):** Both selected players choose moves in secret. Because **Collisions** (same square) and **Duels** (swapping squares) destroy both pieces, purely deterministic strategies can be exploited—strong play requires **mixed (stochastic) strategies**.
- **Stochastic Chance Nodes:** Every turn randomly picks 2 alive players and 1 piece type. Single games are noisy, so learning and evaluation require many seeded rollouts.
- **Implicit vs. Explicit Negotiation:** The base game has no chat/messaging phase, meaning negotiation is *tacit* (communicated through threats and target selection). Explicit negotiation can be layered on later as a controlled experiment.

---

## 2. Summary of Best AI Approaches

| Research Goal | Best Model / Algorithm | Why It Fits Blitz Contest |
| :--- | :--- | :--- |
| **Interpretable baseline & evolutionary study** *(matches README)* | **Genetic Algorithm (GA) / CMA-ES** over heuristic weights (expanding the 6-feature bot in `script.js`) | Fast, transparent, easy to inspect which strategic concepts (queen safety, center control, leader-targeting) evolve first. |
| **Deep strategy, mixed policies & tacit alliances** *(recommended core)* | **Action-Masked PPO + Self-Play / Population League (PBT / PSRO)** with a small CNN/ResNet (8×8 board) | Naturally learns **stochastic policies** (essential for simultaneous collisions/duels), handles 4-player non-stationarity via league play, and lets you snapshot checkpoints to measure learning curves. |
| **Tactical search & exact Nash behavior** *(advanced)* | **Simultaneous-Move MCTS (Decoupled UCT / Exp3)** or **Deep CFR** | Explicitly reasons about simultaneous move matrices (collisions/duels) and chance nodes instead of relying purely on reactive intuition. |
| **Explicit negotiation / coalitions** *(if you add a chat/signal phase)* | **Discrete cheap-talk tokens (MARL)** or **local LLMs** (e.g., Qwen/Llama via Ollama/vLLM) | Discrete tokens train at RL speed; LLMs let you study human-readable persuasion/betrayal (best used in evaluation tournaments or hybrid LLM-strategist + RL-tactician setups). |
| **Ranking system (ELO)** | **OpenSkill / TrueSkill (Plackett-Luce)** + **α-Rank** (instead of raw 2-player Elo) | Standard Elo assumes 1v1 zero-sum games. **OpenSkill** handles 4-player elimination rankings (`1st–4th`) and uncertainty cleanly; **α-Rank** captures non-transitive rock-paper-scissors cycles. |

---

## 3. Detailed Breakdown of Each Approach

### A. Evolutionary Algorithms (GA / CMA-ES) — *Best Starting Point*
- **How it works:** Represent an agent as a vector of weights `w` scoring each legal move (extending the 6 features already in `script.js`: capture value, threat penalty, last-queen lock, danger escape, center bias, randomness). Add multiplayer features such as:
  - *Target's remaining queens* (encourages finishing off a player or attacking the leader).
  - *Mutual collision/duel risk* (probability the active opponent also targets that square).
  - *Mobility / piece protection* (number of friendly defenders vs. attackers).
- **Algorithms to try:**
  - **Standard GA** (tournament selection + crossover + Gaussian mutation) — classic, easy to implement from scratch.
  - **CMA-ES** (`cma` or `evosax`) — state-of-the-art black-box optimizer for continuous weight vectors (10–100 parameters); usually converges much faster than a vanilla GA.
- **What you learn:** Fitness landscapes, evolutionary arms races, overfitting to a static opponent pool vs. co-evolution, and how handcrafted strategic priors perform.
- **Limitations:** Limited by the features you invent; struggles to discover complex multi-turn spatial traps on its own.

---

### B. Multi-Agent Reinforcement Learning: Action-Masked PPO + League Self-Play — *Best Core Deep-AI Model*
- **How it works:** A neural network takes the 8×8 board (encoded as spatial channels: my rooks/bishops/queens, opponent pieces, neutral pawns, void corners, plus active opponent & rolled piece type) and outputs:
  1. A **policy distribution** over all possible moves (with invalid moves masked to `−∞` before softmax).
  2. A **value estimate** of winning / expected placement.
- **Why Action-Masked PPO is ideal here:**
  - **Stochastic by design:** Softmax policies naturally learn mixed strategies for simultaneous collisions and duels.
  - **Stable & beginner-friendly:** Easier to debug than off-policy MARL (QMIX/MADDPG) and works cleanly with PettingZoo.
  - **Canonical board rotation:** Rotate the 8×8 board so the acting player is always at the bottom (`P1` perspective). Every player shares the same spatial representation, cutting training time by ~4×.
- **Why Self-Play needs a *League* (Historical Pool / PSRO):**
  - Naive self-play (only playing against your current copy) can forget how to beat older strategies or collapse into weird conventions.
  - Keep a **league/pool of past checkpoints** (plus heuristic bots). Sample opponents from the pool (e.g., 70% latest self, 30% past checkpoints/baselines). This also gives you a ready-made ladder to plot **OpenSkill / ELO vs. training steps**.
- **Recommended architecture:** A lightweight **4–6 block Residual CNN** (64–128 channels) over the 8×8 grid—small enough to train rapidly on a single consumer GPU or even CPU with a Rust backend.
- **Libraries:** CleanRL (single-file readable PPO—great for learning!), Stable-Baselines3 (`MaskablePPO` via `sb3-contrib`), or RLlib.

---

### C. Simultaneous-Move Search & Game Theory (SM-MCTS / Deep CFR) — *Advanced Tactical Depth*
- **The challenge:** Classic chess minimax/AlphaZero assumes alternating turns. In Blitz Contest, both active players move simultaneously, so each node is a small **normal-form matrix game** (like Rock-Paper-Scissors) preceded by a **chance node** (the slot spin).
- **Approaches:**
  - **SM-MCTS (Decoupled UCT / Exp3 / Regret Matching):** At each tree node, both active players maintain independent bandit statistics over their own actions and update jointly on rollout outcomes.
  - **Deep CFR (Counterfactual Regret Minimization):** Learns approximate Nash equilibria directly in imperfect-information / simultaneous games.
- **What you learn:** Exact game-theoretic concepts (Nash equilibrium, exploitability, chance-node branching, variance reduction).

---

### D. Studying Negotiation & Alliances
You can study negotiation at three increasing levels of complexity:

1. **Level 1 — Implicit (Tacit) Negotiation (No rule changes):**
   - Even with zero chat, 4-player games exhibit emergent alliances (e.g., two 1-queen players refusing to attack each other while focusing on a 2-queen leader).
   - **How to measure it:** Log an **aggression matrix** `(attacker_rank, target_rank)` over thousands of games to quantify whether agents learn leader-targeting, retaliation ("tit-for-tat" against whoever captured their piece last), or deterrence.
2. **Level 2 — Explicit Cheap Talk (Discrete Signals in MARL):**
   - Add a pre-move phase where each player broadcasts a small discrete message (e.g., `4–8` tokens, or structured signals like `PROPOSE_TRUCE(player)` / `TARGET(player)`).
   - Because signals are *non-binding* ("cheap talk"), you can study when agents learn honest signaling vs. deception/betrayal!
3. **Level 3 — Natural-Language Diplomacy (Local LLMs / Hybrid Agents):**
   - Use local models (e.g., Qwen/Llama via Ollama or vLLM) to exchange short text messages and form/break alliances.
   - **Tip:** Pure LLMs are bad at raw 8×8 spatial geometry and slow for thousands of games. A **hybrid agent**—where an LLM decides high-level diplomacy/target priority and a fast RL or heuristic policy picks the legal tactical move—is much stronger and far more informative to study.

---

## 4. Developing a Valid ELO / Ranking System

Standard 2-player **Elo** breaks down in 4-player free-for-all games because there are 4 placements (`1st, 2nd, 3rd, 4th`), draws, and multiplayer interference.

1. **Primary Rating: OpenSkill (Plackett-Luce)** (`pip install openskill` / `uv add openskill`)
   - Open-source, patent-free successor to TrueSkill.
   - Takes the 4-player finish order (elimination order, with ties for simultaneous elimination) and tracks both skill `μ` and uncertainty `σ`.
   - Lets you plot clean learning curves (`ordinal = μ - 3σ`) as agents improve.
2. **Advanced Multi-Agent Evaluation: α-Rank (DeepMind)**
   - In multiplayer games, strength is often **non-transitive** (Aggressive Bot beats Greedy Bot, Defensive Bot beats Aggressive Bot, Greedy Bot beats Defensive Bot).
   - Build a 4-player empirical payoff table between your top agents and compute **α-Rank** to see which strategies actually dominate the evolutionary ecosystem.
3. **Controlling Slot-Machine Luck (Paired-Seed Tournaments):**
   - Because the slot roll adds high variance, evaluate a 4-agent matchup in **batches of 4 (or 24) games sharing the exact same RNG seed**, rotating seat positions each game.
   - Comparing win-rate variance across identical seeds vs. different seeds directly answers your README question on **skill vs. luck / game mechanic complexity**.

---

## 5. Suggested Personal Learning Roadmap

1. **Step 1 — Engine + Baselines:** Finish the Rust+Python engine, port `HeuristicBotV0`, and run a paired-seed OpenSkill tournament against `RandomAgent`.
2. **Step 2 — Evolutionary Lab:** Implement CMA-ES / GA over expanded heuristic weights. Inspect *what* weights evolve and whether leader-targeting emerges naturally.
3. **Step 3 — Deep MARL:** Implement a clean single-file **Action-Masked PPO** with canonical board rotation and a historical checkpoint league. Watch the OpenSkill ladder climb and analyze replays at different training stages.
4. **Step 4 — Negotiation Experiment:** Measure tacit alliances first (aggression/retaliation matrices), then optionally add a discrete cheap-talk token or an LLM diplomacy wrapper and compare how the meta-game shifts.

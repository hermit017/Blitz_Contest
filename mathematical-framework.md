# Blitz Contest — Mathematical Framework & Research Guide

A working mathematical guide for investigating **optimal play**, **multiplayer ELO/rankings**, and **skill vs. luck** in **Blitz Contest**. Rather than giving final answers, each section introduces the core formalism, explains why Blitz Contest's mechanics make it interesting, and suggests concrete questions and coding experiments to explore using [`blitz-core`](file:///home/thehermit/Projects/Blitz_Contest/crates/blitz-core/src/lib.rs) and the workbench.

> See also: [SPEC.md](file:///home/thehermit/Projects/Blitz_Contest/SPEC.md) (exact deterministic rules) and [possible-models.md](file:///home/thehermit/Projects/Blitz_Contest/possible-models.md) (AI training paradigms).

---

## 1. Formal Game Model

Blitz Contest is a **4-player, general-sum, finite-horizon Stochastic (Markov) Game with simultaneous-move stages and chance nodes**:

$$\mathcal{G} = \big(\mathcal{N},\; \mathcal{S},\; \Omega,\; P,\; \{A_i\}_{i \in \mathcal{N}},\; f,\; R\big)$$

- **Players:** $\mathcal{N} = \{0, 1, 2, 3\}$ (`P1..P4`). Let $\mathcal{N}_{\text{alive}}(s) \subseteq \mathcal{N}$ be the players with at least 1 Queen remaining.
- **State:** $s \in \mathcal{S}$ encodes the 60 playable squares of the $8 \times 8$ board, turn count $t$, and consecutive non-capture count $c$.
- **Chance Node (Slot Roll):** Before players act, nature draws $\omega = (\{i, j\}, \tau) \sim P(\cdot \mid s)$:
  - A pair $\{i, j\} \subset \mathcal{N}_{\text{alive}}(s)$ chosen uniformly from $\binom{|\mathcal{N}_{\text{alive}}(s)|}{2}$ pairs.
  - A piece type $\tau \in \{\text{Rook}, \text{Bishop}, \text{Queen}\}$ chosen uniformly from the eligible set (either `intersection` or `union` of piece types owned by $i$ and $j$).
- **Simultaneous Actions:** Conditional on $(s, \omega)$, only players $i$ and $j$ move, independently and simultaneously choosing $a_i \in A_i(s, \omega)$ and $a_j \in A_j(s, \omega)$ (where `Pass` is legal only if no piece move exists).
- **Deterministic Transition:** $s' = f(s, \omega, a_i, a_j)$ applies the exact resolution order: **Collision $\to$ Duel $\to$ Escape $\to$ Capture $\to$ Elimination $\to$ Draw/Win check**.
- **Terminal Payoffs:** At terminal state $s_{\text{term}}$, you can study two payoff formulations:
  1. **Winner-take-all:** $R_i = 1$ if $i$ wins, $0$ if eliminated, $\frac{1}{|K|}$ for a draw among surviving set $K$.
  2. **Placement utility:** $R_i = u(\text{rank}_i)$ (e.g., `[1.0, 0.5, 0.2, 0.0]` for 1st–4th), which aligns closely with 4-player elimination rankings.

### Questions to Investigate & Develop
1. **$C_4$ Rotational Symmetry:** Because the initial board, void corners, and rules are invariant under $90^\circ$ rotations $\rho$, show that for any symmetric policy profile $\boldsymbol{\pi}$, $V_i^{\boldsymbol{\pi}}(s) = V_{\rho(i)}^{\boldsymbol{\pi}}(\rho(s))$. *(This is why canonical board observations in `blitz-core` cut learning complexity by $4\times$.)*
2. **Branching Factor:** Empirically measure the distribution of $|A_i(s, \omega)|$ and joint action space $|A_i| \times |A_j|$ across turns in `HeuristicBotV0` vs. `RandomAgent` replays. How large is the typical stage bimatrix?
3. **Rule Sensitivity:** How does switching `piece_roll_rule` between `intersection` and `union` change the chance entropy $H(\omega \mid s)$ and the frequency of forced `Pass` turns?

---

## 2. Defining "Best Plays": Equilibria, Mixed Strategies & Stage Games

Because players $i$ and $j$ move simultaneously without seeing each other's choice, **Collisions** and **Duels** introduce Rock-Paper-Scissors-like mutual destruction. A deterministic policy can therefore be systematically trapped—optimal play generally requires a **mixed strategy** $\pi_i(\cdot \mid s, \omega) \in \Delta(A_i(s, \omega))$.

### The Stochastic Bellman Equation
For any joint policy profile $\boldsymbol{\pi} = (\pi_0, \pi_1, \pi_2, \pi_3)$, define player $i$'s **state value** (expected payoff *before* the slot spins):

$$V_i^{\boldsymbol{\pi}}(s) = \mathbb{E}_{\omega = (\{p,q\}, \tau) \sim P(\cdot \mid s)} \left[ \mathbb{E}_{a_p \sim \pi_p,\; a_q \sim \pi_q} \left[ V_i^{\boldsymbol{\pi}}\!\big(f(s, \omega, a_p, a_q)\big) \right] \right]$$

Once $\omega = (\{i, j\}, \tau)$ is revealed, the current turn is a **2-player bimatrix game** $(M_i, M_j)$ whose entries are continuation values:

$$M_i(a_i, a_j) = V_i^{\boldsymbol{\pi}}\!\big(f(s, \omega, a_i, a_j)\big), \qquad M_j(a_i, a_j) = V_j^{\boldsymbol{\pi}}\!\big(f(s, \omega, a_i, a_j)\big)$$

### Three Distinct Notions of "Best Play"

1. **Exploitative Best Response (against a known/modeled opponent $\hat{\pi}_j$):**
   $$a_i^{\text{BR}} \in \arg\max_{a_i \in A_i} \sum_{a_j \in A_j} \hat{\pi}_j(a_j \mid s, \omega)\, M_i(a_i, a_j)$$
   - *Key insight:* `HeuristicBotV0` ignores what the *other active player* is about to do this turn. Even a 1-ply expected-value lookahead against a simple model $\hat{\pi}_j$ immediately reasons about Collisions, Duels, and Escapes!

2. **Maximin / Minimax Mixed Strategy (Exact Optimum in 2-Player Endgames):**
   When only 2 players remain ($|\mathcal{N}_{\text{alive}}(s)| = 2$), the game becomes **2-player zero-sum** (ignoring draws, $M_j = 1 - M_i$). By von Neumann's Minimax Theorem, the game has a unique value $v^*$ achieved by solving a small Linear Program:
   $$\max_{\pi_i \in \Delta(A_i),\; v \in \mathbb{R}} \; v \qquad \text{subject to} \quad \sum_{a_i \in A_i} \pi_i(a_i)\, M_i(a_i, a_j) \ge v \quad \forall a_j \in A_j$$
   With 3–4 players alive, maximin is no longer necessarily optimal (it assumes opponent $j$ wants to hurt you even at $j$'s own expense), though it remains a useful **safety floor**.

3. **Markov Perfect Equilibrium (MPE / Nash Equilibrium):**
   A profile $\boldsymbol{\pi}^*$ such that at every $(s, \omega)$ and every player $i$:
   $$V_i^{\boldsymbol{\pi}^*}(s) \ge V_i^{(\pi_i',\, \boldsymbol{\pi}^*_{-i})}(s) \qquad \forall \pi_i'$$
   - *Subtlety to study:* In 3–4 player general-sum games, MPE is **not guaranteed to be unique**—different equilibria can correspond to different tacit norms (e.g., mutual deterrence vs. leader-targeting vs. kingmaking).

### Questions to Investigate & Develop
1. **Hand-Constructed Mixed-Strategy Position:** Design a 2-player Queen-vs-Queen board state where a Collision or Duel makes every pure move losing or suboptimal, write down the $2 \times 2$ (or $3 \times 3$) payoff matrix, and solve for the mixed Nash equilibrium by hand.
2. **Exploitability of `HeuristicBotV0`:** Build a 1-step Best-Response bot that models opponent $j$ using `HeuristicBotV0.score_actions()` (converted via softmax) and picks $\arg\max_{a_i} \mathbb{E}_{a_j}[h(f(s,\omega,a_i,a_j))]$. Measure how much its win rate jumps against `HeuristicBotV0`.
3. **2-Player Endgame Solver:** Implement a small LP solver (e.g., `scipy.optimize.linprog`) or Regret Matching on top of a heuristic/learned $V(s)$ for 2-player endgames and compare its decisions against greedy play in the workbench.

---

## 3. Separating Luck from Skill on Every Turn

In a noisy game, winning a match doesn't prove you played well, and losing doesn't prove you blundered. Given any value estimator $\hat{V}_i(s)$ (from Monte Carlo rollouts, a trained PPO critic, or a calibrated heuristic), every turn decomposes cleanly—just like Backgammon equity analysis:

- **Action Equity:**
  $$Q_i(s_t, \omega_t, a_i) = \mathbb{E}_{a_j \sim \pi_j}\!\big[\hat{V}_i(f(s_t, \omega_t, a_i, a_j))\big]$$
- **Move Blunder (Immediate Regret):**
  $$\text{Loss}_i(t) = \max_{a \in A_i(s_t, \omega_t)} Q_i(s_t, \omega_t, a) - Q_i(s_t, \omega_t, a_{i,t}) \ge 0$$
- **Slot-Machine Luck on Turn $t$:**
  $$\text{Luck}_i(t) = \mathbb{E}_{a_p \sim \pi_p,\; a_q \sim \pi_q}\!\big[\hat{V}_i(f(s_t, \omega_t, a_p, a_q))\big] - \hat{V}_i(s_t)$$

Summing over a match from $t = 0$ to $T-1$ yields an exact **telescoping accounting identity** (when $\hat{V}_i = V_i^{\boldsymbol{\pi}}$):

$$R_i(s_T) - V_i(s_0) = \underbrace{\sum_{t=0}^{T-1} \text{Luck}_i(t)}_{\text{Net Slot Luck}} \;-\; \underbrace{\sum_{t=0}^{T-1} \text{Loss}_i(t)}_{\text{Cumulative Decision Errors}} \;+\; \underbrace{\sum_{t=0}^{T-1} \varepsilon_i(t)}_{\text{Simultaneous Surprise}}$$

where $\varepsilon_i(t)$ is the zero-mean surprise from the realization of the opponent's mixed action $a_{j,t}$.

### Questions to Investigate & Develop
1. **Rollout Equity Estimator:** Before training any neural network, estimate $\hat{V}_i(s)$ at key turns of a replay using $K=100$ fast Rust rollouts with `HeuristicBotV0` (or `RandomAgent`). Plot $\hat{V}_i(s_t)$ across turns $t=0 \dots T$—where are the biggest turning points?
2. **Luck vs. Blunder Attribution:** Using the decomposition above, test whether the biggest equity swings in `HeuristicBotV0` matches come from **slot luck** (getting rolled/skipped at critical moments) or **blunders** (walking into collisions, duels, or queen traps).

---

## 4. Mathematical ELO & Multiplayer Ranking Systems

Standard 2-player Elo assumes binary 1v1 outcomes and transitive strength ($A > B > C \implies A > C$). Blitz Contest violates both: matches produce **4-player elimination rankings with ties**, have **high single-game variance**, and may exhibit **non-transitive cycles**.

### A. Parametric Multiplayer Rating: Plackett-Luce (OpenSkill / Generalized Bradley-Terry)
Assign each agent $k$ a latent skill $\theta_k \in \mathbb{R}$ (or Gaussian posterior $\mathcal{N}(\mu_k, \sigma_k^2)$). The probability of observing a strict 4-player finish ordering $(r_1 \succ r_2 \succ r_3 \succ r_4)$ is:

$$P(r_1 \succ r_2 \succ r_3 \succ r_4 \mid \boldsymbol{\theta}) = \prod_{m=1}^{3} \frac{\exp(\theta_{r_m} / \beta)}{\sum_{l=m}^{4} \exp(\theta_{r_l} / \beta)}$$

- **Role of stochasticity ($\beta$):** The scale parameter $\beta > 0$ captures per-game luck/performance noise. More slot-machine randomness increases $\beta$, which flattens single-game win probabilities and increases the sample size $N$ required for tight confidence intervals ($\sigma_k \propto \beta / \sqrt{N}$)—it does **not** break identifiability of $\theta_k$.
- **Ties (simultaneous eliminations / draws):** Handled cleanly via the **Davidson / Hunter tie-augmented Plackett-Luce** likelihood or **OpenSkill's** Bayesian rank update (which consumes `BlitzGame.placement_ranks()` directly).
- **Converting to familiar Elo units:**
  $$\text{Elo}_k = 1500 + \frac{400}{\ln 10}\cdot \frac{\hat{\theta}_k}{\beta}$$
  Under this scaling, a $+400$ Elo gap means $10{:}1$ pairwise outplacement odds.
- **Conservative leaderboard score:** $\text{ordinal}_k = \mu_k - 3\sigma_k$ (99.7% lower confidence bound; prevents lucky low-sample bots from topping the ladder).

### B. Non-Transitive Multi-Agent Ranking: $\alpha$-Rank
What if `Aggressive` beats `Greedy`, `Defensive` beats `Aggressive`, and `Greedy` beats `Defensive`? Any scalar rating $\theta_k$ must fail to predict at least one matchup.

Instead, for a pool of $M$ agents:
1. Estimate the empirical **4-player payoff tensor** $\hat{U}(i;\, k_1, k_2, k_3, k_4)$ over many paired seeds.
2. Construct the **response graph** over strategy profiles where transitions follow finite-population evolutionary selection (Fermi/Moran fixation probability with selection intensity $\alpha$).
3. Compute the unique stationary distribution $\boldsymbol{\pi}_{\alpha}$ of this Markov chain (**$\alpha$-Rank**). The mass assigned to each strategy reflects its long-run evolutionary dominance, naturally handling cycles!

### Questions to Investigate & Develop
1. **Build Plackett-Luce MLE From Scratch:** Implement Hunter's Minorization-Maximization (MM) algorithm (about 25 lines of NumPy) on a round-robin dataset of `BlitzGame.placement_ranks()` and compare its fitted ratings against `openskill` and the lightweight online tracker in [runner.py](file:///home/thehermit/Projects/Blitz_Contest/python/blitz_contest/runner.py#L140-L195).
2. **Calibration Check (Goodness of Fit):** Compare the Plackett-Luce model's predicted 4-player win probabilities against empirical out-of-sample win rates (log-loss / Brier score). Where does the scalar model under-predict or over-predict? Large residuals are a signature of **non-transitivity** or **coalition effects**!
3. **Cycle Hunt:** Run an all-combinations tournament among `random`, `heuristic_v0`, `heuristic_aggressive`, `heuristic_defensive` (and later GA/PPO checkpoints). Check whether pairwise or 4-player payoffs contain any non-transitive cycles and run $\alpha$-Rank on the payoff tensor.

---

## 5. Quantifying Skill vs. Luck & the "Elo Ceiling"

A central question from [README.md](file:///home/thehermit/Projects/Blitz_Contest/README.md) is: *How feasible is an ELO system given Blitz Contest's mechanics?* You can answer this quantitatively using **paired-seed experimental design** (already supported by `rotate_seats=True` in [runner.py](file:///home/thehermit/Projects/Blitz_Contest/python/blitz_contest/runner.py#L220-L246)).

### Paired-Seed Variance Decomposition (ANOVA)
Fix a lineup of 4 agents and evaluate across $S$ RNG seeds. For each seed $s \in \{1, \dots, S\}$, run all $4$ cyclic seat rotations (or all $4! = 24$ permutations) using the **exact same seed $s$**. Let $Y_{a, s, r} \in \{0, 1\}$ (or placement score) be agent $a$'s outcome on seed $s$ in rotation $r$.

By the Law of Total Variance:

$$\text{Var}(Y) = \underbrace{\text{Var}_a\!\big(\mathbb{E}[Y \mid a]\big)}_{\text{Skill Variance } \sigma^2_{\text{skill}}} \;+\; \underbrace{\text{Var}_s\!\big(\mathbb{E}[Y \mid s]\big)}_{\text{Seed / Slot Luck } \sigma^2_{\text{seed}}} \;+\; \underbrace{\mathbb{E}_{a,s}\!\big[\text{Var}(Y \mid a, s)\big]}_{\text{Seat / Interaction / Mixed-Strategy Noise}}$$

- **Variance Reduction:** Paired-seed rotation cancels out first-order slot-roll luck when comparing two agents, shrinking the standard error of win-rate differences dramatically.
- **Skill-to-Luck Ratio & Elo Ceiling:** Suppose a near-optimal agent playing 3 weaker/random agents can win at most fraction $p_{\max} < 1$ of games (because catastrophic slot rolls can still eliminate both Queens). That $p_{\max}$ defines an **intrinsic Elo ceiling** for the game mechanics—analogous to how Chess has a huge Elo span, Backgammon has a moderate span, and pure coin-flipping has span $0$.

### Questions to Investigate & Develop
1. **Measure the Variance Reduction Factor:** Run 400 games of `heuristic_v0` vs 3× `random` once with `--no-rotate-seats` and once with paired seat rotation. Compare the standard error of `heuristic_v0`'s estimated win rate across 10 blocks.
2. **Mechanic Ablations:** Vary `max_turns`, `no_capture_draw_turns`, and `piece_roll_rule` (`intersection` vs `union`) and plot how each rule affects:
   - Draw rate (notice `heuristic_v0` vs 3× `random` had ~45% draws at `no_capture_draw_turns=50`!)
   - Skill-to-luck separation (win-rate gap and rating separation between `heuristic_v0` and `random`).
3. **Sample Complexity Curve:** Plot rating error $|\hat{\theta}_k(N) - \hat{\theta}_k(\infty)|$ vs. number of games $N \in \{10, 50, 200, 1000, 5000\}$ to determine the minimum tournament size needed to reliably detect a $+20$ Elo improvement during GA/RL training.

---

## 6. Suggested Study Path & References

If you want to dive deeper into the theory behind each section:

| Topic | Key Concepts to Look Up | Classic Reference |
| :--- | :--- | :--- |
| **Stochastic Games** | Shapley value, Markov Perfect Equilibrium, chance nodes | Shapley (1953), *Stochastic Games*; Filar & Vrieze, *Competitive Markov Decision Processes* |
| **Simultaneous-Move & Mixed Play** | Minimax LP, Bimatrix Nash, Regret Matching, SM-MCTS | Nisan et al., *Algorithmic Game Theory* (Ch. 1–3); Lanctot et al. (2014), *Monte Carlo Sampling & Regret Minimization for Equilibrium Computation* |
| **Multiplayer Ratings** | Plackett-Luce model, MM algorithm, Bayesian skill updates | Hunter (2004), *MM Algorithms for Generalized Bradley-Terry Models*; Weng & Lin (2011), *A Bayesian Approximation Method for Online Ranking* (OpenSkill) |
| **Non-Transitive Evaluation** | Empirical Game-Theoretic Analysis (EGTA), $\alpha$-Rank, Nash Averaging | Omidshafiei et al. (2019), *$\alpha$-Rank: Multi-Agent Evaluation by Evolution* (DeepMind) |
| **Skill vs. Luck & Equity** | Variance decomposition, paired-seed CRN (Common Random Numbers), Backgammon luck/equity | Owen, *Monte Carlo Theory, Methods and Examples* (Ch. 8: Variance Reduction / CRN) |

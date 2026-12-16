# Blitz Contest — Rust + Python Rewrite Tasks

A phased roadmap for rewriting **Blitz Contest** into a fast, headless, deterministic **Rust core engine** with **Python bindings (`PyO3` + `maturin`)** for AI training, tournament evaluation, and strategy research.

---

## Phase 0: Isolation & Reproducibility Setup
- [x] Design repository layout:
  ```text
  Blitz_Contest/
  ├── crates/
  │   ├── blitz-core/        # Pure Rust headless game engine + tests + benchmarks
  │   └── blitz-py/          # PyO3 Python bindings
  ├── python/blitz_contest/  # PettingZoo env, agents, GA/RL training, tournaments, ELO
  ├── configs/               # YAML/TOML experiment & tournament configs
  ├── replays/               # Deterministic match logs (gitignored or DVC-tracked)
  ├── web/                   # Original browser UI (index.html, script.js, style.css)
  ├── Containerfile          # Digest-pinned Podman/Docker image for isolated runs
  ├── Cargo.toml             # Rust workspace
  └── pyproject.toml         # uv + maturin config
  ```
- [x] Initialize Python environment with `uv` (`pyproject.toml`, `uv.lock`, pinned `.python-version`).
- [x] Initialize Rust workspace (`Cargo.toml`, `Cargo.lock`) with `maturin` + `pyo3` build pipeline.
- [x] Create a rootless `Podman` / `Docker` `Containerfile` using a SHA256-pinned base image and `uv sync --frozen` so experiments run identically on any machine.
- [x] Add experiment metadata logging (automatically record `git commit SHA`, config file, and master RNG seed on every run).

---

## Phase 1: Formal Game Specification (Rule Freeze)
- [x] Write a short `SPEC.md` freezing the exact rules extracted from `script.js`:
  - [x] 8×8 board with 4 invalid/void corners `(0,0), (7,0), (0,7), (7,7)`.
  - [x] 4 neutral obstacle Pawns at `(3,3), (3,4), (4,3), (4,4)`.
  - [x] 4 players starting with `[R, B, Q, Q, B, R]` on their respective edges.
  - [x] Turn structure: Chance node (2 alive players + 1 piece type) → simultaneous hidden move selection → simultaneous resolution.
  - [x] Resolution order: **Collision** (same target → both destroyed) → **Duel** (swap squares → both destroyed) → **Escape** (target moved away → no capture) → **Capture** (stationary target destroyed) → **Elimination** (0 Queens left → remove all remaining pieces of that player) → **Win / Draw** check.
- [x] Decide and document edge-case fixes vs original `script.js`:
  - [x] Replace biased `sort(() => Math.random() - 0.5)` with proper **Fisher-Yates shuffle** using an explicit seeded PRNG.
  - [x] Decide piece-type roll rule when only one of the two active players owns a piece type (original `script.js` pools both players' pieces, which can leave one player with 0 legal moves; decide whether to keep union or switch to intersection).
  - [x] Add a **turn cap / no-capture draw rule** (e.g., 200 turns or 50 turns without capture) so headless AI simulations never infinite-loop.
  - [x] Reserve a clean hook for an optional pre-move **communication/negotiation phase** (disabled by default in v1).

---

## Phase 2: Headless Rust Core Engine (`crates/blitz-core`)
- [x] Implement core types: `PlayerId`, `PieceType`, `Piece`, `Move`, `TurnOutcome`, `GameResult`.
- [x] Implement compact board representation (`[Option<Piece>; 64]` or bitboards) and `GameState` with explicit seeded RNG (`rand_chacha::ChaCha8Rng`).
  - [x] Guarantee **zero global randomness** and **zero floating-point non-determinism** in game logic.
- [x] Implement legal move generator for `Rook`, `Bishop`, and `Queen` rays (stopping on void corners, friendly pieces, and captures).
- [x] Implement the slot chance node (alive player pair + piece type draw).
- [x] Implement simultaneous turn resolution (Collisions, Duels, Escapes, Captures, Eliminations, Draw/Turn-cap).
- [x] Implement **canonical player-centric observations** (rotate board so the observing player always sits at the bottom—greatly speeds up neural network learning!) and flat **discrete action indexing + legal action mask**.
- [x] Implement deterministic replay serialization (`serde` → JSONL) storing `(seed, initial_config, per_turn_slot, simultaneous_moves, elimination_order)`.
- [x] Write unit & property tests covering:
  - [x] Collisions (both moving to empty square and both moving to occupied square).
  - [x] Duels (direct swap).
  - [x] Chain moves (`A → B`'s square while `B → C`'s square: `A` does not capture `B`).
  - [x] Simultaneous double-elimination resulting in a Draw.
  - [x] Determinism check: identical seed + identical actions produce byte-identical state hashes and replays.
- [x] Add `criterion` benchmarks to measure headless games/sec.

---

## Phase 3: Python Bindings (`crates/blitz-py`)
- [x] Expose `BlitzGame` / `BlitzBatchEnv` to Python via `PyO3`:
  - [x] `reset(seed: int)`
  - [x] `active_players() -> tuple[int, int]` and `active_piece_type() -> int`
  - [x] `legal_actions(player_id: int) -> list[int]` / `action_mask(player_id: int) -> np.ndarray`
  - [x] `observe(player_id: int) -> np.ndarray`
  - [x] `step(moves: dict[int, int]) -> TurnResult`
  - [x] `rankings() -> list[int]` (elimination order for multiplayer rating)
- [x] Build a **PettingZoo `ParallelEnv`** wrapper in `python/blitz_contest/env.py` for compatibility with standard MARL libraries.
- [x] Add `pytest` parity tests verifying Python bindings match Rust engine behavior and determinism.

---

## Phase 4: Baselines, Tournament Runner & Rating System
- [ ] Implement baseline agents in Python:
  - [ ] `RandomAgent` (seeded).
  - [ ] `HeuristicBotV0` (direct port of the 6-feature bot in `script.js` for benchmarking).
- [ ] Build a **paired-seed tournament runner**:
  - [ ] Rotate all 4 seat positions across identical RNG seeds so every agent faces the exact same slot draws and board geometry.
  - [ ] Log full match outcomes and replays to Parquet/JSONL.
- [ ] Implement multiplayer rating evaluation:
  - [ ] **OpenSkill (Plackett-Luce)** ratings (`μ`, `σ`, ordinal score) based on 4-player finish order.
  - [ ] Optional **α-Rank** script to detect non-transitive strategy cycles (`A > B > C > A`).
- [ ] Measure **skill vs. luck**: run `HeuristicBotV0` vs 3 `RandomAgent`s across 1,000+ seeded games to quantify how much variance comes from the slot machine.

---

## Phase 5: AI Training, Strategy Study & Extensions
- [ ] **Stage 1 (Evolutionary):** Implement GA / CMA-ES over parameterized heuristic weights; track OpenSkill rating and weight evolution across generations.
- [ ] **Stage 2 (MARL):** Train **Action-Masked PPO** with **Self-Play / Population League**; checkpoint policies periodically and build a historical ELO/OpenSkill ladder.
- [ ] **Stage 3 (Analysis):** Build analysis notebooks studying:
  - [ ] Learning curves and phase transitions (e.g., when agents learn queen preservation, duel avoidance, leader-targeting).
  - [ ] Implicit negotiation / tacit alliances (do weaker players systematically target the leader?).
  - [ ] Opening heatmaps and collision/duel frequency over training.
- [ ] **Stage 4 (Optional Extensions):**
  - [ ] Add an explicit pre-move signaling/negotiation channel (discrete tokens for MARL or natural language for local LLMs).
  - [ ] Compile `blitz-core` to **WASM** so the browser UI can replay AI matches or let you play against trained models using the exact same Rust engine.

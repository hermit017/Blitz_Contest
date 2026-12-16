# Blitz Contest — Formal Game Specification (v1.0)

This document freezes the exact deterministic rules for **Blitz Contest**, extracted from the reference browser implementation ([web/script.js](file:///home/thehermit/Projects/Blitz_Contest/web/script.js)) together with explicit edge-case fixes required for fast, reproducible headless AI research.

---

## 1. Board & Coordinate System

- **Grid:** 8×8 board with integer coordinates `(x, y)` where `x ∈ [0, 7]` (left to right) and `y ∈ [0, 7]` (top to bottom).
- **Linear Square Index:** `sq = y * 8 + x ∈ [0, 63]`.
- **Void (Invalid) Corners:** Four corner squares are permanently void and impassable:
  - `(0, 0)` (index `0`)
  - `(7, 0)` (index `7`)
  - `(0, 7)` (index `56`)
  - `(7, 7)` (index `63`)
- **Playable Squares:** 60 squares. No piece may begin on, pass through, or land on a void corner.

---

## 2. Pieces & Initial Layout

### Piece Types
| Type | ID | Movement | Capturable |
| :--- | :---: | :--- | :---: |
| **Rook** | `0` | Any distance along orthogonal rays (`±x`, `±y`) | Yes |
| **Bishop** | `1` | Any distance along diagonal rays (`±x, ±y`) | Yes |
| **Queen** | `2` | Any distance along all 8 rays (Rook + Bishop) | Yes |
| **Pawn** *(Neutral)* | `3` | Immobile obstacle (cannot move or be rolled) | Yes |

### Neutral Obstacles
Four neutral Pawns (`owner = Neutral`) start in the center 2×2 block:
- `(3, 3)`, `(3, 4)`, `(4, 3)`, `(4, 4)`

Neutral Pawns block rays and may be captured by any player's moving piece.

### Players & Starting Edges
Four players (`PlayerId ∈ {0, 1, 2, 3}`, corresponding to `P1..P4` in `web/script.js`) each start with 6 pieces in the palindromic order `[Rook, Bishop, Queen, Queen, Bishop, Rook]`:

| Player | JS Name | Edge | Squares (`[R, B, Q, Q, B, R]`) |
| :---: | :---: | :---: | :--- |
| `0` | P1 (Blue) | Bottom (`y = 7`) | `(1,7), (2,7), (3,7), (4,7), (5,7), (6,7)` |
| `1` | P2 (Red) | Left (`x = 0`) | `(0,1), (0,2), (0,3), (0,4), (0,5), (0,6)` |
| `2` | P3 (Green) | Top (`y = 0`) | `(1,0), (2,0), (3,0), (4,0), (5,0), (6,0)` |
| `3` | P4 (Yellow) | Right (`x = 7`) | `(7,1), (7,2), (7,3), (7,4), (7,5), (7,6)` |

The board, void corners, neutral pawns, and starting armies have exact 4-fold rotational symmetry ($C_4$), with players ordered clockwise: `0 (Bottom) → 1 (Left) → 2 (Top) → 3 (Right) → 0`.

---

## 3. Legal Move Generation

For an active player `p` and rolled piece type `T ∈ {Rook, Bishop, Queen}`:
- Enumerate all pieces on the board owned by `p` with type `T`.
- For each such piece at `(x, y)`, cast rays along the directions permitted by `T`:
  - Stop immediately if the next square is out of bounds or a void corner.
  - If the square is empty, add `(from → to)` as a legal move and continue along the ray.
  - If the square contains a **friendly** piece (owned by `p`), stop along this ray (square is not legal).
  - If the square contains an **enemy** piece or a **neutral Pawn**, add `(from → to)` as a legal capture move and stop along this ray.
- **Compulsory Move / Forced Pass:**
  - If a player has at least one legal move for `(p, T)`, they **must** submit one of those legal moves.
  - Only when a player has **zero** legal moves for `(p, T)` (e.g., all pieces of type `T` are boxed in by friendly pieces, or the player owns no pieces of type `T` under `Union` roll mode) is `Pass` the sole legal action.

---

## 4. Turn Structure

Each turn consists of four deterministic stages:

1. **Chance Node (Slot Machine):**
   - Collect all alive players in ascending ID order.
   - Sample 2 distinct alive players uniformly at random using an unbiased **Fisher-Yates shuffle** driven by an explicit per-game seeded `ChaCha8Rng`. Store the active pair in canonical ascending order `(p_a, p_b)` with `p_a < p_b`.
   - Build the ordered candidate list of piece types from `[Rook, Bishop, Queen]` according to the configured **Piece-Type Roll Rule** (see Section 6.2), and sample 1 type uniformly from the candidate list with the same `ChaCha8Rng`.
2. **Optional Pre-Move Communication / Negotiation Hook:**
   - Reserved extension point executed after the slot roll and before move commitment (disabled by default in v1; see Section 6.4).
3. **Simultaneous Hidden Move Selection:**
   - Both active players `p_a` and `p_b` independently submit one legal action (`Move { from, to }` or `Pass`) without seeing the opponent's choice for the current turn.
4. **Simultaneous Resolution:**
   - Both submitted moves are resolved atomically according to Section 5.

---

## 5. Simultaneous Resolution Order

Let `M` be the set of submitted non-pass moves on the current turn (`|M| ∈ {0, 1, 2}`). Resolution executes in the following exact order:

1. **Collision (Same Destination):**
   - If two moves target the same square (`m1.to == m2.to`), **both** moving pieces are destroyed and removed from their origin squares.
   - If a stationary third piece (enemy or neutral Pawn) occupies that target square, it is **not** destroyed (matching `web/script.js` lines 677–747: both colliding movers annihilate before landing).
2. **Duel (Direct Swap):**
   - If `m1.to == m2.from` and `m2.to == m1.from`, **both** moving pieces are destroyed and removed from their origin squares.
3. **Escape (Simultaneous Departure):**
   - All surviving (non-collided, non-dueled) moving pieces vacate their origin squares simultaneously.
   - Consequently, in a chain move where `A` moves to `B`'s origin square while `B` moves to `C`'s square (`C ≠ A.from`), `B` escapes safely and is **not** captured by `A`.
4. **Capture (Stationary Target):**
   - Each surviving moving piece lands on `m.to`.
   - If a stationary piece remains at `m.to`, that stationary piece is captured (destroyed) and replaced by the moving piece.
5. **Turn Counters:**
   - Increment `turn_count` by 1.
   - If any piece was destroyed in Steps 1, 2, or 4 (collision, duel, or capture), reset `turns_without_capture = 0`; otherwise increment `turns_without_capture` by 1.
6. **Elimination Check:**
   - For each currently alive player `p`: if `p` has **0 Queens** remaining on the board:
     - Mark `p` as eliminated (`alive[p] = false`).
     - Immediately remove **all** remaining pieces owned by `p` (Rooks, Bishops) from the board.
   - Record all players eliminated on this turn together as a simultaneous elimination group (preserving ties for multiplayer ratings).
7. **Win / Draw Check:**
   - Let `S` be the number of remaining alive players:
     - `S == 1`: The sole surviving player wins (`GameResult::Winner(p)`).
     - `S == 0`: Simultaneous elimination of the final players results in a draw (`GameResult::Draw(DrawReason::SimultaneousElimination)`).
     - `S >= 2`:
       - If `turn_count >= config.max_turns`: `GameResult::Draw(DrawReason::TurnCap)`.
       - Else if `turns_without_capture >= config.no_capture_draw_turns`: `GameResult::Draw(DrawReason::NoCaptureLimit)`.
       - Else: Game continues and immediately draws the next turn's slot chance node.

---

## 6. Frozen Design Decisions & Edge-Case Fixes vs. `web/script.js`

### 6.1 Unbiased Seeded PRNG (Fisher-Yates)
- **Original `script.js`:** Used `pIndices.sort(() => Math.random() - 0.5)`, which is non-uniform/biased and relies on unseeded global `Math.random()`.
- **v1 Specification:** All randomness uses an explicit per-game `rand_chacha::ChaCha8Rng` seeded from a `u64` seed, with Fisher-Yates shuffling for player-pair selection and uniform index sampling over canonically sorted piece types. There is **zero global RNG state** and **zero floating-point arithmetic** in game logic.

### 6.2 Piece-Type Roll Rule (`Intersection` Default, `Union` Configurable)
- **Original `script.js`:** Pooled pieces from *both* active players (union), allowing the slot machine to roll a Rook or Bishop when only one active player owned that type, leaving the other player unable to act.
- **v1 Specification (Default — `Intersection`):** Roll uniformly from piece types owned by **both** active players (`types(p_a) ∩ types(p_b)`). Because every alive player is guaranteed to own at least 1 Queen, this intersection is always non-empty and guarantees both active players own at least one piece of the rolled type.
- **Compatibility Option (`Union`):** Configurable via `GameConfig::piece_roll_rule = PieceRollRule::Union` to reproduce original `script.js` behavior (the player lacking that piece type receives a forced `Pass` action).

### 6.3 Turn Cap & No-Capture Draw Rule
- **Original `script.js`:** Had no turn limit; headless AI rollouts could loop indefinitely.
- **v1 Specification:** Configurable draw limits with defaults:
  - `max_turns = 200` (`DrawReason::TurnCap`)
  - `no_capture_draw_turns = 50` (`DrawReason::NoCaptureLimit`)
  - Setting either limit to `None` disables that specific cap.

### 6.4 Reserved Pre-Move Communication / Negotiation Hook
- **v1 Specification:** `GameConfig` includes `enable_communication: bool` (default `false`), and the core engine defines a `CommunicationHook` trait / `SignalPacket` type invoked between the slot roll and move commitment when enabled. In v1, the default `NoOpCommunication` hook performs zero work and emits no tokens, preserving a clean, backwards-compatible extension point for Phase 5 cheap-talk or LLM diplomacy experiments.

---

## 7. Canonical Player-Centric Representation & Action Encoding

### Canonical Board Rotation
To exploit exact $C_4$ symmetry during neural-network training, observations and actions can be rotated into the observing player `p`'s canonical frame so that `p` always occupies the **bottom edge (`y = 7`)** and opponents occupy clockwise relative slots `1` (Left), `2` (Top), `3` (Right):

| Observer `p` | World `(x, y)` → Canonical `(cx, cy)` | Canonical `(cx, cy)` → World `(x, y)` |
| :---: | :---: | :---: |
| `0` (Bottom) | `(x, y)` | `(cx, cy)` |
| `1` (Left) | `(y, 7 - x)` | `(7 - cy, cx)` |
| `2` (Top) | `(7 - x, 7 - y)` | `(7 - cx, 7 - cy)` |
| `3` (Right) | `(7 - y, x)` | `(cy, 7 - cx)` |

### Canonical Observation Tensor (`(23, 8, 8)` `f32`)
For observing player `p`:
- Channels `0..=2`: Own (Rel-0, bottom) `Rook`, `Bishop`, `Queen`
- Channels `3..=5`: Rel-1 (`(p + 1) % 4`, left) `Rook`, `Bishop`, `Queen`
- Channels `6..=8`: Rel-2 (`(p + 2) % 4`, top) `Rook`, `Bishop`, `Queen`
- Channels `9..=11`: Rel-3 (`(p + 3) % 4`, right) `Rook`, `Bishop`, `Queen`
- Channel `12`: Neutral Pawns
- Channel `13`: Void corners mask (`1.0` on corners, `0.0` elsewhere)
- Channels `14..=17`: Active-in-slot flags for Rel-0, Rel-1, Rel-2, Rel-3 (broadcast across 8×8)
- Channels `18..=20`: Active piece type one-hot (`Rook`, `Bishop`, `Queen`, broadcast across 8×8)
- Channel `21`: Normalized turn count (`turn_count / max_turns`, clamped to `[0, 1]`, or `0.0` if uncapped)
- Channel `22`: Normalized turns-without-capture (`turns_without_capture / no_capture_draw_turns`, clamped to `[0, 1]`, or `0.0` if uncapped)

### Flat Discrete Action Space (`4097` actions)
- Move action: `action = from_sq * 64 + to_sq ∈ [0, 4095]`, where `from_sq` and `to_sq` are in the **player's canonical frame** when using canonical actions (or world frame when explicitly requested).
- Pass action: `PASS_ACTION = 4096` (legal if and only if the player has 0 legal piece moves on the current turn, or is not an active player).
- Legal action mask: boolean array of shape `(4097,)` with at least one `true` entry whenever the game is ongoing.

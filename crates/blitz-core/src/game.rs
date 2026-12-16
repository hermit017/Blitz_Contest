use crate::board::Board;
use crate::comm::{CommunicationHook, NoOpCommunication, SignalPacket};
use crate::observation::{
    action_mask_canonical, action_mask_world, encode_canonical_observation,
    legal_actions_canonical, legal_actions_world, OBS_SIZE,
};
use crate::replay::{ReplayFooter, ReplayLog, ReplayTurn};
use crate::types::{
    Action, DrawReason, GameConfig, GameError, GameResult, Move, Owner, PieceRollRule, PieceType,
    PlayerId, ResolutionEvent, SlotRoll, TurnOutcome, ACTION_SPACE_SIZE, NUM_PLAYERS,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Deterministic, headless Blitz Contest game engine state.
///
/// Guarantees zero global randomness and zero floating-point operations in game logic.
#[derive(Debug, Clone)]
pub struct GameState {
    board: Board,
    alive: [bool; NUM_PLAYERS],
    rng: ChaCha8Rng,
    seed: u64,
    config: GameConfig,
    turn_count: u32,
    turns_without_capture: u32,
    current_slot: Option<SlotRoll>,
    result: Option<GameResult>,
    /// Chronological list of elimination groups (players eliminated on the same turn share a group).
    elimination_order: Vec<Vec<PlayerId>>,
    /// Signals produced by the optional pre-move communication hook for the current turn.
    pending_signals: Vec<SignalPacket>,
    /// Optional deterministic replay recorder.
    replay: Option<ReplayLog>,
}

impl GameState {
    /// Create a new standard game with explicit RNG seed and configuration.
    pub fn new(seed: u64, config: GameConfig) -> Self {
        Self::new_internal(seed, config, false)
    }

    /// Create a new standard game with deterministic JSONL replay recording enabled.
    pub fn new_with_replay(seed: u64, config: GameConfig) -> Self {
        Self::new_internal(seed, config, true)
    }

    fn new_internal(seed: u64, config: GameConfig, record_replay: bool) -> Self {
        let mut state = Self {
            board: Board::standard_initial(),
            alive: [true; NUM_PLAYERS],
            rng: ChaCha8Rng::seed_from_u64(seed),
            seed,
            config,
            turn_count: 0,
            turns_without_capture: 0,
            current_slot: None,
            result: None,
            elimination_order: Vec::new(),
            pending_signals: Vec::new(),
            replay: if record_replay {
                Some(ReplayLog::new(seed, config))
            } else {
                None
            },
        };
        state.roll_next_slot();
        state
    }

    /// Construct a custom board state (useful for unit tests and scenario verification).
    ///
    /// Players with 0 Queens on `board` are marked dead immediately. If `forced_slot` is
    /// `None`, the slot chance node is rolled using `ChaCha8Rng::seed_from_u64(seed)`.
    pub fn from_custom(
        board: Board,
        seed: u64,
        config: GameConfig,
        forced_slot: Option<SlotRoll>,
    ) -> Self {
        let mut alive = [false; NUM_PLAYERS];
        for p in PlayerId::ALL {
            alive[p.index()] = board.count_queens(p) > 0;
        }
        let mut state = Self {
            board,
            alive,
            rng: ChaCha8Rng::seed_from_u64(seed),
            seed,
            config,
            turn_count: 0,
            turns_without_capture: 0,
            current_slot: None,
            result: None,
            elimination_order: Vec::new(),
            pending_signals: Vec::new(),
            replay: None,
        };

        let survivors: Vec<PlayerId> = PlayerId::ALL
            .into_iter()
            .filter(|p| state.alive[p.index()])
            .collect();
        if survivors.len() == 1 {
            state.result = Some(GameResult::Winner(survivors[0]));
        } else if survivors.is_empty() {
            state.result = Some(GameResult::Draw(DrawReason::SimultaneousElimination));
        } else if let Some(slot) = forced_slot {
            state.current_slot = Some(slot);
        } else {
            state.roll_next_slot();
        }

        state
    }

    /// Reset to a fresh match with a new seed, keeping config and replay-recording preference.
    pub fn reset(&mut self, seed: u64) {
        let record_replay = self.replay.is_some();
        *self = Self::new_internal(seed, self.config, record_replay);
    }

    #[inline]
    pub const fn board(&self) -> &Board {
        &self.board
    }

    #[inline]
    pub const fn alive(&self) -> &[bool; NUM_PLAYERS] {
        &self.alive
    }

    #[inline]
    pub const fn is_alive(&self, player: PlayerId) -> bool {
        self.alive[player.index()]
    }

    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    #[inline]
    pub const fn config(&self) -> &GameConfig {
        &self.config
    }

    #[inline]
    pub const fn turn_count(&self) -> u32 {
        self.turn_count
    }

    #[inline]
    pub const fn turns_without_capture(&self) -> u32 {
        self.turns_without_capture
    }

    #[inline]
    pub const fn current_slot(&self) -> Option<SlotRoll> {
        self.current_slot
    }

    #[inline]
    pub const fn result(&self) -> Option<GameResult> {
        self.result
    }

    #[inline]
    pub const fn is_over(&self) -> bool {
        self.result.is_some()
    }

    #[inline]
    pub fn elimination_order(&self) -> &[Vec<PlayerId>] {
        &self.elimination_order
    }

    #[inline]
    pub fn pending_signals(&self) -> &[SignalPacket] {
        &self.pending_signals
    }

    #[inline]
    pub fn replay(&self) -> Option<&ReplayLog> {
        self.replay.as_ref()
    }

    /// Invoke an explicit pre-move communication hook if `config.enable_communication` is enabled.
    pub fn run_communication_phase<H: CommunicationHook>(&mut self, hook: &mut H) {
        self.pending_signals.clear();
        if self.config.enable_communication {
            if let Some(slot) = self.current_slot {
                self.pending_signals = hook.on_pre_move(self.turn_count, slot);
            }
        }
    }

    /// Canonical `(23, 8, 8)` observation for `observer`.
    pub fn observe_canonical(&self, observer: PlayerId) -> [f32; OBS_SIZE] {
        encode_canonical_observation(self, observer)
    }

    /// Legal flat action indices in `player`'s canonical frame.
    pub fn legal_actions_canonical(&self, player: PlayerId) -> Vec<u16> {
        legal_actions_canonical(self, player)
    }

    /// Boolean legal action mask (`4097`) in `player`'s canonical frame.
    pub fn action_mask_canonical(&self, player: PlayerId) -> [bool; ACTION_SPACE_SIZE] {
        action_mask_canonical(self, player)
    }

    /// Legal flat action indices in world coordinates.
    pub fn legal_actions_world(&self, player: PlayerId) -> Vec<u16> {
        legal_actions_world(self, player)
    }

    /// Boolean legal action mask (`4097`) in world coordinates.
    pub fn action_mask_world(&self, player: PlayerId) -> [bool; ACTION_SPACE_SIZE] {
        action_mask_world(self, player)
    }

    /// Legal world-coordinate moves for `player` on the current turn (empty if inactive or boxed in).
    pub fn legal_moves(&self, player: PlayerId) -> Vec<Move> {
        let Some(slot) = self.current_slot else {
            return Vec::new();
        };
        if !slot.contains(player) {
            return Vec::new();
        }
        self.board.legal_moves_for(player, slot.piece_type)
    }

    /// Roll the next slot chance node using unbiased Fisher-Yates shuffle on `self.rng`.
    fn roll_next_slot(&mut self) {
        let mut alive_players = [PlayerId::P0; NUM_PLAYERS];
        let mut n_alive = 0usize;
        for p in PlayerId::ALL {
            if self.alive[p.index()] {
                alive_players[n_alive] = p;
                n_alive += 1;
            }
        }

        if n_alive < 2 {
            self.current_slot = None;
            return;
        }

        // Unbiased Fisher-Yates shuffle over alive_players[0..n_alive]
        for i in (1..n_alive).rev() {
            let j = self.rng.gen_range(0..=i);
            alive_players.swap(i, j);
        }

        let (mut p0, mut p1) = (alive_players[0], alive_players[1]);
        if p0.0 > p1.0 {
            std::mem::swap(&mut p0, &mut p1);
        }

        let m0 = self.board.owned_movable_mask(p0);
        let m1 = self.board.owned_movable_mask(p1);
        let combined_mask = match self.config.piece_roll_rule {
            PieceRollRule::Intersection => m0 & m1,
            PieceRollRule::Union => m0 | m1,
        };

        // Build candidate list in strict canonical ascending order [Rook, Bishop, Queen]
        let mut candidates = [PieceType::Queen; 3];
        let mut n_candidates = 0usize;
        for pt in PieceType::MOVABLE {
            if (combined_mask & (1 << pt.as_u8())) != 0 {
                candidates[n_candidates] = pt;
                n_candidates += 1;
            }
        }

        let piece_type = if n_candidates > 0 {
            let idx = self.rng.gen_range(0..n_candidates);
            candidates[idx]
        } else {
            // Unreachable for valid states (alive players always have >= 1 Queen), safe fallback
            PieceType::Queen
        };

        let slot = SlotRoll {
            active_players: [p0, p1],
            piece_type,
        };
        self.current_slot = Some(slot);

        // Execute no-op communication phase hook cleanly by default
        let mut noop = NoOpCommunication;
        self.run_communication_phase(&mut noop);
    }

    /// Execute one simultaneous turn given **canonical** actions for the two active players.
    pub fn step_canonical(
        &mut self,
        canonical_actions: [(PlayerId, Action); 2],
    ) -> Result<TurnOutcome, GameError> {
        let world_actions = [
            (
                canonical_actions[0].0,
                canonical_actions[0].1.from_canonical(canonical_actions[0].0),
            ),
            (
                canonical_actions[1].0,
                canonical_actions[1].1.from_canonical(canonical_actions[1].0),
            ),
        ];
        self.step(world_actions)
    }

    /// Execute one simultaneous turn given **world-coordinate** actions for the two active players.
    ///
    /// Order of the two tuples does not matter; they are normalized to match `slot.active_players`.
    pub fn step(&mut self, submitted: [(PlayerId, Action); 2]) -> Result<TurnOutcome, GameError> {
        if let Some(res) = self.result {
            return Err(GameError::GameAlreadyOver(res));
        }
        let slot = self
            .current_slot
            .expect("ongoing game must always have an active slot");

        // Validate player IDs match the two active players
        let [(p_a, act_a), (p_b, act_b)] = submitted;
        if p_a == p_b {
            return Err(GameError::DuplicatePlayerMove(p_a));
        }
        if !slot.contains(p_a) {
            return Err(GameError::PlayerNotActive(p_a));
        }
        if !slot.contains(p_b) {
            return Err(GameError::PlayerNotActive(p_b));
        }

        // Normalize into slot.active_players order: [slot_p0, slot_p1]
        let ordered_actions = if p_a == slot.active_players[0] {
            [(p_a, act_a), (p_b, act_b)]
        } else {
            [(p_b, act_b), (p_a, act_a)]
        };

        // Validate legality of both submitted actions
        for &(player, action) in &ordered_actions {
            self.validate_action(player, slot.piece_type, action)?;
        }

        // --- Simultaneous Resolution (SPEC.md Section 5) ---
        let mut events: Vec<ResolutionEvent> = Vec::new();
        let mut any_destruction = false;

        let m0 = match ordered_actions[0].1 {
            Action::Move(m) => Some((ordered_actions[0].0, m)),
            Action::Pass => None,
        };
        let m1 = match ordered_actions[1].1 {
            Action::Move(m) => Some((ordered_actions[1].0, m)),
            Action::Pass => None,
        };

        let mut destroyed = [false; 2];

        // 1. Collision (same target square) & 2. Duel (direct swap)
        if let (Some((p0, mv0)), Some((p1, mv1))) = (m0, m1) {
            if mv0.to == mv1.to {
                // Collision: both moving pieces destroyed; any stationary occupant at mv0.to survives.
                destroyed = [true, true];
                any_destruction = true;
                events.push(ResolutionEvent::Collision {
                    square: mv0.to,
                    players: [p0, p1],
                    piece_type: slot.piece_type,
                });
            } else if mv0.to == mv1.from && mv1.to == mv0.from {
                // Duel: direct swap, both moving pieces destroyed.
                destroyed = [true, true];
                any_destruction = true;
                events.push(ResolutionEvent::Duel {
                    squares: [mv0.from, mv1.from],
                    players: [p0, p1],
                    piece_type: slot.piece_type,
                });
            }
        }

        // Remove collided/dueled movers from their origin squares
        let movers = [m0, m1];
        for (i, mover) in movers.iter().enumerate() {
            if destroyed[i] {
                if let Some((_, mv)) = mover {
                    self.board.clear(mv.from);
                }
            }
        }

        // 3. Escape: all surviving moving pieces vacate origin squares simultaneously
        let mut lifted: [Option<(PlayerId, Move, crate::types::Piece)>; 2] = [None, None];
        for (i, mover) in movers.iter().enumerate() {
            if !destroyed[i] {
                if let Some((pid, mv)) = mover {
                    let piece = self
                        .board
                        .get(*mv_from(mv))
                        .expect("validated move must have piece on origin square");
                    self.board.clear(mv.from);
                    lifted[i] = Some((*pid, *mv, piece));
                }
            }
        }

        // 4. Capture & placement: surviving movers land on their destinations
        for entry in lifted.into_iter().flatten() {
            let (pid, mv, piece) = entry;
            if let Some(victim) = self.board.get(mv.to) {
                any_destruction = true;
                events.push(ResolutionEvent::Capture {
                    attacker: pid,
                    attacker_type: piece.piece_type,
                    victim_owner: victim.owner,
                    victim_type: victim.piece_type,
                    square: mv.to,
                });
            }
            self.board.set(mv.to, Some(piece));
        }

        // 5. Turn counters
        self.turn_count += 1;
        if any_destruction {
            self.turns_without_capture = 0;
        } else {
            self.turns_without_capture += 1;
        }

        // 6. Elimination check (0 Queens remaining -> remove all remaining pieces of that player)
        let mut eliminated = Vec::new();
        for p in PlayerId::ALL {
            if self.alive[p.index()] && self.board.count_queens(p) == 0 {
                self.alive[p.index()] = false;
                self.board.remove_all_of_player(p);
                eliminated.push(p);
                events.push(ResolutionEvent::Elimination { player: p });
            }
        }
        if !eliminated.is_empty() {
            self.elimination_order.push(eliminated.clone());
        }

        // 7. Win / Draw check
        let survivors: Vec<PlayerId> = PlayerId::ALL
            .into_iter()
            .filter(|p| self.alive[p.index()])
            .collect();

        self.result = match survivors.len() {
            0 => Some(GameResult::Draw(DrawReason::SimultaneousElimination)),
            1 => Some(GameResult::Winner(survivors[0])),
            _ => {
                if self
                    .config
                    .max_turns
                    .is_some_and(|cap| self.turn_count >= cap)
                {
                    Some(GameResult::Draw(DrawReason::TurnCap))
                } else if self
                    .config
                    .no_capture_draw_turns
                    .is_some_and(|cap| self.turns_without_capture >= cap)
                {
                    Some(GameResult::Draw(DrawReason::NoCaptureLimit))
                } else {
                    None
                }
            }
        };

        if self.result.is_none() {
            self.roll_next_slot();
        } else {
            self.current_slot = None;
            self.pending_signals.clear();
        }

        let state_hash = self.state_hash();

        // Update replay log if enabled
        if self.replay.is_some() {
            let rankings = if self.result.is_some() {
                Some(self.rankings())
            } else {
                None
            };
            if let Some(replay) = &mut self.replay {
                replay.push_turn(ReplayTurn {
                    turn: self.turn_count,
                    slot,
                    actions: ordered_actions,
                    eliminated: eliminated.clone(),
                    state_hash,
                    result: self.result,
                });
                if let Some(ranks) = rankings {
                    replay.finalize(ReplayFooter {
                        result: self.result,
                        elimination_order: self.elimination_order.clone(),
                        rankings: ranks,
                        total_turns: self.turn_count,
                        final_state_hash: state_hash,
                    });
                }
            }
        }

        Ok(TurnOutcome {
            turn: self.turn_count,
            slot,
            actions: ordered_actions,
            events,
            eliminated,
            result: self.result,
            state_hash,
        })
    }

    fn validate_action(
        &self,
        player: PlayerId,
        piece_type: PieceType,
        action: Action,
    ) -> Result<(), GameError> {
        match action {
            Action::Move(mv) => {
                if self.board.is_legal_move(player, piece_type, mv) {
                    Ok(())
                } else {
                    Err(GameError::IllegalAction { player, action })
                }
            }
            Action::Pass => {
                if self.board.legal_moves_for(player, piece_type).is_empty() {
                    Ok(())
                } else {
                    Err(GameError::IllegalAction { player, action })
                }
            }
        }
    }

    /// Return players ordered from 1st place (winner / survivors) to last place (earliest eliminated).
    ///
    /// Simultaneous eliminations and surviving drawn players are tie-broken deterministically
    /// by remaining queens (desc), total pieces (desc), then player ID (asc).
    pub fn rankings(&self) -> Vec<PlayerId> {
        let mut order = Vec::with_capacity(NUM_PLAYERS);

        // Surviving players first (winner or tied survivors in a draw)
        let mut survivors: Vec<PlayerId> = PlayerId::ALL
            .into_iter()
            .filter(|p| self.alive[p.index()])
            .collect();
        survivors.sort_by(|&a, &b| {
            self.board
                .count_queens(b)
                .cmp(&self.board.count_queens(a))
                .then_with(|| {
                    self.board
                        .count_pieces(b)
                        .cmp(&self.board.count_pieces(a))
                })
                .then_with(|| a.0.cmp(&b.0))
        });
        order.extend(survivors);

        // Eliminated groups in reverse chronological order (latest eliminated finished higher)
        for group in self.elimination_order.iter().rev() {
            let mut g = group.clone();
            g.sort_by_key(|p| p.0);
            order.extend(g);
        }

        // Any players that started dead in custom states (not in elimination_order)
        for p in PlayerId::ALL {
            if !order.contains(&p) {
                order.push(p);
            }
        }

        order
    }

    /// 0-indexed finish ranks per player `[rank_p0, rank_p1, rank_p2, rank_p3]`,
    /// where simultaneously eliminated or drawn surviving players share the same rank
    /// (ideal for OpenSkill Plackett-Luce rating updates).
    pub fn placement_ranks(&self) -> [u8; NUM_PLAYERS] {
        let mut ranks = [0u8; NUM_PLAYERS];
        let mut current_rank = 0u8;

        let survivors: Vec<PlayerId> = PlayerId::ALL
            .into_iter()
            .filter(|p| self.alive[p.index()])
            .collect();
        if !survivors.is_empty() {
            for &p in &survivors {
                ranks[p.index()] = current_rank;
            }
            current_rank += survivors.len() as u8;
        }

        for group in self.elimination_order.iter().rev() {
            for &p in group {
                ranks[p.index()] = current_rank;
            }
            current_rank += group.len() as u8;
        }

        // Any players starting dead in custom boards
        let mut seen = [false; NUM_PLAYERS];
        for p in survivors {
            seen[p.index()] = true;
        }
        for group in &self.elimination_order {
            for &p in group {
                seen[p.index()] = true;
            }
        }
        for p in PlayerId::ALL {
            if !seen[p.index()] {
                ranks[p.index()] = current_rank;
            }
        }

        ranks
    }

    /// Deterministic 64-bit FNV-1a hash of the complete observable game state
    /// (board, alive flags, turn counters, current slot, result, elimination order).
    pub fn state_hash(&self) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf29ce484222325;
        const FNV_PRIME: u64 = 0x100000001b3;

        let mut h = FNV_OFFSET;
        let mut feed = |byte: u8| {
            h ^= byte as u64;
            h = h.wrapping_mul(FNV_PRIME);
        };

        for cell in self.board.cells() {
            match cell {
                None => feed(0),
                Some(p) => {
                    let owner_tag = match p.owner {
                        Owner::Neutral => 1u8,
                        Owner::Player(pid) => 2u8 + pid.0,
                    };
                    feed(owner_tag);
                    feed(p.piece_type.as_u8() + 1);
                }
            }
        }

        for a in self.alive {
            feed(a as u8);
        }

        for b in self.turn_count.to_le_bytes() {
            feed(b);
        }
        for b in self.turns_without_capture.to_le_bytes() {
            feed(b);
        }

        match self.current_slot {
            None => feed(0),
            Some(s) => {
                feed(1);
                feed(s.active_players[0].0);
                feed(s.active_players[1].0);
                feed(s.piece_type.as_u8());
            }
        }

        match self.result {
            None => feed(0),
            Some(GameResult::Winner(p)) => {
                feed(1);
                feed(p.0);
            }
            Some(GameResult::Draw(reason)) => {
                feed(2);
                feed(match reason {
                    DrawReason::SimultaneousElimination => 1,
                    DrawReason::TurnCap => 2,
                    DrawReason::NoCaptureLimit => 3,
                });
            }
        }

        for group in &self.elimination_order {
            feed(0xff);
            for p in group {
                feed(p.0);
            }
        }

        h
    }
}

#[inline]
const fn mv_from(mv: &Move) -> &crate::types::Square {
    &mv.from
}

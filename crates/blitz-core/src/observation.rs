use crate::game::GameState;
use crate::types::{
    Action, Owner, PieceType, PlayerId, Square, ACTION_SPACE_SIZE, NUM_SQUARES, PASS_ACTION,
};

/// Number of feature channels in a canonical observation tensor.
///
/// Layout `(23, 8, 8)`:
/// - `0..=2`: Rel-0 (self, bottom) Rook, Bishop, Queen
/// - `3..=5`: Rel-1 (left) Rook, Bishop, Queen
/// - `6..=8`: Rel-2 (top) Rook, Bishop, Queen
/// - `9..=11`: Rel-3 (right) Rook, Bishop, Queen
/// - `12`: Neutral Pawns
/// - `13`: Void corners mask
/// - `14..=17`: Active-in-slot flags for Rel-0..Rel-3
/// - `18..=20`: Active piece type one-hot (`Rook`, `Bishop`, `Queen`)
/// - `21`: Normalized turn count (`turn_count / max_turns`, or `0.0` if uncapped)
/// - `22`: Normalized no-capture count (`turns_without_capture / no_capture_draw_turns`, or `0.0` if uncapped)
pub const OBS_CHANNELS: usize = 23;
pub const OBS_SIZE: usize = OBS_CHANNELS * NUM_SQUARES;

/// Encode a canonical player-centric observation tensor of shape `(23, 8, 8)` in row-major order.
///
/// Note: Floating-point conversion happens strictly inside this read-only observation encoder;
/// game simulation and state transitions use zero floating-point arithmetic.
pub fn encode_canonical_observation(state: &GameState, observer: PlayerId) -> [f32; OBS_SIZE] {
    let mut obs = [0.0f32; OBS_SIZE];

    // 1. Pieces (channels 0..=12) and void corners (channel 13)
    for world_idx in 0..NUM_SQUARES {
        let world_sq = Square(world_idx as u8);
        let canon_sq = world_sq.to_canonical(observer);
        let c_idx = canon_sq.index();

        if world_sq.is_void() {
            obs[13 * NUM_SQUARES + c_idx] = 1.0;
            continue;
        }

        if let Some(piece) = state.board().get(world_sq) {
            match piece.owner {
                Owner::Neutral => {
                    obs[12 * NUM_SQUARES + c_idx] = 1.0;
                }
                Owner::Player(pid) => {
                    let rel_player = pid.relative_to(observer) as usize;
                    let pt_offset = match piece.piece_type {
                        PieceType::Rook => 0,
                        PieceType::Bishop => 1,
                        PieceType::Queen => 2,
                        PieceType::Pawn => continue,
                    };
                    let channel = rel_player * 3 + pt_offset;
                    obs[channel * NUM_SQUARES + c_idx] = 1.0;
                }
            }
        }
    }

    // 2. Active slot players (channels 14..=17) and active piece type (channels 18..=20)
    if let Some(slot) = state.current_slot() {
        for active_p in slot.active_players {
            let rel = active_p.relative_to(observer) as usize;
            let base = (14 + rel) * NUM_SQUARES;
            obs[base..base + NUM_SQUARES].fill(1.0);
        }
        if let Some(pt_idx) = match slot.piece_type {
            PieceType::Rook => Some(0),
            PieceType::Bishop => Some(1),
            PieceType::Queen => Some(2),
            PieceType::Pawn => None,
        } {
            let base = (18 + pt_idx) * NUM_SQUARES;
            obs[base..base + NUM_SQUARES].fill(1.0);
        }
    }

    // 3. Normalized progress counters (channels 21..=22)
    let turn_progress = match state.config().max_turns {
        Some(limit) if limit > 0 => (state.turn_count() as f32 / limit as f32).min(1.0),
        _ => 0.0,
    };
    obs[21 * NUM_SQUARES..22 * NUM_SQUARES].fill(turn_progress);

    let no_cap_progress = match state.config().no_capture_draw_turns {
        Some(limit) if limit > 0 => {
            (state.turns_without_capture() as f32 / limit as f32).min(1.0)
        }
        _ => 0.0,
    };
    obs[22 * NUM_SQUARES..23 * NUM_SQUARES].fill(no_cap_progress);

    obs
}

/// Legal flat action indices for `player` in **world** coordinates (`0..=4096`).
///
/// If the game is over or `player` is not active (or has 0 piece moves), returns `[PASS_ACTION]`.
pub fn legal_actions_world(state: &GameState, player: PlayerId) -> Vec<u16> {
    let Some(slot) = state.current_slot() else {
        return vec![PASS_ACTION];
    };
    if !slot.contains(player) {
        return vec![PASS_ACTION];
    }
    let moves = state.board().legal_moves_for(player, slot.piece_type);
    if moves.is_empty() {
        return vec![PASS_ACTION];
    }
    moves.into_iter().map(|m| m.encode()).collect()
}

/// Legal flat action indices for `player` in **`player`'s canonical** coordinates (`0..=4096`).
pub fn legal_actions_canonical(state: &GameState, player: PlayerId) -> Vec<u16> {
    let Some(slot) = state.current_slot() else {
        return vec![PASS_ACTION];
    };
    if !slot.contains(player) {
        return vec![PASS_ACTION];
    }
    let moves = state.board().legal_moves_for(player, slot.piece_type);
    if moves.is_empty() {
        return vec![PASS_ACTION];
    }
    let mut actions: Vec<u16> = moves
        .into_iter()
        .map(|m| m.to_canonical(player).encode())
        .collect();
    actions.sort_unstable();
    actions
}

/// Boolean action mask of length `4097` in **world** coordinates.
pub fn action_mask_world(state: &GameState, player: PlayerId) -> [bool; ACTION_SPACE_SIZE] {
    let mut mask = [false; ACTION_SPACE_SIZE];
    for action in legal_actions_world(state, player) {
        mask[action as usize] = true;
    }
    mask
}

/// Boolean action mask of length `4097` in **`player`'s canonical** coordinates.
pub fn action_mask_canonical(state: &GameState, player: PlayerId) -> [bool; ACTION_SPACE_SIZE] {
    let mut mask = [false; ACTION_SPACE_SIZE];
    for action in legal_actions_canonical(state, player) {
        mask[action as usize] = true;
    }
    mask
}

/// Convert a flat action index from `player`'s canonical frame to world frame.
#[inline]
pub fn canonical_action_to_world(player: PlayerId, action_idx: u16) -> Option<u16> {
    Action::decode(action_idx).map(|a| a.from_canonical(player).encode())
}

/// Convert a flat action index from world frame to `player`'s canonical frame.
#[inline]
pub fn world_action_to_canonical(player: PlayerId, action_idx: u16) -> Option<u16> {
    Action::decode(action_idx).map(|a| a.to_canonical(player).encode())
}

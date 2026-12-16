use serde::{Deserialize, Serialize};
use std::fmt;

pub const BOARD_SIZE: usize = 8;
pub const NUM_SQUARES: usize = 64;
pub const NUM_PLAYERS: usize = 4;

/// Discrete action index representing a forced pass (when a player has 0 legal moves
/// or is not active on the current turn).
pub const PASS_ACTION: u16 = 4096;

/// Total size of the flat discrete action space: `64 * 64` square-to-square moves + 1 pass.
pub const ACTION_SPACE_SIZE: usize = 4097;

/// Strongly-typed player identifier (`0..=3`, corresponding to P1..P4 in `web/script.js`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PlayerId(pub u8);

impl PlayerId {
    pub const P0: Self = Self(0);
    pub const P1: Self = Self(1);
    pub const P2: Self = Self(2);
    pub const P3: Self = Self(3);
    pub const ALL: [Self; NUM_PLAYERS] = [Self::P0, Self::P1, Self::P2, Self::P3];

    #[inline]
    pub const fn new(id: u8) -> Option<Self> {
        if (id as usize) < NUM_PLAYERS {
            Some(Self(id))
        } else {
            None
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Relative seat index `(self - observer) mod 4`, where `0` is `observer`,
    /// `1` is clockwise-left, `2` is opposite-top, `3` is counter-clockwise-right.
    #[inline]
    pub const fn relative_to(self, observer: Self) -> u8 {
        (self.0 + NUM_PLAYERS as u8 - observer.0) % NUM_PLAYERS as u8
    }
}

impl fmt::Display for PlayerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "P{}", self.0 + 1)
    }
}

/// Piece owner: one of the 4 players or a neutral center obstacle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Owner {
    Player(PlayerId),
    Neutral,
}

/// Piece kind in Blitz Contest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum PieceType {
    Rook = 0,
    Bishop = 1,
    Queen = 2,
    Pawn = 3,
}

impl PieceType {
    /// All movable piece types in canonical ascending order.
    pub const MOVABLE: [Self; 3] = [Self::Rook, Self::Bishop, Self::Queen];

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Rook),
            1 => Some(Self::Bishop),
            2 => Some(Self::Queen),
            3 => Some(Self::Pawn),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// A piece occupying a board square.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Piece {
    pub owner: Owner,
    pub piece_type: PieceType,
}

impl Piece {
    #[inline]
    pub const fn new(owner: Owner, piece_type: PieceType) -> Self {
        Self { owner, piece_type }
    }

    #[inline]
    pub const fn player(player: PlayerId, piece_type: PieceType) -> Self {
        Self {
            owner: Owner::Player(player),
            piece_type,
        }
    }

    #[inline]
    pub const fn neutral_pawn() -> Self {
        Self {
            owner: Owner::Neutral,
            piece_type: PieceType::Pawn,
        }
    }
}

/// A square index `0..64` (`sq = y * 8 + x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Square(pub u8);

impl Square {
    #[inline]
    pub const fn from_index(idx: u8) -> Option<Self> {
        if (idx as usize) < NUM_SQUARES {
            Some(Self(idx))
        } else {
            None
        }
    }

    #[inline]
    pub const fn from_xy(x: u8, y: u8) -> Option<Self> {
        if (x as usize) < BOARD_SIZE && (y as usize) < BOARD_SIZE {
            Some(Self(y * 8 + x))
        } else {
            None
        }
    }

    #[inline]
    pub const fn x(self) -> u8 {
        self.0 & 7
    }

    #[inline]
    pub const fn y(self) -> u8 {
        self.0 >> 3
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns `true` for the four void corners `(0,0), (7,0), (0,7), (7,7)`.
    #[inline]
    pub const fn is_void(self) -> bool {
        matches!(self.0, 0 | 7 | 56 | 63)
    }

    #[inline]
    pub const fn is_playable(self) -> bool {
        (self.0 as usize) < NUM_SQUARES && !self.is_void()
    }

    /// Rotate a world square into `observer`'s canonical frame (where `observer` sits at bottom `y = 7`).
    #[inline]
    pub const fn to_canonical(self, observer: PlayerId) -> Self {
        let x = self.x();
        let y = self.y();
        let (cx, cy) = match observer.0 {
            0 => (x, y),
            1 => (y, 7 - x),
            2 => (7 - x, 7 - y),
            3 => (7 - y, x),
            _ => (x, y),
        };
        Self(cy * 8 + cx)
    }

    /// Rotate a square from `observer`'s canonical frame back into world coordinates.
    #[inline]
    pub const fn from_canonical(self, observer: PlayerId) -> Self {
        let cx = self.x();
        let cy = self.y();
        let (x, y) = match observer.0 {
            0 => (cx, cy),
            1 => (7 - cy, cx),
            2 => (7 - cx, 7 - cy),
            3 => (cy, 7 - cx),
            _ => (cx, cy),
        };
        Self(y * 8 + x)
    }
}

/// A piece move from one playable square to another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Move {
    pub from: Square,
    pub to: Square,
}

impl Move {
    #[inline]
    pub const fn new(from: Square, to: Square) -> Self {
        Self { from, to }
    }

    #[inline]
    pub const fn to_canonical(self, observer: PlayerId) -> Self {
        Self {
            from: self.from.to_canonical(observer),
            to: self.to.to_canonical(observer),
        }
    }

    #[inline]
    pub const fn from_canonical(self, observer: PlayerId) -> Self {
        Self {
            from: self.from.from_canonical(observer),
            to: self.to.from_canonical(observer),
        }
    }

    #[inline]
    pub const fn encode(self) -> u16 {
        (self.from.0 as u16) * 64 + (self.to.0 as u16)
    }
}

/// A player's submitted action for a turn: either a board move or a forced pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Action {
    Move(Move),
    Pass,
}

impl Action {
    #[inline]
    pub const fn encode(self) -> u16 {
        match self {
            Self::Move(m) => m.encode(),
            Self::Pass => PASS_ACTION,
        }
    }

    #[inline]
    pub const fn decode(index: u16) -> Option<Self> {
        if index == PASS_ACTION {
            Some(Self::Pass)
        } else if (index as usize) < ACTION_SPACE_SIZE {
            let from = Square((index / 64) as u8);
            let to = Square((index % 64) as u8);
            Some(Self::Move(Move { from, to }))
        } else {
            None
        }
    }

    #[inline]
    pub const fn to_canonical(self, observer: PlayerId) -> Self {
        match self {
            Self::Move(m) => Self::Move(m.to_canonical(observer)),
            Self::Pass => Self::Pass,
        }
    }

    #[inline]
    pub const fn from_canonical(self, observer: PlayerId) -> Self {
        match self {
            Self::Move(m) => Self::Move(m.from_canonical(observer)),
            Self::Pass => Self::Pass,
        }
    }
}

/// Outcome of the slot-machine chance node at the start of a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SlotRoll {
    /// Two distinct alive players in canonical ascending ID order (`active_players[0] < active_players[1]`).
    pub active_players: [PlayerId; 2],
    /// Rolled movable piece type (`Rook`, `Bishop`, or `Queen`).
    pub piece_type: PieceType,
}

impl SlotRoll {
    #[inline]
    pub const fn contains(&self, player: PlayerId) -> bool {
        self.active_players[0].0 == player.0 || self.active_players[1].0 == player.0
    }
}

/// Policy for rolling the active piece type when two active players own different piece types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PieceRollRule {
    /// Roll only from piece types owned by BOTH active players (default; always non-empty since alive players have >= 1 Queen).
    #[default]
    Intersection,
    /// Roll from piece types owned by EITHER active player (original `web/script.js` behavior).
    Union,
}

/// Configuration for a Blitz Contest match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GameConfig {
    pub piece_roll_rule: PieceRollRule,
    pub max_turns: Option<u32>,
    pub no_capture_draw_turns: Option<u32>,
    pub enable_communication: bool,
}

impl Default for GameConfig {
    fn default() -> Self {
        Self {
            piece_roll_rule: PieceRollRule::Intersection,
            max_turns: Some(200),
            no_capture_draw_turns: Some(50),
            enable_communication: false,
        }
    }
}

/// Reason a match ended in a draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DrawReason {
    SimultaneousElimination,
    TurnCap,
    NoCaptureLimit,
}

/// Terminal outcome of a match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GameResult {
    Winner(PlayerId),
    Draw(DrawReason),
}

/// Structured event emitted during simultaneous turn resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResolutionEvent {
    Collision {
        square: Square,
        players: [PlayerId; 2],
        piece_type: PieceType,
    },
    Duel {
        squares: [Square; 2],
        players: [PlayerId; 2],
        piece_type: PieceType,
    },
    Capture {
        attacker: PlayerId,
        attacker_type: PieceType,
        victim_owner: Owner,
        victim_type: PieceType,
        square: Square,
    },
    Elimination {
        player: PlayerId,
    },
}

/// Full summary returned by `GameState::step`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnOutcome {
    pub turn: u32,
    pub slot: SlotRoll,
    pub actions: [(PlayerId, Action); 2],
    pub events: Vec<ResolutionEvent>,
    pub eliminated: Vec<PlayerId>,
    pub result: Option<GameResult>,
    pub state_hash: u64,
}

/// Errors returned when an invalid step or configuration is requested.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GameError {
    GameAlreadyOver(GameResult),
    InvalidPlayer(u8),
    PlayerNotActive(PlayerId),
    MissingActivePlayer(PlayerId),
    DuplicatePlayerMove(PlayerId),
    IllegalAction { player: PlayerId, action: Action },
    InvalidActionIndex(u16),
}

impl fmt::Display for GameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GameAlreadyOver(res) => write!(f, "game is already over: {:?}", res),
            Self::InvalidPlayer(id) => write!(f, "invalid player id: {}", id),
            Self::PlayerNotActive(p) => write!(f, "player {} is not active on this turn", p),
            Self::MissingActivePlayer(p) => write!(f, "missing action for active player {}", p),
            Self::DuplicatePlayerMove(p) => write!(f, "duplicate move submitted for player {}", p),
            Self::IllegalAction { player, action } => {
                write!(f, "illegal action {:?} for player {}", action, player)
            }
            Self::InvalidActionIndex(idx) => write!(f, "invalid action index: {}", idx),
        }
    }
}

impl std::error::Error for GameError {}

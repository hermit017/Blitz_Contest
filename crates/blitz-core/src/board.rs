use crate::types::{Move, Owner, Piece, PieceType, PlayerId, Square, NUM_SQUARES};
use serde::{Deserialize, Serialize};

const ROOK_DIRS: [(i8, i8); 4] = [(0, 1), (0, -1), (1, 0), (-1, 0)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const QUEEN_DIRS: [(i8, i8); 8] = [
    (0, 1),
    (0, -1),
    (1, 0),
    (-1, 0),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

/// Compact 8×8 board representation stored inline as `[Option<Piece>; 64]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Board {
    cells: [Option<Piece>; NUM_SQUARES],
}

impl Serialize for Board {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.cells.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Board {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let v: Vec<Option<Piece>> = Vec::deserialize(deserializer)?;
        if v.len() != NUM_SQUARES {
            return Err(serde::de::Error::invalid_length(v.len(), &"64 board squares"));
        }
        let mut cells = [None; NUM_SQUARES];
        cells.copy_from_slice(&v);
        Ok(Self { cells })
    }
}

impl Board {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            cells: [None; NUM_SQUARES],
        }
    }

    /// Constructs the standard Blitz Contest initial board per `SPEC.md` and `web/script.js`.
    pub fn standard_initial() -> Self {
        let mut board = Self::empty();

        // 4 Neutral center obstacle Pawns
        for &(x, y) in &[(3, 3), (3, 4), (4, 3), (4, 4)] {
            board.set_xy(x, y, Piece::neutral_pawn());
        }

        let order = [
            PieceType::Rook,
            PieceType::Bishop,
            PieceType::Queen,
            PieceType::Queen,
            PieceType::Bishop,
            PieceType::Rook,
        ];

        for (i, &pt) in order.iter().enumerate() {
            let offset = (i as u8) + 1;
            // P0 (Bottom, y = 7)
            board.set_xy(offset, 7, Piece::player(PlayerId::P0, pt));
            // P1 (Left, x = 0)
            board.set_xy(0, offset, Piece::player(PlayerId::P1, pt));
            // P2 (Top, y = 0)
            board.set_xy(offset, 0, Piece::player(PlayerId::P2, pt));
            // P3 (Right, x = 7)
            board.set_xy(7, offset, Piece::player(PlayerId::P3, pt));
        }

        board
    }

    #[inline]
    pub const fn cells(&self) -> &[Option<Piece>; NUM_SQUARES] {
        &self.cells
    }

    #[inline]
    pub const fn get(&self, sq: Square) -> Option<Piece> {
        self.cells[sq.index()]
    }

    #[inline]
    pub fn set(&mut self, sq: Square, piece: Option<Piece>) {
        debug_assert!(piece.is_none() || sq.is_playable());
        self.cells[sq.index()] = piece;
    }

    #[inline]
    pub fn set_xy(&mut self, x: u8, y: u8, piece: Piece) {
        let sq = Square::from_xy(x, y).expect("coordinates out of bounds");
        assert!(sq.is_playable(), "cannot place piece on void corner ({x}, {y})");
        self.cells[sq.index()] = Some(piece);
    }

    #[inline]
    pub fn clear(&mut self, sq: Square) {
        self.cells[sq.index()] = None;
    }

    pub fn remove_all_of_player(&mut self, player: PlayerId) -> usize {
        let mut removed = 0;
        for cell in &mut self.cells {
            if matches!(cell, Some(p) if p.owner == Owner::Player(player)) {
                *cell = None;
                removed += 1;
            }
        }
        removed
    }

    pub fn count_queens(&self, player: PlayerId) -> u8 {
        let mut count = 0u8;
        for cell in &self.cells {
            if matches!(
                cell,
                Some(Piece {
                    owner: Owner::Player(pid),
                    piece_type: PieceType::Queen,
                }) if *pid == player
            ) {
                count += 1;
            }
        }
        count
    }

    pub fn count_pieces(&self, player: PlayerId) -> u8 {
        let mut count = 0u8;
        for cell in &self.cells {
            if matches!(cell, Some(p) if p.owner == Owner::Player(player)) {
                count += 1;
            }
        }
        count
    }

    /// Returns a 3-bit bitmask of movable piece types (`Rook`, `Bishop`, `Queen`) owned by `player`.
    pub fn owned_movable_mask(&self, player: PlayerId) -> u8 {
        let mut mask = 0u8;
        for cell in &self.cells {
            if let Some(Piece {
                owner: Owner::Player(pid),
                piece_type,
            }) = cell
            {
                if *pid == player && *piece_type != PieceType::Pawn {
                    mask |= 1 << piece_type.as_u8();
                }
            }
        }
        mask
    }

    /// Generate all legal moves for `player` using pieces of `piece_type`.
    /// Moves are returned in deterministic ascending `(from, ray_dir, distance)` order.
    pub fn legal_moves_for(&self, player: PlayerId, piece_type: PieceType) -> Vec<Move> {
        let dirs: &[(i8, i8)] = match piece_type {
            PieceType::Rook => &ROOK_DIRS,
            PieceType::Bishop => &BISHOP_DIRS,
            PieceType::Queen => &QUEEN_DIRS,
            PieceType::Pawn => return Vec::new(),
        };

        let mut moves = Vec::with_capacity(32);

        for sq_idx in 0..NUM_SQUARES {
            let Some(piece) = self.cells[sq_idx] else {
                continue;
            };
            if piece.owner != Owner::Player(player) || piece.piece_type != piece_type {
                continue;
            }

            let from = Square(sq_idx as u8);
            let fx = from.x() as i8;
            let fy = from.y() as i8;

            for &(dx, dy) in dirs {
                let mut x = fx + dx;
                let mut y = fy + dy;

                while (0..8).contains(&x) && (0..8).contains(&y) {
                    let to = Square((y as u8) * 8 + (x as u8));
                    if to.is_void() {
                        break;
                    }
                    match self.cells[to.index()] {
                        None => {
                            moves.push(Move::new(from, to));
                        }
                        Some(target) => {
                            if target.owner != Owner::Player(player) {
                                moves.push(Move::new(from, to));
                            }
                            break;
                        }
                    }
                    x += dx;
                    y += dy;
                }
            }
        }

        moves
    }

    /// Fast legality check for a single world-coordinate move.
    pub fn is_legal_move(&self, player: PlayerId, piece_type: PieceType, mv: Move) -> bool {
        if piece_type == PieceType::Pawn || !mv.from.is_playable() || !mv.to.is_playable() {
            return false;
        }
        if mv.from == mv.to {
            return false;
        }
        let Some(piece) = self.get(mv.from) else {
            return false;
        };
        if piece.owner != Owner::Player(player) || piece.piece_type != piece_type {
            return false;
        }
        if let Some(target) = self.get(mv.to) {
            if target.owner == Owner::Player(player) {
                return false;
            }
        }

        let dx = (mv.to.x() as i8) - (mv.from.x() as i8);
        let dy = (mv.to.y() as i8) - (mv.from.y() as i8);

        let is_ortho = dx == 0 || dy == 0;
        let is_diag = dx.abs() == dy.abs();

        let dir_ok = match piece_type {
            PieceType::Rook => is_ortho,
            PieceType::Bishop => is_diag,
            PieceType::Queen => is_ortho || is_diag,
            PieceType::Pawn => false,
        };
        if !dir_ok {
            return false;
        }

        let step_x = dx.signum();
        let step_y = dy.signum();
        let mut x = (mv.from.x() as i8) + step_x;
        let mut y = (mv.from.y() as i8) + step_y;

        while x != (mv.to.x() as i8) || y != (mv.to.y() as i8) {
            let sq = Square((y as u8) * 8 + (x as u8));
            if sq.is_void() || self.cells[sq.index()].is_some() {
                return false;
            }
            x += step_x;
            y += step_y;
        }

        true
    }
}

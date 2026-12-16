pub mod board;
pub mod comm;
pub mod game;
pub mod observation;
pub mod replay;
pub mod types;

pub use board::Board;
pub use comm::{CommunicationHook, NoOpCommunication, SignalPacket};
pub use game::GameState;
pub use observation::{
    action_mask_canonical, action_mask_world, canonical_action_to_world,
    encode_canonical_observation, legal_actions_canonical, legal_actions_world,
    world_action_to_canonical, OBS_CHANNELS, OBS_SIZE,
};
pub use replay::{ReplayFooter, ReplayHeader, ReplayLog, ReplayRecord, ReplayTurn};
pub use types::{
    Action, DrawReason, GameConfig, GameError, GameResult, Move, Owner, Piece, PieceRollRule,
    PieceType, PlayerId, ResolutionEvent, SlotRoll, Square, TurnOutcome, ACTION_SPACE_SIZE,
    BOARD_SIZE, NUM_PLAYERS, NUM_SQUARES, PASS_ACTION,
};

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn sq(x: u8, y: u8) -> Square {
        Square::from_xy(x, y).unwrap()
    }

    #[test]
    fn initial_board_layout_matches_spec() {
        let board = Board::standard_initial();

        // 4 void corners must be empty and void
        for &(x, y) in &[(0, 0), (7, 0), (0, 7), (7, 7)] {
            let s = sq(x, y);
            assert!(s.is_void());
            assert!(board.get(s).is_none());
        }

        // 4 neutral center pawns
        for &(x, y) in &[(3, 3), (3, 4), (4, 3), (4, 4)] {
            assert_eq!(board.get(sq(x, y)), Some(Piece::neutral_pawn()));
        }

        // Each player has 6 pieces including 2 queens
        for p in PlayerId::ALL {
            assert_eq!(board.count_pieces(p), 6);
            assert_eq!(board.count_queens(p), 2);
        }

        // Spot check edge layout [R, B, Q, Q, B, R]
        assert_eq!(
            board.get(sq(1, 7)),
            Some(Piece::player(PlayerId::P0, PieceType::Rook))
        );
        assert_eq!(
            board.get(sq(3, 7)),
            Some(Piece::player(PlayerId::P0, PieceType::Queen))
        );
        assert_eq!(
            board.get(sq(0, 2)),
            Some(Piece::player(PlayerId::P1, PieceType::Bishop))
        );
        assert_eq!(
            board.get(sq(4, 0)),
            Some(Piece::player(PlayerId::P2, PieceType::Queen))
        );
        assert_eq!(
            board.get(sq(7, 6)),
            Some(Piece::player(PlayerId::P3, PieceType::Rook))
        );
    }

    #[test]
    fn rays_stop_at_void_corners_friends_and_captures() {
        let mut board = Board::empty();
        // P0 Rook at (1, 1), P0 Queen at (3, 1), Neutral Pawn at (1, 3)
        board.set_xy(1, 1, Piece::player(PlayerId::P0, PieceType::Rook));
        board.set_xy(3, 1, Piece::player(PlayerId::P0, PieceType::Queen));
        board.set_xy(1, 3, Piece::neutral_pawn());

        let moves = board.legal_moves_for(PlayerId::P0, PieceType::Rook);
        let targets: Vec<(u8, u8)> = moves.iter().map(|m| (m.to.x(), m.to.y())).collect();

        // Up: (1, 0) playable
        assert!(targets.contains(&(1, 0)));
        // Left: (0, 1) playable
        assert!(targets.contains(&(0, 1)));
        // Right: (2, 1) empty, blocked by friend at (3, 1)
        assert!(targets.contains(&(2, 1)));
        assert!(!targets.contains(&(3, 1)));
        assert!(!targets.contains(&(4, 1)));
        // Down: (1, 2) empty, (1, 3) capture neutral pawn, stop before (1, 4)
        assert!(targets.contains(&(1, 2)));
        assert!(targets.contains(&(1, 3)));
        assert!(!targets.contains(&(1, 4)));

        // Bishop at (1, 1) cannot enter void corner (0, 0)
        board.set_xy(1, 1, Piece::player(PlayerId::P0, PieceType::Bishop));
        let b_moves = board.legal_moves_for(PlayerId::P0, PieceType::Bishop);
        assert!(!b_moves.iter().any(|m| m.to.is_void()));
        assert!(!b_moves.iter().any(|m| m.to == sq(0, 0)));
    }

    #[test]
    fn collision_on_empty_square_destroys_both() {
        let mut board = Board::empty();
        board.set_xy(1, 7, Piece::player(PlayerId::P0, PieceType::Queen));
        board.set_xy(3, 7, Piece::player(PlayerId::P0, PieceType::Rook));
        board.set_xy(7, 1, Piece::player(PlayerId::P1, PieceType::Queen));
        board.set_xy(3, 1, Piece::player(PlayerId::P1, PieceType::Rook));

        let slot = SlotRoll {
            active_players: [PlayerId::P0, PlayerId::P1],
            piece_type: PieceType::Rook,
        };
        let mut game = GameState::from_custom(board, 7, GameConfig::default(), Some(slot));

        // Both Rooks move to empty square (3, 4)
        let outcome = game
            .step([
                (PlayerId::P0, Action::Move(Move::new(sq(3, 7), sq(3, 4)))),
                (PlayerId::P1, Action::Move(Move::new(sq(3, 1), sq(3, 4)))),
            ])
            .unwrap();

        assert!(outcome
            .events
            .iter()
            .any(|e| matches!(e, ResolutionEvent::Collision { square, .. } if *square == sq(3, 4))));
        assert!(game.board().get(sq(3, 4)).is_none());
        assert!(game.board().get(sq(3, 7)).is_none());
        assert!(game.board().get(sq(3, 1)).is_none());
        assert_eq!(game.turns_without_capture(), 0);
    }

    #[test]
    fn collision_on_occupied_square_destroys_movers_and_spares_occupant() {
        let mut board = Board::empty();
        board.set_xy(1, 7, Piece::player(PlayerId::P0, PieceType::Queen));
        board.set_xy(3, 7, Piece::player(PlayerId::P0, PieceType::Rook));
        board.set_xy(7, 1, Piece::player(PlayerId::P1, PieceType::Queen));
        board.set_xy(3, 1, Piece::player(PlayerId::P1, PieceType::Rook));
        // Stationary neutral pawn at (3, 4)
        board.set_xy(3, 4, Piece::neutral_pawn());

        let slot = SlotRoll {
            active_players: [PlayerId::P0, PlayerId::P1],
            piece_type: PieceType::Rook,
        };
        let mut game = GameState::from_custom(board, 7, GameConfig::default(), Some(slot));

        let outcome = game
            .step([
                (PlayerId::P0, Action::Move(Move::new(sq(3, 7), sq(3, 4)))),
                (PlayerId::P1, Action::Move(Move::new(sq(3, 1), sq(3, 4)))),
            ])
            .unwrap();

        assert!(outcome
            .events
            .iter()
            .any(|e| matches!(e, ResolutionEvent::Collision { square, .. } if *square == sq(3, 4))));
        // Both colliding Rooks are gone, stationary Pawn survives!
        assert!(game.board().get(sq(3, 7)).is_none());
        assert!(game.board().get(sq(3, 1)).is_none());
        assert_eq!(game.board().get(sq(3, 4)), Some(Piece::neutral_pawn()));
    }

    #[test]
    fn duel_direct_swap_destroys_both() {
        let mut board = Board::empty();
        board.set_xy(1, 7, Piece::player(PlayerId::P0, PieceType::Queen));
        board.set_xy(2, 4, Piece::player(PlayerId::P0, PieceType::Rook));
        board.set_xy(7, 1, Piece::player(PlayerId::P1, PieceType::Queen));
        board.set_xy(5, 4, Piece::player(PlayerId::P1, PieceType::Rook));

        let slot = SlotRoll {
            active_players: [PlayerId::P0, PlayerId::P1],
            piece_type: PieceType::Rook,
        };
        let mut game = GameState::from_custom(board, 11, GameConfig::default(), Some(slot));

        let outcome = game
            .step([
                (PlayerId::P0, Action::Move(Move::new(sq(2, 4), sq(5, 4)))),
                (PlayerId::P1, Action::Move(Move::new(sq(5, 4), sq(2, 4)))),
            ])
            .unwrap();

        assert!(outcome
            .events
            .iter()
            .any(|e| matches!(e, ResolutionEvent::Duel { .. })));
        assert!(game.board().get(sq(2, 4)).is_none());
        assert!(game.board().get(sq(5, 4)).is_none());
        assert_eq!(game.turns_without_capture(), 0);
    }

    #[test]
    fn chain_move_escape_does_not_capture() {
        let mut board = Board::empty();
        board.set_xy(1, 7, Piece::player(PlayerId::P0, PieceType::Queen));
        board.set_xy(2, 4, Piece::player(PlayerId::P0, PieceType::Rook)); // A
        board.set_xy(7, 1, Piece::player(PlayerId::P1, PieceType::Queen));
        board.set_xy(5, 4, Piece::player(PlayerId::P1, PieceType::Rook)); // B

        let slot = SlotRoll {
            active_players: [PlayerId::P0, PlayerId::P1],
            piece_type: PieceType::Rook,
        };
        let mut game = GameState::from_custom(board, 19, GameConfig::default(), Some(slot));

        // A: (2,4) -> (5,4) (B's square), B: (5,4) -> (5,2) (escapes!)
        let outcome = game
            .step([
                (PlayerId::P0, Action::Move(Move::new(sq(2, 4), sq(5, 4)))),
                (PlayerId::P1, Action::Move(Move::new(sq(5, 4), sq(5, 2)))),
            ])
            .unwrap();

        assert!(outcome.events.is_empty());
        assert!(game.board().get(sq(2, 4)).is_none());
        assert_eq!(
            game.board().get(sq(5, 4)),
            Some(Piece::player(PlayerId::P0, PieceType::Rook))
        );
        assert_eq!(
            game.board().get(sq(5, 2)),
            Some(Piece::player(PlayerId::P1, PieceType::Rook))
        );
        assert_eq!(game.turns_without_capture(), 1);
    }

    #[test]
    fn simultaneous_double_elimination_is_draw_and_clears_pieces() {
        let mut board = Board::empty();
        // Only 2 alive players, each with 1 Queen and 1 Rook
        board.set_xy(2, 4, Piece::player(PlayerId::P0, PieceType::Queen));
        board.set_xy(1, 7, Piece::player(PlayerId::P0, PieceType::Rook));
        board.set_xy(5, 4, Piece::player(PlayerId::P1, PieceType::Queen));
        board.set_xy(6, 0, Piece::player(PlayerId::P1, PieceType::Rook));

        let slot = SlotRoll {
            active_players: [PlayerId::P0, PlayerId::P1],
            piece_type: PieceType::Queen,
        };
        let mut game = GameState::from_custom(board, 23, GameConfig::default(), Some(slot));

        // Queens swap -> Duel -> Both eliminated simultaneously -> Draw
        let outcome = game
            .step([
                (PlayerId::P0, Action::Move(Move::new(sq(2, 4), sq(5, 4)))),
                (PlayerId::P1, Action::Move(Move::new(sq(5, 4), sq(2, 4)))),
            ])
            .unwrap();

        assert_eq!(
            outcome.result,
            Some(GameResult::Draw(DrawReason::SimultaneousElimination))
        );
        assert_eq!(outcome.eliminated, vec![PlayerId::P0, PlayerId::P1]);
        // Remaining Rooks of eliminated players must be removed from the board
        assert_eq!(game.board().count_pieces(PlayerId::P0), 0);
        assert_eq!(game.board().count_pieces(PlayerId::P1), 0);
        // Both players tied for 1st (0-indexed rank 0)
        let ranks = game.placement_ranks();
        assert_eq!(ranks[0], 0);
        assert_eq!(ranks[1], 0);
    }

    #[test]
    fn elimination_clears_all_remaining_pieces_and_declares_winner() {
        let mut union_cfg = GameConfig::default();
        union_cfg.piece_roll_rule = PieceRollRule::Union;
        let slot2 = SlotRoll {
            active_players: [PlayerId::P0, PlayerId::P1],
            piece_type: PieceType::Rook,
        };
        let mut board2 = Board::empty();
        board2.set_xy(1, 7, Piece::player(PlayerId::P0, PieceType::Queen));
        board2.set_xy(2, 4, Piece::player(PlayerId::P0, PieceType::Rook));
        board2.set_xy(5, 4, Piece::player(PlayerId::P1, PieceType::Queen));
        board2.set_xy(6, 0, Piece::player(PlayerId::P1, PieceType::Bishop));

        let mut g2 = GameState::from_custom(board2, 31, union_cfg, Some(slot2));
        // P1 has no Rooks, so P1 must Pass; P0 Rook captures P1's last Queen at (5,4)
        assert_eq!(g2.legal_actions_world(PlayerId::P1), vec![PASS_ACTION]);

        let outcome = g2
            .step([
                (PlayerId::P0, Action::Move(Move::new(sq(2, 4), sq(5, 4)))),
                (PlayerId::P1, Action::Pass),
            ])
            .unwrap();

        assert_eq!(outcome.result, Some(GameResult::Winner(PlayerId::P0)));
        assert_eq!(outcome.eliminated, vec![PlayerId::P1]);
        assert_eq!(g2.board().count_pieces(PlayerId::P1), 0);
        assert!(g2.board().get(sq(6, 0)).is_none());
        assert_eq!(g2.rankings()[0], PlayerId::P0);
        assert_eq!(g2.rankings()[1], PlayerId::P1);
    }

    #[test]
    fn turn_cap_and_no_capture_draw_rules_work() {
        let mut board = Board::empty();
        board.set_xy(2, 7, Piece::player(PlayerId::P0, PieceType::Queen));
        board.set_xy(5, 0, Piece::player(PlayerId::P1, PieceType::Queen));

        let cfg = GameConfig {
            piece_roll_rule: PieceRollRule::Intersection,
            max_turns: Some(10),
            no_capture_draw_turns: Some(2),
            enable_communication: false,
        };
        let mut game = GameState::from_custom(board, 99, cfg, None);

        // Two non-capturing turns trigger NoCaptureLimit
        game.step([
            (PlayerId::P0, Action::Move(Move::new(sq(2, 7), sq(2, 6)))),
            (PlayerId::P1, Action::Move(Move::new(sq(5, 0), sq(5, 1)))),
        ])
        .unwrap();
        assert!(!game.is_over());

        let outcome = game
            .step([
                (PlayerId::P0, Action::Move(Move::new(sq(2, 6), sq(2, 7)))),
                (PlayerId::P1, Action::Move(Move::new(sq(5, 1), sq(5, 0)))),
            ])
            .unwrap();
        assert_eq!(
            outcome.result,
            Some(GameResult::Draw(DrawReason::NoCaptureLimit))
        );
    }

    #[test]
    fn canonical_rotation_is_bijective_and_symmetric() {
        for p in PlayerId::ALL {
            for idx in 0..64u8 {
                let s = Square(idx);
                let canon = s.to_canonical(p);
                assert_eq!(canon.from_canonical(p), s);
                assert_eq!(s.is_void(), canon.is_void());
            }
        }

        // At initial state, all 4 players have identical piece planes (channels 0..=13) in canonical frame!
        let state = GameState::new(1234, GameConfig::default());
        let obs0 = state.observe_canonical(PlayerId::P0);
        for p in [PlayerId::P1, PlayerId::P2, PlayerId::P3] {
            let obsp = state.observe_canonical(p);
            // Channels 0..=13 (14 * 64 floats) must be bit-identical across all 4 players!
            assert_eq!(&obs0[..14 * 64], &obsp[..14 * 64]);
        }
    }

    #[test]
    fn replay_jsonl_roundtrip_and_determinism() {
        let cfg = GameConfig::default();
        let mut g1 = GameState::new_with_replay(2026, cfg);
        let mut g2 = GameState::new_with_replay(2026, cfg);
        let mut policy_rng1 = ChaCha8Rng::seed_from_u64(777);
        let mut policy_rng2 = ChaCha8Rng::seed_from_u64(777);

        while !g1.is_over() {
            let slot1 = g1.current_slot().unwrap();
            let slot2 = g2.current_slot().unwrap();
            assert_eq!(slot1, slot2);

            let pick = |g: &GameState, p: PlayerId, rng: &mut ChaCha8Rng| -> Action {
                let acts = g.legal_actions_canonical(p);
                let idx = acts[rng.gen_range(0..acts.len())];
                Action::decode(idx).unwrap()
            };

            let a1 = [
                (slot1.active_players[0], pick(&g1, slot1.active_players[0], &mut policy_rng1)),
                (slot1.active_players[1], pick(&g1, slot1.active_players[1], &mut policy_rng1)),
            ];
            let a2 = [
                (slot2.active_players[0], pick(&g2, slot2.active_players[0], &mut policy_rng2)),
                (slot2.active_players[1], pick(&g2, slot2.active_players[1], &mut policy_rng2)),
            ];

            let o1 = g1.step_canonical(a1).unwrap();
            let o2 = g2.step_canonical(a2).unwrap();
            assert_eq!(o1.state_hash, o2.state_hash);
        }

        let jsonl1 = g1.replay().unwrap().to_jsonl().unwrap();
        let jsonl2 = g2.replay().unwrap().to_jsonl().unwrap();
        assert_eq!(jsonl1, jsonl2);

        let parsed = ReplayLog::from_jsonl(&jsonl1).unwrap();
        assert_eq!(&parsed, g1.replay().unwrap());
    }

    proptest! {
        #[test]
        fn prop_identical_seed_and_actions_produce_identical_hashes_and_replays(seed in any::<u64>()) {
            let cfg = GameConfig::default();
            let mut g1 = GameState::new_with_replay(seed, cfg);
            let mut g2 = GameState::new_with_replay(seed, cfg);
            let mut r1 = ChaCha8Rng::seed_from_u64(seed.wrapping_add(1));
            let mut r2 = ChaCha8Rng::seed_from_u64(seed.wrapping_add(1));

            let mut steps = 0;
            while !g1.is_over() && steps < 250 {
                let s1 = g1.current_slot().unwrap();
                let s2 = g2.current_slot().unwrap();
                prop_assert_eq!(s1, s2);

                // In Intersection mode, both active players must own >= 1 piece of the rolled type
                for p in s1.active_players {
                    let owned = g1.board().owned_movable_mask(p);
                    prop_assert_ne!(owned & (1 << s1.piece_type.as_u8()), 0);
                }

                let pick = |g: &GameState, p: PlayerId, rng: &mut ChaCha8Rng| {
                    let acts = g.legal_actions_canonical(p);
                    let mask = g.action_mask_canonical(p);
                    let mask_count = mask.iter().filter(|&&b| b).count();
                    assert_eq!(acts.len(), mask_count);
                    let chosen = acts[rng.gen_range(0..acts.len())];
                    assert!(mask[chosen as usize]);
                    Action::decode(chosen).unwrap()
                };

                let m1 = [
                    (s1.active_players[0], pick(&g1, s1.active_players[0], &mut r1)),
                    (s1.active_players[1], pick(&g1, s1.active_players[1], &mut r1)),
                ];
                let m2 = [
                    (s2.active_players[0], pick(&g2, s2.active_players[0], &mut r2)),
                    (s2.active_players[1], pick(&g2, s2.active_players[1], &mut r2)),
                ];

                let o1 = g1.step_canonical(m1).unwrap();
                let o2 = g2.step_canonical(m2).unwrap();
                prop_assert_eq!(o1.state_hash, o2.state_hash);
                steps += 1;
            }

            prop_assert!(g1.is_over());
            prop_assert_eq!(g1.state_hash(), g2.state_hash());
            prop_assert_eq!(g1.rankings(), g2.rankings());
            prop_assert_eq!(
                g1.replay().unwrap().to_jsonl().unwrap(),
                g2.replay().unwrap().to_jsonl().unwrap()
            );
        }
    }
}

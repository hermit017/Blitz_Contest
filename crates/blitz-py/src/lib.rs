use blitz_core::{
    canonical_action_to_world, world_action_to_canonical, Action, DrawReason, GameConfig,
    GameError, GameResult, GameState, Owner, PieceRollRule, PlayerId, ResolutionEvent, TurnOutcome,
    ACTION_SPACE_SIZE, BOARD_SIZE, NUM_PLAYERS, NUM_SQUARES, OBS_CHANNELS, OBS_SIZE, PASS_ACTION,
};
use numpy::ndarray::{Array1, Array3, Array4, Array5};
use numpy::{IntoPyArray, PyArray1, PyArray3, PyArray4, PyArray5};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;

fn parse_player_id(player_id: u8) -> PyResult<PlayerId> {
    PlayerId::new(player_id)
        .ok_or_else(|| PyValueError::new_err(format!("invalid player_id: {} (expected 0..=3)", player_id)))
}

fn parse_piece_roll_rule(rule: &str) -> PyResult<PieceRollRule> {
    match rule.to_ascii_lowercase().as_str() {
        "intersection" => Ok(PieceRollRule::Intersection),
        "union" => Ok(PieceRollRule::Union),
        other => Err(PyValueError::new_err(format!(
            "invalid piece_roll_rule '{}'; expected 'intersection' or 'union'",
            other
        ))),
    }
}

fn draw_reason_str(reason: DrawReason) -> &'static str {
    match reason {
        DrawReason::SimultaneousElimination => "simultaneous_elimination",
        DrawReason::TurnCap => "turn_cap",
        DrawReason::NoCaptureLimit => "no_capture_limit",
    }
}

fn game_err_to_py(err: GameError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn parse_moves_map(
    state: &GameState,
    moves: &HashMap<u8, u16>,
    canonical: bool,
) -> PyResult<[(PlayerId, Action); 2]> {
    let slot = state.current_slot().ok_or_else(|| {
        PyValueError::new_err(format!(
            "game is already over: {:?}",
            state.result()
        ))
    })?;

    let p0 = slot.active_players[0];
    let p1 = slot.active_players[1];

    // Ensure no invalid player IDs were supplied
    for &pid in moves.keys() {
        parse_player_id(pid)?;
    }

    let a0_idx = *moves.get(&p0.0).ok_or_else(|| {
        PyValueError::new_err(format!("missing action for active player {}", p0.0))
    })?;
    let a1_idx = *moves.get(&p1.0).ok_or_else(|| {
        PyValueError::new_err(format!("missing action for active player {}", p1.0))
    })?;

    let mut a0 = Action::decode(a0_idx)
        .ok_or_else(|| PyValueError::new_err(format!("invalid action index: {}", a0_idx)))?;
    let mut a1 = Action::decode(a1_idx)
        .ok_or_else(|| PyValueError::new_err(format!("invalid action index: {}", a1_idx)))?;

    if canonical {
        a0 = a0.from_canonical(p0);
        a1 = a1.from_canonical(p1);
    }

    Ok([(p0, a0), (p1, a1)])
}

/// Structured result of a single resolved turn.
#[pyclass(name = "TurnResult")]
#[derive(Debug, Clone)]
pub struct PyTurnResult {
    #[pyo3(get)]
    pub turn: u32,
    #[pyo3(get)]
    pub active_players: (u8, u8),
    #[pyo3(get)]
    pub active_piece_type: u8,
    #[pyo3(get)]
    pub eliminated: Vec<u8>,
    #[pyo3(get)]
    pub done: bool,
    #[pyo3(get)]
    pub winner: Option<u8>,
    #[pyo3(get)]
    pub draw_reason: Option<String>,
    #[pyo3(get)]
    pub state_hash: u64,
    events_raw: Vec<ResolutionEvent>,
}

impl From<TurnOutcome> for PyTurnResult {
    fn from(outcome: TurnOutcome) -> Self {
        let (done, winner, draw_reason) = match outcome.result {
            None => (false, None, None),
            Some(GameResult::Winner(p)) => (true, Some(p.0), None),
            Some(GameResult::Draw(reason)) => (true, None, Some(draw_reason_str(reason).to_string())),
        };
        Self {
            turn: outcome.turn,
            active_players: (
                outcome.slot.active_players[0].0,
                outcome.slot.active_players[1].0,
            ),
            active_piece_type: outcome.slot.piece_type.as_u8(),
            eliminated: outcome.eliminated.into_iter().map(|p| p.0).collect(),
            done,
            winner,
            draw_reason,
            state_hash: outcome.state_hash,
            events_raw: outcome.events,
        }
    }
}

#[pymethods]
impl PyTurnResult {
    /// Resolution events emitted during this turn as Python dictionaries.
    #[getter]
    fn events<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for ev in &self.events_raw {
            let d = PyDict::new(py);
            match *ev {
                ResolutionEvent::Collision {
                    square,
                    players,
                    piece_type,
                } => {
                    d.set_item("type", "collision")?;
                    d.set_item("square", square.0)?;
                    d.set_item("players", (players[0].0, players[1].0))?;
                    d.set_item("piece_type", piece_type.as_u8())?;
                }
                ResolutionEvent::Duel {
                    squares,
                    players,
                    piece_type,
                } => {
                    d.set_item("type", "duel")?;
                    d.set_item("squares", (squares[0].0, squares[1].0))?;
                    d.set_item("players", (players[0].0, players[1].0))?;
                    d.set_item("piece_type", piece_type.as_u8())?;
                }
                ResolutionEvent::Capture {
                    attacker,
                    attacker_type,
                    victim_owner,
                    victim_type,
                    square,
                } => {
                    d.set_item("type", "capture")?;
                    d.set_item("attacker", attacker.0)?;
                    d.set_item("attacker_type", attacker_type.as_u8())?;
                    let owner_int: i8 = match victim_owner {
                        Owner::Neutral => -1,
                        Owner::Player(p) => p.0 as i8,
                    };
                    d.set_item("victim_owner", owner_int)?;
                    d.set_item("victim_type", victim_type.as_u8())?;
                    d.set_item("square", square.0)?;
                }
                ResolutionEvent::Elimination { player } => {
                    d.set_item("type", "elimination")?;
                    d.set_item("player", player.0)?;
                }
            }
            list.append(d)?;
        }
        Ok(list)
    }

    fn __repr__(&self) -> String {
        format!(
            "TurnResult(turn={}, active_players={:?}, piece_type={}, done={}, winner={:?}, draw_reason={:?})",
            self.turn,
            self.active_players,
            self.active_piece_type,
            self.done,
            self.winner,
            self.draw_reason
        )
    }
}

/// Single headless deterministic Blitz Contest game environment.
#[pyclass(name = "BlitzGame")]
pub struct PyBlitzGame {
    state: GameState,
    canonical: bool,
}

#[pymethods]
impl PyBlitzGame {
    #[new]
    #[pyo3(signature = (
        seed = 0,
        piece_roll_rule = "intersection",
        max_turns = Some(200),
        no_capture_draw_turns = Some(50),
        enable_communication = false,
        canonical = true,
        record_replay = false
    ))]
    fn new(
        seed: u64,
        piece_roll_rule: &str,
        max_turns: Option<u32>,
        no_capture_draw_turns: Option<u32>,
        enable_communication: bool,
        canonical: bool,
        record_replay: bool,
    ) -> PyResult<Self> {
        let cfg = GameConfig {
            piece_roll_rule: parse_piece_roll_rule(piece_roll_rule)?,
            max_turns,
            no_capture_draw_turns,
            enable_communication,
        };
        let state = if record_replay {
            GameState::new_with_replay(seed, cfg)
        } else {
            GameState::new(seed, cfg)
        };
        Ok(Self { state, canonical })
    }

    /// Reset the game to initial layout using `seed`.
    fn reset(&mut self, seed: u64) {
        self.state.reset(seed);
    }

    /// Currently rolled pair of active players `(p0, p1)`, or `None` if game over.
    fn active_players(&self) -> Option<(u8, u8)> {
        self.state
            .current_slot()
            .map(|s| (s.active_players[0].0, s.active_players[1].0))
    }

    /// Currently rolled piece type (`0=Rook, 1=Bishop, 2=Queen`), or `None` if game over.
    fn active_piece_type(&self) -> Option<u8> {
        self.state.current_slot().map(|s| s.piece_type.as_u8())
    }

    /// Legal flat action indices for `player_id` (in canonical coordinates if `canonical=True`, else world).
    fn legal_actions(&self, player_id: u8) -> PyResult<Vec<u16>> {
        let p = parse_player_id(player_id)?;
        if self.canonical {
            Ok(self.state.legal_actions_canonical(p))
        } else {
            Ok(self.state.legal_actions_world(p))
        }
    }

    /// Boolean legal action mask of shape `(4097,)` for `player_id`.
    fn action_mask<'py>(
        &self,
        py: Python<'py>,
        player_id: u8,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let p = parse_player_id(player_id)?;
        let mask = if self.canonical {
            self.state.action_mask_canonical(p)
        } else {
            self.state.action_mask_world(p)
        };
        Ok(Array1::from_vec(mask.to_vec()).into_pyarray(py))
    }

    /// Canonical player-centric observation tensor of shape `(23, 8, 8)` (`float32`).
    fn observe<'py>(
        &self,
        py: Python<'py>,
        player_id: u8,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let p = parse_player_id(player_id)?;
        let flat = self.state.observe_canonical(p);
        let arr = Array3::from_shape_vec((OBS_CHANNELS, BOARD_SIZE, BOARD_SIZE), flat.to_vec())
            .expect("OBS_SIZE matches (23, 8, 8)");
        Ok(arr.into_pyarray(py))
    }

    /// Execute one simultaneous turn given `{player_id: action_index}` for both active players.
    fn step(&mut self, moves: HashMap<u8, u16>) -> PyResult<PyTurnResult> {
        let world_actions = parse_moves_map(&self.state, &moves, self.canonical)?;
        let outcome = self.state.step(world_actions).map_err(game_err_to_py)?;
        Ok(PyTurnResult::from(outcome))
    }

    /// Finish order from 1st place to 4th place (`list[int]`).
    fn rankings(&self) -> Vec<u8> {
        self.state.rankings().into_iter().map(|p| p.0).collect()
    }

    /// 0-indexed placement ranks `[rank_p0, rank_p1, rank_p2, rank_p3]` preserving simultaneous ties.
    fn placement_ranks(&self) -> Vec<u8> {
        self.state.placement_ranks().to_vec()
    }

    /// Currently alive player IDs.
    fn alive_players(&self) -> Vec<u8> {
        PlayerId::ALL
            .into_iter()
            .filter(|&p| self.state.is_alive(p))
            .map(|p| p.0)
            .collect()
    }

    fn is_over(&self) -> bool {
        self.state.is_over()
    }

    fn turn_count(&self) -> u32 {
        self.state.turn_count()
    }

    fn turns_without_capture(&self) -> u32 {
        self.state.turns_without_capture()
    }

    fn state_hash(&self) -> u64 {
        self.state.state_hash()
    }

    fn winner(&self) -> Option<u8> {
        match self.state.result() {
            Some(GameResult::Winner(p)) => Some(p.0),
            _ => None,
        }
    }

    fn draw_reason(&self) -> Option<String> {
        match self.state.result() {
            Some(GameResult::Draw(r)) => Some(draw_reason_str(r).to_string()),
            _ => None,
        }
    }

    #[getter]
    fn canonical(&self) -> bool {
        self.canonical
    }

    /// Return the 64 board squares in world row-major order as `(owner_id, piece_type) | None`
    /// (`owner_id = -1` for neutral pawns).
    fn board_cells(&self) -> Vec<Option<(i8, u8)>> {
        self.state
            .board()
            .cells()
            .iter()
            .map(|cell| {
                cell.map(|p| {
                    let owner = match p.owner {
                        Owner::Neutral => -1,
                        Owner::Player(pid) => pid.0 as i8,
                    };
                    (owner, p.piece_type.as_u8())
                })
            })
            .collect()
    }

    /// Serialize the recorded replay as JSONL if `record_replay=True`, else `None`.
    fn replay_jsonl(&self) -> PyResult<Option<String>> {
        match self.state.replay() {
            None => Ok(None),
            Some(log) => log
                .to_jsonl()
                .map(Some)
                .map_err(|e| PyValueError::new_err(e.to_string())),
        }
    }
}

/// Vectorized batch of `N` independent Blitz Contest environments in Rust.
#[pyclass(name = "BlitzBatchEnv")]
pub struct PyBlitzBatchEnv {
    games: Vec<GameState>,
    canonical: bool,
}

#[pymethods]
impl PyBlitzBatchEnv {
    #[new]
    #[pyo3(signature = (
        num_envs,
        seeds = None,
        piece_roll_rule = "intersection",
        max_turns = Some(200),
        no_capture_draw_turns = Some(50),
        enable_communication = false,
        canonical = true
    ))]
    fn new(
        num_envs: usize,
        seeds: Option<Vec<u64>>,
        piece_roll_rule: &str,
        max_turns: Option<u32>,
        no_capture_draw_turns: Option<u32>,
        enable_communication: bool,
        canonical: bool,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let cfg = GameConfig {
            piece_roll_rule: parse_piece_roll_rule(piece_roll_rule)?,
            max_turns,
            no_capture_draw_turns,
            enable_communication,
        };
        let seed_vec = match seeds {
            Some(s) => {
                if s.len() != num_envs {
                    return Err(PyValueError::new_err(format!(
                        "seeds length ({}) must equal num_envs ({})",
                        s.len(),
                        num_envs
                    )));
                }
                s
            }
            None => (0..num_envs as u64).collect(),
        };
        let games = seed_vec
            .into_iter()
            .map(|seed| GameState::new(seed, cfg))
            .collect();
        Ok(Self { games, canonical })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.games.len()
    }

    fn reset(&mut self, seeds: Vec<u64>) -> PyResult<()> {
        if seeds.len() != self.games.len() {
            return Err(PyValueError::new_err(format!(
                "seeds length ({}) must equal num_envs ({})",
                seeds.len(),
                self.games.len()
            )));
        }
        for (game, seed) in self.games.iter_mut().zip(seeds) {
            game.reset(seed);
        }
        Ok(())
    }

    fn reset_at(&mut self, index: usize, seed: u64) -> PyResult<()> {
        let game = self.games.get_mut(index).ok_or_else(|| {
            PyValueError::new_err(format!("env index {} out of range", index))
        })?;
        game.reset(seed);
        Ok(())
    }

    fn active_players(&self) -> Vec<Option<(u8, u8)>> {
        self.games
            .iter()
            .map(|g| {
                g.current_slot()
                    .map(|s| (s.active_players[0].0, s.active_players[1].0))
            })
            .collect()
    }

    fn active_piece_types(&self) -> Vec<Option<u8>> {
        self.games
            .iter()
            .map(|g| g.current_slot().map(|s| s.piece_type.as_u8()))
            .collect()
    }

    fn legal_actions(&self, env_index: usize, player_id: u8) -> PyResult<Vec<u16>> {
        let game = self.games.get(env_index).ok_or_else(|| {
            PyValueError::new_err(format!("env index {} out of range", env_index))
        })?;
        let p = parse_player_id(player_id)?;
        if self.canonical {
            Ok(game.legal_actions_canonical(p))
        } else {
            Ok(game.legal_actions_world(p))
        }
    }

    /// Canonical observations for all environments and all 4 players: shape `(N, 4, 23, 8, 8)`.
    fn observe_all<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray5<f32>> {
        let n = self.games.len();
        let mut buf = Vec::with_capacity(n * NUM_PLAYERS * OBS_SIZE);
        for game in &self.games {
            for p in PlayerId::ALL {
                buf.extend_from_slice(&game.observe_canonical(p));
            }
        }
        let arr = Array5::from_shape_vec((n, NUM_PLAYERS, OBS_CHANNELS, BOARD_SIZE, BOARD_SIZE), buf)
            .expect("shape matches");
        arr.into_pyarray(py)
    }

    /// Canonical observations for one player across all environments: shape `(N, 23, 8, 8)`.
    fn observe_player<'py>(
        &self,
        py: Python<'py>,
        player_id: u8,
    ) -> PyResult<Bound<'py, PyArray4<f32>>> {
        let p = parse_player_id(player_id)?;
        let n = self.games.len();
        let mut buf = Vec::with_capacity(n * OBS_SIZE);
        for game in &self.games {
            buf.extend_from_slice(&game.observe_canonical(p));
        }
        let arr = Array4::from_shape_vec((n, OBS_CHANNELS, BOARD_SIZE, BOARD_SIZE), buf)
            .expect("shape matches");
        Ok(arr.into_pyarray(py))
    }

    /// Boolean action masks for all environments and all 4 players: shape `(N, 4, 4097)`.
    fn action_masks_all<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<bool>> {
        let n = self.games.len();
        let mut buf = Vec::with_capacity(n * NUM_PLAYERS * ACTION_SPACE_SIZE);
        for game in &self.games {
            for p in PlayerId::ALL {
                let mask = if self.canonical {
                    game.action_mask_canonical(p)
                } else {
                    game.action_mask_world(p)
                };
                buf.extend_from_slice(&mask);
            }
        }
        let arr = Array3::from_shape_vec((n, NUM_PLAYERS, ACTION_SPACE_SIZE), buf)
            .expect("shape matches");
        arr.into_pyarray(py)
    }

    /// Step all environments simultaneously. Entries with `None` are skipped (e.g. already-finished envs).
    fn step(
        &mut self,
        moves_list: Vec<Option<HashMap<u8, u16>>>,
    ) -> PyResult<Vec<Option<PyTurnResult>>> {
        if moves_list.len() != self.games.len() {
            return Err(PyValueError::new_err(format!(
                "moves_list length ({}) must equal num_envs ({})",
                moves_list.len(),
                self.games.len()
            )));
        }

        // Validate all moves upfront before mutating any environment
        let mut parsed: Vec<Option<[(PlayerId, Action); 2]>> = Vec::with_capacity(self.games.len());
        for (game, maybe_moves) in self.games.iter().zip(moves_list.iter()) {
            match maybe_moves {
                None => parsed.push(None),
                Some(m) => {
                    let actions = parse_moves_map(game, m, self.canonical)?;
                    parsed.push(Some(actions));
                }
            }
        }

        let mut results = Vec::with_capacity(self.games.len());
        for (game, maybe_actions) in self.games.iter_mut().zip(parsed) {
            match maybe_actions {
                None => results.push(None),
                Some(actions) => {
                    let outcome = game.step(actions).map_err(game_err_to_py)?;
                    results.push(Some(PyTurnResult::from(outcome)));
                }
            }
        }
        Ok(results)
    }

    fn is_over(&self) -> Vec<bool> {
        self.games.iter().map(|g| g.is_over()).collect()
    }

    fn rankings(&self) -> Vec<Vec<u8>> {
        self.games
            .iter()
            .map(|g| g.rankings().into_iter().map(|p| p.0).collect())
            .collect()
    }

    fn state_hashes(&self) -> Vec<u64> {
        self.games.iter().map(|g| g.state_hash()).collect()
    }
}

#[pyfunction]
fn py_canonical_action_to_world(player_id: u8, action_idx: u16) -> PyResult<u16> {
    let p = parse_player_id(player_id)?;
    canonical_action_to_world(p, action_idx)
        .ok_or_else(|| PyValueError::new_err(format!("invalid action index: {}", action_idx)))
}

#[pyfunction]
fn py_world_action_to_canonical(player_id: u8, action_idx: u16) -> PyResult<u16> {
    let p = parse_player_id(player_id)?;
    world_action_to_canonical(p, action_idx)
        .ok_or_else(|| PyValueError::new_err(format!("invalid action index: {}", action_idx)))
}

#[pyfunction]
fn encode_action(from_sq: u8, to_sq: u8) -> PyResult<u16> {
    if (from_sq as usize) >= NUM_SQUARES || (to_sq as usize) >= NUM_SQUARES {
        return Err(PyValueError::new_err("square index must be in 0..64"));
    }
    Ok((from_sq as u16) * 64 + (to_sq as u16))
}

#[pyfunction]
fn decode_action(action_idx: u16) -> PyResult<Option<(u8, u8)>> {
    match Action::decode(action_idx) {
        Some(Action::Pass) => Ok(None),
        Some(Action::Move(m)) => Ok(Some((m.from.0, m.to.0))),
        None => Err(PyValueError::new_err(format!(
            "invalid action index: {}",
            action_idx
        ))),
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBlitzGame>()?;
    m.add_class::<PyBlitzBatchEnv>()?;
    m.add_class::<PyTurnResult>()?;
    m.add_function(wrap_pyfunction!(py_canonical_action_to_world, m)?)?;
    m.add_function(wrap_pyfunction!(py_world_action_to_canonical, m)?)?;
    m.add_function(wrap_pyfunction!(encode_action, m)?)?;
    m.add_function(wrap_pyfunction!(decode_action, m)?)?;
    m.add("ACTION_SPACE_SIZE", ACTION_SPACE_SIZE)?;
    m.add("PASS_ACTION", PASS_ACTION)?;
    m.add("OBS_CHANNELS", OBS_CHANNELS)?;
    m.add("BOARD_SIZE", BOARD_SIZE)?;
    m.add("NUM_PLAYERS", NUM_PLAYERS)?;
    Ok(())
}

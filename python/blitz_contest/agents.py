"""Baseline agents, extensible Agent protocol, and action-scoring hooks for Blitz Contest."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import random
from typing import Callable, Protocol, Sequence

from blitz_contest._core import (
    BOARD_SIZE,
    PASS_ACTION,
    BlitzGame,
    decode_action,
    py_canonical_action_to_world as canonical_action_to_world,
)

ROOK = 0
BISHOP = 1
QUEEN = 2
PAWN = 3

PIECE_NAMES: dict[int, str] = {
    ROOK: "Rook",
    BISHOP: "Bishop",
    QUEEN: "Queen",
    PAWN: "Pawn",
}

PLAYER_NAMES: dict[int, str] = {
    0: "P1",
    1: "P2",
    2: "P3",
    3: "P4",
}

VOID_SQUARES: frozenset[int] = frozenset({0, 7, 56, 63})

_ORTHOGONAL_DIRS: tuple[tuple[int, int], ...] = ((0, 1), (0, -1), (1, 0), (-1, 0))
_DIAGONAL_DIRS: tuple[tuple[int, int], ...] = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_QUEEN_DIRS: tuple[tuple[int, int], ...] = _ORTHOGONAL_DIRS + _DIAGONAL_DIRS


@dataclass(frozen=True)
class ActionScore:
    """Scored legal action returned by an agent for live inspection & overlays."""

    action: int
    world_action: int
    from_sq: int | None
    to_sq: int | None
    score: float
    components: dict[str, float] = field(default_factory=dict)


class Agent(Protocol):
    """Protocol implemented by all Blitz Contest agents (baselines, GA, RL)."""

    name: str

    def reset(self, seed: int | None = None) -> None:
        """Reset internal RNG/episode state for a new match."""
        ...

    def select_action(self, game: BlitzGame, player_id: int) -> int:
        """Select one legal action index in ``game``'s coordinate frame."""
        ...

    def score_actions(self, game: BlitzGame, player_id: int) -> list[ActionScore]:
        """Score all legal actions (sorted best-first) for board inspection overlays."""
        ...

    def parameters(self) -> dict[str, float]:
        """Return numeric parameters/weights for metrics logging (empty if non-parametric)."""
        ...


def is_playable_xy(x: int, y: int) -> bool:
    if x < 0 or x >= BOARD_SIZE or y < 0 or y >= BOARD_SIZE:
        return False
    return (y * BOARD_SIZE + x) not in VOID_SQUARES


def compute_threatened_squares(
    cells: Sequence[tuple[int, int] | None],
    player_id: int,
) -> set[int]:
    """Return world square indices currently threatened by any enemy piece.

    Directly mirrors ``isSquareThreatened`` / ``getValidMoves`` in ``web/script.js``:
    neutral pawns (owner == -1) and friendly pieces (owner == player_id) are skipped;
    each enemy Rook, Bishop, or Queen casts rays until blocked by out-of-bounds, a void
    corner, or any piece (including enemy pieces of other players or friendly pieces of
    ``player_id``, which stop the ray after marking that square as threatened).
    """
    threatened: set[int] = set()

    for sq, cell in enumerate(cells):
        if cell is None:
            continue
        owner, piece_type = cell
        if owner < 0 or owner == player_id:
            continue

        if piece_type == ROOK:
            dirs = _ORTHOGONAL_DIRS
        elif piece_type == BISHOP:
            dirs = _DIAGONAL_DIRS
        elif piece_type == QUEEN:
            dirs = _QUEEN_DIRS
        else:
            continue

        sx = sq & 7
        sy = sq >> 3

        for dx, dy in dirs:
            x = sx + dx
            y = sy + dy
            while is_playable_xy(x, y):
                target_sq = y * BOARD_SIZE + x
                occupant = cells[target_sq]
                if occupant is None:
                    threatened.add(target_sq)
                else:
                    if occupant[0] != owner:
                        threatened.add(target_sq)
                    break
                x += dx
                y += dy

    return threatened


class RandomAgent:
    """Seeded uniform-random baseline agent."""

    def __init__(self, seed: int = 0, name: str = "random") -> None:
        self.name = name
        self._seed = int(seed)
        self._rng = random.Random(self._seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._seed = int(seed)
        self._rng = random.Random(self._seed)

    def select_action(self, game: BlitzGame, player_id: int) -> int:
        legal = game.legal_actions(player_id)
        if not legal:
            return PASS_ACTION
        return self._rng.choice(legal)

    def score_actions(self, game: BlitzGame, player_id: int) -> list[ActionScore]:
        legal = game.legal_actions(player_id)
        if not legal:
            return [ActionScore(PASS_ACTION, PASS_ACTION, None, None, 1.0, {"uniform_prob": 1.0})]
        prob = 1.0 / len(legal)
        canonical = game.canonical
        scored: list[ActionScore] = []
        for act in legal:
            world_act = canonical_action_to_world(player_id, act) if canonical else act
            decoded = decode_action(world_act)
            from_sq, to_sq = decoded if decoded is not None else (None, None)
            scored.append(
                ActionScore(
                    action=act,
                    world_action=world_act,
                    from_sq=from_sq,
                    to_sq=to_sq,
                    score=prob,
                    components={"uniform_prob": prob},
                )
            )
        return scored

    def parameters(self) -> dict[str, float]:
        return {}


@dataclass(frozen=True)
class HeuristicWeights:
    """Parameterized 6-feature heuristic weights (defaults match ``web/script.js``)."""

    queen_value: float = 50.0
    rook_value: float = 10.0
    bishop_value: float = 10.0
    pawn_value: float = 5.0
    capture_weight: float = 10.0
    risk_weight: float = 10.0
    last_queen_penalty: float = 5000.0
    escape_bonus: float = 50.0
    center_weight: float = 0.5
    noise_scale: float = 2.0

    def piece_value(self, piece_type: int) -> float:
        if piece_type == QUEEN:
            return self.queen_value
        if piece_type == ROOK:
            return self.rook_value
        if piece_type == BISHOP:
            return self.bishop_value
        if piece_type == PAWN:
            return self.pawn_value
        return 0.0

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> HeuristicWeights:
        valid = {k: float(v) for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class HeuristicBotV0:
    """Direct deterministic Python port of the 6-feature bot in ``web/script.js``.

    Features:
    1. Capture bonus: ``piece_value(victim) * capture_weight``
    2. Risk penalty: ``-piece_value(mover) * risk_weight`` if destination is threatened
    3. Last Queen safety lock: ``-last_queen_penalty`` if moving last Queen to threatened square
    4. Danger escape bonus: ``+escape_bonus`` if moving from threatened to safe square
    5. Center bias: ``(8 - manhattan_dist_to_center) * center_weight``
    6. Seeded tie-breaking noise: ``U[0, noise_scale)``
    """

    def __init__(
        self,
        weights: HeuristicWeights | None = None,
        seed: int = 0,
        name: str = "heuristic_v0",
    ) -> None:
        self.name = name
        self.weights = weights if weights is not None else HeuristicWeights()
        self._seed = int(seed)
        self._rng = random.Random(self._seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._seed = int(seed)
        self._rng = random.Random(self._seed)

    def _score_legal_actions(
        self,
        game: BlitzGame,
        player_id: int,
        *,
        include_noise: bool,
    ) -> list[ActionScore]:
        legal = game.legal_actions(player_id)
        if not legal or (len(legal) == 1 and legal[0] == PASS_ACTION):
            return [ActionScore(PASS_ACTION, PASS_ACTION, None, None, 0.0, {"pass": 0.0})]

        cells = game.board_cells()
        canonical = game.canonical
        w = self.weights

        my_queens = sum(
            1 for cell in cells if cell is not None and cell[0] == player_id and cell[1] == QUEEN
        )
        threatened = compute_threatened_squares(cells, player_id)

        scored: list[ActionScore] = []
        for act in legal:
            world_act = canonical_action_to_world(player_id, act) if canonical else act
            decoded = decode_action(world_act)
            if decoded is None:
                scored.append(ActionScore(act, world_act, None, None, 0.0, {"pass": 0.0}))
                continue

            from_sq, to_sq = decoded
            mover_cell = cells[from_sq]
            mover_type = mover_cell[1] if mover_cell is not None else ROOK
            victim_cell = cells[to_sq]

            # 1. Capture bonus
            capture_comp = (
                w.piece_value(victim_cell[1]) * w.capture_weight if victim_cell is not None else 0.0
            )

            # 2. Risk penalty
            is_target_threatened = to_sq in threatened
            risk_comp = -w.piece_value(mover_type) * w.risk_weight if is_target_threatened else 0.0

            # 3. Last Queen safety lock
            last_queen_comp = (
                -w.last_queen_penalty
                if (mover_type == QUEEN and my_queens == 1 and is_target_threatened)
                else 0.0
            )

            # 4. Danger escape bonus
            is_currently_threatened = from_sq in threatened
            escape_comp = (
                w.escape_bonus if (is_currently_threatened and not is_target_threatened) else 0.0
            )

            # 5. Center bias (Manhattan distance to (3.5, 3.5))
            to_x = to_sq & 7
            to_y = to_sq >> 3
            dist = abs(to_x - 3.5) + abs(to_y - 3.5)
            center_comp = (8.0 - dist) * w.center_weight

            # 6. Tie-breaking noise
            noise_comp = self._rng.random() * w.noise_scale if (include_noise and w.noise_scale > 0.0) else 0.0

            total = capture_comp + risk_comp + last_queen_comp + escape_comp + center_comp + noise_comp
            components = {
                "capture": capture_comp,
                "risk": risk_comp,
                "last_queen_lock": last_queen_comp,
                "escape": escape_comp,
                "center": center_comp,
            }
            if include_noise:
                components["noise"] = noise_comp

            scored.append(
                ActionScore(
                    action=act,
                    world_action=world_act,
                    from_sq=from_sq,
                    to_sq=to_sq,
                    score=total,
                    components=components,
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored

    def score_actions(self, game: BlitzGame, player_id: int) -> list[ActionScore]:
        """Return deterministic feature-scored legal actions (best-first) without mutating RNG."""
        return self._score_legal_actions(game, player_id, include_noise=False)

    def select_action(self, game: BlitzGame, player_id: int) -> int:
        scored = self._score_legal_actions(game, player_id, include_noise=True)
        return scored[0].action if scored else PASS_ACTION

    def parameters(self) -> dict[str, float]:
        return self.weights.to_dict()


AgentFactory = Callable[[int], Agent]

AGENT_REGISTRY: dict[str, AgentFactory] = {
    "heuristic_v0": lambda seed: HeuristicBotV0(seed=seed, name="heuristic_v0"),
    "random": lambda seed: RandomAgent(seed=seed, name="random"),
    "heuristic_aggressive": lambda seed: HeuristicBotV0(
        weights=HeuristicWeights(capture_weight=16.0, risk_weight=6.0, center_weight=1.0),
        seed=seed,
        name="heuristic_aggressive",
    ),
    "heuristic_defensive": lambda seed: HeuristicBotV0(
        weights=HeuristicWeights(capture_weight=8.0, risk_weight=16.0, escape_bonus=85.0),
        seed=seed,
        name="heuristic_defensive",
    ),
}


def register_agent(name: str, factory: AgentFactory) -> None:
    """Register a custom agent factory (e.g. GA genome or trained PPO checkpoint)."""
    AGENT_REGISTRY[name] = factory


def available_agents() -> list[str]:
    """Return sorted registered agent spec names."""
    return sorted(AGENT_REGISTRY.keys())


def create_agent(spec: str, seed: int = 0) -> Agent:
    """Instantiate a registered agent by name with an explicit seed."""
    key = spec.strip()
    if key not in AGENT_REGISTRY:
        raise ValueError(
            f"Unknown agent '{spec}'. Available agents: {', '.join(available_agents())}"
        )
    return AGENT_REGISTRY[key](int(seed))

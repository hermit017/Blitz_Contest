"""Deterministic replay loading/scrubbing and streaming metrics.jsonl I/O."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from blitz_contest._core import (
    BOARD_SIZE,
    PASS_ACTION,
    BlitzGame,
    decode_action,
    encode_action,
)
from blitz_contest.agents import ActionScore

METRICS_SCHEMA_VERSION = 1

_PIECE_STR_TO_ID: dict[str, int] = {
    "Rook": 0,
    "Bishop": 1,
    "Queen": 2,
    "Pawn": 3,
}


@dataclass(frozen=True)
class TurnSnapshot:
    """Immutable snapshot of a Blitz Contest match at a given turn index (0 = initial)."""

    turn: int
    cells: tuple[tuple[int, int] | None, ...]
    next_active_players: tuple[int, int] | None
    next_piece_type: int | None
    alive_players: tuple[int, ...]
    state_hash: int
    done: bool
    winner: int | None
    draw_reason: str | None
    rankings: tuple[int, ...]
    prev_active_players: tuple[int, int] | None = None
    prev_piece_type: int | None = None
    submitted_moves: dict[int, int] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    eliminated: list[int] = field(default_factory=list)
    agent_scores: dict[int, list[ActionScore]] = field(default_factory=dict)


def snapshot_from_game(
    game: BlitzGame,
    *,
    prev_active_players: tuple[int, int] | None = None,
    prev_piece_type: int | None = None,
    submitted_moves: dict[int, int] | None = None,
    events: list[dict[str, Any]] | None = None,
    eliminated: list[int] | None = None,
    agent_scores: dict[int, list[ActionScore]] | None = None,
) -> TurnSnapshot:
    """Capture an immutable ``TurnSnapshot`` from the current ``BlitzGame`` state."""
    return TurnSnapshot(
        turn=int(game.turn_count()),
        cells=tuple(game.board_cells()),
        next_active_players=game.active_players(),
        next_piece_type=game.active_piece_type(),
        alive_players=tuple(game.alive_players()),
        state_hash=int(game.state_hash()),
        done=bool(game.is_over()),
        winner=game.winner(),
        draw_reason=game.draw_reason(),
        rankings=tuple(game.rankings()),
        prev_active_players=prev_active_players,
        prev_piece_type=prev_piece_type,
        submitted_moves=dict(submitted_moves) if submitted_moves else {},
        events=list(events) if events else [],
        eliminated=list(eliminated) if eliminated else [],
        agent_scores={k: list(v) for k, v in agent_scores.items()} if agent_scores else {},
    )


def _decode_replay_action(raw_action: Any) -> int:
    """Parse a serialized ``blitz_core::Action`` JSON value into a world action index."""
    if raw_action == "Pass":
        return PASS_ACTION
    if isinstance(raw_action, dict) and "Move" in raw_action:
        move = raw_action["Move"]
        return encode_action(int(move["from"]), int(move["to"]))
    raise ValueError(f"Unrecognized serialized replay action: {raw_action!r}")


@dataclass
class ReplaySession:
    """Loaded deterministic match with random-access per-turn snapshots."""

    seed: int
    config: dict[str, Any]
    snapshots: list[TurnSnapshot]
    agent_names: tuple[str, str, str, str] = ("P1", "P2", "P3", "P4")
    replay_jsonl_text: str = ""
    source_path: Path | None = None

    @property
    def num_turns(self) -> int:
        return max(0, len(self.snapshots) - 1)

    @property
    def final_snapshot(self) -> TurnSnapshot:
        return self.snapshots[-1]

    def snapshot_at(self, index: int) -> TurnSnapshot:
        clamped = max(0, min(index, len(self.snapshots) - 1))
        return self.snapshots[clamped]

    @classmethod
    def from_jsonl(
        cls,
        data: str,
        *,
        source_path: Path | None = None,
        agent_names: tuple[str, str, str, str] | None = None,
    ) -> ReplaySession:
        """Parse a ``blitz-core`` JSONL replay and reconstruct every turn snapshot."""
        header: dict[str, Any] | None = None
        turn_records: list[dict[str, Any]] = []
        meta_agents: tuple[str, str, str, str] | None = None

        for line_no, raw in enumerate(data.splitlines(), start=1):
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            rtype = rec.get("record_type")
            if rtype == "header":
                header = rec
                if "agent_names" in rec and len(rec["agent_names"]) == 4:
                    meta_agents = tuple(str(x) for x in rec["agent_names"])  # type: ignore[assignment]
            elif rtype == "turn":
                turn_records.append(rec)
            elif rtype == "footer":
                continue
            elif rtype == "meta":
                if "agent_names" in rec and len(rec["agent_names"]) == 4:
                    meta_agents = tuple(str(x) for x in rec["agent_names"])  # type: ignore[assignment]
            else:
                raise ValueError(f"Unknown replay record_type {rtype!r} on line {line_no}")

        if header is None:
            raise ValueError("Replay JSONL is missing required header record")

        seed = int(header["seed"])
        cfg = dict(header.get("config", {}))
        game = BlitzGame(
            seed=seed,
            piece_roll_rule=str(cfg.get("piece_roll_rule", "intersection")),
            max_turns=cfg.get("max_turns", 200),
            no_capture_draw_turns=cfg.get("no_capture_draw_turns", 50),
            enable_communication=bool(cfg.get("enable_communication", False)),
            canonical=False,
            record_replay=False,
        )

        snapshots: list[TurnSnapshot] = [snapshot_from_game(game)]

        for trec in turn_records:
            slot = trec["slot"]
            prev_active = (int(slot["active_players"][0]), int(slot["active_players"][1]))
            raw_pt = slot["piece_type"]
            prev_pt = _PIECE_STR_TO_ID[raw_pt] if isinstance(raw_pt, str) else int(raw_pt)

            moves: dict[int, int] = {}
            for pid, raw_act in trec["actions"]:
                moves[int(pid)] = _decode_replay_action(raw_act)

            res = game.step(moves)
            expected_hash = int(trec["state_hash"])
            if int(res.state_hash) != expected_hash:
                raise ValueError(
                    f"Replay integrity mismatch at turn {res.turn}: "
                    f"expected hash {expected_hash}, got {res.state_hash}"
                )

            snapshots.append(
                snapshot_from_game(
                    game,
                    prev_active_players=prev_active,
                    prev_piece_type=prev_pt,
                    submitted_moves=moves,
                    events=list(res.events),
                    eliminated=list(res.eliminated),
                )
            )

        names = agent_names or meta_agents or ("P1", "P2", "P3", "P4")
        return cls(
            seed=seed,
            config=cfg,
            snapshots=snapshots,
            agent_names=names,
            replay_jsonl_text=data,
            source_path=source_path,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> ReplaySession:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        sidecar_agents: tuple[str, str, str, str] | None = None
        meta_path = p.with_suffix(".meta.json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta.get("agent_names"), list) and len(meta["agent_names"]) == 4:
                    sidecar_agents = tuple(str(x) for x in meta["agent_names"])  # type: ignore[assignment]
            except (OSError, json.JSONDecodeError):
                pass
        return cls.from_jsonl(text, source_path=p, agent_names=sidecar_agents)

    def save(self, path: str | Path, *, write_sidecar_meta: bool = True) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.replay_jsonl_text, encoding="utf-8")
        if write_sidecar_meta:
            meta_path = p.with_suffix(".meta.json")
            meta_payload = {
                "seed": self.seed,
                "agent_names": list(self.agent_names),
                "num_turns": self.num_turns,
                "winner": self.final_snapshot.winner,
                "draw_reason": self.final_snapshot.draw_reason,
                "rankings": list(self.final_snapshot.rankings),
            }
            meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
        self.source_path = p
        return p


def extract_board_heatmaps(sessions: Sequence[ReplaySession]) -> dict[str, np.ndarray]:
    """Aggregate 8x8 spatial heatmaps across one or more ``ReplaySession`` objects."""
    destinations = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float64)
    captures = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float64)
    collisions = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float64)
    duels = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float64)
    occupancy = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float64)

    for session in sessions:
        for snap in session.snapshots:
            for sq, cell in enumerate(snap.cells):
                if cell is not None and cell[0] >= 0:
                    occupancy[sq >> 3, sq & 7] += 1.0

            for act in snap.submitted_moves.values():
                decoded = decode_action(act)
                if decoded is not None:
                    _, to_sq = decoded
                    destinations[to_sq >> 3, to_sq & 7] += 1.0

            for ev in snap.events:
                etype = ev.get("type")
                if etype == "capture":
                    sq = int(ev["square"])
                    captures[sq >> 3, sq & 7] += 1.0
                elif etype == "collision":
                    sq = int(ev["square"])
                    collisions[sq >> 3, sq & 7] += 1.0
                elif etype == "duel":
                    for sq in ev["squares"]:
                        s = int(sq)
                        duels[s >> 3, s & 7] += 1.0

    return {
        "destinations": destinations,
        "captures": captures,
        "collisions": collisions,
        "duels": duels,
        "occupancy": occupancy,
    }


@dataclass(frozen=True)
class MetricsRecord:
    """One generation / evaluation checkpoint entry in ``metrics.jsonl``."""

    step: int
    label: str
    games_played: int
    win_rates: dict[str, float] = field(default_factory=dict)
    draw_rate: float = 0.0
    avg_turns: float = 0.0
    collision_rate: float = 0.0
    duel_rate: float = 0.0
    capture_rate: float = 0.0
    ratings: dict[str, dict[str, float]] = field(default_factory=dict)
    parameters: dict[str, float] = field(default_factory=dict)
    replay_paths: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    timestamp_utc: str = ""
    schema_version: int = METRICS_SCHEMA_VERSION

    def to_json_line(self) -> str:
        payload = asdict(self)
        if not payload["timestamp_utc"]:
            payload["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        return json.dumps(payload, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MetricsRecord:
        return cls(
            step=int(data["step"]),
            label=str(data.get("label", f"step_{data['step']}")),
            games_played=int(data.get("games_played", 0)),
            win_rates={str(k): float(v) for k, v in data.get("win_rates", {}).items()},
            draw_rate=float(data.get("draw_rate", 0.0)),
            avg_turns=float(data.get("avg_turns", 0.0)),
            collision_rate=float(data.get("collision_rate", 0.0)),
            duel_rate=float(data.get("duel_rate", 0.0)),
            capture_rate=float(data.get("capture_rate", 0.0)),
            ratings={
                str(k): {str(rk): float(rv) for rk, rv in v.items()}
                for k, v in data.get("ratings", {}).items()
            },
            parameters={str(k): float(v) for k, v in data.get("parameters", {}).items()},
            replay_paths=[str(p) for p in data.get("replay_paths", [])],
            extra=dict(data.get("extra", {})),
            timestamp_utc=str(data.get("timestamp_utc", "")),
            schema_version=int(data.get("schema_version", METRICS_SCHEMA_VERSION)),
        )


class MetricsLogger:
    """Append-only JSONL writer for headless training & tournament sweeps."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: MetricsRecord) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(record.to_json_line())
            fh.write("\n")
            fh.flush()


def load_metrics_jsonl(path: str | Path) -> list[MetricsRecord]:
    """Load all ``MetricsRecord`` lines from a ``metrics.jsonl`` file."""
    p = Path(path)
    if not p.exists():
        return []
    records: list[MetricsRecord] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        records.append(MetricsRecord.from_dict(json.loads(line)))
    return records


class MetricsTailer:
    """Incremental reader that live-tails a growing ``metrics.jsonl`` file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._offset: int = 0
        self.records: list[MetricsRecord] = []

    def reset(self) -> None:
        self._offset = 0
        self.records.clear()

    def poll(self) -> list[MetricsRecord]:
        """Read any newly appended complete lines since the last poll."""
        if not self.path.exists():
            return []

        size = self.path.stat().st_size
        if size < self._offset:
            # File was truncated or rewritten; restart from beginning
            self.reset()

        new_records: list[MetricsRecord] = []
        with self.path.open("rb") as fh:
            fh.seek(self._offset)
            while True:
                line_bytes = fh.readline()
                if not line_bytes or not line_bytes.endswith(b"\n"):
                    break
                self._offset = fh.tell()
                text = line_bytes.decode("utf-8").strip()
                if not text:
                    continue
                rec = MetricsRecord.from_dict(json.loads(text))
                self.records.append(rec)
                new_records.append(rec)

        return new_records

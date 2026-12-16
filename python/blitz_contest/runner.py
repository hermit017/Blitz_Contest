"""Headless match simulator, paired-seed sweep runner, and ``blitz-run`` CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Sequence

from blitz_contest._core import (
    BlitzGame,
    py_canonical_action_to_world as canonical_action_to_world,
)
from blitz_contest.agents import (
    ActionScore,
    Agent,
    available_agents,
    create_agent,
)
from blitz_contest.logging_io import (
    MetricsLogger,
    MetricsRecord,
    ReplaySession,
    TurnSnapshot,
    snapshot_from_game,
)
from blitz_contest.metadata import record_experiment_metadata


@dataclass
class MatchOutcome:
    """Summary and optional replay/snapshots of a single completed Blitz Contest match."""

    seed: int
    agent_names: tuple[str, str, str, str]
    turns: int
    winner: int | None
    draw_reason: str | None
    rankings: tuple[int, ...]
    placement_ranks: tuple[int, ...]
    captures: int
    collisions: int
    duels: int
    replay_jsonl: str | None = None
    session: ReplaySession | None = None


def play_match(
    agents: Sequence[Agent],
    seed: int,
    *,
    piece_roll_rule: str = "intersection",
    max_turns: int | None = 200,
    no_capture_draw_turns: int | None = 50,
    record_replay: bool = False,
    capture_snapshots: bool = False,
    capture_scores: bool = False,
    canonical: bool = False,
) -> MatchOutcome:
    """Run one complete deterministic Blitz Contest match with 4 agents."""
    if len(agents) != 4:
        raise ValueError(f"Expected exactly 4 agents, got {len(agents)}")

    for seat, agent in enumerate(agents):
        agent.reset((seed * 1_000_003 + seat * 9_973 + 17) & 0xFFFFFFFFFFFFFFFF)

    game = BlitzGame(
        seed=seed,
        piece_roll_rule=piece_roll_rule,
        max_turns=max_turns,
        no_capture_draw_turns=no_capture_draw_turns,
        canonical=canonical,
        record_replay=record_replay or capture_snapshots,
    )

    snapshots: list[TurnSnapshot] = []
    if capture_snapshots:
        snapshots.append(snapshot_from_game(game))

    captures = 0
    collisions = 0
    duels = 0

    while not game.is_over():
        ap = game.active_players()
        pt = game.active_piece_type()
        if ap is None or pt is None:
            break

        scores_by_player: dict[int, list[ActionScore]] = {}
        moves: dict[int, int] = {}
        world_moves: dict[int, int] = {}

        for pid in ap:
            if capture_scores:
                scores_by_player[pid] = agents[pid].score_actions(game, pid)
            act = agents[pid].select_action(game, pid)
            moves[pid] = act
            world_moves[pid] = canonical_action_to_world(pid, act) if canonical else act

        res = game.step(moves)
        events = list(res.events)
        for ev in events:
            etype = ev.get("type")
            if etype == "capture":
                captures += 1
            elif etype == "collision":
                collisions += 1
            elif etype == "duel":
                duels += 1

        if capture_snapshots:
            snapshots.append(
                snapshot_from_game(
                    game,
                    prev_active_players=ap,
                    prev_piece_type=pt,
                    submitted_moves=world_moves,
                    events=events,
                    eliminated=list(res.eliminated),
                    agent_scores=scores_by_player,
                )
            )

    agent_names = tuple(a.name for a in agents)
    assert len(agent_names) == 4
    replay_text = game.replay_jsonl() if (record_replay or capture_snapshots) else None

    session: ReplaySession | None = None
    if capture_snapshots:
        session = ReplaySession(
            seed=seed,
            config={
                "piece_roll_rule": piece_roll_rule,
                "max_turns": max_turns,
                "no_capture_draw_turns": no_capture_draw_turns,
                "enable_communication": False,
            },
            snapshots=snapshots,
            agent_names=(agent_names[0], agent_names[1], agent_names[2], agent_names[3]),
            replay_jsonl_text=replay_text or "",
        )

    return MatchOutcome(
        seed=seed,
        agent_names=(agent_names[0], agent_names[1], agent_names[2], agent_names[3]),
        turns=int(game.turn_count()),
        winner=game.winner(),
        draw_reason=game.draw_reason(),
        rankings=tuple(game.rankings()),
        placement_ranks=tuple(game.placement_ranks()),
        captures=captures,
        collisions=collisions,
        duels=duels,
        replay_jsonl=replay_text,
        session=session,
    )


@dataclass
class _RatingState:
    """Lightweight Plackett-Luce / Bayesian-style online rating tracker (mu, sigma)."""

    mu: float = 25.0
    sigma: float = 8.333

    @property
    def ordinal(self) -> float:
        return self.mu - 3.0 * self.sigma

    def to_dict(self) -> dict[str, float]:
        return {
            "mu": round(self.mu, 4),
            "sigma": round(self.sigma, 4),
            "ordinal": round(self.ordinal, 4),
        }


def _update_pairwise_ratings(
    ratings: dict[str, _RatingState],
    seat_labels: Sequence[str],
    placement_ranks: Sequence[int],
) -> None:
    """Update online ratings from 4-player placement ranks (0 = 1st, preserving ties)."""
    beta = 25.0 / 6.0
    deltas: dict[str, float] = {label: 0.0 for label in seat_labels}
    sigma_factors: dict[str, float] = {label: 0.0 for label in seat_labels}

    for i in range(4):
        for j in range(i + 1, 4):
            li, lj = seat_labels[i], seat_labels[j]
            if li == lj:
                continue
            ri, rj = ratings[li], ratings[lj]
            c = math.sqrt(ri.sigma**2 + rj.sigma**2 + 2.0 * beta**2)
            p_i = 1.0 / (1.0 + math.exp(-(ri.mu - rj.mu) / c))
            if placement_ranks[i] < placement_ranks[j]:
                s_i = 1.0
            elif placement_ranks[i] > placement_ranks[j]:
                s_i = 0.0
            else:
                s_i = 0.5
            err = s_i - p_i
            k_i = (ri.sigma**2) / c
            k_j = (rj.sigma**2) / c
            deltas[li] += k_i * err * 0.35
            deltas[lj] -= k_j * err * 0.35
            v = p_i * (1.0 - p_i)
            sigma_factors[li] += (ri.sigma**2 / (c**2)) * v
            sigma_factors[lj] += (rj.sigma**2 / (c**2)) * v

    for label, delta in deltas.items():
        st = ratings[label]
        st.mu += delta
        decay = max(0.90, 1.0 - 0.15 * sigma_factors[label])
        st.sigma = max(0.75, st.sigma * decay)


@dataclass
class SweepResult:
    """Aggregated summary returned by ``run_headless_sweep``."""

    output_dir: Path
    metrics_path: Path
    records: list[MetricsRecord] = field(default_factory=list)


def run_headless_sweep(
    agent_specs: Sequence[str],
    *,
    output_dir: str | Path,
    steps: int = 10,
    games_per_step: int = 20,
    master_seed: int = 42,
    piece_roll_rule: str = "intersection",
    max_turns: int | None = 200,
    no_capture_draw_turns: int | None = 50,
    rotate_seats: bool = True,
    save_replays_per_step: int = 1,
    experiment_name: str | None = None,
    config_path: str | Path | None = None,
) -> SweepResult:
    """Run a headless multi-step evaluation sweep, writing ``metrics.jsonl`` and sample replays."""
    if len(agent_specs) != 4:
        raise ValueError(f"Expected 4 agent specs, got {len(agent_specs)}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    replays_dir = out_dir / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    # Overwrite any stale metrics file when starting a fresh sweep in output_dir
    if metrics_path.exists():
        metrics_path.unlink()

    record_experiment_metadata(
        master_seed=master_seed,
        config_path=config_path,
        experiment_name=experiment_name or out_dir.name,
        output_path=out_dir / "metadata.json",
        extra={
            "agent_specs": list(agent_specs),
            "steps": steps,
            "games_per_step": games_per_step,
            "piece_roll_rule": piece_roll_rule,
            "rotate_seats": rotate_seats,
        },
    )

    # Disambiguate duplicate specs so per-seat metrics remain distinct if desired,
    # while also tracking by unique spec name when specs differ.
    unique_specs = list(dict.fromkeys(agent_specs))
    use_seat_keys = len(unique_specs) == 1
    seat_keys = [f"P{i + 1}:{spec}" for i, spec in enumerate(agent_specs)] if use_seat_keys else list(agent_specs)
    rating_keys = list(dict.fromkeys(seat_keys))
    ratings: dict[str, _RatingState] = {k: _RatingState() for k in rating_keys}

    logger = MetricsLogger(metrics_path)
    records: list[MetricsRecord] = []

    base_agents = [create_agent(spec, seed=master_seed + i) for i, spec in enumerate(agent_specs)]
    seed_cursor = master_seed

    for step_idx in range(1, steps + 1):
        wins: dict[str, int] = {k: 0 for k in rating_keys}
        draws = 0
        total_turns = 0
        total_captures = 0
        total_collisions = 0
        total_duels = 0
        saved_replays: list[str] = []

        for g_idx in range(games_per_step):
            rot = (g_idx % 4) if rotate_seats else 0
            # Paired seeds when rotating seats: every 4 games reuse the same seed across all 4 rotations
            match_seed = (master_seed + (step_idx - 1) * games_per_step + (g_idx // 4)) if rotate_seats else seed_cursor
            seed_cursor += 1

            rotated_agents = [base_agents[(s - rot) % 4] for s in range(4)]
            rotated_labels = [seat_keys[(s - rot) % 4] for s in range(4)]

            want_replay = len(saved_replays) < save_replays_per_step
            outcome = play_match(
                rotated_agents,
                seed=match_seed,
                piece_roll_rule=piece_roll_rule,
                max_turns=max_turns,
                no_capture_draw_turns=no_capture_draw_turns,
                record_replay=want_replay,
                capture_snapshots=want_replay,
            )

            total_turns += outcome.turns
            total_captures += outcome.captures
            total_collisions += outcome.collisions
            total_duels += outcome.duels

            if outcome.winner is not None:
                wins[rotated_labels[outcome.winner]] += 1
            else:
                draws += 1

            _update_pairwise_ratings(ratings, rotated_labels, outcome.placement_ranks)

            if want_replay and outcome.session is not None:
                outcome.session.agent_names = (
                    rotated_labels[0],
                    rotated_labels[1],
                    rotated_labels[2],
                    rotated_labels[3],
                )
                rpath = replays_dir / f"step_{step_idx:04d}_g{g_idx:03d}_seed{match_seed}.jsonl"
                outcome.session.save(rpath)
                saved_replays.append(str(rpath.relative_to(out_dir)))

        denom = max(1, games_per_step)
        # Collect representative parameters from first parametric agent (for parameter evolution plotting)
        params: dict[str, float] = {}
        for idx, agent in enumerate(base_agents):
            ap = agent.parameters()
            if ap:
                prefix = f"{seat_keys[idx]}." if len(unique_specs) > 1 else ""
                for pk, pv in ap.items():
                    params[f"{prefix}{pk}"] = pv
                if len(unique_specs) == 1:
                    break

        rec = MetricsRecord(
            step=step_idx,
            label=f"step_{step_idx:03d}",
            games_played=games_per_step,
            win_rates={k: round(v / denom, 4) for k, v in wins.items()},
            draw_rate=round(draws / denom, 4),
            avg_turns=round(total_turns / denom, 2),
            collision_rate=round(total_collisions / denom, 3),
            duel_rate=round(total_duels / denom, 3),
            capture_rate=round(total_captures / denom, 3),
            ratings={k: st.to_dict() for k, st in ratings.items()},
            parameters=params,
            replay_paths=saved_replays,
            extra={"rotate_seats": rotate_seats, "piece_roll_rule": piece_roll_rule},
        )
        logger.append(rec)
        records.append(rec)

    return SweepResult(output_dir=out_dir, metrics_path=metrics_path, records=records)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blitz-run",
        description="Run headless Blitz Contest bot evaluations and log metrics + replays.",
    )
    parser.add_argument(
        "--agents",
        nargs=4,
        default=["heuristic_v0", "random", "random", "random"],
        metavar=("P1", "P2", "P3", "P4"),
        help=f"4 agent specs (available: {', '.join(available_agents())})",
    )
    parser.add_argument("--steps", type=int, default=10, help="Number of logged evaluation steps")
    parser.add_argument(
        "--games-per-step",
        type=int,
        default=20,
        help="Number of matches played per logged step",
    )
    parser.add_argument("--seed", type=int, default=42, help="Master RNG seed")
    parser.add_argument(
        "--rule",
        choices=["intersection", "union"],
        default="intersection",
        help="Piece-type roll rule",
    )
    parser.add_argument(
        "--no-rotate-seats",
        action="store_true",
        help="Disable paired-seed seat rotation across matches",
    )
    parser.add_argument(
        "--replays-per-step",
        type=int,
        default=1,
        help="Sample deterministic replays saved per step",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("replays/runs/latest"),
        help="Output run directory for metadata.json, metrics.jsonl, and replays/",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    result = run_headless_sweep(
        args.agents,
        output_dir=args.output,
        steps=args.steps,
        games_per_step=args.games_per_step,
        master_seed=args.seed,
        piece_roll_rule=args.rule,
        rotate_seats=not args.no_rotate_seats,
        save_replays_per_step=args.replays_per_step,
    )

    last = result.records[-1]
    total_games = sum(r.games_played for r in result.records)
    print(f"Completed {total_games} headless games across {len(result.records)} steps.")
    print(f"Run directory: {result.output_dir}")
    print(f"Metrics log:   {result.metrics_path}")
    print(f"Final step win rates: {last.win_rates} (draw_rate={last.draw_rate:.2%})")
    print(
        f"Dynamics (last step): avg_turns={last.avg_turns:.1f}, "
        f"captures/g={last.capture_rate:.2f}, collisions/g={last.collision_rate:.2f}, "
        f"duels/g={last.duel_rate:.2f}"
    )
    print(
        "Ratings (ordinal): "
        + ", ".join(f"{k}={v['ordinal']:.2f} (mu={v['mu']:.2f})" for k, v in last.ratings.items())
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

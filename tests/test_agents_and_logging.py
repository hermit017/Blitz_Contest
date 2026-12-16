"""Unit tests for baseline agents, deterministic replay scrubbing, metrics I/O, and headless sweeps."""

from __future__ import annotations

from pathlib import Path

from blitz_contest import (
    BOARD_SIZE,
    BlitzGame,
    HeuristicBotV0,
    HeuristicWeights,
    MetricsLogger,
    MetricsRecord,
    MetricsTailer,
    RandomAgent,
    ReplaySession,
    available_agents,
    create_agent,
    extract_board_heatmaps,
    load_metrics_jsonl,
    play_match,
    run_headless_sweep,
)


def test_agent_registry_and_determinism() -> None:
    names = available_agents()
    assert "heuristic_v0" in names
    assert "random" in names

    a1 = [create_agent("heuristic_v0", seed=i) for i in range(4)]
    a2 = [create_agent("heuristic_v0", seed=i) for i in range(4)]
    out1 = play_match(a1, seed=123, record_replay=True)
    out2 = play_match(a2, seed=123, record_replay=True)

    assert out1.turns == out2.turns
    assert out1.winner == out2.winner
    assert out1.draw_reason == out2.draw_reason
    assert out1.rankings == out2.rankings
    assert out1.replay_jsonl == out2.replay_jsonl


def test_heuristic_scores_identical_in_canonical_and_world_modes() -> None:
    g_canon = BlitzGame(seed=77, canonical=True)
    g_world = BlitzGame(seed=77, canonical=False)

    ap = g_canon.active_players()
    assert ap is not None
    bot = HeuristicBotV0(seed=9)

    for pid in ap:
        s_canon = bot.score_actions(g_canon, pid)
        s_world = bot.score_actions(g_world, pid)
        assert len(s_canon) == len(s_world)
        map_canon = {item.world_action: round(item.score, 6) for item in s_canon}
        map_world = {item.world_action: round(item.score, 6) for item in s_world}
        assert map_canon == map_world


def test_random_agent_score_actions_uniform() -> None:
    game = BlitzGame(seed=5, canonical=False)
    ap = game.active_players()
    assert ap is not None
    rand_bot = RandomAgent(seed=5)
    scores = rand_bot.score_actions(game, ap[0])
    assert len(scores) == len(game.legal_actions(ap[0]))
    assert abs(sum(s.score for s in scores) - 1.0) < 1e-6


def test_heuristic_bot_beats_random_over_paired_seeds() -> None:
    """HeuristicBotV0 should substantially outperform 3 RandomAgents (skill > luck)."""
    wins_h = 0
    wins_r = 0
    n_games = 40
    for i in range(n_games):
        rot = i % 4
        seed = 1000 + (i // 4)
        base = [
            HeuristicBotV0(seed=i),
            RandomAgent(seed=i + 100),
            RandomAgent(seed=i + 200),
            RandomAgent(seed=i + 300),
        ]
        agents = [base[(s - rot) % 4] for s in range(4)]
        out = play_match(agents, seed=seed)
        if out.winner is not None:
            if agents[out.winner].name == "heuristic_v0":
                wins_h += 1
            else:
                wins_r += 1

    # Random baseline expectation is 25% of decided games; HeuristicBotV0 should clearly beat that
    assert wins_h > wins_r / 3.0 * 1.5
    assert wins_h >= 12


def test_heuristic_weights_roundtrip() -> None:
    w = HeuristicWeights(capture_weight=14.5, escape_bonus=75.0)
    rebuilt = HeuristicWeights.from_dict(w.to_dict())
    assert rebuilt == w


def test_replay_session_save_load_and_heatmaps(tmp_path: Path) -> None:
    agents = [create_agent("heuristic_v0", seed=i) for i in range(4)]
    out = play_match(agents, seed=314, record_replay=True, capture_snapshots=True, capture_scores=True)
    assert out.session is not None
    assert out.session.num_turns == out.turns

    replay_path = tmp_path / "sample.jsonl"
    out.session.save(replay_path)

    loaded = ReplaySession.from_file(replay_path)
    assert loaded.seed == 314
    assert loaded.num_turns == out.turns
    assert loaded.agent_names == out.agent_names
    assert [s.state_hash for s in loaded.snapshots] == [s.state_hash for s in out.session.snapshots]

    heatmaps = extract_board_heatmaps([loaded])
    for key in ("destinations", "captures", "collisions", "duels", "occupancy"):
        assert heatmaps[key].shape == (BOARD_SIZE, BOARD_SIZE)
        assert (heatmaps[key] >= 0.0).all()
    assert heatmaps["destinations"].sum() > 0


def test_metrics_logger_and_live_tailer(tmp_path: Path) -> None:
    mpath = tmp_path / "metrics.jsonl"
    logger = MetricsLogger(mpath)
    tailer = MetricsTailer(mpath)

    assert tailer.poll() == []

    logger.append(MetricsRecord(step=1, label="step_001", games_played=10, win_rates={"a": 0.6}, draw_rate=0.1))
    batch1 = tailer.poll()
    assert len(batch1) == 1
    assert batch1[0].step == 1
    assert tailer.poll() == []

    logger.append(MetricsRecord(step=2, label="step_002", games_played=10, win_rates={"a": 0.7}, draw_rate=0.0))
    batch2 = tailer.poll()
    assert len(batch2) == 1
    assert batch2[0].step == 2
    assert len(tailer.records) == 2

    loaded = load_metrics_jsonl(mpath)
    assert [r.step for r in loaded] == [1, 2]


def test_headless_sweep_creates_metadata_metrics_and_replays(tmp_path: Path) -> None:
    run_dir = tmp_path / "sweep_run"
    result = run_headless_sweep(
        ["heuristic_v0", "random", "random", "random"],
        output_dir=run_dir,
        steps=3,
        games_per_step=8,
        master_seed=42,
        save_replays_per_step=1,
    )

    assert (run_dir / "metadata.json").exists()
    assert result.metrics_path.exists()
    assert len(result.records) == 3

    loaded_records = load_metrics_jsonl(result.metrics_path)
    assert len(loaded_records) == 3
    for rec in loaded_records:
        assert rec.games_played == 8
        assert len(rec.replay_paths) == 1
        replay_file = run_dir / rec.replay_paths[0]
        assert replay_file.exists()
        sess = ReplaySession.from_file(replay_file)
        assert sess.num_turns > 0

"""Pytest parity, determinism, PettingZoo API, and metadata tests for Blitz Contest."""

from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np
from pettingzoo.test import parallel_api_test
import pytest

from blitz_contest import (
    ACTION_SPACE_SIZE,
    BOARD_SIZE,
    NUM_PLAYERS,
    OBS_CHANNELS,
    PASS_ACTION,
    BlitzBatchEnv,
    BlitzGame,
    BlitzParallelEnv,
    canonical_action_to_world,
    decode_action,
    encode_action,
    parallel_env,
    record_experiment_metadata,
    world_action_to_canonical,
)


def test_action_encoding_and_rotation_roundtrip() -> None:
    assert ACTION_SPACE_SIZE == 4097
    assert PASS_ACTION == 4096
    assert decode_action(PASS_ACTION) is None

    for pid in range(NUM_PLAYERS):
        assert canonical_action_to_world(pid, PASS_ACTION) == PASS_ACTION
        assert world_action_to_canonical(pid, PASS_ACTION) == PASS_ACTION

        for sq_from in (1, 10, 27, 50, 62):
            for sq_to in (2, 18, 35, 55):
                act = encode_action(sq_from, sq_to)
                assert decode_action(act) == (sq_from, sq_to)
                world = canonical_action_to_world(pid, act)
                back = world_action_to_canonical(pid, world)
                assert back == act


def test_canonical_and_world_mode_exact_parity() -> None:
    """Running identical seeds in canonical and world modes yields identical state hashes & replays."""
    for seed in (0, 42, 1337, 99999):
        g_canon = BlitzGame(seed=seed, canonical=True, record_replay=True)
        g_world = BlitzGame(seed=seed, canonical=False, record_replay=True)
        rng = random.Random(seed + 101)

        assert g_canon.state_hash() == g_world.state_hash()

        while not g_canon.is_over():
            ap_c = g_canon.active_players()
            ap_w = g_world.active_players()
            assert ap_c == ap_w and ap_c is not None
            assert g_canon.active_piece_type() == g_world.active_piece_type()

            moves_canon: dict[int, int] = {}
            moves_world: dict[int, int] = {}

            for pid in ap_c:
                acts_c = g_canon.legal_actions(pid)
                acts_w = g_world.legal_actions(pid)
                assert len(acts_c) == len(acts_w)
                assert set(canonical_action_to_world(pid, a) for a in acts_c) == set(acts_w)

                mask_c = g_canon.action_mask(pid)
                assert mask_c.shape == (ACTION_SPACE_SIZE,)
                assert mask_c.dtype == np.bool_
                assert int(mask_c.sum()) == len(acts_c)
                assert set(np.flatnonzero(mask_c).tolist()) == set(acts_c)

                chosen_c = rng.choice(acts_c)
                moves_canon[pid] = chosen_c
                moves_world[pid] = canonical_action_to_world(pid, chosen_c)

            res_c = g_canon.step(moves_canon)
            res_w = g_world.step(moves_world)

            assert res_c.turn == res_w.turn
            assert res_c.state_hash == res_w.state_hash
            assert res_c.eliminated == res_w.eliminated
            assert res_c.done == res_w.done
            assert res_c.winner == res_w.winner
            assert res_c.draw_reason == res_w.draw_reason
            assert res_c.events == res_w.events

        assert g_canon.rankings() == g_world.rankings()
        assert g_canon.placement_ranks() == g_world.placement_ranks()
        assert g_canon.replay_jsonl() == g_world.replay_jsonl()


def test_determinism_across_resets() -> None:
    g1 = BlitzGame(seed=2026, record_replay=True)
    g2 = BlitzGame(seed=999, record_replay=True)
    g2.reset(2026)

    rng1 = random.Random(555)
    rng2 = random.Random(555)

    while not g1.is_over():
        ap = g1.active_players()
        assert ap == g2.active_players() and ap is not None
        m1 = {p: rng1.choice(g1.legal_actions(p)) for p in ap}
        m2 = {p: rng2.choice(g2.legal_actions(p)) for p in ap}
        r1 = g1.step(m1)
        r2 = g2.step(m2)
        assert r1.state_hash == r2.state_hash

    assert g1.replay_jsonl() == g2.replay_jsonl()
    assert g1.rankings() == g2.rankings()


def test_observe_tensor_shape_and_c4_symmetry() -> None:
    game = BlitzGame(seed=7)
    obs0 = game.observe(0)
    assert obs0.shape == (OBS_CHANNELS, BOARD_SIZE, BOARD_SIZE)
    assert obs0.dtype == np.float32

    # All 4 players have identical canonical board planes (0..13) at initial position
    for pid in (1, 2, 3):
        obsp = game.observe(pid)
        np.testing.assert_array_equal(obs0[:14], obsp[:14])


def test_batch_env_matches_single_games() -> None:
    seeds = [10, 20, 30, 40, 50, 60, 70, 80]
    batch = BlitzBatchEnv(num_envs=len(seeds), seeds=seeds)
    singles = [BlitzGame(seed=s) for s in seeds]
    rng = random.Random(314159)

    assert batch.num_envs == len(seeds)

    for _ in range(40):
        obs_all = batch.observe_all()
        masks_all = batch.action_masks_all()
        assert obs_all.shape == (len(seeds), NUM_PLAYERS, OBS_CHANNELS, BOARD_SIZE, BOARD_SIZE)
        assert masks_all.shape == (len(seeds), NUM_PLAYERS, ACTION_SPACE_SIZE)

        for i, single in enumerate(singles):
            for p in range(NUM_PLAYERS):
                np.testing.assert_array_equal(obs_all[i, p], single.observe(p))
                np.testing.assert_array_equal(masks_all[i, p], single.action_mask(p))

        assert batch.state_hashes() == [g.state_hash() for g in singles]
        assert batch.active_players() == [g.active_players() for g in singles]
        assert batch.active_piece_types() == [g.active_piece_type() for g in singles]

        moves_list: list[dict[int, int] | None] = []
        single_results = []
        for i, single in enumerate(singles):
            ap = single.active_players()
            if ap is None:
                moves_list.append(None)
                single_results.append(None)
            else:
                mv = {p: rng.choice(single.legal_actions(p)) for p in ap}
                moves_list.append(mv)
                single_results.append(single.step(mv))

        batch_results = batch.step(moves_list)
        for br, sr in zip(batch_results, single_results):
            if sr is None:
                assert br is None
            else:
                assert br is not None
                assert br.state_hash == sr.state_hash
                assert br.done == sr.done
                assert br.winner == sr.winner

        if all(batch.is_over()):
            break

    assert batch.rankings() == [g.rankings() for g in singles]


def test_illegal_moves_raise_value_error() -> None:
    game = BlitzGame(seed=1)
    ap = game.active_players()
    assert ap is not None
    # Passing when legal moves exist must fail
    with pytest.raises(ValueError):
        game.step({ap[0]: PASS_ACTION, ap[1]: PASS_ACTION})

    # Missing an active player must fail
    with pytest.raises(ValueError):
        game.step({ap[0]: game.legal_actions(ap[0])[0]})


def test_pettingzoo_parallel_api_compliance() -> None:
    env = parallel_env(seed=42, max_turns=60, no_capture_draw_turns=30)
    parallel_api_test(env, num_cycles=200)


def test_pettingzoo_env_parity_with_rust_game() -> None:
    seed = 777
    env = BlitzParallelEnv(seed=seed)
    game = BlitzGame(seed=seed)
    rng = random.Random(888)

    obs, infos = env.reset(seed=seed)
    assert len(obs) == 4
    assert game.state_hash() == infos["player_0"]["state_hash"]

    while env.agents:
        actions: dict[str, int] = {}
        active = game.active_players()
        assert active is not None
        rust_moves: dict[int, int] = {}

        for agent in env.agents:
            mask = obs[agent]["action_mask"]
            legal = np.flatnonzero(mask).tolist()
            assert len(legal) >= 1
            chosen = rng.choice(legal)
            actions[agent] = chosen
            pid = int(agent.split("_")[1])
            if pid in active:
                rust_moves[pid] = chosen
            else:
                assert legal == [PASS_ACTION]

        obs, rewards, terminations, truncations, infos = env.step(actions)
        res = game.step(rust_moves)

        any_agent = next(iter(infos))
        assert infos[any_agent]["state_hash"] == res.state_hash
        assert infos[any_agent]["rankings"] == game.rankings()

        if res.done:
            assert env.agents == []
            if res.winner is not None:
                assert rewards[f"player_{res.winner}"] == 1.0

    assert game.is_over()
    assert env.render() is None  # render_mode was None

    ansi_env = BlitzParallelEnv(seed=seed, render_mode="ansi")
    ansi_env.reset(seed=seed)
    board_str = ansi_env.render()
    assert board_str is not None and "NP" in board_str and "XX" in board_str


def test_experiment_metadata_logging(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cfg_path = repo_root / "configs" / "default.toml"
    out_file = tmp_path / "run_meta.json"

    meta = record_experiment_metadata(
        master_seed=12345,
        config_path=cfg_path,
        output_path=out_file,
        repo_dir=repo_root,
        extra={"phase": "test"},
    )

    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["master_seed"] == 12345
    assert loaded["experiment_name"] == "default"
    assert loaded["config_sha256"] is not None and len(loaded["config_sha256"]) == 64
    assert loaded["config"]["game"]["piece_roll_rule"] == "intersection"
    assert loaded["git_commit_sha"] is not None and len(loaded["git_commit_sha"]) == 40
    assert meta.extra["phase"] == "test"

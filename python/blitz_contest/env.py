"""PettingZoo ParallelEnv wrapper around the Rust BlitzGame engine."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from gymnasium import spaces
import numpy as np
from pettingzoo import ParallelEnv

from blitz_contest._core import (
    ACTION_SPACE_SIZE,
    BOARD_SIZE,
    NUM_PLAYERS,
    OBS_CHANNELS,
    PASS_ACTION,
    BlitzGame,
)

AGENT_NAMES: tuple[str, ...] = tuple(f"player_{i}" for i in range(NUM_PLAYERS))
AGENT_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(AGENT_NAMES)}
ID_TO_AGENT: dict[int, str] = {idx: name for idx, name in enumerate(AGENT_NAMES)}


class BlitzParallelEnv(ParallelEnv[str, dict[str, np.ndarray], int]):
    """PettingZoo ``ParallelEnv`` interface for Blitz Contest.

    Every alive agent receives a canonical player-centric observation dict:
      - ``"observation"``: ``float32`` tensor of shape ``(23, 8, 8)``
      - ``"action_mask"``: ``int8`` binary mask of shape ``(4097,)``

    Active players choose among their legal piece moves (or forced ``PASS_ACTION``
    if boxed in / missing pieces under ``union`` mode). Inactive alive players have
    only ``PASS_ACTION`` enabled in their action mask, allowing standard synchronous
    MARL loops to query and step all alive agents uniformly.
    """

    metadata = {
        "name": "blitz_contest_v1",
        "is_parallelizable": True,
        "render_modes": ["ansi"],
    }

    def __init__(
        self,
        seed: int = 0,
        piece_roll_rule: str = "intersection",
        max_turns: int | None = 200,
        no_capture_draw_turns: int | None = 50,
        enable_communication: bool = False,
        canonical: bool = True,
        record_replay: bool = False,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.possible_agents: list[str] = list(AGENT_NAMES)
        self.agents: list[str] = []
        self.render_mode = render_mode
        self._seed = int(seed)
        self._game = BlitzGame(
            seed=self._seed,
            piece_roll_rule=piece_roll_rule,
            max_turns=max_turns,
            no_capture_draw_turns=no_capture_draw_turns,
            enable_communication=enable_communication,
            canonical=canonical,
            record_replay=record_replay,
        )

    @property
    def game(self) -> BlitzGame:
        """Underlying Rust ``BlitzGame`` instance."""
        return self._game

    @lru_cache(maxsize=NUM_PLAYERS)
    def observation_space(self, agent: str) -> spaces.Space:
        if agent not in AGENT_TO_ID:
            raise ValueError(f"Unknown agent: {agent}")
        return spaces.Dict(
            {
                "observation": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(OBS_CHANNELS, BOARD_SIZE, BOARD_SIZE),
                    dtype=np.float32,
                ),
                "action_mask": spaces.Box(
                    low=0,
                    high=1,
                    shape=(ACTION_SPACE_SIZE,),
                    dtype=np.int8,
                ),
            }
        )

    @lru_cache(maxsize=NUM_PLAYERS)
    def action_space(self, agent: str) -> spaces.Space:
        if agent not in AGENT_TO_ID:
            raise ValueError(f"Unknown agent: {agent}")
        return spaces.Discrete(ACTION_SPACE_SIZE)

    def _make_obs(self, agent: str) -> dict[str, np.ndarray]:
        pid = AGENT_TO_ID[agent]
        return {
            "observation": self._game.observe(pid),
            "action_mask": self._game.action_mask(pid).astype(np.int8, copy=False),
        }

    def _make_info(self, agent: str) -> dict[str, Any]:
        pid = AGENT_TO_ID[agent]
        active = self._game.active_players()
        return {
            "player_id": pid,
            "is_active": active is not None and pid in active,
            "active_players": active,
            "active_piece_type": self._game.active_piece_type(),
            "turn": self._game.turn_count(),
            "state_hash": self._game.state_hash(),
            "rankings": self._game.rankings(),
            "placement_ranks": self._game.placement_ranks(),
            "winner": self._game.winner(),
            "draw_reason": self._game.draw_reason(),
        }

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]]]:
        if seed is not None:
            self._seed = int(seed)
        self._game.reset(self._seed)
        self.agents = [ID_TO_AGENT[pid] for pid in self._game.alive_players()]
        observations = {agent: self._make_obs(agent) for agent in self.agents}
        infos = {agent: self._make_info(agent) for agent in self.agents}
        return observations, infos

    def step(
        self,
        actions: dict[str, int],
    ) -> tuple[
        dict[str, dict[str, np.ndarray]],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        if not self.agents:
            return {}, {}, {}, {}, {}

        prev_agents = list(self.agents)
        active = self._game.active_players()
        if active is None:
            self.agents = []
            return {}, {}, {}, {}, {}

        # Validate inactive agents didn't pass invalid action indices if supplied
        for agent, act in actions.items():
            if agent not in AGENT_TO_ID:
                raise ValueError(f"Unknown agent in actions: {agent}")
            pid = AGENT_TO_ID[agent]
            if pid not in active and int(act) != PASS_ACTION:
                raise ValueError(
                    f"Inactive agent {agent} must submit PASS_ACTION ({PASS_ACTION}), got {act}"
                )

        active_moves: dict[int, int] = {}
        for pid in active:
            agent = ID_TO_AGENT[pid]
            if agent not in actions:
                raise ValueError(f"Missing action for active agent '{agent}'")
            active_moves[pid] = int(actions[agent])

        result = self._game.step(active_moves)

        eliminated_set = set(result.eliminated)
        is_truncation = result.draw_reason in ("turn_cap", "no_capture_limit")

        rewards: dict[str, float] = {}
        terminations: dict[str, bool] = {}
        truncations: dict[str, bool] = {}

        for agent in prev_agents:
            pid = AGENT_TO_ID[agent]
            was_eliminated = pid in eliminated_set

            if result.done:
                if is_truncation:
                    terminations[agent] = was_eliminated
                    truncations[agent] = not was_eliminated
                else:
                    terminations[agent] = True
                    truncations[agent] = False

                if result.winner == pid:
                    rewards[agent] = 1.0
                elif was_eliminated:
                    rewards[agent] = -1.0
                else:
                    rewards[agent] = 0.0
            else:
                terminations[agent] = was_eliminated
                truncations[agent] = False
                rewards[agent] = -1.0 if was_eliminated else 0.0

        observations = {agent: self._make_obs(agent) for agent in prev_agents}
        infos = {agent: self._make_info(agent) for agent in prev_agents}

        if result.done:
            self.agents = []
        else:
            self.agents = [
                agent
                for agent in prev_agents
                if not terminations[agent] and not truncations[agent]
            ]

        return observations, rewards, terminations, truncations, infos

    def render(self) -> str | None:
        if self.render_mode != "ansi":
            return None
        cells = self._game.board_cells()
        piece_chars = {0: "R", 1: "B", 2: "Q", 3: "P"}
        lines: list[str] = []
        for y in range(BOARD_SIZE):
            row: list[str] = []
            for x in range(BOARD_SIZE):
                if (x, y) in ((0, 0), (7, 0), (0, 7), (7, 7)):
                    row.append("XX")
                    continue
                cell = cells[y * BOARD_SIZE + x]
                if cell is None:
                    row.append("..")
                else:
                    owner, pt = cell
                    prefix = "N" if owner == -1 else str(owner)
                    row.append(f"{prefix}{piece_chars[pt]}")
            lines.append(" ".join(row))
        return "\n".join(lines)

    def close(self) -> None:
        pass


def parallel_env(**kwargs: Any) -> BlitzParallelEnv:
    """Factory function following PettingZoo conventions."""
    return BlitzParallelEnv(**kwargs)

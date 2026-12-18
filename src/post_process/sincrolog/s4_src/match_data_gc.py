from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .match_data_utils import empty_1d, empty_2d


@dataclass(slots=True, frozen=True)
class GCRobotState:
    gametime: float
    team: int
    player: int
    x: float
    y: float
    theta: float
    ballx: float
    bally: float
    ballage: float
    fallen: bool
    penalized: bool
    gamestate: Any
    playing: bool

    @property
    def key(self) -> tuple[int, int]:
        return (self.team, self.player)


@dataclass(slots=True, frozen=True)
class GCState:
    robots: dict[tuple[int, int], GCRobotState]
    active: dict[tuple[int, int], GCRobotState]
    is_playing: bool

    @classmethod
    def empty(cls) -> GCState:
        return cls(robots={}, active={}, is_playing=False)

    @property
    def is_empty(self) -> bool:
        return len(self.robots) == 0

    def __bool__(self) -> bool:
        return len(self.robots) > 0

    def __len__(self) -> int:
        return len(self.robots)


class GCLightweightDS:
    """Indexed, incremental view of GameController messages."""

    def __init__(self, gc_df: pd.DataFrame) -> None:
        self._reset_cursor()

        if gc_df.empty:
            self.max_gametime = float('-inf')
            self._messages: list[GCRobotState] = []
            self._tracks: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
            return

        required = ['gametime', 'team', 'player', 'x', 'y', 'theta', 'ballx', 'bally', 'ballage', 'fallen', 'penalized', 'gamestate', 'playing']

        # if this actually happens it's b/c a robot literally sent NaN to the GC, should be handled in a previous step
        assert not gc_df[required].isna().any(axis=None), "Unexpected NaN values in GC dataset"

        ordered = gc_df.sort_values('gametime', kind='mergesort')

        self._messages = [
            GCRobotState(
                gametime=gt,
                team=team, player=player,
                x=x, y=y, theta=theta,
                ballx=ballx, bally=bally, ballage=ballage,
                fallen=fallen, penalized=penalized,
                gamestate=gamestate, playing=playing,
            )
            for gt, team, player, x, y, theta, ballx, bally, ballage, fallen, penalized, gamestate, playing in zip(
                ordered['gametime'].tolist(),
                ordered['team'].tolist(),
                ordered['player'].tolist(),
                ordered['x'].tolist(),
                ordered['y'].tolist(),
                ordered['theta'].tolist(),
                ordered['ballx'].tolist(),
                ordered['bally'].tolist(),
                ordered['ballage'].tolist(),
                ordered['fallen'].tolist(),
                ordered['penalized'].tolist(),
                ordered['gamestate'].tolist(),
                ordered['playing'].tolist(),
            )
        ]
        self.max_gametime = self._messages[-1].gametime

        self._tracks = {
            (team, player): (
                grp['gametime'].to_numpy(dtype=np.float64),
                grp[['x', 'y']].to_numpy(dtype=np.float64),
            )
            for (team, player), grp in ordered.groupby(['team', 'player'], sort=False)
        }

    def _reset_cursor(self) -> None:
        self._ptr = 0
        self._last_cutoff = float('-inf')
        self._latest = {}
        self._sorted_keys = []
        self._cached_state = GCState.empty()

    def state_at(self, timestamp: float, future_offset: float = 500) -> GCState:
        """Return the latest GCState up to timestamp + future_offset."""
        cutoff = timestamp + future_offset
        if cutoff < self._last_cutoff:
            print("Non-sequential call to state_at.")  # TEMP to verify assumption
            self._reset_cursor()
        self._last_cutoff = cutoff

        changed = False
        new_key_added = False

        while self._ptr < len(self._messages) and self._messages[self._ptr].gametime <= cutoff:
            robot = self._messages[self._ptr]
            key = robot.key
            if key not in self._latest:
                new_key_added = True
            self._latest[key] = robot
            self._ptr += 1
            changed = True

        if changed:
            if new_key_added:
                self._sorted_keys = sorted(self._latest.keys())
            robots = {k: self._latest[k] for k in self._sorted_keys}
            active = {k: r for k, r in robots.items() if not r.penalized}
            is_playing = any(r.playing for r in robots.values())
            self._cached_state = GCState(robots=robots, active=active, is_playing=is_playing)

        return self._cached_state

    def get_future_trajectory(self, robot_key: tuple[int, int], current_time: float, window_ms: float) -> tuple[np.ndarray, np.ndarray]:
        """Return sorted (times, xy) arrays for GC messages in [current_time, current_time + window_ms]."""
        times, xy = self._tracks[robot_key]
        lo = np.searchsorted(times, current_time, side='left')
        hi = np.searchsorted(times, current_time + window_ms, side='right')
        if lo >= hi:
            return empty_1d(), empty_2d()
        return times[lo:hi], xy[lo:hi]

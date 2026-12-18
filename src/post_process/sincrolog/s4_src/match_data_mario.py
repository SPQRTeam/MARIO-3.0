from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
import math
from typing import Any, Iterator

import numpy as np
import pandas as pd

from .match_data_utils import empty_1d, empty_2d


@dataclass(slots=True, frozen=True)
class MarioDetection:
    id: int
    type: str
    x: float
    y: float
    bbox: str


@dataclass(slots=True, frozen=True)
class MarioFrame:
    frame: int
    timestamp: float
    robots: dict[int, MarioDetection]
    ball_pos: tuple[float, float] | None  # TODO turn into detection

    def unassigned_robots(self, assigned_ids: set[int] | Any) -> list[MarioDetection]:
        return [
            robot
            for mario_id, robot in self.robots.items()
            if mario_id not in assigned_ids
        ]

    def min_robot_distance(self, x: float, y: float, max_distance: float) -> float:
        """Return the min Euclidean distance to any visible robot, capped at max_distance."""
        if not self.robots:
            return max_distance
        return min(max_distance, *(math.hypot(r.x - x, r.y - y) for r in self.robots.values()))

# TODO put in MarioFrame
def _build_frame(frame: int, timestamp: float, detections: list[MarioDetection]) -> MarioFrame:
    robots: dict[int, MarioDetection] = {}
    ball_pos: tuple[float, float] | None = None

    for det in detections:
        if det.type == 'robot':
            assert det.id not in robots, f"Duplicate robot id {det.id} in frame {frame}"
            robots[det.id] = det
        elif det.type == 'ball' and ball_pos is None:
            # TODO maybe step2 should ensure theres at most 1 ball via some smart stuff
            ball_pos = (det.x, det.y)

    return MarioFrame(
        frame=frame,
        timestamp=timestamp,
        robots=robots,
        ball_pos=ball_pos,
    )


class MarioLightweightDS:
    """Indexed, read-only view of MARIO detections for fast per-frame and track queries."""

    def __init__(self, mario_df: pd.DataFrame, vision_config: Any = None) -> None:
        self._vision_config = vision_config
        self.colors: dict[int, set[str]] = {}
        self._frames: list[MarioFrame] = []
        self._tracks: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        if mario_df.empty:
            return

        ids = mario_df['id'].tolist()
        for mario_id, color in zip(ids, mario_df['color'].tolist()):
            if mario_id not in self.colors:
                self.colors[mario_id] = color

        # Group detections by gametime (preserving row order) and map each unique frame to its first gametime
        frame_first_gametime: dict[int, float] = {}
        gametime_rows: defaultdict[float, list[MarioDetection]] = defaultdict(list)
        for frame_n, gametime, mario_id, mario_type, field_x, field_y, bbox in zip(
            mario_df['frame'].tolist(),
            mario_df['gametime'].tolist(),
            ids,
            mario_df['type'].tolist(),
            mario_df['field_x'].tolist(),
            mario_df['field_y'].tolist(),
            mario_df['bounding_box_in_image_space'].tolist(),
        ):
            if frame_n not in frame_first_gametime:
                frame_first_gametime[frame_n] = gametime
            gametime_rows[gametime].append(MarioDetection(id=mario_id, type=mario_type, x=field_x, y=field_y, bbox=bbox))

        self._frames = [
            _build_frame(frame_i, frame_first_gametime[frame_i], gametime_rows[frame_first_gametime[frame_i]])
            for frame_i in sorted(frame_first_gametime.keys())
        ]

        ordered = mario_df.sort_values('gametime', kind='mergesort')
        self._tracks = {
            mario_id: (
                grp['gametime'].to_numpy(dtype=np.float64),
                grp[['field_x', 'field_y']].to_numpy(dtype=np.float64),
            )
            for mario_id, grp in ordered.groupby('id', sort=False)
        }

    def __len__(self) -> int:
        return len(self._frames)

    def count_frames_in_range(self, min_time: float, max_time: float) -> int:
        return sum(1 for f in self._frames if min_time <= f.timestamp <= max_time)

    def iter_frames(self) -> Iterator[MarioFrame]:
        """Yield a MarioFrame for each unique frame in ascending frame order."""
        return iter(self._frames)

    def is_id_lost(self, mario_id: int, current_time: float, future_window_ms: float = 2000) -> bool:
        """Return True if mario_id has no detections in (current_time, current_time + future_window_ms]."""
        times, _ = self._tracks[mario_id]
        idx = np.searchsorted(times, current_time, side='right')
        return idx >= len(times) or times[idx] > current_time + future_window_ms

    def get_future_trajectory(self, mario_id: int, current_time: float, window_ms: float) -> tuple[np.ndarray, np.ndarray]:
        """Return sorted (times, xy) arrays for detections in (current_time, current_time + window_ms]."""
        times, xy = self._tracks[mario_id]
        lo = np.searchsorted(times, current_time, side='right')
        hi = np.searchsorted(times, current_time + window_ms, side='right')
        if lo >= hi:
            return empty_1d(), empty_2d()
        return times[lo:hi], xy[lo:hi]

    def get_pos_at(self, mario_id: int, max_time: float) -> tuple[float, float] | None:
        """Return the last (x, y) for mario_id with gametime <= max_time, or None."""
        times, xy = self._tracks[mario_id]
        idx = np.searchsorted(times, max_time, side='right') - 1
        if idx < 0:
            return None
        return (float(xy[idx, 0]), float(xy[idx, 1]))

    # TODO the need for equiv_color_config_cache is dubious but i wanna make at least one commit first
    @cached_property
    def equivalent_colors(self) -> dict[int, set[str]]:
        """Map each mario_id to the union of its equivalent color names."""
        if self._vision_config is None:
            raise ValueError("vision_config must be provided to MarioLightweightDS to resolve equivalent colors")
        equiv_color_config_cache: dict[str, set[str]] = {}
        result: dict[int, set[str]] = {}
        for mario_id, colors_raw in self.colors.items():
            assert isinstance(colors_raw, set)
            equiv: set[str] = set()
            for c in colors_raw:
                if c not in equiv_color_config_cache:
                    equiv_color_config_cache[c] = self._vision_config.equivalent_colors(c)
                equiv |= equiv_color_config_cache[c]
            result[mario_id] = equiv
        return result

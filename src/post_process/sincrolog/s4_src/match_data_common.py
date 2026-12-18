from __future__ import annotations

import numpy as np

def slice_trajectory(
    times: np.ndarray,
    xy: np.ndarray,
    start_time: float,
    end_time: float,
    include_start: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted (times, xy) arrays in [start_time, end_time] or (start_time, end_time]."""
    if include_start:
        lo_side = 'left'
    else:
        lo_side = 'right'
    lo = np.searchsorted(times, start_time, side=lo_side)
    hi = np.searchsorted(times, end_time, side='right')
    if lo >= hi:
        return np.empty(0, dtype=np.float64), np.empty((0, 2), dtype=np.float64)
    return times[lo:hi], xy[lo:hi]

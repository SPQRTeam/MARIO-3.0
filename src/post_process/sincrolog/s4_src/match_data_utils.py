from __future__ import annotations

import numpy as np

# TODO questo va messo nella directory utils con un nome diverso

def empty_1d() -> np.ndarray:
    """Return a fresh empty 1D float64 array."""
    return np.empty(0, dtype=np.float64)


def empty_2d() -> np.ndarray:
    """Return a fresh empty (0, 2) float64 array."""
    return np.empty((0, 2), dtype=np.float64)

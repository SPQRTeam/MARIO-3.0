from bisect import bisect_right
from collections import defaultdict

class LatestStateIndex:
    """Precomputes the latest row per key at each timestamp for fast lookups."""

    def __init__(self, df, time_col, key_cols):
        self.times = []
        self.snapshots = []

        df_clean = df.dropna(subset=[time_col])
        if df_clean.empty:
            return

        # mergesort is stable, preserving original row order when timestamps tie
        df_sorted = df_clean.sort_values(time_col, kind="mergesort")
        state = {}
        current_time = None

        for row in df_sorted.itertuples(index=False):
            t = getattr(row, time_col)
            if current_time is not None and t != current_time:
                self.times.append(current_time)
                self.snapshots.append(tuple(state.values()))
            current_time = t
            key = tuple(getattr(row, col) for col in key_cols)
            state[key] = row

        # Store the final timestamp's snapshot
        self.times.append(current_time)
        self.snapshots.append(tuple(state.values()))

    def at(self, timestamp):
        """Return a tuple of the latest rows (one per key) at or before timestamp."""
        idx = bisect_right(self.times, timestamp) - 1
        if idx < 0:
            return ()
        return self.snapshots[idx]


# TODO trasformare in oggetto, per farlo uniforme con l'altro
def build_frame_index(df, frame_col="frame"):
    """Group DataFrame rows by frame number for O(1) lookup."""
    index = defaultdict(list)
    for row in df.itertuples(index=False):
        index[getattr(row, frame_col)].append(row)
    return dict(index)
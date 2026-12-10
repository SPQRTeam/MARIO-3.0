from dataclasses import dataclass
import pandas as pd

@dataclass(frozen=True)
class MariofieldGlobals:
    MARIO_START_TIME: float
    FLIP_TEAM: int
    team_colors: dict
    width: int
    height: int
    fps: int
    gc_df: pd.DataFrame
    gc_index: object  # TODO
    mario_df: pd.DataFrame
    mario_index: object  # TODO
    sincrolog_df: pd.DataFrame
    sincrolog_index: object  # TODO
    draw: object  # TODO
    show_gc_field: bool

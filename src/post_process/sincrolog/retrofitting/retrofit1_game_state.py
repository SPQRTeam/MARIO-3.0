import argparse
from pathlib import Path
import pandas as pd
import src.utils as utils

def merge_gamestate(sincrolog_df, gc_fixed_penalties, section_name, future_offset=500):
    min_gt = gc_fixed_penalties['gametime'].min()
    max_gt = gc_fixed_penalties['gametime'].max()

    df = sincrolog_df[
        (sincrolog_df['timestamp_ms'] >= max(0, min_gt - future_offset)) &
        (sincrolog_df['timestamp_ms'] <= max_gt)
    ].copy().reset_index(drop=True)

    gc_states = utils.get_gc_state_at_time_VECTOR(
        gc_fixed_penalties,
        df,
        future_offset=future_offset,
    )

    assert gc_states['gametime'].notna().all(), f"Missing gamestate match in {section_name}"

    df.insert(df.columns.get_loc('playing'), 'gamestate', gc_states['gamestate'])
    return df


def main(section_name, config):
    print(f"Retro-stating {section_name}")

    paths = config.get_paths(gc_section_name=section_name)

    gc_fixed_penalties = pd.read_csv(paths.gc_post_step3_csv)
    sincrolog_df = pd.read_csv(paths.merged_csv)

    merged_df = merge_gamestate(sincrolog_df, gc_fixed_penalties, section_name)

    paths.merged_csv.rename(paths.merged_csv.with_name("merged.csv.OLD.NO.STATE"))
    merged_df.to_csv(paths.merged_csv, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=None, help="Path to config.yaml (default: ./config.yaml)")
    parser.add_argument('--game-name', '--game', '-g', type=str, default=None, help="Name of the game to work with (a directory in data/). If unspecified, will use the last one used in this project.")
    parser.add_argument('--sections', '-s', nargs='+', help="Sections to work with. ONLY THE NUMBERS OR LETTERS. Defaults to all.")
    args = parser.parse_args()
    args.streaming = False  # for MarioConfig compatibility
    args.verbose = False  # for MarioConfig compatibility

    config = utils.MarioConfig.from_yaml(args, update_game_history=False)
    paths = config.get_paths()
    section_names = utils.get_section_names_to_do(paths.game_dir, config.dir_names.gc_section_prefix, args.sections)
    for sn in section_names:
        main(sn, config)

import argparse
import json
import numpy as np
from pathlib import Path
import pandas as pd
import src.post_process.sincrolog.step3_penalties as step3
import src.utils as utils

# let me add a little check to reduce the chance of undoing the retrofit by executing it twice.
# It's pretty weak, but somewhat indicative: since most robots face forward in Set (theta close to 0),
# if the robots of the flip_team have theta closer to 180° as they begin Playing
# then it's likely their orientation has already been corrected.
def might_be_already_thetaflipped(df, gc_flip_team):
    # this assumes the sincrolog CSV starts at the beginning of Playing,
    # skipping the initial Ready and Set.
    # It's currently true, I have no reason to expect this to change in the future,
    # and this script will have a short lifetime, but still, it's worth noting
    first_frames = df[df.timestamp_ms <= 500]
    flip_team_thetas = first_frames[first_frames.team == gc_flip_team]["robot_theta"]
    # assumes normalized angles in [-pi, pi]
    possibly_uncorrected_thetas = np.count_nonzero(flip_team_thetas.between(-np.pi/2, np.pi/2))
    return possibly_uncorrected_thetas / len(flip_team_thetas) < 0.5


def retrofit_step4(section_name, config):
    print(f"Retro-thetaing {section_name}")
    paths = config.get_paths(gc_section_name=section_name)

    # gc_fixed_penalties = pd.read_csv(paths.gc_post_step3_csv)
    sincrolog_df = pd.read_csv(paths.merged_csv)
    with open(paths.section_params, 'r') as f:
        params = json.load(f)
    gc_flip_team = params["manual"]["gc_flip_team"]

    if might_be_already_thetaflipped(sincrolog_df, gc_flip_team):
        print(f"{config.game_name}/{section_name}: The thetas of the flip team look like they might have already been flipped. The operation will continue, but you may want to investigate and possibly restore the .OLD.NO.THETA. You can also just run this again, the operation is the inverse of itself (short of floating-point errors).")

    flip_team_mask = sincrolog_df['team'] == gc_flip_team  # cache to simplify the coming expressions
    sincrolog_df.loc[flip_team_mask, 'robot_theta'] %= 2 * np.pi
    sincrolog_df.loc[flip_team_mask, 'robot_theta'] -= np.pi

    paths.merged_csv.rename(paths.merged_csv.with_name("merged.csv.OLD.NO.THETA"))
    sincrolog_df.to_csv(paths.merged_csv, index=False)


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
        # step3 is rather fast, so it's best to just call it normally rather than engineering a retrofit
        step3.main(sn, config)
        # step4 is much slower, so a specialized retrofit is in order
        retrofit_step4(sn, config)

import ast
import numpy as np
import pandas as pd

import src.post_process.sincrolog.s2_src.interpolate_ball as ball_interpolation
import src.post_process.sincrolog.s2_src.interpolate_robot as robot_interpolation
import src.post_process.sincrolog.s2_src.process_colors as colors

def main(section_name, config):
    paths = config.get_paths(mario_section_name=section_name)
    df = pd.read_csv(
        paths.mario_csv,
        dtype={"frame": np.int64, "id": np.int32},
        converters={"bounding_box_in_image_space": ast.literal_eval},
    )

    # erase all track ids for the ball: there is only one ball, after all
    # TODO this line is still untested, I just added it after noticing,
    # while restoring nao vision, that there's a fallback from volov8 to v12
    # that may introduce ids different than -1 for the ball.
    # the test is postponed to the next use of sincrolog.
    df[df.type == "ball"].id = -1


    # ROBOT PERSISTENCE CRITERION
    # (while ball tracking is already pretty weak on its own in this version of MARIO)
    first_rows = df.drop_duplicates("id")
    robot_ids = first_rows.loc[first_rows["type"] == "robot", "id"]
    counts = df["id"].value_counts()
    short_ids = counts.index[counts < config.min_robot_persistence_frames]
    ids_to_drop = short_ids.intersection(robot_ids)
    df = df[~df["id"].isin(ids_to_drop)]

    df = colors.go(df, config, section_name)
    df = ball_interpolation.go(df, config)
    df = robot_interpolation.go(df, config)

    reordered_columns = list(df.columns)
    reordered_columns.remove("bounding_box_in_image_space")
    reordered_columns.append("bounding_box_in_image_space")
    df = df.reindex(columns=reordered_columns)

    # this is just for diffing, can be commented out for performance
    def format_sorted_set(x):
        if not isinstance(x, set):
            return x
        if not x:
            return "set()"
        return "{" + ", ".join(repr(el) for el in sorted(x)) + "}"
    df["color"] = df["color"].apply(format_sorted_set)

    df.to_csv(paths.mario_post_step2_csv, header=True, index=False)

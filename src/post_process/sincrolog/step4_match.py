import tqdm
import ast
import pandas as pd
from src.post_process.sincrolog.s4_src.match_data_gc import GCLightweightDS
from src.post_process.sincrolog.s4_src.match_data_mario import MarioLightweightDS
import src.post_process.sincrolog.s4_src.match_robot as match_robot
import json
import src.utils as utils

import logging
logger = logging.getLogger(__name__)


def merge_robots(gc_data, mario_data, time_limit, team_map, config, section_name):
    results = []

    ball_x = None
    ball_y = None

    valid_frame_count = mario_data.count_frames_in_range(0, gc_data.max_gametime)
    logger.info(f"--- Inizio Merge Robots ({valid_frame_count} frames) ---")

    robot_matcher = match_robot.RobotMatcher(
        gc_data=gc_data,
        mario_data=mario_data,
        team_map=team_map,
        config=config,
    )

    logger.info("\n[DEBUG] ASSEGNAZIONI INIZIALI:")
    for robot_key, mario_id in robot_matcher.assignments.items():
        logger.info(f"  Robot {robot_key} → MARIO ID {mario_id}")
    logger.info(f"GC only (senza assegnazione): {robot_matcher.gc_only}\n")

    frames_tqdm = tqdm.tqdm(mario_data.iter_frames(), total=len(mario_data), desc=f"step4 for {section_name}")
    for mario_frame in frames_tqdm:
        frame_n = mario_frame.frame
        timestamp = mario_frame.timestamp
        frames_tqdm.set_postfix_str(f"gametime: {timestamp/1000:.2f}s", refresh=False)
        if time_limit > 0 and timestamp > time_limit * 1000:
            break
        if timestamp < 0 or timestamp > gc_data.max_gametime:
            continue

        gc_state = gc_data.state_at(timestamp)

        robot_matcher.update(gc_state, mario_frame)

        if gc_state.is_empty:
            continue

        global_playing = gc_state.is_playing

        if mario_frame.ball is not None:
            ball_x, ball_y = mario_frame.ball.x, mario_frame.ball.y

        for robot_key, gc_robot in gc_state.robots.items():
            final_x, final_y = gc_robot.x, gc_robot.y
            position_source = 'gc'
            bounding_box_in_image_space = "()"

            mario_id = robot_matcher.assignments.get(robot_key, None)
            if mario_id is not None:
                mario_robot = mario_frame.robots.get(mario_id, None)
                if mario_robot is not None:
                    final_x, final_y = mario_robot.x, mario_robot.y
                    bounding_box_in_image_space = mario_robot.bbox
                    position_source = 'mario'
                # there used to be a 'gc_mario_gap' for position_source if mario_id is not None but mario_robot is None,
                # that is not represented as a 'gc' row with a non-null mario_id

            flipped_flag = robot_matcher.gc_flipped_state.get(robot_key, False)

            results.append({
                'timestamp_ms': timestamp, 'frame_n': frame_n, 'team': gc_robot.team, 'player': gc_robot.player, 'mario_id': mario_id,
                'robot_x': final_x, 'robot_y': final_y, 'robot_theta': gc_robot.theta,
                'ball_x': ball_x, 'ball_y': ball_y, 'ball_age': gc_robot.ballage,
                'robot_ball_x': gc_robot.ballx, 'robot_ball_y': gc_robot.bally,
                'fallen': gc_robot.fallen, 'penalized': gc_robot.penalized,
                'gamestate': gc_robot.gamestate, 'playing': global_playing,
                'position_source': position_source,
                'bounding_box_in_image_space': bounding_box_in_image_space,
                'flipped': flipped_flag
            })

    logger.info("--- Merge Manuale Completato ---")
    return pd.DataFrame(results), pd.DataFrame(robot_matcher.break_events)



def main(section_name, time_limit, config):

    paths = config.get_paths(gc_section_name=section_name)

    paths.sincrolog_output_dir.mkdir(parents=True, exist_ok=True)

    with open(paths.section_params, 'r') as f:
        params = json.load(f)

    paths = config.get_paths(gc_section_name=section_name, mario_section_name=params["manual"]["mario_half_name"])

    team_map = utils.extract_team_mapping_from_yaml(paths.gameinfo)

    match_robot.setup_logger(paths, level=config.logging.level)

    mario_df = pd.read_csv(paths.mario_post_step2_csv)
    unique_colors = {s: ast.literal_eval(s) for s in mario_df["color"].unique()}
    mario_df["color"] = mario_df["color"].map(unique_colors)

    mario_df["videotime"] = (mario_df.frame / config.processing.fps) * 1000
    mario_df["gametime"] = mario_df.videotime - params["manual"]["mario_start_time"]

    try:
        gc_fixed_penalties = pd.read_csv(paths.gc_post_step3_csv)
    except pd.errors.EmptyDataError:
        print("This section has no GC data, there is nothing to merge")
        print("Maybe it was such a small section that it had no playing? Who knows.")
        print("Anyways, bye")
        pd.DataFrame().to_csv(paths.merged_csv, index=False)
        return

    gc_data = GCLightweightDS(gc_fixed_penalties)
    mario_data = MarioLightweightDS(mario_df, vision_config=config.vision_config)

    merged_df, break_df = merge_robots(gc_data, mario_data, time_limit, team_map, config, section_name)
    # TODO sincrolog the ball sometime (and decide which should be made first so the other can use the first maybe)

    logger.info(f"[CONFIG] Salvando output in: {paths.merged_csv}")
    merged_df.to_csv(paths.merged_csv, index=False)

    if not break_df.empty:
        # Ordina per timestamp per cronologia
        break_df = break_df.sort_values('timestamp_ms').reset_index(drop=True)
        break_df.to_csv(paths.breaks_csv, index=False)

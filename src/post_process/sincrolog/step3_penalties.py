import math
import pandas as pd
import numpy as np
import json

import logging
logger = logging.getLogger(__name__)

def find_gc_start_time(gc_df, gc_validity_start_time):
    # returns a column with the time in the csv for which it is greater than or equal to that of the initial whistle and the condition if
    # the robots are actually starting to play
    valid = (gc_df.gctime >= gc_validity_start_time) & (gc_df.playing)
    if not valid.any():
        return None
    return gc_df[valid].iloc[0].gctime

def crash_condition(gc_df, max_absence_time=20000):
    """
    If a robot is not detected for more than 20 seconds, consider it penalized from the very first moment it stops being detected.
    """
    corrected_gc_df = gc_df.copy()
    gc_df_filtered = gc_df[gc_df.gametime >= 0]

    logger.info(f"\n[CRASHED ROBOT] Robot absent for {max_absence_time/1000:.1f} seconds...")

    if gc_df_filtered.empty:
        return corrected_gc_df

    game_end_time = gc_df_filtered["gametime"].max()

    for (team, player), robot_history in gc_df_filtered.groupby(["team", "player"], sort=False):
        if len(robot_history) < 2:
            continue

        robot_key = (team, player)
        times = np.sort(robot_history["gametime"].to_numpy())
        gap_indices = np.flatnonzero(np.diff(times) > max_absence_time)
        final_absence = game_end_time - times[-1]
        has_final_crash = final_absence > max_absence_time

        if len(gap_indices) == 0 and not has_final_crash:
            continue

        robot_mask = (corrected_gc_df.team == team) & (corrected_gc_df.player == player)

        for idx in gap_indices:
            crash_start_time = times[idx]
            crash_end_time = times[idx + 1]
            absence_duration = crash_end_time - crash_start_time

            logger.info(f"Robot {robot_key}: CRASHED from {crash_start_time/1000:.1f}s to {crash_end_time/1000:.1f}s (absence of {absence_duration/1000:.1f}s)")

            # Mark all records from the moment of the crash until the return as penalized
            crash_mask = robot_mask & (corrected_gc_df.gametime >= crash_start_time) & (corrected_gc_df.gametime < crash_end_time)

            records_penalized = crash_mask.sum()
            logger.info(f"{records_penalized} records marked as penalized during the absence")

            corrected_gc_df.loc[crash_mask, 'penalized'] = True

        # Check if the robot disappears permanently at the end
        if has_final_crash:
            last_seen_time = times[-1]
            logger.info(f"Robot {robot_key}: CRASHED DEFINITIVELY from {last_seen_time/1000:.1f}s to the end")

            # Mark all records as penalized from the final crash moment onward.
            crash_mask = robot_mask & (corrected_gc_df.gametime >= last_seen_time)

            records_penalized = crash_mask.sum()
            logger.info(f" {records_penalized} records marked as penalized from the final crash")

            corrected_gc_df.loc[crash_mask, 'penalized'] = True

    return corrected_gc_df

def exclude_robots_from_gc(gc_df, exclusions):
    """
    Esclude robot specifici dal dataset GC in determinati intervalli di tempo.

    Args:
        gc_df: DataFrame con i dati GC
        exclusions: Lista di dict con formato:
                   [{'team_number': int, 'player_number': int, 'start_time': ms, 'end_time': ms, 'reason': str}]

    Returns:
        DataFrame: gc_df filtrato senza i robot esclusi negli intervalli specificati
    """
    if not exclusions:
        return gc_df

    gc_df = gc_df.copy()

    logger.info(f"\n[ROBOT EXCLUSIONS] Applying {len(exclusions)} exclusions...")

    for exclusion in exclusions:
        team = exclusion['team_number']
        player = exclusion['player_number']
        start_time = exclusion['start_time']
        end_time = exclusion['end_time']
        reason = exclusion.get('reason', 'No reason provided')

        # Maschera per identificare le righe da escludere
        exclusion_mask = (
            (gc_df.team == team) &
            (gc_df.player == player) &
            (gc_df.gametime >= start_time) &
            (gc_df.gametime <= end_time)
        )

        excluded_count = exclusion_mask.sum()
        logger.info(f"  → Excluding robot (team={team}, player={player}) from {start_time/1000:.2f}s to {end_time/1000:.2f}s")
        logger.info(f"    Reason: {reason}")
        logger.info(f"    Records excluded: {excluded_count}")

        # Rimuovi le righe che corrispondono ai criteri di esclusione
        gc_df = gc_df[~exclusion_mask]

    return gc_df

def filter_gc_after_penalty(gc_df, min_movement=500):
    """
    Removes GC records of robots that exit penalty but have not yet relocalized.
    A robot is considered "non-relocalized" if its position does not change significantly
    compared to the last position during the penalty.

    Args:
        gc_df: gc DataFrame
        min_movement: Minimum distance in mm to consider a robot "relocalized"

    Returns:
        DataFrame: gc_df filtered without the records of non-relocalized robots post-penalty
    """
    gc_df = gc_df.copy()
    gc_df_filtered = gc_df[gc_df.gametime >= 0]

    logger.info(f"\n[NON-RELOCALIZED ROBOTS] Detecting robots not relocalized after penalty...")

    records_to_remove = []

    for (team, player), robot_history in gc_df_filtered.groupby(["team", "player"], sort=False):
        # this needs at least two points in time to make sense
        if len(robot_history) < 2:
            continue

        # if the robot was never penalized then there's nothing to do
        penalized = robot_history["penalized"].to_numpy()
        if not penalized.any():
            continue

        robot_key = (team, player)
        gametimes = robot_history["gametime"].to_numpy()
        xs = robot_history["x"].to_numpy()
        ys = robot_history["y"].to_numpy()
        idx_vals = robot_history.index.to_numpy()

        if not (gametimes[:-1] <= gametimes[1:]).all():
            order = np.argsort(gametimes, kind="mergesort")
            gametimes = gametimes[order]
            penalized = penalized[order]
            xs = xs[order]
            ys = ys[order]
            idx_vals = idx_vals[order]

        pen_x = None
        pen_y = None
        penalty_end_time = None

        for i in range(len(gametimes)):
            is_penalized = penalized[i]
            x = xs[i]
            y = ys[i]
            current_time = gametimes[i]

            if is_penalized:
                # Save the last position during penalty
                pen_x = x
                pen_y = y
                penalty_end_time = None  # Reset
            elif pen_x is not None and penalty_end_time is None:
                # The robot has just exited the penalty
                penalty_end_time = current_time
                logger.info(f"Robot {robot_key}: exited penalty at {penalty_end_time/1000:.2f}s")
                logger.info(f"Last penalty position: ({pen_x:.1f}, {pen_y:.1f})")

            # If the robot has exited the penalty but has not yet moved
            if penalty_end_time is not None and not is_penalized:
                movement = math.hypot(x - pen_x, y - pen_y)

                if movement < min_movement:
                    # The robot has not yet moved enough - remove this record
                    records_to_remove.append(idx_vals[i])
                else:
                    # The robot has moved enough - it is re-localized
                    logger.info(f"Robot {robot_key} relocalized at {current_time/1000:.2f}s (moved {movement:.1f}mm)")
                    pen_x = None
                    pen_y = None
                    penalty_end_time = None

    if records_to_remove:
        logger.info(f"Removing {len(records_to_remove)} non-relocalized records")
        gc_df = gc_df.drop(records_to_remove)
    else:
        logger.info(f"No non-relocalized records found")

    return gc_df

def main(section_name, config):

    paths = config.get_paths(gc_section_name=section_name)
    gc_df = pd.read_csv(paths.gc_raw_csv)

    if not paths.section_params.exists():
        with open(paths.section_params, 'w') as f:
            f.write("{\n\n}")
        print(f"{paths.section_params.relative_to(paths.game_dir)} does not exist! Created it for convenience, but do fill it!")
        return

    with open(paths.section_params, 'r') as f:
        params = json.load(f)
    gc_flip_team = params["manual"]["gc_flip_team"]

    # gc_validity_start_time is read from the configuration json file
    gc_start_time = find_gc_start_time(gc_df, params["manual"]["gc_validity_start_time"])
    logger.info(f"[DEBUG] gc_start_time: {gc_start_time}")

    if gc_start_time is None:
        final_corrected_gc_df = pd.DataFrame([])
    else:
        # save the new gc_start_time in a new field
        gc_df["gametime"] = gc_df.gctime - gc_start_time
        logger.info("[DEBUG] Primi valori GC:")
        logger.info(gc_df[["gctime", "gametime", "playing"]].head(10))
        # COORDINATE TRANSFORMATION: flip the poses of one team
        if gc_flip_team is not None:
            flip_team_mask = gc_df['team'] == gc_flip_team  # cache to simplify the coming expressions
            # flipping x,y means center symmetry
            gc_df.loc[flip_team_mask, ['x', 'y']] *= -1
            # likewise theta needs to be flipped too (i.e. rotated by 180°)
            gc_df.loc[flip_team_mask, 'theta'] %= 2 * np.pi
            gc_df.loc[flip_team_mask, 'theta'] -= np.pi
            # ball needs no adjustment, it's relative

        params['calculated_gc_start_time'] = float(gc_start_time)
        with open(paths.section_params, 'w', encoding='utf-8') as f:
            json.dump(params, f, indent=4, ensure_ascii=False)

        # APPLY ROBOT EXCLUSIONS (BEFORE crash detection)
        robot_exclusions = params["manual"].get("robot_exclusions", [])
        if robot_exclusions:
            gc_df = exclude_robots_from_gc(gc_df, robot_exclusions)

        # CONSIDER ROBOT CRASHES
        final_corrected_gc_df = crash_condition(gc_df, max_absence_time=20000)
        final_corrected_gc_df = filter_gc_after_penalty(final_corrected_gc_df, min_movement=500)
    logger.info(f"[CONFIG] Saving output to: {paths.gc_post_step3_csv}")
    final_corrected_gc_df.to_csv(paths.gc_post_step3_csv, index=False)

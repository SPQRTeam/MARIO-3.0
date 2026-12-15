import pandas as pd

from .interpolation_generics import interpolate_moving, get_velocity

def _get_robot(robotdf_by_frame, frame):
    if frame not in robotdf_by_frame.index:
        return None
    return robotdf_by_frame.loc[frame]

def _process_robot(robotdf, config):
    robotdf_by_frame = robotdf.set_index('frame')
    assert robotdf_by_frame.index.is_unique, "By construction there should be only 1 detection per of a specific robot id per frame"
    frames_with_robot = robotdf_by_frame.index.to_numpy()
    interpolation_rows = []

    for i in range(len(frames_with_robot) - 1):
        frame1 = frames_with_robot[i]
        frame2 = frames_with_robot[i + 1]
        dt = frame2 - frame1

        # wanna handle cases where the robot disappears
        if dt <= 1 or dt > config.max_frames_for_robot_interp:
            continue

        robot1 = _get_robot(robotdf_by_frame, frame1)
        robot2 = _get_robot(robotdf_by_frame, frame2)
        assert robot1 is not None and robot2 is not None

        vel1 = get_velocity(robotdf_by_frame, frame1, -1, config.mario_postprocessing.max_frame_lookup_for_velocity, _get_robot)
        vel2 = get_velocity(robotdf_by_frame, frame2, 1, config.mario_postprocessing.max_frame_lookup_for_velocity, _get_robot)
        interpolate_moving(frame1, robot1, vel1, frame2, robot2, vel2, interpolation_rows)

    return interpolation_rows

def go(df, config):
    print(config.max_frames_for_robot_interp)
    allbotsdf = df[df['type'] == 'robot']
    interpolation_rows = []
    for _, robotdf in allbotsdf.groupby('id', sort=False):
        interpolation_rows.extend(_process_robot(robotdf, config))

    df = pd.concat([df, pd.DataFrame(interpolation_rows)])
    df.sort_values(by=["frame", "type"], axis=0, inplace=True, ignore_index=True)
    return df

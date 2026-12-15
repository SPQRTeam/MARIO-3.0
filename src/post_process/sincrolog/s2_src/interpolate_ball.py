import numpy as np
import pandas as pd

from .interpolation_generics import interpolate_still, interpolate_moving, get_velocity, _pos

def _get_ball(balldf_by_frame, frame):
    if frame not in balldf_by_frame.index:
        return None
    return balldf_by_frame.loc[frame]

def go(df, config):
    balldf = df[df['type'] == 'ball']
    # need a smarter idea to handle cases with multiple detections
    balldf_by_frame = balldf.drop_duplicates(subset='frame', keep='first').set_index('frame')
    frames_with_ball = balldf_by_frame.index.to_numpy()

    max_frames_for_ball_interp = max(config.max_frames_for_moving_ball_interp, config.max_frames_for_still_ball_interp)
    interpolation_rows = []
    for i in range(len(frames_with_ball) - 1):
        frame1 = frames_with_ball[i]
        frame2 = frames_with_ball[i + 1]
        dt = frame2 - frame1

        # wanna handle cases where the ball disappears
        if dt <= 1 or dt > max_frames_for_ball_interp:
            continue

        ball1 = _get_ball(balldf_by_frame, frame1)
        ball2 = _get_ball(balldf_by_frame, frame2)
        assert ball1 is not None and ball2 is not None

        # if the disappearance is short enough, fill in missing frames via interpolation
        if dt <= config.max_frames_for_moving_ball_interp:
            vel1 = get_velocity(balldf_by_frame, frame1, -1, config.mario_postprocessing.max_frame_lookup_for_velocity, _get_ball)
            vel2 = get_velocity(balldf_by_frame, frame2, 1, config.mario_postprocessing.max_frame_lookup_for_velocity, _get_ball)
            interpolate_moving(frame1, ball1, vel1, frame2, ball2, vel2, interpolation_rows)

        # if the ball remained still, fill in the missing frames by having it remain still
        elif dt <= config.max_frames_for_still_ball_interp:
            dist = np.linalg.norm(_pos(ball1) - _pos(ball2))
            if dist <= config.mario_postprocessing.max_field_dist_for_still_ball_interp:
                interpolate_still(ball1, ball2, dt, frame1, interpolation_rows)

    df = pd.concat([df, pd.DataFrame(interpolation_rows)])
    df.sort_values(by=["frame", "type"], axis=0, inplace=True, ignore_index=True)
    return df

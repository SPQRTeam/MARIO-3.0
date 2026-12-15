import numpy as np
import pandas as pd

from .interpolation_generics import interpolate_still, interpolate_moving, get_velocity, _pos

def _get_ball(balldf, frame):
    ball = balldf[balldf['frame'] == frame]
    if ball.empty:
        return None
    ball = ball.iloc[0]  # need a smarter idea to handle cases with multiple detections
    return ball

def go(df, config):
    balldf = df[df['type'] == 'ball']
    frames_with_ball = balldf['frame'].unique()
    interpolation_rows = []
    for i in range(len(frames_with_ball) - 1):
        frame1 = frames_with_ball[i]
        frame2 = frames_with_ball[i+1]
        dt = frame2 - frame1

        # wanna handle cases where the ball disappears
        if dt <= 1:
            continue

        ball1 = _get_ball(balldf, frame1)
        ball2 = _get_ball(balldf, frame2)
        assert ball1 is not None and ball2 is not None
        dist = np.linalg.norm(_pos(ball1) - _pos(ball2))

        # if the disappearance is short enough, fill in missing frames via interpolation
        if dt <= config.max_frames_for_moving_ball_interp:
            vel1 = get_velocity(balldf, frame1, -1, config.mario_postprocessing.max_frame_lookup_for_velocity, _get_ball)
            vel2 = get_velocity(balldf, frame2, 1, config.mario_postprocessing.max_frame_lookup_for_velocity, _get_ball)
            interpolate_moving(frame1, ball1, vel1, frame2, ball2, vel2, interpolation_rows)

        # if the ball remained still, fill in the missing frames by having it remain still
        elif dist <= config.mario_postprocessing.max_field_dist_for_still_ball_interp and dt <= config.max_frames_for_still_ball_interp:
            interpolate_still(ball1, ball2, dt, frame1, interpolation_rows)

    df = pd.concat([df, pd.DataFrame(interpolation_rows)])
    df.sort_values(by=["frame", "type"], axis=0, inplace=True, ignore_index=True)
    return df


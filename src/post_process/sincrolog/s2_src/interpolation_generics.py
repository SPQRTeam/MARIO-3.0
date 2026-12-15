import numpy as np

def _pos(row):  # readability
    return np.array((row["field_x"], row["field_y"]), dtype=float)

# find instant velocity, i.e. use only the indicated frame and a close one in the specified scan direction.
# the ball is too unpredictable for any average.
def get_velocity(balldf, frame, scan_dir, delta_frame, pos_getter):
    # setup
    indicated_ball = pos_getter(balldf, frame)
    other_ball = None
    assert scan_dir==1 or scan_dir==-1
    assert indicated_ball is not None

    # find next ball
    while other_ball is None and delta_frame > 0:
        other_ball = pos_getter(balldf, frame + delta_frame*scan_dir)
        delta_frame -= 1
    delta_frame += 1

    # calculate velocity
    if other_ball is None:
        return None
    delta_pos = scan_dir * (_pos(other_ball) - _pos(indicated_ball))
    return delta_pos / delta_frame

def _template(ball1):
    return {
        # frame to be specified
        "id": ball1.id,
        "type": ball1.type,
        "color": ball1.color,
        # field_x and field_y to be specified
        "bounding_box_in_image_space": (-1,-1,-1,-1),
    }

def _jump_interp(p1, p2, alpha):
    return p1 if alpha < 0.5 else p2

# I'm kinda reimplementing scipy but for two points and such small gaps this is faster and I have a lot of data
def _hermite_interp(frame1, p1, v1, frame2, p2, v2):
    dt = float(frame2 - frame1)
    inv_dt = 1.0 / dt
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    vx1, vy1 = float(v1[0]) * dt, float(v1[1]) * dt
    vx2, vy2 = float(v2[0]) * dt, float(v2[1]) * dt

    def interp(frame):
        s = (frame - frame1) * inv_dt
        s2 = s * s
        s3 = s2 * s
        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + s
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2
        return (
            h00 * x1 + h10 * vx1 + h01 * x2 + h11 * vx2,
            h00 * y1 + h10 * vy1 + h01 * y2 + h11 * vy2,
        )

    return interp

def _linear_interp(frame1, p1, frame2, p2):
    inv_dt = 1.0 / (frame2 - frame1)
    x1, y1 = float(p1[0]), float(p1[1])
    dx = float(p2[0]) - x1
    dy = float(p2[1]) - y1

    def interp(frame):
        s = (frame - frame1) * inv_dt
        return (x1 + s * dx, y1 + s * dy)

    return interp

def interpolate_moving(frame1, ball1, vel1, frame2, ball2, vel2, output):
    dt = frame2 - frame1
    p1 = _pos(ball1)
    p2 = _pos(ball2)
    if vel1 is not None and vel2 is not None:
        # Memo: there's also Hermite RBF interp if we wanna implement it
        # https://stackoverflow.com/questions/75560981/how-to-interpolate-position-using-velocity-and-position-samples#79699137
        interpolator = _hermite_interp(frame1, p1, vel1, frame2, p2, vel2)
    else:
        # linear interpolation fallback
        interpolator = _linear_interp(frame1, p1, frame2, p2)
    base = _template(ball1)
    for i in range(1, dt):
        x, y = interpolator(frame1+i)
        newdata = base.copy()
        newdata["frame"] = frame1 + i
        newdata["field_x"] = x
        newdata["field_y"] = y
        output.append(newdata)

def interpolate_still(ball1, ball2, dt, frame1, output):
    p1 = _pos(ball1)
    p2 = _pos(ball2)
    base = _template(ball1)
    for i in range(1, dt):
        x, y = _jump_interp(p1, p2, i/dt)
        newdata = base.copy()
        newdata["frame"] = frame1 + i
        newdata["field_x"] = x
        newdata["field_y"] = y
        output.append(newdata)

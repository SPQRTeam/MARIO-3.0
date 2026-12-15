import numpy as np

def _pos(row):  # readability
    return np.array((row["field_x"], row["field_y"]), dtype=float)

# find instant velocity, i.e. use only the indicated frame and a close one in the specified scan direction.
# the ball is too unpredictable for any average, and the robots even more so.
def get_velocity(df, frame, scan_dir, delta_frame, pos_getter):
    # setup
    indicated = pos_getter(df, frame)
    other = None
    assert scan_dir==1 or scan_dir==-1
    assert indicated is not None

    # find next ball/robot
    while other is None and delta_frame > 0:
        other = pos_getter(df, frame + delta_frame*scan_dir)
        delta_frame -= 1
    delta_frame += 1

    # calculate velocity
    if other is None:
        return None
    delta_pos = scan_dir * (_pos(other) - _pos(indicated))
    return delta_pos / delta_frame

def _template(row):
    return {
        # frame to be specified
        "id": row["id"],
        "type": row["type"],
        "color": row["color"],
        # field_x and field_y to be specified
        "bounding_box_in_image_space": (-1,-1,-1,-1),
    }

def _jump_interp(pos1, pos2, alpha):
    return pos1 if alpha < 0.5 else pos2

# I'm kinda reimplementing scipy but for two points and such small gaps this is faster and I have a lot of data
def _hermite_interp(frame1, pos1, vel1, frame2, pos2, vel2):
    dt = float(frame2 - frame1)
    inv_dt = 1.0 / dt
    x1, y1 = float(pos1[0]), float(pos1[1])
    x2, y2 = float(pos2[0]), float(pos2[1])
    vx1, vy1 = float(vel1[0]) * dt, float(vel1[1]) * dt
    vx2, vy2 = float(vel2[0]) * dt, float(vel2[1]) * dt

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

def _linear_interp(frame1, pos1, frame2, pos2):
    inv_dt = 1.0 / (frame2 - frame1)
    x1, y1 = float(pos1[0]), float(pos1[1])
    dx = float(pos2[0]) - x1
    dy = float(pos2[1]) - y1

    def interp(frame):
        s = (frame - frame1) * inv_dt
        return (x1 + s * dx, y1 + s * dy)

    return interp

def interpolate_moving(frame1, row1, vel1, frame2, row2, vel2, output):
    dt = frame2 - frame1
    pos1 = _pos(row1)
    pos2 = _pos(row2)
    if vel1 is not None and vel2 is not None:
        # Memo: there's also Hermite RBF interp if we wanna implement it
        # https://stackoverflow.com/questions/75560981/how-to-interpolate-position-using-velocity-and-position-samples#79699137
        interpolator = _hermite_interp(frame1, pos1, vel1, frame2, pos2, vel2)
    else:
        # linear interpolation fallback
        interpolator = _linear_interp(frame1, pos1, frame2, pos2)
    base = _template(row1)
    for i in range(1, dt):
        x, y = interpolator(frame1+i)
        newdata = base.copy()
        newdata["frame"] = frame1 + i
        newdata["field_x"] = x
        newdata["field_y"] = y
        output.append(newdata)

def interpolate_still(row1, row2, dt, frame1, output):
    pos1 = _pos(row1)
    pos2 = _pos(row2)
    base = _template(row1)
    for i in range(1, dt):
        x, y = _jump_interp(pos1, pos2, i/dt)
        newdata = base.copy()
        newdata["frame"] = frame1 + i
        newdata["field_x"] = x
        newdata["field_y"] = y
        output.append(newdata)

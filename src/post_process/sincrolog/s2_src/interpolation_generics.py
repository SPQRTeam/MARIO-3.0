import scipy

def _pos(row):  # readability
    return (row[["field_x", "field_y"]]).to_numpy()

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

def interpolate_moving(frame1, ball1, vel1, frame2, ball2, vel2, output):
    dt = frame2 - frame1
    if vel1 is not None and vel2 is not None:
        # Memo: there's also Hermite RBF interp if we wanna implement it
        # https://stackoverflow.com/questions/75560981/how-to-interpolate-position-using-velocity-and-position-samples#79699137
        interpolator = scipy.interpolate.CubicHermiteSpline(
            [frame1, frame2],
            [_pos(ball1), _pos(ball2)],
            [vel1, vel2],
        )
    else:
        # linear interpolation fallback
        interpolator = scipy.interpolate.make_interp_spline(
            [frame1, frame2],
            [_pos(ball1), _pos(ball2)],
            k=1,
        )
    for i in range(1, dt):
        p = interpolator(frame1+i)
        newdata = _template(ball1)
        newdata["frame"] = frame1 + i
        newdata["field_x"] = p[0]
        newdata["field_y"] = p[1]
        output.append(newdata)

def interpolate_still(ball1, ball2, dt, frame1, output):
    for i in range(1, dt):
        p = _jump_interp(_pos(ball1), _pos(ball2), i/dt)
        newdata = _template(ball1)
        newdata["frame"] = frame1 + i
        newdata["field_x"] = p[0]
        newdata["field_y"] = p[1]
        output.append(newdata)
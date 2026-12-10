from src.post_process.mariofield.globals import MariofieldGlobals

def process_frame_mario(frame, frame_idx, the_globals: MariofieldGlobals):
    timestamp = frame_idx / the_globals.fps * 1000 - the_globals.MARIO_START_TIME

    if the_globals.show_gc_field:
        the_globals.draw.warped_field(frame)

    # MARIO-robots
    for row in the_globals.mario_index.get(frame_idx, ()):
        if row.type == "robot":
            the_globals.draw.free_mario_bb(
                frame=frame,
                bounding_box=row.bounding_box_in_image_space,
                color=row.color,
                xy=(row.field_x, row.field_y),
                mario_id=row.id,
            )
        else:
            the_globals.draw.free_mario_bb(
                frame=frame,
                bounding_box=row.bounding_box_in_image_space,
                color=row.color,
            )

    # GC-robots
    for row in the_globals.gc_index.at(timestamp):
        if row.penalized:
            continue
        the_globals.draw.small_gc_pose(
            frame=frame,
            xy=(row.x, row.y),
            color=the_globals.team_colors[row.team],
        )
from collections import defaultdict
import cv2 as cv

from src.post_process.mariofield.globals import MariofieldGlobals

# SIDE-EFFECT
def process_frame_fused(frame, frame_idx, the_globals: MariofieldGlobals):
    timestamp = frame_idx / the_globals.fps * 1000 - the_globals.MARIO_START_TIME

    if the_globals.show_gc_field:
        the_globals.draw.warped_field(frame)

    # assuming the info from the dataset is dense enough, otherwise this would need to be a persistent state
    is_flipped = defaultdict(lambda: False)

    # MARIO-robots
    for row in the_globals.sincrolog_index.at(timestamp):
        is_flipped[(row.team, row.player)] = row.flipped
        if row.position_source != "mario_dynamic":
            assert row.position_source == "gc_mario_gap" or "mario" not in row.position_source
            continue
        the_globals.draw.associated_mario_bb(
            frame=frame, 
            xy=(row.robot_x, row.robot_y),
            bounding_box=row.bounding_box_in_image_space,
            player_number=row.player,
            team_color=the_globals.team_colors[row.team],
        )
    
    penalized_nonflip_team = set()
    penalized_flip_team = set()

    # GC-robots
    for row in the_globals.gc_index.at(timestamp):
        if row.penalized:
            if row.team == the_globals.FLIP_TEAM:
                penalized_flip_team.add(row.player)
            else:
                penalized_nonflip_team.add(row.player)
            continue
        the_globals.draw.big_gc_pose(
            frame=frame,
            xy=(row.x, row.y),
            color=the_globals.team_colors[row.team],
            player_number=row.player,
            is_flipped=is_flipped[(row.team, row.player)],
            theta=row.theta,
        )

    if penalized_nonflip_team:
        color = the_globals.team_colors["nonflip"]
        cv.putText(frame, "Pen. "+" ".join(str(p) for p in sorted(penalized_nonflip_team)), (0, the_globals.height-the_globals.height//40), cv.FONT_HERSHEY_SIMPLEX, 2, color, 3)
    if penalized_flip_team:
        color = the_globals.team_colors["flip"]
        cv.putText(frame, "Pen. "+" ".join(str(p) for p in sorted(penalized_flip_team)), (the_globals.width//2, the_globals.height-the_globals.height//40), cv.FONT_HERSHEY_SIMPLEX, 2, color, 3)
    # ball
    # balls = sincrolog_ball_df[sincrolog_ball_df.timestamp_ms <= timestamp]
    # if not balls.empty:
    #         ball_row = balls.iloc[-1]
    #         if getattr(ball_row, "is_playing", True):
    #             if not math.isnan(ball_row.chosen_ball_x) and not math.isnan(ball_row.chosen_ball_y):
    #                 pos = draw.position_to_image_pipeline(ball_row.chosen_ball_x, ball_row.chosen_ball_y)
    #                 cv2_x(frame, pos, (20,20), (0, 255, 0), 2)  
    #             if not math.isnan(ball_row.mario_ball_x):
    #                 pos = draw.position_to_image_pipeline(ball_row.mario_ball_x, ball_row.mario_ball_y)
    #                 draw.centered_rect(frame, pos, (20,20), (255,255,255), 2)
    #             if not math.isnan(ball_row.gc_ball_x):
    #                 pos = draw.position_to_image_pipeline(ball_row.gc_ball_x, ball_row.gc_ball_y)
    #                 cv.circle(frame, pos, 20, (255,255,255), 2)
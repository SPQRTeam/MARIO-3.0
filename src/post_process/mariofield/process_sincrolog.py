from collections import defaultdict
import cv2 as cv

from src.post_process.mariofield.globals import MariofieldGlobals

# SIDE-EFFECT
# TODO mettere ottimizzazione degli index
def process_frame_sincrolog(frame, frame_idx, the_globals: MariofieldGlobals):
    timestamp = frame_idx / the_globals.fps * 1000 - the_globals.MARIO_START_TIME

    if the_globals.show_gc_field:
        the_globals.draw.warped_field(frame)

    is_flipped = defaultdict(lambda: False)
    is_associated = defaultdict(lambda: False)

    s_frame = the_globals.sincrolog_df[the_globals.sincrolog_df.frame_n == frame_idx]
    if s_frame.empty:
        return  # no data :(


    # MARIO-robots
    m_frame = the_globals.mario_df[the_globals.mario_df.frame == frame_idx]
    for _, m_row in m_frame.iterrows():
        s_row = s_frame[s_frame.mario_id == m_row.id]
        assert len(s_row) <= 1
        s_row = s_row.iloc[0] if not s_row.empty else None
        if s_row is not None and s_row.position_source == "mario_dynamic":
            is_flipped[(s_row.team, s_row.player)] = s_row.flipped
            is_associated[(s_row.team, s_row.player)] = True
            the_globals.draw.associated_mario_bb(
                frame=frame,
                xy=(s_row.robot_x, s_row.robot_y),
                bounding_box=s_row.bounding_box_in_image_space,
                player_number=s_row.player,
                team_color=the_globals.team_colors[s_row.team],
                theta=s_row.robot_theta,
            )
        else:
            assert s_row is None or s_row.position_source == "gc_mario_gap" or "mario" not in s_row.position_source
            the_globals.draw.free_mario_bb(
                frame=frame,
                bounding_box=m_row.bounding_box_in_image_space,
                color=m_row.color,
                xy=(m_row.field_x, m_row.field_y),
                mario_id=m_row.id,
            )
    
    penalized_nonflip_team = set()
    penalized_flip_team = set()

    # GC-robots
    g_frame = the_globals.gc_df[the_globals.gc_df.gametime <= timestamp].drop_duplicates(("player","team"), keep="last")
    for _, g_row in g_frame.iterrows():
        if g_row.penalized:
            if g_row.team == the_globals.FLIP_TEAM:
                penalized_flip_team.add(g_row.player)
            else:
                penalized_nonflip_team.add(g_row.player)
            continue
        s_row = s_frame[(s_frame["team"] == g_row.team) & (s_frame["player"] == g_row.player)]
        assert len(s_row) == 1, f"{frame_idx} {s_frame.timestamp_ms} {g_row.gametime} {g_row.team} {g_row.player} {s_row.position_source}"
        s_row = s_row.iloc[0]
        if is_associated[(g_row.team, g_row.player)]:
            assert s_row.position_source == "mario_dynamic"
            the_globals.draw.small_gc_pose(
                frame=frame,
                xy=(g_row.x, g_row.y),
                color=the_globals.team_colors[g_row.team],
            )
        else:
            assert "gc" in s_row.position_source, f"{s_row.timestamp_ms} {g_row.gametime} {s_row.team} {s_row.player} {s_row.position_source}"
            the_globals.draw.big_gc_pose(
                frame=frame,
                xy=(s_row.robot_x, s_row.robot_y),
                color=the_globals.team_colors[s_row.team],
                player_number=s_row.player,
                theta=s_row.robot_theta
            )

    if penalized_nonflip_team:
        color = the_globals.team_colors["nonflip"]
        cv.putText(frame, "Pen. "+" ".join(str(p) for p in sorted(penalized_nonflip_team)), (0, the_globals.height-the_globals.height//40), cv.FONT_HERSHEY_SIMPLEX, 2, color, 3)
    if penalized_flip_team:
        color = the_globals.team_colors["flip"]
        cv.putText(frame, "Pen. "+" ".join(str(p) for p in sorted(penalized_flip_team)), (the_globals.width//2, the_globals.height-the_globals.height//40), cv.FONT_HERSHEY_SIMPLEX, 2, color, 3)
    # ball if it gets sincro'd ........
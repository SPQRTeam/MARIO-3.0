import cv2 as cv

from src.utils.opencv_qt_fonts import ensure_opencv_qt_fonts

ensure_opencv_qt_fonts()

import multiprocessing
from multiprocessing.shared_memory import SharedMemory
import numpy as np
import pandas as pd
import ast
import json
import argparse
import math
import traceback
from collections import defaultdict
import math
import src.utils as utils
import tqdm
from pathlib import Path
from src.utils.drawing import Drawer, TEAM_COLORS
from src.vision.calibration import Calibration
import src.core.files_handling as files_module
from concurrent.futures import ThreadPoolExecutor
from src.vision.bounding_box import BoundingBox

from src.post_process.mariofield.globals import MariofieldGlobals
import src.post_process.mariofield.df_index as mariofield_indices
import src.post_process.mariofield.video_writer as mariofield_video_writers

# TODO mettere opzione per selezionare tra vecchio e nuovo video writer (l'opzione potrebbe chiamarsi gpu così non devo farlo troppo granulare e copre anche eventuale lettura accelerata)






# sorry but multiprocessing w/o globals is a major pain
def init(_gc_section_name):
    global cap, frame_count, out, working_files_tracker, gc_section_name, the_globals

    gc_section_name = _gc_section_name

    paths = config.get_paths(gc_section_name=_gc_section_name)
    working_files_tracker = files_module.TempWorkingFilesManager(paths.gc_section_dir)

    # Carica i parametri dal file di configurazione JSON
    with open(paths.section_params, 'r', encoding='utf-8') as f:
        params = json.load(f)

    mario_half_name = params["manual"]["mario_half_name"]

    paths = config.get_paths(gc_section_name=_gc_section_name, mario_section_name=mario_half_name)

    cap = cv.VideoCapture(str(paths.source_video))
    width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    # center loaded below
    frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv.CAP_PROP_FPS)
    assert round(fps)==30, f"fps expected to be 30 but actually is {fps}"

    if args.viz_mode == "fused":
        output_filename = "FUSIONVIZ.mp4"
    elif args.viz_mode == "mario":
        output_filename = "MARIOVIZ.mp4"
    else:
        output_filename = "SINCROLOGVIZ.mp4"
    out = mariofield_video_writers.FFmpegVideoWriter(
        working_files_tracker.register_and_get_twf(paths.sincrolog_output_dir / output_filename),
        fps,
        (width, height),
        codec="libx264_nvenc",
    )

    gc_df = pd.read_csv(paths.gc_post_step3_csv)
    gc_index = mariofield_indices.LatestStateIndex(gc_df, time_col="gametime", key_cols=("player", "team"))

    mario_df = pd.read_csv(
        paths.mario_post_step2_csv,
        converters={
            'bounding_box_in_image_space': ast.literal_eval,
            'color': ast.literal_eval,
        },
    )
    mario_index = mariofield_indices.build_frame_index(mario_df)

    if args.viz_mode in {"fused", "sincrolog"}:
        sincrolog_df = pd.read_csv(
            paths.merged_csv,
            converters={'bounding_box_in_image_space': ast.literal_eval},
        )
        sincrolog_index = mariofield_indices.LatestStateIndex(
            sincrolog_df, time_col="timestamp_ms", key_cols=("player", "team")
        )
        #sincrolog_ball_df = pd.read_csv(output_dir / "ball_dataset.csv")
        #sincrolog_ball_index = ...
    else:
        sincrolog_df = None
        sincrolog_index = None

    team_map = utils.extract_team_mapping_from_yaml(paths.gameinfo)
    flip_team = params["manual"]["gc_flip_team"]
    hcol = TEAM_COLORS[team_map.home_color]
    acol = TEAM_COLORS[team_map.away_color]

    the_globals = MariofieldGlobals(
        MARIO_START_TIME=params["manual"]["mario_start_time"],
        FLIP_TEAM=flip_team,
        team_colors={
            team_map.home: hcol,
            team_map.away: acol,
            "flip": hcol if flip_team == team_map.home else acol,
            "nonflip": hcol if flip_team != team_map.home else acol,
        },
        width=width,
        height=height,
        fps=fps,
        gc_df=gc_df,
        gc_index=gc_index,
        mario_df=mario_df,
        mario_index=mario_index,
        sincrolog_df=sincrolog_df,
        sincrolog_index=sincrolog_index,
        draw=Drawer(config, Calibration.load(paths.camera_calibration_npz)),
    )

def end():
    working_files_tracker.finalize_and_cleanup()



def _draw_associated_mario_bb(frame, x, y, bounding_box, player_number, team_number, theta=None):
    pos = the_globals.draw.position_to_image_pipeline(x, y)
    team_color = the_globals.team_colors[team_number]
    if theta is not None:
        the_globals.draw.heading_line(frame, pos, theta, length=40, color=team_color, thickness=4)
    the_globals.draw.centered_rect(frame, pos, (20,20), (0,255,255), -1)
    bb = BoundingBox.from_x1y1wh(*bounding_box).as_int()
    cv.rectangle(frame, (bb.x1, bb.y1), (bb.x2, bb.y2), (0,255,255), 2)
    text_pos = (pos[0]-10, pos[1]+10)
    cv.putText(frame, str(player_number), text_pos, cv.FONT_HERSHEY_SIMPLEX, 1, team_color, 2)
    cv.fillConvexPoly(frame, (np.array([[bb.x2-20, bb.y1+10], [bb.x2+21, bb.y1+2], [bb.x2+6, bb.y1-19]])), (0,255,255))
    cv.putText(frame, str(player_number), (bb.x2-5, bb.y1+5), cv.FONT_HERSHEY_SIMPLEX, 0.75, team_color, 2)

def _draw_free_mario_bb(frame, bounding_box, color, x=None, y=None, mario_id=None):
    bb = BoundingBox.from_x1y1wh(*bounding_box).as_int()
    the_globals.draw.multicolor_rect(frame, (bb.x1, bb.y1), (bb.x2, bb.y2), color, 1)
    if x is not None and y is not None:
        pos = the_globals.draw.position_to_image_pipeline(x, y)
        the_globals.draw.centered_rect(frame, pos, (5,5), (0,0,0), 1)
        if mario_id is not None:
            cv.putText(frame, str(mario_id), (bb.x1, bb.y1-5), cv.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 3)
            cv.putText(frame, str(mario_id), (bb.x1, bb.y1-5), cv.FONT_HERSHEY_SIMPLEX, 0.75, (0,0,0), 2)

def _draw_big_gc_pose(frame, x, y, player_number, team_number, is_flipped=False, theta=None):
    color = the_globals.team_colors[team_number]
    pos = the_globals.draw.position_to_image_pipeline(x, y, is_flipped)
    if theta is not None:
        the_globals.draw.heading_line(frame, pos, theta, length=35, color=color, thickness=4)
    cv.circle(frame, pos, 20, color, -1)
    text_pos = (pos[0]-10, pos[1]+10)
    cv.putText(frame, str(player_number), text_pos, cv.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    if is_flipped:
        the_globals.draw.flip_border(frame, pos, 20, 4)

def _draw_small_gc_pose(frame, x, y, team_number):
    color = the_globals.team_colors[team_number]
    pos = the_globals.draw.position_to_image_pipeline(x, y)
    cv.circle(frame, pos, 4, color, -1)


# SIDE-EFFECT
def process_frame_fused(frame, frame_idx):
    timestamp = frame_idx / the_globals.fps * 1000 - the_globals.MARIO_START_TIME

    if args.show_gc_field:
        the_globals.draw.warped_field(frame)

    # assuming the info from the dataset is dense enough, otherwise this would need to be a persistent state
    is_flipped = defaultdict(lambda: False)

    # MARIO-robots
    for row in the_globals.sincrolog_index.at(timestamp):
        is_flipped[(row.team, row.player)] = row.flipped
        if row.position_source != "mario_dynamic":
            assert row.position_source == "gc_mario_gap" or "mario" not in row.position_source
            continue
        _draw_associated_mario_bb(frame, x=row.robot_x, y=row.robot_y, bounding_box=row.bounding_box_in_image_space, player_number=row.player, team_number=row.team)
    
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
        _draw_big_gc_pose(frame, x=row.x, y=row.y, player_number=row.player, team_number=row.team, is_flipped=is_flipped[(row.team, row.player)], theta=row.theta)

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

def process_frame_mario(frame, frame_idx):
    timestamp = frame_idx / the_globals.fps * 1000 - the_globals.MARIO_START_TIME

    if args.show_gc_field:
        the_globals.draw.warped_field(frame)

    # MARIO-robots
    for row in the_globals.mario_index.get(frame_idx, ()):
        if row.type == "robot":
            _draw_free_mario_bb(frame, bounding_box=row.bounding_box_in_image_space, color=row.color, x=row.field_x, y=row.field_y, mario_id=row.id)
        else:
            _draw_free_mario_bb(frame, bounding_box=row.bounding_box_in_image_space, color=row.color)

    # GC-robots
    for row in the_globals.gc_index.at(timestamp):
        if row.penalized:
            continue
        _draw_small_gc_pose(frame, x=row.x, y=row.y, team_number=row.team)

# SIDE-EFFECT
# TODO mettere ottimizzazione degli index
def process_frame_sincrolog(frame, frame_idx):
    timestamp = frame_idx / the_globals.fps * 1000 - the_globals.MARIO_START_TIME

    if args.show_gc_field:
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
            _draw_associated_mario_bb(frame, x=s_row.robot_x, y=s_row.robot_y, bounding_box=s_row.bounding_box_in_image_space, player_number=s_row.player, team_number=s_row.team, theta=s_row.robot_theta)
        else:
            assert s_row is None or s_row.position_source == "gc_mario_gap" or "mario" not in s_row.position_source
            _draw_free_mario_bb(frame, bounding_box=m_row.bounding_box_in_image_space, color=m_row.color, x=m_row.field_x, y=m_row.field_y, mario_id=m_row.id)
    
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
            _draw_small_gc_pose(frame, x=g_row.x, y=g_row.y, team_number=g_row.team)
        else:
            assert "gc" in s_row.position_source, f"{s_row.timestamp_ms} {g_row.gametime} {s_row.team} {s_row.player} {s_row.position_source}"
            _draw_big_gc_pose(frame, x=s_row.robot_x, y=s_row.robot_y, player_number=s_row.player, team_number=s_row.team, theta=s_row.robot_theta)

    if penalized_nonflip_team:
        color = the_globals.team_colors["nonflip"]
        cv.putText(frame, "Pen. "+" ".join(str(p) for p in sorted(penalized_nonflip_team)), (0, the_globals.height-the_globals.height//40), cv.FONT_HERSHEY_SIMPLEX, 2, color, 3)
    if penalized_flip_team:
        color = the_globals.team_colors["flip"]
        cv.putText(frame, "Pen. "+" ".join(str(p) for p in sorted(penalized_flip_team)), (the_globals.width//2, the_globals.height-the_globals.height//40), cv.FONT_HERSHEY_SIMPLEX, 2, color, 3)
    # ball if it gets sincro'd ........

import atexit

_worker_shms = []
_worker_batches = []


def _worker_init(shm_names, batch_shape):
    global _worker_shms, _worker_batches
    cv.setNumThreads(1)
    _worker_shms = [SharedMemory(name=n, create=False) for n in shm_names]
    _worker_batches = [
        np.ndarray(batch_shape, dtype=np.uint8, buffer=s.buf) for s in _worker_shms
    ]
    for s in _worker_shms:
        atexit.register(s.close)


def process_frame_parallel(task):
    buf_id, frame_idx = task
    try:
        frame = _worker_batches[buf_id][frame_idx % args.batch_size]
        if args.viz_mode == "fused":
            process_frame_fused(frame, frame_idx)
        elif args.viz_mode == "mario":
            process_frame_mario(frame, frame_idx)
        else:
            process_frame_sincrolog(frame, frame_idx)
    except Exception:
        print(traceback.format_exc())


# used to be temporary, but it's still somewhat useful as a simpler test bed
# and for compatibility with certain Windows systems.
# not guaranteed to have the latest features though.
def main_legacy():
    frame_idx = math.ceil(the_globals.MARIO_START_TIME / 1000 * the_globals.fps)
    initial_frame_idx = frame_idx
    cap.set(cv.CAP_PROP_POS_FRAMES, frame_idx)
    progressbar = tqdm.tqdm(total=frame_count - frame_idx, desc=f"{args.viz_mode} visualization for {gc_section_name}")

    while cap.isOpened():

        _ret, frame = cap.read()

        if not _ret:
            print("Could not read (stream finished?)")
            break
        
        if args.viz_mode == "fused":
            process_frame_fused(frame, frame_idx)
        elif args.viz_mode == "mario":
            process_frame_mario(frame, frame_idx)
        else:
            process_frame_sincrolog(frame, frame_idx)
        frame_idx += 1

        out.write(frame)

        progressbar.update(args.batch_size)

        cv.imshow("frame", frame)
        if cv.waitKey(1) == ord('q'):
            break

        if args.time_limit >= 0 and frame_idx - initial_frame_idx >= args.time_limit * the_globals.fps:
            print("Time limit reached")
            break

    cap.release()
    out.release()
    cv.destroyAllWindows()


import time
def main_parallel():
    # Leave 2 cores free for video decoding, cvtColor, and FFmpeg
    process_number = max(1, cv.getNumberOfCPUs() - 2)
    batch_shape = (args.batch_size, the_globals.height, the_globals.width, 3)
    nbytes = args.batch_size * the_globals.height * the_globals.width * 3

    shms = [SharedMemory(name=f"mariofield_buffer_{i}", create=True, size=nbytes) for i in range(2)]
    batches = [np.ndarray(batch_shape, dtype=np.uint8, buffer=s.buf) for s in shms]

    frame_idx = math.ceil(the_globals.MARIO_START_TIME / 1000 * the_globals.fps)
    initial_frame_idx = frame_idx
    cap.set(cv.CAP_PROP_POS_FRAMES, frame_idx)

    progressbar = tqdm.tqdm(
        total=frame_count - frame_idx,
        desc=f"{args.viz_mode} visualization for {gc_section_name}",
    )
    timings = defaultdict(float)

    def write_batch(buf_id, idxs):
        buf = batches[buf_id]
        for i in idxs:
            out.write(buf[i % args.batch_size])

    try:
        t0 = time.perf_counter()
        # Pool is entered BEFORE writer (fork-safe) and exited AFTER writer finishes
        with multiprocessing.Pool(
            processes=process_number,
            initializer=_worker_init,
            initargs=([s.name for s in shms], batch_shape),
        ) as pool, ThreadPoolExecutor(max_workers=1) as writer:
            timings["0_pool_init"] += time.perf_counter() - t0

            buf_id = 0
            pending_write = None

            while cap.isOpened():
                buf = batches[buf_id]
                idxs = []

                # 1. Read into buf[buf_id] while writer encodes the other buffer
                t0 = time.perf_counter()
                while len(idxs) < args.batch_size:
                    _ret, frame = cap.read()
                    if _ret:
                        buf[frame_idx % args.batch_size] = frame
                        idxs.append(frame_idx)
                        frame_idx += 1
                    else:
                        break
                t1 = time.perf_counter()

                # 2. Process in parallel (still overlapping with the previous write)
                chunksize = max(1, len(idxs) // (process_number * 2))
                pool.map(
                    process_frame_parallel,
                    [(buf_id, i) for i in idxs],
                    chunksize=chunksize,
                )
                t2 = time.perf_counter()

                # 3. Preview before handing this buffer off to the writer
                cv.imshow("frame", buf[idxs[0] % args.batch_size])
                quit_pressed = (cv.waitKey(1) == ord('q'))
                t3 = time.perf_counter()

                # 4. Wait for previous write to finish, then kick off this batch's write
                if pending_write is not None:
                    pending_write.result()
                t4 = time.perf_counter()

                pending_write = writer.submit(write_batch, buf_id, idxs)
                buf_id ^= 1  # flip 0 <-> 1
                progressbar.update(len(idxs))

                timings["1_read"] += t1 - t0
                timings["2_process"] += t2 - t1
                timings["3_imshow"] += t3 - t2
                timings["4_wait_write"] += t4 - t3

                if quit_pressed:
                    break
                if not _ret:
                    print("Could not read (stream finished?)")
                    break
                if args.time_limit >= 0 and frame_idx - initial_frame_idx >= args.time_limit * the_globals.fps:
                    print("Time limit reached")
                    break

            # Wait for the final batch to finish writing before closing shared memory
            t0 = time.perf_counter()
            if pending_write is not None:
                pending_write.result()
            timings["5_final_flush"] += time.perf_counter() - t0
    finally:
        for s in shms:
            s.close()
            s.unlink()
        cap.release()
        out.release()
        cv.destroyAllWindows()

    total = sum(timings.values()) or 1.0
    print("\n--- Stage breakdown ---")
    for k, v in timings.items():
        print(f"{k:15s}: {v:6.2f}s ({v/total*100:5.1f}%)")



parser = argparse.ArgumentParser()
parser.add_argument("viz_mode", type=str, choices=["fused", "mario", "sincrolog"], help="Select visualization type")
parser.add_argument("--config", "-c", type=Path, default=None, help="Path to config.yaml (default: ./config.yaml)")
parser.add_argument('--mario', '-m', action="store_true", help="Make MARIO visualization")
parser.add_argument('--fused', '-f', action="store_true", help="Make FUSED visualization")
parser.add_argument('--game-name', '--game', '-g', type=str, default=None, help="Name of the game to work with (a directory in data/). If unspecified, will use the last one used in this project.")
parser.add_argument('--sections', '-s', nargs='+', type=str, help="Sections to work with. ONLY THE NUMBERS. Defaults to all.")
parser.add_argument("--time-limit", "-l", type=int, default=-1)
parser.add_argument("--batch-size", "-b", type=int, default=300)
parser.add_argument("--no-parallel", action="store_false", dest="parallel")
parser.add_argument("--show-gc-field", action="store_true")
args = parser.parse_args()
args.streaming = False  # for MarioConfig compatibility
args.field_type = None  # for MarioConfig compatibility
args.vision_type = None  # for MarioConfig compatibility
args.verbose = False  # for MarioConfig compatibility

config = utils.MarioConfig.from_yaml(args)
paths = config.get_paths()

section_names = utils.get_section_names_to_do(paths.game_dir, config.dir_names.gc_section_prefix, args.sections)

for sn in section_names:
    try:
        init(sn)
    except pd.errors.EmptyDataError:
        print(f"Empty data for {sn}, it's probably bad")
        continue

    if args.parallel:
        main_parallel()
    else:
        main_legacy()

    end()
    
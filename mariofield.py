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
from bisect import bisect_right
from src.utils.drawing import Drawer, TEAM_COLORS
from src.vision.calibration import Calibration
import src.core.files_handling as files_module
import subprocess
from concurrent.futures import ThreadPoolExecutor

# TODO mettere opzione per selezionare tra vecchio e nuovo video writer (l'opzione potrebbe chiamarsi gpu così non devo farlo troppo granulare e copre anche eventuale lettura accelerata)


class FFmpegVideoWriter:
    """Drop-in replacement for cv.VideoWriter using multi-threaded FFmpeg."""

    def __init__(self, path, fps, frame_size, codec="libx264"):
        width, height = frame_size
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "yuv420p",          # <-- 1. tell FFmpeg input is already yuv420p
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "pipe:0",
        ]

        if codec == "h264_nvenc":  # NVIDIA GPU (fastest if available)
            cmd += ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "23"]
        else:  # Multi-threaded CPU (works everywhere)
            cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23"]

        cmd += ["-pix_fmt", "yuv420p", str(path)]

        # Large stdin buffer reduces syscall overhead when feeding full frames
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            bufsize=width * height * 3 // 2,  # <-- 2. exact size of one yuv420p frame
        )

    def write(self, frame):
        yuv = cv.cvtColor(frame, cv.COLOR_BGR2YUV_I420)  # <-- 3. fast multi-threaded SIMD convert
        # memoryview writes directly from the NumPy buffer without copying to bytes
        self.proc.stdin.write(memoryview(yuv))

    def release(self):
        if self.proc is None:
            return
        if self.proc.stdin:
            self.proc.stdin.close()
        ret = self.proc.wait()
        self.proc = None
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with status {ret}")




class LatestStateIndex:
    """Precomputes the latest row per key at each timestamp for fast lookups."""

    def __init__(self, df, time_col, key_cols):
        self.times = []
        self.snapshots = []

        df_clean = df.dropna(subset=[time_col])
        if df_clean.empty:
            return

        # mergesort is stable, preserving original row order when timestamps tie
        df_sorted = df_clean.sort_values(time_col, kind="mergesort")
        state = {}
        current_time = None

        for row in df_sorted.itertuples(index=False):
            t = getattr(row, time_col)
            if current_time is not None and t != current_time:
                self.times.append(current_time)
                self.snapshots.append(tuple(state.values()))
            current_time = t
            key = tuple(getattr(row, col) for col in key_cols)
            state[key] = row

        # Store the final timestamp's snapshot
        self.times.append(current_time)
        self.snapshots.append(tuple(state.values()))

    def at(self, timestamp):
        """Return a tuple of the latest rows (one per key) at or before timestamp."""
        idx = bisect_right(self.times, timestamp) - 1
        if idx < 0:
            return ()
        return self.snapshots[idx]


def build_frame_index(df, frame_col="frame"):
    """Group DataFrame rows by frame number for O(1) lookup."""
    index = defaultdict(list)
    for row in df.itertuples(index=False):
        index[getattr(row, frame_col)].append(row)
    return dict(index)




# sorry but multiprocessing w/o globals is a major pain
def init(_gc_section_name):
    global MARIO_START_TIME, FLIP_TEAM, team_map, cap, width, height, \
        frame_count, fps, out, gc_df, gc_index, mario_df, mario_index, \
        sincrolog_df, sincrolog_index, draw, working_files_tracker, \
        gc_section_name

    gc_section_name = _gc_section_name

    paths = config.get_paths(gc_section_name=_gc_section_name)
    working_files_tracker = files_module.TempWorkingFilesManager(paths.gc_section_dir)

    team_map = utils.extract_team_mapping_from_yaml(paths.gameinfo)

    # Carica i parametri dal file di configurazione JSON
    with open(paths.section_params, 'r', encoding='utf-8') as f:
        params = json.load(f)

    MARIO_START_TIME = params["manual"]["mario_start_time"]
    FLIP_TEAM = params["manual"]["gc_flip_team"]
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
    out = FFmpegVideoWriter(
        working_files_tracker.register_and_get_twf(paths.sincrolog_output_dir / output_filename),
        fps,
        (width, height),
        codec="libx264_nvenc",
    )

    gc_df = pd.read_csv(paths.gc_post_step3_csv)
    gc_index = LatestStateIndex(gc_df, time_col="gametime", key_cols=("player", "team"))

    mario_df = pd.read_csv(
        paths.mario_post_step2_csv,
        converters={
            'bounding_box_in_image_space': ast.literal_eval,
            'color': ast.literal_eval,
        },
    )
    mario_index = build_frame_index(mario_df)

    if args.viz_mode in {"fused", "sincrolog"}:
        sincrolog_df = pd.read_csv(
            paths.merged_csv,
            converters={'bounding_box_in_image_space': ast.literal_eval},
        )
        sincrolog_index = LatestStateIndex(
            sincrolog_df, time_col="timestamp_ms", key_cols=("player", "team")
        )
        #sincrolog_ball_df = pd.read_csv(output_dir / "ball_dataset.csv")
        #sincrolog_ball_index = ...
    else:
        sincrolog_df = None
        sincrolog_index = None

    calibration = Calibration.load(paths.camera_calibration_npz)
    draw = Drawer(config, calibration)

def end():
    working_files_tracker.finalize_and_cleanup()



def _draw_associated_mario_bb(frame, x, y, bounding_box, player_number, team_number, theta=None):
    pos = draw.position_to_image_pipeline(x, y)
    team_color = TEAM_COLORS[team_map.home_color] if team_number == team_map.home else TEAM_COLORS[team_map.away_color]
    if theta is not None:
        LENGTH = 40
        # minus sine due to image space y-coordinate being down-positive
        cv.line(frame, pos, (int(pos[0] + LENGTH*np.cos(theta)), int(pos[1] - LENGTH*np.sin(theta))), team_color, 4)
    draw.centered_rect(frame, pos, (20,20), (0,255,255), -1)
    bbx, bby, bbw, bbh = tuple(int(a) for a in bounding_box)
    cv.rectangle(frame, (bbx, bby), (bbx+bbw, bby+bbh), (0,255,255), 2)
    text_pos = (pos[0]-10, pos[1]+10)
    cv.putText(frame, str(player_number), text_pos, cv.FONT_HERSHEY_SIMPLEX, 1, team_color, 2)
    cv.fillConvexPoly(frame, (np.array([[bbx+bbw-20, bby+10], [bbx+bbw+21, bby+2], [bbx+bbw+6, bby-19]])), (0,255,255))
    cv.putText(frame, str(player_number), (bbx+bbw-5, bby+5), cv.FONT_HERSHEY_SIMPLEX, 0.75, team_color, 2)

def _draw_free_mario_bb(frame, bounding_box, color, x=None, y=None, mario_id=None):
    bbx, bby, bbw, bbh = tuple(int(a) for a in bounding_box)
    draw.multicolor_rect(frame, (bbx, bby), (bbx+bbw, bby+bbh), color, 1)
    if x is not None and y is not None:
        pos = draw.position_to_image_pipeline(x, y)
        draw.centered_rect(frame, pos, (5,5), (0,0,0), 1)
        if mario_id is not None:
            cv.putText(frame, str(mario_id), (bbx, bby-5), cv.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 3)
            cv.putText(frame, str(mario_id), (bbx, bby-5), cv.FONT_HERSHEY_SIMPLEX, 0.75, (0,0,0), 2)

def _draw_big_gc_pose(frame, x, y, player_number, team_number, is_flipped=False, theta=None):
    color = TEAM_COLORS[team_map.home_color] if team_number == team_map.home else TEAM_COLORS[team_map.away_color]
    pos = draw.position_to_image_pipeline(x, y, is_flipped)
    if theta is not None:
        LENGTH = 35
        # minus sine due to image space y-coordinate being down-positive
        cv.line(frame, pos, (int(pos[0] + LENGTH*np.cos(theta)), int(pos[1] - LENGTH*np.sin(theta))), color, 4)
    cv.circle(frame, pos, 20, color, -1)
    text_pos = (pos[0]-10, pos[1]+10)
    cv.putText(frame, str(player_number), text_pos, cv.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    if is_flipped:
        draw.flip_border(frame, pos, 20, 4)

def _draw_small_gc_pose(frame, x, y, team_number):
    color = TEAM_COLORS[team_map.home_color] if team_number == team_map.home else TEAM_COLORS[team_map.away_color]
    pos = draw.position_to_image_pipeline(x, y)
    cv.circle(frame, pos, 4, color, -1)


# SIDE-EFFECT
def process_frame_fused(frame, frame_idx):
    timestamp = frame_idx / fps * 1000 - MARIO_START_TIME

    if args.show_gc_field:
        draw.warped_field(frame)

    # assuming the info from the dataset is dense enough, otherwise this would need to be a persistent state
    is_flipped = defaultdict(lambda: False)

    # MARIO-robots
    for row in sincrolog_index.at(timestamp):
        is_flipped[(row.team, row.player)] = row.flipped
        if row.position_source != "mario_dynamic":
            assert row.position_source == "gc_mario_gap" or "mario" not in row.position_source
            continue
        _draw_associated_mario_bb(frame, x=row.robot_x, y=row.robot_y, bounding_box=row.bounding_box_in_image_space, player_number=row.player, team_number=row.team)
    
    penalized_nonflip_team = set()
    penalized_flip_team = set()

    # GC-robots
    for row in gc_index.at(timestamp):
        if row.penalized:
            if row.team == FLIP_TEAM:
                penalized_flip_team.add(row.player)
            else:
                penalized_nonflip_team.add(row.player)
            continue
        _draw_big_gc_pose(frame, x=row.x, y=row.y, player_number=row.player, team_number=row.team, is_flipped=is_flipped[(row.team, row.player)], theta=row.theta)

    if penalized_nonflip_team:
        color = TEAM_COLORS[team_map.home_color] if team_map.home != FLIP_TEAM else TEAM_COLORS[team_map.away_color]
        cv.putText(frame, "Pen. "+" ".join(str(p) for p in sorted(penalized_nonflip_team)), (0, height-height//40), cv.FONT_HERSHEY_SIMPLEX, 2, color, 3)
    if penalized_flip_team:
        color = TEAM_COLORS[team_map.home_color] if team_map.home == FLIP_TEAM else TEAM_COLORS[team_map.away_color]
        cv.putText(frame, "Pen. "+" ".join(str(p) for p in sorted(penalized_flip_team)), (width//2, height-height//40), cv.FONT_HERSHEY_SIMPLEX, 2, color, 3)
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
    timestamp = frame_idx / fps * 1000 - MARIO_START_TIME

    if args.show_gc_field:
        draw.warped_field(frame)

    # MARIO-robots
    for row in mario_index.get(frame_idx, ()):
        if row.type == "robot":
            _draw_free_mario_bb(frame, bounding_box=row.bounding_box_in_image_space, color=row.color, x=row.field_x, y=row.field_y, mario_id=row.id)
        else:
            _draw_free_mario_bb(frame, bounding_box=row.bounding_box_in_image_space, color=row.color)

    # GC-robots
    for row in gc_index.at(timestamp):
        if row.penalized:
            continue
        _draw_small_gc_pose(frame, x=row.x, y=row.y, team_number=row.team)

# SIDE-EFFECT
def process_frame_sincrolog(frame, frame_idx):
    timestamp = frame_idx / fps * 1000 - MARIO_START_TIME

    if args.show_gc_field:
        draw.warped_field(frame)

    is_flipped = defaultdict(lambda: False)
    is_associated = defaultdict(lambda: False)

    s_frame = sincrolog_df[sincrolog_df.frame_n == frame_idx]
    if s_frame.empty:
        return  # no data :(


    # MARIO-robots
    m_frame = mario_df[mario_df.frame == frame_idx]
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
    g_frame = gc_df[gc_df.gametime <= timestamp].drop_duplicates(("player","team"), keep="last")
    for _, g_row in g_frame.iterrows():
        if g_row.penalized:
            if g_row.team == FLIP_TEAM:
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
        color = TEAM_COLORS[team_map.home_color] if team_map.home != FLIP_TEAM else TEAM_COLORS[team_map.away_color]
        cv.putText(frame, "Pen. "+" ".join(str(p) for p in sorted(penalized_nonflip_team)), (0, height-height//40), cv.FONT_HERSHEY_SIMPLEX, 2, color, 3)
    if penalized_flip_team:
        color = TEAM_COLORS[team_map.home_color] if team_map.home == FLIP_TEAM else TEAM_COLORS[team_map.away_color]
        cv.putText(frame, "Pen. "+" ".join(str(p) for p in sorted(penalized_flip_team)), (width//2, height-height//40), cv.FONT_HERSHEY_SIMPLEX, 2, color, 3)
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
    frame_idx = math.ceil(MARIO_START_TIME / 1000 * fps)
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

        if args.time_limit >= 0 and frame_idx - initial_frame_idx >= args.time_limit * fps:
            print("Time limit reached")
            break

    cap.release()
    out.release()
    cv.destroyAllWindows()


import time
def main_parallel():
    # Leave 2 cores free for video decoding, cvtColor, and FFmpeg
    process_number = max(1, cv.getNumberOfCPUs() - 2)
    batch_shape = (args.batch_size, height, width, 3)
    nbytes = args.batch_size * height * width * 3

    shms = [SharedMemory(name=f"mariofield_buffer_{i}", create=True, size=nbytes) for i in range(2)]
    batches = [np.ndarray(batch_shape, dtype=np.uint8, buffer=s.buf) for s in shms]

    frame_idx = math.ceil(MARIO_START_TIME / 1000 * fps)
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
                if args.time_limit >= 0 and frame_idx - initial_frame_idx >= args.time_limit * fps:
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
    
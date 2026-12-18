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
import atexit

from src.post_process.mariofield.globals import MariofieldGlobals
import src.post_process.mariofield.df_index as mariofield_indices
from src.post_process.mariofield.process_fused import process_frame_fused
from src.post_process.mariofield.process_mario import process_frame_mario
from src.post_process.mariofield.process_sincrolog import process_frame_sincrolog
import src.post_process.mariofield.video_writer as mariofield_video_writers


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

    if args.fast:
        out = mariofield_video_writers.FFmpegVideoWriter(
            working_files_tracker.register_and_get_twf(paths.sincrolog_output_dir / output_filename),
            fps,
            (width, height),
            codec="libx264",
        )
    else:
        out = cv.VideoWriter(
            str(working_files_tracker.register_and_get_twf(paths.sincrolog_output_dir / output_filename)),
            cv.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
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
        # just b/c I updated the position_source column, this might go away in time
        assert sincrolog_df["position_source"].isin({"gc", "mario"}).all(), f"Unexpected position_source values: {set(sincrolog_df['position_source'].unique())}"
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
        show_gc_field=args.show_gc_field,
    )

def end():
    working_files_tracker.finalize_and_cleanup()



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
            process_frame_fused(frame, frame_idx, the_globals)
        elif args.viz_mode == "mario":
            process_frame_mario(frame, frame_idx, the_globals)
        else:
            process_frame_sincrolog(frame, frame_idx, the_globals)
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
            process_frame_fused(frame, frame_idx, the_globals)
        elif args.viz_mode == "mario":
            process_frame_mario(frame, frame_idx, the_globals)
        else:
            process_frame_sincrolog(frame, frame_idx, the_globals)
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
parser.add_argument('--game-name', '--game', '-g', type=str, default=None, help="Name of the game to work with (a directory in data/). If unspecified, will use the last one used in this project.")
parser.add_argument('--sections', '-s', nargs='+', type=str, help="Sections to work with. ONLY THE NUMBERS. Defaults to all.")
parser.add_argument("--time-limit", "-l", type=int, default=-1)
parser.add_argument("--batch-size", "-b", type=int, default=300)
parser.add_argument("--no-parallel", action="store_false", dest="parallel")
parser.add_argument("--show-gc-field", action="store_true")
parser.add_argument("--fast", action="store_true", help="Use faster video I/O methods (currently breaks \"mario\" mode)")
args = parser.parse_args()
args.streaming = False  # for MarioConfig compatibility
args.field_type = None  # for MarioConfig compatibility
args.vision_type = None  # for MarioConfig compatibility
args.verbose = False  # for MarioConfig compatibility

# TODO prob qualcosa nell'encoding del nuovo I/O generato sta rompendo le free_mario_bb
if args.fast and args.viz_mode == "mario":
    print("Fast mode currently breaks mario visualization, defaulting to slow mode until this is investigated")
    args.fast = False
if args.fast and args.viz_mode == "sincrolog":
    print("Fast mode currently breaks sincrolog visualization too, but I'll leave this on fast b/c it's not as prominent")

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
    
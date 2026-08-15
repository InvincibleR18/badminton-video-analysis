"""Run all three stages over a spread of clips and summarise how each one did.

Everything so far has been measured on a single rally, so nothing yet says whether
any of it generalises. This picks one clip from each of ten different match folders
- clips inside a match share a venue, a court and a camera, so ten from one match
would test almost nothing - and writes a table of what happened.

The three stages are independent and are kept that way here. Hit detection needs
only the track, the frame rate and the frame size; finding the shuttle needs only
the empty-court image, not the homography. So a clip whose court cannot be found
still gets its shuttle and hit results, which is exactly the clip where seeing them
matters. The court reaches the hit stage only to be drawn on its review video, and
that video is still written without one.

Read out/multiple_outs/summary.csv first. Ten folders of pictures are not
scannable; one table is.
"""

from __future__ import annotations

import csv
import os
import random
import traceback
from glob import glob

import cv2
import numpy as np

from court_detection import (
    BACKGROUND_SAMPLING,
    Court,
    CourtCalibrationError,
    create_line_mask_by_local_contrast,
    detect_line_segments_hough,
    draw_court_model_overlay,
    isolate_static_background_median,
    merge_collinear_segments,
    select_court_boundary,
    zoom_court_corners,
)
from hit_detection import find_events
from shuttle_detection import detect_shuttle_heatmaps_tracknet
# The batch runner writes the same per-clip output as the single-clip runner, so it
# borrows the drawing and the CSV rather than keeping copies that can drift.
from run_hits import HIT_LABEL_FRAMES, review_frame, write_hits_csv
from utils import (
    read_all_frames,
    read_shuttle_track,
    sample_frames,
    write_shuttle_track,
)

DATASET = "dataset/TrackNetV2_dataset"
OUT_ROOT = "out/multiple_outs"
WEIGHTS_PATH = "weights/ckpts/TrackNet_best.pt"
WINDOW_STEP = 1

# How many match folders to take from each category.
#
# Not uniformly at random across all 29 folders: Professional holds 23 of them, so
# uniform sampling would give about eight Professional clips and quite possibly no
# Amateur at all. The amateur and test footage is the part most likely to defeat
# court detection, which is the thing worth finding out. Amateur and Test have
# exactly three folders each, so all of them are taken.
MATCHES_PER_CATEGORY = {"Amateur": 3, "Test": 3, "Professional": 4}

# Fixed so the same ten clips come back on a re-run and results are comparable.
SEED = 0


def choose_clips(dataset: str, wanted: dict[str, int], seed: int) -> list[str]:
    """One clip from each of several match folders, spread across the categories."""
    rng = random.Random(seed)
    chosen = []
    for category, how_many in wanted.items():
        folders = sorted(glob(f"{dataset}/{category}/*/"))
        if not folders:
            raise FileNotFoundError(f"no match folders under {dataset}/{category}")
        picked = folders if len(folders) <= how_many else rng.sample(folders, how_many)
        for folder in sorted(picked):
            clips = sorted(glob(f"{folder}video/*.mp4"))
            if not clips:
                raise FileNotFoundError(f"no clips under {folder}video/")
            chosen.append(rng.choice(clips))
    return chosen


def clip_label(video_path: str) -> str:
    """A folder name that says where the clip came from without needing a lookup."""
    parts = video_path.split(os.sep)
    category, match, clip = parts[-4], parts[-3], os.path.splitext(parts[-1])[0]
    return f"{category.lower()}_{match}_{clip}"


def run_court(background, out_dir: str, row: dict) -> Court | None:
    """Find the court and draw it over the empty court for checking by eye.

    Returned as well as drawn, because the hit stage draws the same court over its
    review video.
    """
    os.makedirs(out_dir, exist_ok=True)
    mask = create_line_mask_by_local_contrast(background)
    cv2.imwrite(f"{out_dir}/mask.png", mask)

    merged = merge_collinear_segments(detect_line_segments_hough(mask), mask)
    row["lines_found"] = len(merged)
    try:
        court = select_court_boundary(merged, mask)
    except CourtCalibrationError as error:
        # A legitimate outcome, not a crash: no set of four lines explained the
        # others well enough to trust. Recorded so it shows up in the table, and
        # mask.png above is the first thing to look at when it happens.
        row["court_ok"] = 0
        row["error"] = f"court: {error}"
        return None

    overlay = draw_court_model_overlay(background, court)
    cv2.imwrite(f"{out_dir}/court.png", overlay)
    cv2.imwrite(f"{out_dir}/court_corners_zoom.png",
                zoom_court_corners(overlay, court.corners))
    row["court_ok"] = 1
    row["court_score"] = round(court.score, 3)
    row["court_runner_up"] = round(court.runner_up_score, 3)
    return court


def run_shuttle(frames, background, out_dir: str, row: dict):
    """Find the shuttle in every frame, reusing the track if it is already there."""
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(f"{out_dir}/empty_court.png", background)

    track_path = f"{out_dir}/track.csv"
    if os.path.exists(track_path):
        track = read_shuttle_track(track_path)
        print("    shuttle: reusing existing track")
    else:
        _, track = detect_shuttle_heatmaps_tracknet(
            frames, background, WEIGHTS_PATH, window_step=WINDOW_STEP
        )
        write_shuttle_track(track_path, track)

    confidence = np.array([p.confidence for p in track])
    row["shuttle_median_conf"] = round(float(np.median(confidence)), 3)
    row["shuttle_tracked_frac"] = round(float((confidence >= 0.5).mean()), 3)
    return track


def run_hits(frames, track, fps, court, out_dir: str, row: dict) -> None:
    """Find the hits and write the review video, as run_hits.py does for one clip."""
    os.makedirs(out_dir, exist_ok=True)
    height, width = frames[0].shape[:2]

    events, candidates = find_events(track, fps, width, height)
    write_hits_csv(f"{out_dir}/hits.csv", events, candidates, track)

    labels: dict[int, str] = {}
    for event in events:
        for offset in range(HIT_LABEL_FRAMES):
            labels.setdefault(event.frame + offset, f"HIT {event.caught_by}")

    writer = cv2.VideoWriter(f"{out_dir}/hits.mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame, peak in zip(frames, track):
        writer.write(review_frame(frame, peak, labels.get(peak.frame), court))
    writer.release()

    at = [e.frame for e in events]
    gaps = [b - a for a, b in zip(at, at[1:])]
    serve = next((e.frame for e in events if e.found_by != "velocity_change"), None)
    with open(f"{out_dir}/summary.txt", "w") as f:
        f.write(f"serve: {serve if serve is not None else 'not found'}\n")
        f.write(f"{len(events)} events at frames: {at}\n")
        f.write(f"gaps between events: {gaps}\n")

    row["serve_frame"] = serve if serve is not None else ""
    row["n_events"] = len(events)
    row["event_frames"] = " ".join(str(f) for f in at)
    row["smallest_gap"] = min(gaps) if gaps else ""


def process_clip(video_path: str) -> dict:
    """All three stages for one clip. Never raises: a failure becomes a row."""
    parts = video_path.split(os.sep)
    row = {
        "clip": clip_label(video_path), "category": parts[-4], "match": parts[-3],
        "frames": "", "fps": "", "lines_found": "", "court_ok": "",
        "court_score": "", "court_runner_up": "", "shuttle_median_conf": "",
        "shuttle_tracked_frac": "", "serve_frame": "", "n_events": "",
        "event_frames": "", "smallest_gap": "", "error": "",
    }
    out_dir = f"{OUT_ROOT}/{row['clip']}"

    try:
        frames = read_all_frames(video_path)
        fps = cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FPS)
        row["frames"], row["fps"] = len(frames), round(fps, 2)
        background = isolate_static_background_median(
            sample_frames(video_path, **BACKGROUND_SAMPLING)
        )
    except Exception as error:  # nothing downstream can run without these
        row["error"] = f"load: {error}"
        return row

    # Each stage is guarded on its own, because the court failing says nothing
    # about whether the shuttle can be found. A court of None only costs the hit
    # video its court lines.
    try:
        court = run_court(background, f"{out_dir}/court_detection", row)
    except Exception:
        court = None
        row["error"] = f"court: {traceback.format_exc(limit=1).strip()}"

    try:
        track = run_shuttle(frames, background, f"{out_dir}/shuttle_detection", row)
    except Exception:
        row["error"] = (row["error"] + " | " if row["error"] else "") + \
            f"shuttle: {traceback.format_exc(limit=1).strip()}"
        return row

    try:
        run_hits(frames, track, fps, court, f"{out_dir}/hit_detection", row)
    except Exception:
        row["error"] = (row["error"] + " | " if row["error"] else "") + \
            f"hits: {traceback.format_exc(limit=1).strip()}"
    return row


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    clips = choose_clips(DATASET, MATCHES_PER_CATEGORY, SEED)
    print(f"{len(clips)} clips chosen (seed {SEED}):")
    for path in clips:
        print(f"  {path}")

    rows = []
    for i, path in enumerate(clips, 1):
        print(f"\n[{i}/{len(clips)}] {clip_label(path)}")
        row = process_clip(path)
        rows.append(row)
        print(f"    court {row['court_ok'] or 'FAILED'} score={row['court_score']}  "
              f"shuttle conf={row['shuttle_median_conf']}  "
              f"events={row['n_events']}  {row['error']}")

    summary = f"{OUT_ROOT}/summary.csv"
    with open(summary, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print(f"\nsaved {summary}")

    failed = [r["clip"] for r in rows if r["court_ok"] != 1]
    print(f"court found on {len(rows) - len(failed)}/{len(rows)} clips"
          + (f"; failed: {', '.join(failed)}" if failed else ""))


if __name__ == "__main__":
    main()

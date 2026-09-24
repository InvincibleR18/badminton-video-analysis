"""Run court detection on a single frame of a video, and write what each step found.

This exists for footage the pipeline has never seen: a camera you placed yourself,
where the first question is not "who won the rally" but "does the court detection
work on this angle at all". run_pipeline.py cannot answer that. It names its output
folder from the dataset's directory layout, so it raises on any other path, and it
runs every stage after the court - both neural networks, hits, attribution, a demo
video - which is minutes of work to reach a stage that takes a second.

ONE FRAME, not the median of forty that the pipeline uses. The median exists to
remove the players; on an empty court there is nothing to remove, so a frame is
the same picture for less work and lets you say which frame.

    venv/bin/python -m court_detection.diagnose_court <video> [frame] [calibration]

frame defaults to the middle of the clip. Output goes to
out/diagnose_court/<video name>_frame<N>/, a folder per frame rather than one
folder overwritten, because the point is to compare several.

calibration is the path to a lens calibration JSON, as written for a camera whose
lens bows straight lines (see lens_calibration.py). Given one, the frame is
straightened before anything looks at it and the output folder gains a _calibrated
suffix, so the corrected and uncorrected runs of the same frame sit side by side
rather than one overwriting the other - which is the comparison worth having, since
the failure a wide lens causes is a confident wrong court rather than an error.

A picture is written after every step, because when detection fails on a new angle
the answer is a single "no court found" and that says nothing about which of the
four steps broke. Read them in order: frame.png is the frame itself, untouched, so
you can see which one was used and what was in it; mask.png says whether the paint
was found at all, segments.png whether it became lines, merged_lines.png whether
the fragments of one line were joined into one, and court.png whether the right
four lines were picked out of them.
"""

from __future__ import annotations

import os
import sys

# Run as a file path rather than with -m, Python puts this folder on the import path
# instead of the repo root, and the package this module is part of stops being
# importable from inside it. Put the root back so both ways of starting it work.
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from court_detection.lens_calibration import (
    check_frame_size,
    load as load_calibration,
    undistort,
)
from court_detection import (
    CourtCalibrationError,
    create_line_mask_by_local_contrast,
    detect_line_segments_hough,
    draw_boundary_candidate,
    draw_court_model_overlay,
    merge_collinear_segments,
    select_court_boundary,
    zoom_court_corners,
)

RED = (0, 0, 255)
YELLOW = (0, 255, 255)


def read_frame(video_path: str, index: int | None):
    """One frame of the video, and how many frames it has.

    index None means the middle of the clip. Raises rather than returning None on a
    failed read: every caller here wants a frame, and a None would only become a
    crash somewhere further away with less to say about why (GUIDELINES 12).
    """
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise SystemExit(f"could not open {video_path}")

    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if index is None:
        index = total // 2

    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise SystemExit(f"could not read frame {index} of {video_path}, "
                         f"which has {total} frames")
    return frame, index, total


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__.strip())

    video_path = sys.argv[1]
    wanted = int(sys.argv[2]) if len(sys.argv) > 2 else None
    calibration_path = sys.argv[3] if len(sys.argv) > 3 else None
    frame, index, total = read_frame(video_path, wanted)

    suffix = ""
    if calibration_path:
        matrix, coefficients, saved = load_calibration(calibration_path)
        check_frame_size(saved, frame, calibration_path)
        frame = undistort(frame, matrix, coefficients)
        suffix = "_calibrated"
        print(f"straightened with {calibration_path} "
              f"({saved['model']} model, {saved['rms_reprojection_error_px']:.2f}px error)")

    name = os.path.splitext(os.path.basename(video_path))[0]
    out_dir = f"out/diagnose_court/{name}_frame{index}{suffix}"
    os.makedirs(out_dir, exist_ok=True)
    # Written only when the search could not choose, so clear any left by a run
    # that could not.
    for stale in os.listdir(out_dir):
        if stale.startswith("tied_candidate_"):
            os.remove(f"{out_dir}/{stale}")

    height, width = frame.shape[:2]
    print(f"frame {index} of {total}, {width}x{height}")

    # The frame exactly as detection saw it. Every other picture here has something
    # drawn over it, so this is the only one that says which frame was used and
    # whether anything was in the way, without an overlay to argue with.
    cv2.imwrite(f"{out_dir}/frame.png", frame)

    mask = create_line_mask_by_local_contrast(frame)
    cv2.imwrite(f"{out_dir}/mask.png", mask)

    segments = detect_line_segments_hough(mask)
    picture = frame.copy()
    for x1, y1, x2, y2 in segments:
        cv2.line(picture, (x1, y1), (x2, y2), RED, 2)
    cv2.imwrite(f"{out_dir}/segments.png", picture)

    merged = merge_collinear_segments(segments, mask)
    picture = frame.copy()
    for line in merged:
        (x1, y1), (x2, y2) = line.extent
        cv2.line(picture, (round(x1), round(y1)), (round(x2), round(y2)), YELLOW, 2)
    cv2.imwrite(f"{out_dir}/merged_lines.png", picture)

    print(f"{len(segments)} segments -> {len(merged)} merged lines")

    try:
        court = select_court_boundary(merged, mask)
    except CourtCalibrationError as error:
        print(f"NO COURT: {error}")
        write_candidates(frame, error.candidates, out_dir, decided=False)
        print(f"wrote {out_dir}/")
        raise SystemExit(1)

    if court.tied_candidates:
        write_candidates(frame, court.tied_candidates, out_dir, decided=True)

    overlay = draw_court_model_overlay(frame, court)
    cv2.imwrite(f"{out_dir}/court.png", overlay)
    # Magnified corners, so any gap between the prediction and the paint is visible
    # rather than lost in a 1px line at full frame scale.
    cv2.imwrite(f"{out_dir}/court_corners_zoom.png",
                zoom_court_corners(overlay, court.corners))

    off_paint = [i for i, on in enumerate(court.corner_on_paint) if not on]
    print(f"COURT FOUND, score {court.score:.3f} "
          f"(runner-up {court.runner_up_score:.3f})"
          + (f", corners off the paint: {off_paint}" if off_paint else ""))
    print(f"wrote {out_dir}/")


def write_candidates(frame, candidates, out_dir: str, decided: bool):
    """One picture per court that explained as many lines as the best.

    A tie is a question about which courts were confused for each other, and only a
    picture answers that. When the corners decided between them, the first is the one
    that was chosen.
    """
    for i, candidate in enumerate(candidates, start=1):
        verdict = ("CHOSEN" if i == 1 else "not chosen") if decided else "undecided"
        cv2.imwrite(f"{out_dir}/tied_candidate_{i}.png",
                    draw_boundary_candidate(frame, candidate, f"candidate {i}: {verdict}"))


if __name__ == "__main__":
    main()

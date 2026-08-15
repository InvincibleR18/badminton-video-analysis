from __future__ import annotations

import csv
import os

import cv2

from court_detection import (
    BACKGROUND_SAMPLING,
    Court,
    CourtCalibrationError,
    create_line_mask_by_local_contrast,
    detect_line_segments_hough,
    draw_court_lines,
    isolate_static_background_median,
    merge_collinear_segments,
    select_court_boundary,
)
from hit_detection import find_events
from shuttle_detection import ShuttlePeak
from utils import read_all_frames, read_shuttle_track, sample_frames

VIDEO_PATH = "dataset/TrackNetV2_dataset/Professional/match1/video/1_01_00.mp4"
# Written by run_shuttle.py. Reused rather than re-running the network, which takes
# minutes; this stage needs seconds, so re-detecting each time would make it painful
# to look at the output and change one number.
TRACK_PATH = "out/shuttle_detection/peaks.csv"
OUT_DIR = "out/hit_detection"

# A hit lasts one frame. The label is held slightly longer so it is not missed when
# stepping through, but short enough that it stays clear which frame was picked.
HIT_LABEL_FRAMES = 2

RED = (0, 0, 255)
YELLOW = (0, 255, 255)


def write_hits_csv(path, events, candidates, track) -> None:
    """Every frame that got past the gates, and what became of it.

    The events are listed too, including a serve the velocity rule never saw, so
    the file explains the video on its own. Written here rather than in
    hit_detection so that module stays free of file handling (GUIDELINES 1), and
    shared with the batch runner so the two cannot drift apart.
    """
    found_by = {e.frame: e.found_by for e in events}
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "found_by", "caught_by", "turn_deg", "speed_change",
                      "change_px", "speed_before", "speed_after", "confidence",
                      "selected"])
        serve_only = [e for e in events if e.found_by == "first_flight"]
        for event in serve_only:
            out.writerow([event.frame, event.found_by, event.caught_by, "", "", "",
                          "", "", round(track[event.frame].confidence, 4), 1])
        for c in sorted(candidates, key=lambda c: c.frame):
            out.writerow([c.frame, found_by.get(c.frame, "") if c.selected else "",
                          c.caught_by, round(c.turn_degrees, 1),
                          round(c.speed_change, 3), round(c.change_px, 1),
                          round(c.speed_before, 1), round(c.speed_after, 1),
                          round(c.confidence, 4), int(c.selected)])


def find_court(video_path: str) -> Court | None:
    """The court for this clip, or None if the lines do not support one.

    None is a normal outcome, not a failure to handle later: a clip whose court
    cannot be found still gets its review video, because a clip the pipeline
    struggles with is exactly the one worth watching.
    """
    background = isolate_static_background_median(
        sample_frames(video_path, **BACKGROUND_SAMPLING)
    )
    mask = create_line_mask_by_local_contrast(background)
    merged = merge_collinear_segments(detect_line_segments_hough(mask), mask)
    try:
        return select_court_boundary(merged, mask)
    except CourtCalibrationError as error:
        print(f"no court: {error}")
        return None


def review_frame(frame, peak: ShuttlePeak, label: str | None,
                 court: Court | None = None):
    """One video frame with what the pipeline thinks drawn on it.

    Full size rather than the network's 512x288, because the shuttle is a few pixels
    across and a shrunken frame cannot be used to check a call by eye.

    The court goes on underneath the shuttle so one video answers both questions at
    once - where the shuttle was, and where it was relative to the court - rather
    than needing this video and court.png side by side.
    """
    panel = frame.copy()
    if court is not None:
        draw_court_lines(panel, court)
    x, y = int(round(peak.x)), int(round(peak.y))
    cv2.circle(panel, (x, y), 14, RED, 2)
    cv2.putText(panel, f"{peak.confidence:.2f}", (x + 20, y + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
    if label is not None:
        cv2.putText(panel, label, (x + 20, y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2)
    cv2.putText(panel, f"frame {peak.frame}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2)
    return panel


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    track = read_shuttle_track(TRACK_PATH)
    frames = read_all_frames(VIDEO_PATH)
    fps = cv2.VideoCapture(VIDEO_PATH).get(cv2.CAP_PROP_FPS)
    height, width = frames[0].shape[:2]
    print(f"read {len(frames)} frames of {width}x{height} at {fps:.2f} fps, "
          f"{len(track)} tracked positions")
    court = find_court(VIDEO_PATH)

    events, candidates = find_events(track, fps, width, height)
    write_hits_csv(f"{OUT_DIR}/hits.csv", events, candidates, track)
    print(f"saved {OUT_DIR}/hits.csv "
          f"({len(candidates)} passed both gates, {len(events)} events kept)")

    # Which frames carry a label, and what it says.
    labels: dict[int, str] = {}
    for event in events:
        for offset in range(HIT_LABEL_FRAMES):
            labels.setdefault(event.frame + offset, f"HIT {event.caught_by}")

    writer = cv2.VideoWriter(f"{OUT_DIR}/hits.mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame, peak in zip(frames, track):
        writer.write(review_frame(frame, peak, labels.get(peak.frame), court))
    writer.release()
    print(f"saved {OUT_DIR}/hits.mp4")

    at = [e.frame for e in events]
    gaps = [b - a for a, b in zip(at, at[1:])]
    serve = next((e.frame for e in events if e.found_by != "velocity_change"), None)
    lines = [
        f"serve: {serve if serve is not None else 'not found'}",
        f"{len(events)} events at frames: {at}",
        f"gaps between events: {gaps}",
        # Players take turns, so a gap far shorter than the rest is a sign of an
        # invented event, and one far longer is a sign of a missed one.
        f"smallest gap: {min(gaps) if gaps else 'n/a'}",
        f"{sum(1 for c in candidates if not c.selected)} candidates suppressed "
        f"as neighbours of a stronger frame",
    ]
    with open(f"{OUT_DIR}/summary.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

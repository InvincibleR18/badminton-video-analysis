from __future__ import annotations

import csv
import os

import cv2

from hit_detection import (
    find_hit_candidates_by_velocity_change,
    find_serve_by_first_flight,
)
from shuttle_detection import ShuttlePeak
from utils import read_all_frames

VIDEO_PATH = "TrackNetV2_dataset/Professional/match1/video/1_01_00.mp4"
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


def read_track(path: str) -> list[ShuttlePeak]:
    with open(path) as f:
        return [
            ShuttlePeak(int(row["frame"]), float(row["x"]), float(row["y"]),
                        float(row["confidence"]))
            for row in csv.DictReader(f)
        ]


def review_frame(frame, peak: ShuttlePeak, label: str | None):
    """One video frame with what the pipeline thinks drawn on it.

    Full size rather than the network's 512x288, because the shuttle is a few pixels
    across and a shrunken frame cannot be used to check a call by eye.
    """
    panel = frame.copy()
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

    track = read_track(TRACK_PATH)
    frames = read_all_frames(VIDEO_PATH)
    fps = cv2.VideoCapture(VIDEO_PATH).get(cv2.CAP_PROP_FPS)
    height, width = frames[0].shape[:2]
    print(f"read {len(frames)} frames of {width}x{height} at {fps:.2f} fps, "
          f"{len(track)} tracked positions")

    candidates = find_hit_candidates_by_velocity_change(track, fps, width, height)
    serve = find_serve_by_first_flight(track, fps, width, height)

    # The two rules find hits by different evidence, so which one produced an event
    # is recorded next to it rather than lost in the merge.
    events = [(c.frame, "velocity_change", c.caught_by)
              for c in candidates if c.selected]
    if serve is not None:
        events.append((serve, "first_flight", "serve"))
    events.sort()

    with open(f"{OUT_DIR}/hits.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "how", "caught_by", "turn_deg", "speed_change",
                      "change_px", "speed_before", "speed_after", "confidence",
                      "selected"])
        if serve is not None:
            out.writerow([serve, "first_flight", "serve", "", "", "", "", "",
                          round(track[serve].confidence, 4), 1])
        for c in sorted(candidates, key=lambda c: c.frame):
            out.writerow([c.frame, "velocity_change", c.caught_by,
                          round(c.turn_degrees, 1), round(c.speed_change, 3),
                          round(c.change_px, 1), round(c.speed_before, 1),
                          round(c.speed_after, 1), round(c.confidence, 4),
                          int(c.selected)])
    print(f"saved {OUT_DIR}/hits.csv "
          f"({len(candidates)} passed both gates, {len(events)} events kept)")

    # Which frames carry a label, and what it says.
    labels: dict[int, str] = {}
    for frame_i, _, caught_by in events:
        for offset in range(HIT_LABEL_FRAMES):
            labels.setdefault(frame_i + offset, f"HIT {caught_by}")

    writer = cv2.VideoWriter(f"{OUT_DIR}/hits.mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame, peak in zip(frames, track):
        writer.write(review_frame(frame, peak, labels.get(peak.frame)))
    writer.release()
    print(f"saved {OUT_DIR}/hits.mp4")

    at = [f for f, _, _ in events]
    gaps = [b - a for a, b in zip(at, at[1:])]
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

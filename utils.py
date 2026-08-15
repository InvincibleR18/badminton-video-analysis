import csv

import cv2
import numpy as np

from shuttle_detection import ShuttlePeak


def sample_frames(
    video_path: str, n_samples: int = 40, start_frac: float = 0.0, end_frac: float = 1.0
) -> list[np.ndarray]:
    """Sample n_samples frames evenly spaced within [start_frac, end_frac] of the
    clip's duration. Defaults to the whole clip; narrow the range to avoid
    low-motion stretches (e.g. pre-serve setup) that would otherwise be
    over-represented relative to how little they actually vary."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = int(start_frac * (total - 1))
    end = int(end_frac * (total - 1))
    idxs = np.linspace(start, end, min(n_samples, end - start + 1)).astype(int)

    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


def read_all_frames(video_path: str) -> list[np.ndarray]:
    """Every frame of the clip, in order.

    sample_frames spreads a fixed number of samples over the clip, which is what
    building a background image wants. Finding the shuttle wants the opposite:
    consecutive frames, because a fast shuttle is barely visible in any single
    frame and is identified by how it moves from one frame to the next.

    Holds the whole clip in memory: about 1.8 GB for 650 frames of 1280x720.
    Fine for one rally, not for a whole match.
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def write_shuttle_track(path: str, track: list[ShuttlePeak]) -> None:
    """One row per frame: where the shuttle was and how sure the detector was.

    Rounded, because the detector reports on a grid a couple of pixels wide and
    printing more digits than that suggests a precision it does not have.
    """
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "x", "y", "confidence"])
        for peak in track:
            out.writerow([peak.frame, round(peak.x, 1), round(peak.y, 1),
                          round(peak.confidence, 4)])


def read_shuttle_track(path: str) -> list[ShuttlePeak]:
    """Read back what write_shuttle_track wrote.

    Finding the shuttle takes minutes and the steps after it take seconds, so
    keeping the track on disk is what makes those steps worth iterating on.
    """
    with open(path) as f:
        return [
            ShuttlePeak(int(row["frame"]), float(row["x"]), float(row["y"]),
                        float(row["confidence"]))
            for row in csv.DictReader(f)
        ]

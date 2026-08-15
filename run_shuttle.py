import csv
import os

import cv2
import numpy as np

from utils import read_all_frames, sample_frames
from court_detection import BACKGROUND_SAMPLING, isolate_static_background_median
from shuttle_detection import (
    MODEL_HEIGHT,
    MODEL_WIDTH,
    detect_shuttle_heatmaps_tracknet,
)

VIDEO_PATH = "dataset/TrackNetV2_dataset/Professional/match1/video/1_01_00.mp4"
WEIGHTS_PATH = "weights/ckpts/TrackNet_best.pt"
OUT_DIR = "out/shuttle_detection"

# One window predicted per this many frames. 1 slides one frame at a time, so
# every frame is predicted 8 times and averaged; 8 predicts each frame once and
# is 8x faster.
WINDOW_STEP = 1


RED = (0, 0, 255)


def side_by_side(frame, heatmap, frame_i: int, peak) -> np.ndarray:
    """The frame next to its heatmap, so the bright spot can be checked against
    the shuttle by eye. Both panels are at the size the network works at."""
    left = cv2.resize(frame, (MODEL_WIDTH, MODEL_HEIGHT))
    grey = (np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8)
    right = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)

    x = int(round(peak.x * MODEL_WIDTH / frame.shape[1]))
    y = int(round(peak.y * MODEL_HEIGHT / frame.shape[0]))
    for panel in (left, right):
        cv2.circle(panel, (x, y), 9, RED, 1)
        # Alongside the circle rather than in a corner, so the number is read
        # together with the position it belongs to. Flipped to the left of the
        # circle near the right edge so it stays on the panel.
        text_x = x + 14 if x < MODEL_WIDTH - 70 else x - 62
        cv2.putText(panel, f"{peak.confidence:.2f}", (text_x, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 1)

    panel = np.hstack([left, right])
    cv2.putText(panel, f"frame {frame_i}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return panel


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    frames = read_all_frames(VIDEO_PATH)
    fps = cv2.VideoCapture(VIDEO_PATH).get(cv2.CAP_PROP_FPS)
    print(f"read {len(frames)} frames of {frames[0].shape[1]}x{frames[0].shape[0]}")

    # The network takes an image of the empty court as one of its inputs, which
    # is the same thing court detection builds, so build it the same way. It is
    # tempting to reuse the frames already in memory instead of re-reading 40 of
    # them, but that is exactly the shortcut that put a player in this picture:
    # the median is only as good as the frames chosen for it.
    background_frames = sample_frames(VIDEO_PATH, **BACKGROUND_SAMPLING)
    median = isolate_static_background_median(background_frames)
    cv2.imwrite(f"{OUT_DIR}/empty_court.png", median)
    print(f"saved {OUT_DIR}/empty_court.png (median of {len(background_frames)} frames)")

    heatmaps, peaks = detect_shuttle_heatmaps_tracknet(
        frames, median, WEIGHTS_PATH, window_step=WINDOW_STEP
    )

    writer = cv2.VideoWriter(
        f"{OUT_DIR}/overlay.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps,
        (MODEL_WIDTH * 2, MODEL_HEIGHT),
    )
    for frame_i, (frame, heatmap, peak) in enumerate(zip(frames, heatmaps, peaks)):
        writer.write(side_by_side(frame, heatmap, frame_i, peak))
    writer.release()
    print(f"saved {OUT_DIR}/overlay.mp4 ({len(frames)} frames)")

    with open(f"{OUT_DIR}/peaks.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "x", "y", "confidence"])
        for peak in peaks:
            out.writerow([peak.frame, round(peak.x, 1), round(peak.y, 1),
                          round(peak.confidence, 4)])
    print(f"saved {OUT_DIR}/peaks.csv")

    confidence = np.array([p.confidence for p in peaks])
    print(f"  confidence: median {np.median(confidence):.2f}  "
          f"below 0.5 in {(confidence < 0.5).sum()}/{len(confidence)} frames")


if __name__ == "__main__":
    main()

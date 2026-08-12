import os

import cv2

from utils import sample_frames
from court_detection import (
    isolate_static_background,
    create_white_line_mask,
    detect_line_segments,
)

VIDEO_PATH = "TrackNetV2_dataset/Professional/match1/video/1_01_00.mp4"
OUT_DIR = "out"


def save_frames(frames, out_dir: str, prefix: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for i, frame in enumerate(frames):
        cv2.imwrite(f"{out_dir}/{prefix}_{i:02d}.png", frame)


def main():
    bg_dir = f"{OUT_DIR}/background"
    frames = sample_frames(VIDEO_PATH, n_samples=40, start_frac=0.55, end_frac=0.95)
    save_frames(frames, f"{bg_dir}/inputs", "input_frame")

    bg = isolate_static_background(frames)
    cv2.imwrite(f"{bg_dir}/background.png", bg)
    print(f"saved {bg_dir}/background.png + {len(frames)} input frames to {bg_dir}/inputs/")

    mask_dir = f"{OUT_DIR}/mask"
    os.makedirs(mask_dir, exist_ok=True)
    mask = create_white_line_mask(bg)
    cv2.imwrite(f"{mask_dir}/mask.png", mask)
    print(f"saved {mask_dir}/mask.png")

    lines_dir = f"{OUT_DIR}/lines"
    os.makedirs(lines_dir, exist_ok=True)
    segments = detect_line_segments(mask)
    overlay = bg.copy()
    for x1, y1, x2, y2 in segments:
        cv2.line(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.imwrite(f"{lines_dir}/lines.png", overlay)
    print(f"saved {lines_dir}/lines.png ({len(segments)} segments)")


if __name__ == "__main__":
    main()

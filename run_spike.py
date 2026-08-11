import os

import cv2

from court_detection import sample_frames, compute_background_frame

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

    bg = compute_background_frame(frames)
    cv2.imwrite(f"{bg_dir}/background.png", bg)
    print(f"saved {bg_dir}/background.png + {len(frames)} input frames to {bg_dir}/inputs/")


if __name__ == "__main__":
    main()

import os

import cv2

from court_detection import sample_frames

VIDEO_PATH = "TrackNetV2_dataset/Professional/match1/video/1_01_00.mp4"
OUT_DIR = "out/samples"
N_SAMPLES = 5


def main():
    frames = sample_frames(VIDEO_PATH, N_SAMPLES)
    print(f"grabbed {len(frames)} frames from {VIDEO_PATH}")

    os.makedirs(OUT_DIR, exist_ok=True)
    for i, frame in enumerate(frames):
        out_path = f"{OUT_DIR}/sample_frame_{i}.png"
        cv2.imwrite(out_path, frame)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()

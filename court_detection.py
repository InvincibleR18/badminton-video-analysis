import cv2
import numpy as np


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


def compute_background_frame(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of the given frames. Moving things (players, shuttle)
    get averaged out, leaving the static court (floor + lines) behind."""
    return np.median(np.stack(frames), axis=0).astype(np.uint8)

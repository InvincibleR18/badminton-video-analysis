from __future__ import annotations


import numpy as np


def isolate_static_background_median(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of the given frames. Moving things (players, shuttle)
    get averaged out, leaving the static court (floor + lines) behind."""
    return np.median(np.stack(frames), axis=0).astype(np.uint8)

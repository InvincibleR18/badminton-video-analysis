from __future__ import annotations


import cv2
import numpy as np


def detect_line_segments_hough(
    mask: np.ndarray,
    min_length_frac: float = 0.08,
    max_gap_frac: float = 0.02,
    vote_threshold: int = 50,
) -> list[tuple[int, int, int, int]]:
    """Find straight line segments in the line mask, returned as (x1, y1, x2, y2)
    endpoint pairs.

    Each pixel votes for the lines it could lie on, and lines that collect enough
    votes are kept, so a line broken up by an occlusion still scores well: the
    votes accumulate whether or not the pixels touch. Length is what separates
    court lines from the advertising text and crowd speckle left in the mask, so
    min_length_frac does the filtering here.

    Lengths are fractions of image height rather than pixel counts, so they track
    the resolution of the footage.

    One physical court line will usually come back as several overlapping
    segments; collapsing those into one line each is a later step.
    """
    height = mask.shape[0]
    segments = cv2.HoughLinesP(
        mask,
        rho=1,
        theta=np.pi / 180,
        threshold=vote_threshold,
        minLineLength=round(min_length_frac * height),
        maxLineGap=round(max_gap_frac * height),
    )
    if segments is None:
        return []
    return [tuple(int(v) for v in seg) for seg in segments.reshape(-1, 4)]

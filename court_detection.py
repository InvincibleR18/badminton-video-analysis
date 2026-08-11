import cv2
import numpy as np


def isolate_static_background(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of the given frames. Moving things (players, shuttle)
    get averaged out, leaving the static court (floor + lines) behind."""
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def create_white_line_mask(
    bg_frame: np.ndarray, line_width_frac: float = 0.007, contrast_margin: int = 20
) -> np.ndarray:
    """Binary mask of court line pixels, found by their *structure* rather than
    their colour: a court line is a thin bright stripe with darker floor on both
    sides. A pixel qualifies if it is brighter than the pixels a short distance
    away on both sides, either horizontally or vertically.

    Testing structure instead of colour means the floor's colour is irrelevant
    (each pixel is only compared to its own neighbours), and large bright areas
    like advertising boards, painted floor logos and white clothing are rejected
    for free, since their interiors are surrounded by more brightness, not less.

    line_width_frac sets how far away the neighbours are, as a fraction of image
    height, so it tracks the resolution of the footage instead of being a fixed
    pixel count. It should be a little wider than the widest line in frame:
    lines thinner than this still pass, lines wider than it do not.
    """
    gray = cv2.cvtColor(bg_frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    offset = max(2, round(line_width_frac * height))

    # Compare each pixel against its neighbours `offset` away in each direction.
    padded = cv2.copyMakeBorder(
        gray, offset, offset, offset, offset, cv2.BORDER_REPLICATE
    ).astype(np.int16)
    center = gray.astype(np.int16)
    left = padded[offset : offset + height, 0:width]
    right = padded[offset : offset + height, 2 * offset : 2 * offset + width]
    above = padded[0:height, offset : offset + width]
    below = padded[2 * offset : 2 * offset + height, offset : offset + width]

    brighter_than_sides = (center - left > contrast_margin) & (
        center - right > contrast_margin
    )
    brighter_than_top_bottom = (center - above > contrast_margin) & (
        center - below > contrast_margin
    )

    # The contrast test alone also fires on specks in the dark crowd/stands, so
    # keep only pixels bright enough to be part of the lit court surface.
    bright_cutoff, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    is_bright = gray >= bright_cutoff

    # Deliberately no morphological cleanup here: lines running across the court
    # are only 2-3px thick once foreshortened, and eroding by even a 3x3 kernel
    # erases them completely. Leftover speckle (advertising text, crowd) is left
    # for the line-detection stage, which discards anything too short to be a line.
    return ((brighter_than_sides | brighter_than_top_bottom) & is_bright).astype(
        np.uint8
    ) * 255

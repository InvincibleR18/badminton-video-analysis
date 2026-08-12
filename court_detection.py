from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np


def isolate_static_background_median(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of the given frames. Moving things (players, shuttle)
    get averaged out, leaving the static court (floor + lines) behind."""
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def create_line_mask_by_local_contrast(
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


class Line(NamedTuple):
    """An infinite line in image coordinates, as a*x + b*y + c = 0 with (a, b) a
    unit normal, plus how much evidence supported it and the span over which that
    evidence was actually found (useful for drawing, and as a sanity check that a
    line is backed by a real run of pixels rather than scattered fragments)."""

    a: float
    b: float
    c: float
    n_segments: int
    support_px: float
    extent: tuple[tuple[float, float], tuple[float, float]]


def _to_normal_form(
    segment: tuple[int, int, int, int], cx: float, cy: float
) -> tuple[float, float, float]:
    """Describe a segment by the infinite line it lies on: the angle of that
    line's normal, and the line's signed perpendicular distance from (cx, cy).
    Both values are independent of where along the line the segment sits, which
    is exactly what makes fragments of one court line comparable.

    Distances are measured from the image centre rather than a corner so that a
    small angle error moves the distance as little as possible.
    """
    x1, y1, x2, y2 = segment
    dx, dy = x2 - x1, y2 - y1
    length = float(np.hypot(dx, dy))
    normal_x, normal_y = -dy / length, dx / length
    theta = float(np.arctan2(normal_y, normal_x))
    rho = normal_x * (x1 - cx) + normal_y * (y1 - cy)
    if theta < 0:
        # A line has no direction, so flip the normal into a canonical half-turn.
        theta += np.pi
        rho = -rho
    return theta, rho, length


def _line_difference(
    theta_a: float, rho_a: float, theta_b: float, rho_b: float
) -> tuple[float, float]:
    """Angle and offset difference between two lines in normal form, accounting
    for angles near 0 and near pi describing the same orientation with a
    flipped normal (which also flips the sign of the offset)."""
    d_theta = abs(theta_a - theta_b)
    if d_theta > np.pi / 2:
        return np.pi - d_theta, abs(rho_a + rho_b)
    return d_theta, abs(rho_a - rho_b)


def merge_collinear_segments(
    segments: list[tuple[int, int, int, int]],
    mask: np.ndarray,
    angle_tol_deg: float = 2.5,
    offset_tol_frac: float = 0.012,
    fit_band_px: float = 4.0,
) -> list[Line]:
    """Collapse segments that lie on the same physical court line into one line
    each, returned strongest-evidence-first.

    Each segment is reduced to the infinite line it lies on, and segments whose
    angle and offset agree within tolerance are grouped. Longer segments are
    considered first so that clusters form around the most reliable evidence.

    offset_tol_frac must stay below the smallest real gap between two distinct
    court lines, or two of them merge into one and the loser disappears from the
    candidate set entirely. At 720p the tightest pair measured is 11px, so the
    default works out well under that.

    Each surviving line is finally re-fitted to the mask pixels lying within
    fit_band_px of it. That puts the line at the centre of the painted stripe by
    construction, rather than wherever the Hough accumulator happened to peak.
    """
    if not segments:
        return []

    height, width = mask.shape
    cx, cy = width / 2, height / 2
    angle_tol = np.radians(angle_tol_deg)
    offset_tol = offset_tol_frac * height

    described = [(*_to_normal_form(s, cx, cy), s) for s in segments]
    described.sort(key=lambda d: -d[2])

    clusters: list[dict] = []
    for theta, rho, length, segment in described:
        for cluster in clusters:
            d_theta, d_rho = _line_difference(
                theta, rho, cluster["theta"], cluster["rho"]
            )
            if d_theta <= angle_tol and d_rho <= offset_tol:
                cluster["n"] += 1
                cluster["support"] += length
                cluster["points"] += [(segment[0], segment[1]), (segment[2], segment[3])]
                break
        else:
            clusters.append(
                {
                    "theta": theta,
                    "rho": rho,
                    "n": 1,
                    "support": length,
                    "points": [(segment[0], segment[1]), (segment[2], segment[3])],
                }
            )

    mask_y, mask_x = np.nonzero(mask)
    lines = []
    for cluster in clusters:
        fitted = _fit_line_to_mask_pixels(
            mask_x, mask_y, cluster["theta"], cluster["rho"], cx, cy, fit_band_px
        )
        if fitted is None:
            continue
        a, b, c = fitted
        lines.append(
            Line(a, b, c, cluster["n"], cluster["support"], _extent_along(cluster["points"], a, b, c))
        )

    lines.sort(key=lambda line: -line.support_px)
    return lines


def _extent_along(
    points: list[tuple[float, float]], a: float, b: float, c: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Project the supporting segment endpoints onto the fitted line and return
    its two furthest-apart points, i.e. the span actually backed by evidence."""
    direction = np.array([-b, a])
    pts = np.array(points, dtype=float)
    on_line = pts - np.outer(pts @ np.array([a, b]) + c, np.array([a, b]))
    t = on_line @ direction
    lo, hi = on_line[t.argmin()], on_line[t.argmax()]
    return (float(lo[0]), float(lo[1])), (float(hi[0]), float(hi[1]))


def _fit_line_to_mask_pixels(
    mask_x: np.ndarray,
    mask_y: np.ndarray,
    theta: float,
    rho: float,
    cx: float,
    cy: float,
    band: float,
) -> tuple[float, float, float] | None:
    """Least-squares fit through the mask pixels within `band` of the given line,
    returning it as a*x + b*y + c = 0. Fitting to the pixels themselves centres
    the result on the painted stripe."""
    normal_x, normal_y = np.cos(theta), np.sin(theta)
    distance = normal_x * (mask_x - cx) + normal_y * (mask_y - cy) - rho
    near = np.abs(distance) <= band
    if near.sum() < 2:
        return None

    points = np.column_stack([mask_x[near], mask_y[near]]).astype(np.float32)
    dir_x, dir_y, x0, y0 = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    a, b = float(-dir_y), float(dir_x)
    return a, b, -(a * float(x0) + b * float(y0))

from __future__ import annotations


from typing import NamedTuple

import cv2
import numpy as np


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
    coverage: float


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
    offset_tol_frac: float = 0.010,
    max_gap_frac: float = 0.06,
    fit_band_px: float = 4.0,
) -> list[Line]:
    """Collapse segments that lie on the same physical court line into one line
    each, returned strongest-evidence-first.

    Each segment is reduced to the infinite line it lies on, and segments whose
    angle and offset agree within tolerance are grouped. Longer segments are
    considered first so that clusters form around the most reliable evidence.

    Lying on the same infinite line is necessary but not sufficient: two patches
    of floor text on opposite sides of the court can be exactly collinear while
    being nothing to do with each other. So a segment must also come within
    max_gap_frac of the span the cluster already covers, measured *along* the
    line. The allowance is what lets a real line survive being interrupted, so
    it needs to exceed a plausible interruption while staying far below the
    distance between unrelated markings.

    offset_tol_frac must stay below the smallest real gap between two distinct
    court lines, or two of them merge into one and the loser disappears from the
    candidate set entirely. Note the comparison is against the *seed* segment of
    the group, not against the line it is finally re-fitted to, so leave room for
    about a pixel of wobble on top of the gap itself.

    The tightest pair measured is the far baseline against the far doubles long
    service line on the DJI's wider framing: 12.6px at 1080p, against 11px here.
    It used to be 13px, which sat inside that gap's own half-pixel spread and cost
    four clips of one recording their far baseline - one of them by a hundredth of
    a pixel - while nine clips of the same unmoved camera were unaffected.

    A fixed fraction of frame height is the wrong shape for this: how far apart
    two court lines look depends on how much of the frame the court fills. A
    camera placed further back walks into the same wall again, and the real fix
    is to split a group whose members form two distinct stripes.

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
    max_gap = max_gap_frac * width

    described = [(*_to_normal_form(s, cx, cy), s) for s in segments]
    described.sort(key=lambda d: -d[2])

    clusters: list[dict] = []
    for theta, rho, length, segment in described:
        ends = [(segment[0], segment[1]), (segment[2], segment[3])]
        for cluster in clusters:
            d_theta, d_rho = _line_difference(
                theta, rho, cluster["theta"], cluster["rho"]
            )
            if d_theta > angle_tol or d_rho > offset_tol:
                continue
            along = [_project_along(p, cluster["theta"]) for p in ends]
            lo, hi = min(along), max(along)
            gap = max(cluster["t_lo"] - hi, lo - cluster["t_hi"], 0.0)
            if gap > max_gap:
                continue
            cluster["n"] += 1
            cluster["support"] += length
            cluster["points"] += ends
            cluster["t_lo"] = min(cluster["t_lo"], lo)
            cluster["t_hi"] = max(cluster["t_hi"], hi)
            break
        else:
            along = [_project_along(p, theta) for p in ends]
            clusters.append(
                {
                    "theta": theta,
                    "rho": rho,
                    "n": 1,
                    "support": length,
                    "points": ends,
                    "t_lo": min(along),
                    "t_hi": max(along),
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
        extent = _extent_along(cluster["points"], a, b, c)
        lines.append(
            Line(
                a,
                b,
                c,
                cluster["n"],
                cluster["support"],
                extent,
                _coverage_along(mask, extent, fit_band_px),
            )
        )

    lines.sort(key=lambda line: -line.support_px)
    return lines


def _project_along(point: tuple[float, float], theta: float) -> float:
    """Position of a point measured along a line whose normal is at angle theta."""
    return -point[0] * np.sin(theta) + point[1] * np.cos(theta)


def _coverage_along(
    mask: np.ndarray, extent: tuple[tuple[float, float], tuple[float, float]], band: float
) -> float:
    """Fraction of evenly spaced points along the line's span that have a mask
    pixel nearby. A real painted line is backed along its whole span; a line
    stitched together from unrelated marks is backed only at its ends."""
    (x1, y1), (x2, y2) = extent
    span = float(np.hypot(x2 - x1, y2 - y1))
    if span < 1:
        return 0.0

    n_samples = max(2, int(span / 4))
    xs = np.linspace(x1, x2, n_samples)
    ys = np.linspace(y1, y2, n_samples)
    height, width = mask.shape
    reach = int(round(band))

    hits = 0
    for x, y in zip(xs, ys):
        x0, x1_ = max(0, int(x) - reach), min(width, int(x) + reach + 1)
        y0, y1_ = max(0, int(y) - reach), min(height, int(y) + reach + 1)
        if x0 < x1_ and y0 < y1_ and mask[y0:y1_, x0:x1_].any():
            hits += 1
    return hits / n_samples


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


# Badminton court in metres, as laid out by BWF. The court is 13.40m x 6.10m
# measured to the *outer* edges of the 40mm lines, and a shuttle touching a line
# is in, so these values are the true in/out boundary.

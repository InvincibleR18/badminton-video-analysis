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
    offset_tol_frac: float = 0.012,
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
COURT_WIDTH_M = 6.10
COURT_LENGTH_M = 13.40
LINE_WIDTH_M = 0.04

# Detected lines sit at the centre of the painted stripe, half a line-width
# inside the boundary, so that is what the homography must be anchored to.
_HALF_LINE = LINE_WIDTH_M / 2
BOUNDARY_CORNERS_M = (
    (_HALF_LINE, _HALF_LINE),                                  # far-left
    (COURT_WIDTH_M - _HALF_LINE, _HALF_LINE),                   # far-right
    (COURT_WIDTH_M - _HALF_LINE, COURT_LENGTH_M - _HALF_LINE),  # near-right
    (_HALF_LINE, COURT_LENGTH_M - _HALF_LINE),                  # near-left
)

# Lines *not* used to build the homography, so they are independent evidence
# that it is right. Each is (constant_axis, value, from, to) in metres.
VERIFICATION_LINES = (
    ("x", 0.46, 0.0, COURT_LENGTH_M),    # left singles sideline
    ("x", 5.64, 0.0, COURT_LENGTH_M),    # right singles sideline
    ("x", 3.05, 0.0, 4.72),              # centre line, far half
    ("x", 3.05, 8.68, COURT_LENGTH_M),   # centre line, near half
    ("y", 0.76, 0.0, COURT_WIDTH_M),     # far doubles long service
    ("y", 4.72, 0.0, COURT_WIDTH_M),     # far short service
    ("y", 8.68, 0.0, COURT_WIDTH_M),     # near short service
    ("y", 12.64, 0.0, COURT_WIDTH_M),    # near doubles long service
)


class CourtCalibrationError(Exception):
    """Raised when no candidate boundary is convincing enough to trust."""


class Court(NamedTuple):
    homography: np.ndarray                       # court metres -> image pixels
    corners: tuple[tuple[float, float], ...]     # far-L, far-R, near-R, near-L
    boundary_lines: tuple[Line, Line, Line, Line]  # far, near, left, right
    score: float                                 # agreement of unused lines, 0..1
    runner_up_score: float


def intersect_lines(line_a: Line, line_b: Line) -> tuple[float, float] | None:
    """Where two lines cross, or None if they are parallel."""
    point = np.cross([line_a.a, line_a.b, line_a.c], [line_b.a, line_b.b, line_b.c])
    if abs(point[2]) < 1e-9:
        return None
    return float(point[0] / point[2]), float(point[1] / point[2])


def _is_convex_quad(corners: list[tuple[float, float]]) -> bool:
    """True if the four corners wind consistently, i.e. form a convex shape and
    not a bowtie. A valid court view is always convex under perspective."""
    signs = []
    for i in range(4):
        ax, ay = corners[i]
        bx, by = corners[(i + 1) % 4]
        cx_, cy_ = corners[(i + 2) % 4]
        signs.append(np.sign((bx - ax) * (cy_ - by) - (by - ay) * (cx_ - bx)))
    return abs(sum(signs)) == 4


def _sample_model_line(
    axis: str, value: float, start: float, end: float, n: int = 40
) -> np.ndarray:
    """Points along one court model line, in metres."""
    steps = np.linspace(start, end, n)
    if axis == "x":
        return np.column_stack([np.full(n, value), steps])
    return np.column_stack([steps, np.full(n, value)])


_MODEL_SAMPLES = np.concatenate(
    [_sample_model_line(*line) for line in VERIFICATION_LINES]
).astype(np.float64)


def select_court_boundary(
    lines: list[Line],
    mask: np.ndarray,
    hit_tolerance_px: float = 4.0,
    min_score: float = 0.80,
    min_margin: float = 0.05,
) -> Court:
    """Find which four candidate lines are the court's outer boundary, by trying
    every pairing and keeping the one whose homography best explains the court
    lines it was *not* built from.

    The four chosen lines define the homography, so they always fit and carry no
    information. The other eight do not, which is what makes them evidence. A
    wrong choice can match one of them by luck - the centre line survives a
    singles-for-doubles mix-up, since the court is symmetric - but not all eight.

    Note there is deliberately no check that the four corners form a court-shaped
    quadrilateral: any four points can be mapped onto any rectangle by a
    homography, so such a test would pass every candidate and prove nothing.

    Raises CourtCalibrationError if the best candidate is weak in absolute terms
    or barely beats the next one, rather than returning an answer that looks
    valid but is not.
    """
    horizontals, verticals = [], []
    for line in lines:
        angle = np.degrees(np.arctan2(-line.a, line.b)) % 180
        (horizontals if min(angle, 180 - angle) < 45 else verticals).append(line)

    if len(horizontals) < 2 or len(verticals) < 2:
        raise CourtCalibrationError(
            f"need at least two lines in each direction, found "
            f"{len(horizontals)} horizontal and {len(verticals)} vertical"
        )

    # Distance to the nearest line pixel, so scoring a point is one lookup.
    distance_to_line = cv2.distanceTransform(
        255 - mask, cv2.DIST_L2, 3
    )
    height, width = mask.shape
    world_corners = np.array(BOUNDARY_CORNERS_M, dtype=np.float32)

    best: Court | None = None
    runner_up = 0.0

    for i, top in enumerate(horizontals):
        for bottom in horizontals[i + 1 :]:
            # The boundary nearer the camera is lower in the image.
            far, near = sorted((top, bottom), key=_mean_image_y)
            for j, side_a in enumerate(verticals):
                for side_b in verticals[j + 1 :]:
                    left, right = sorted((side_a, side_b), key=_mean_image_x)

                    corners = [
                        intersect_lines(far, left),
                        intersect_lines(far, right),
                        intersect_lines(near, right),
                        intersect_lines(near, left),
                    ]
                    if any(c is None for c in corners):
                        continue
                    if not _plausible_quad(corners, width, height):
                        continue

                    homography = cv2.getPerspectiveTransform(
                        world_corners, np.array(corners, dtype=np.float32)
                    )
                    score = _score_homography(
                        homography, distance_to_line, hit_tolerance_px
                    )
                    if best is None or score > best.score:
                        runner_up = best.score if best else runner_up
                        best = Court(
                            homography, tuple(corners), (far, near, left, right), score, 0.0
                        )
                    elif score > runner_up:
                        runner_up = score

    if best is None:
        raise CourtCalibrationError("no candidate produced a usable quadrilateral")

    best = best._replace(runner_up_score=runner_up)
    if best.score < min_score:
        raise CourtCalibrationError(
            f"best court fit only explains {best.score:.1%} of the court lines it "
            f"was not built from (need {min_score:.0%}); the detected lines are "
            f"probably not a court"
        )
    if best.score - runner_up < min_margin:
        raise CourtCalibrationError(
            f"best fit {best.score:.1%} is too close to the next best "
            f"{runner_up:.1%}; the evidence does not distinguish them"
        )
    return best


def _mean_image_y(line: Line) -> float:
    return (line.extent[0][1] + line.extent[1][1]) / 2


def _mean_image_x(line: Line) -> float:
    return (line.extent[0][0] + line.extent[1][0]) / 2


def _plausible_quad(
    corners: list[tuple[float, float]],
    width: int,
    height: int,
    min_area_frac: float = 0.10,
    min_depth_frac: float = 0.20,
) -> bool:
    """Cheap rejection before the expensive scoring.

    Beyond convexity, this encodes a framing assumption rather than a geometric
    law: the court is the subject of the shot, so it takes up a substantial part
    of the frame. That assumption is what rules out quadrilaterals flattened into
    a thin horizontal band, which otherwise score perfectly by squeezing the
    whole court model into a text-dense strip of advertising boards where every
    predicted line lands near *some* pixel. On the sample clip the real court
    covers 18.8% of the frame and spans 40% of its height, against 5.6% and 12%
    for the best such impostor.

    Note this is not a test that the quadrilateral is court-shaped. That would be
    vacuous, since a homography maps any four points onto any rectangle.
    """
    margin_x, margin_y = width, height
    for x, y in corners:
        if not (-margin_x <= x <= 2 * width and -margin_y <= y <= 2 * height):
            return False
    if not _is_convex_quad(corners):
        return False

    pts = np.array(corners)
    if pts[:, 1].max() - pts[:, 1].min() < min_depth_frac * height:
        return False
    area = 0.5 * abs(
        np.dot(pts[:, 0], np.roll(pts[:, 1], -1))
        - np.dot(pts[:, 1], np.roll(pts[:, 0], -1))
    )
    return area >= min_area_frac * width * height


def _score_homography(
    homography: np.ndarray, distance_to_line: np.ndarray, tolerance: float
) -> float:
    """Fraction of the model's unused court lines that land on real line pixels."""
    projected = cv2.perspectiveTransform(
        _MODEL_SAMPLES.reshape(-1, 1, 2), homography
    ).reshape(-1, 2)

    height, width = distance_to_line.shape
    xs = np.round(projected[:, 0]).astype(int)
    ys = np.round(projected[:, 1]).astype(int)
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    if not inside.any():
        return 0.0

    hits = distance_to_line[ys[inside], xs[inside]] <= tolerance
    # Points falling outside the frame count against the hypothesis.
    return float(hits.sum()) / len(projected)


def court_model_lines() -> tuple[tuple[str, float, float, float], ...]:
    """Every line of the court, for drawing a calibration overlay."""
    return VERIFICATION_LINES + (
        ("x", _HALF_LINE, 0.0, COURT_LENGTH_M),
        ("x", COURT_WIDTH_M - _HALF_LINE, 0.0, COURT_LENGTH_M),
        ("y", _HALF_LINE, 0.0, COURT_WIDTH_M),
        ("y", COURT_LENGTH_M - _HALF_LINE, 0.0, COURT_WIDTH_M),
    )

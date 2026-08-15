from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from .court_dimensions import BOUNDARY_CORNERS_M, _MODEL_ENDPOINTS
from .line_merging import Line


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


def select_court_boundary(
    lines: list[Line],
    mask: np.ndarray,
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

    What is scored is how many *distinct* detected lines the model explains. That
    matters more than it sounds: asking only whether predicted lines land on line
    pixels rewards any hypothesis that squeezes the whole model into a small
    pixel-dense area, since everything then lands on something. Five such
    hypotheses tied at a perfect pixel score on the sample clip. Requiring eight
    distinct matches instead asks the hypothesis to explain eight different lines
    in eight different places, which a collapsed model cannot do - those five drop
    to between 0.125 and 0.375 while the real court stays at 1.0.

    Note there is deliberately no check that the four corners form a court-shaped
    quadrilateral: any four points can be mapped onto any rectangle by a
    homography, so such a test would pass every candidate and prove nothing.
    Neither is there any assumption about how much of the frame the court fills,
    which would not survive different framing or a different venue.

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

    described = _describe_lines(lines)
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
                    score = _count_distinct_matches(homography, described)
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
    corners: list[tuple[float, float]], width: int, height: int
) -> bool:
    """Cheap rejection before scoring: the corners must wind consistently and not
    fly off to infinity. Nothing here assumes anything about the court's size or
    position in frame - a quadrilateral squashed into a corner is rejected by
    scoring, on the evidence, rather than by a rule about framing."""
    for x, y in corners:
        if not (-width <= x <= 2 * width and -height <= y <= 2 * height):
            return False
    return _is_convex_quad(corners)


def _describe_lines(lines: list[Line]) -> dict:
    """Pack the detected lines into arrays once, so each hypothesis can be scored
    with a handful of vectorised comparisons instead of a Python loop."""
    extents = np.array([[e[0][0], e[0][1], e[1][0], e[1][1]] for e in (l.extent for l in lines)])
    direction = extents[:, 2:4] - extents[:, 0:2]
    return {
        "a": np.array([l.a for l in lines]),
        "b": np.array([l.b for l in lines]),
        "c": np.array([l.c for l in lines]),
        "angle": np.degrees(np.arctan2([-l.a for l in lines], [l.b for l in lines])) % 180,
        "start": extents[:, 0:2],
        "direction": direction,
        "length_sq": np.maximum((direction ** 2).sum(axis=1), 1e-9),
    }


def _count_distinct_matches(
    homography: np.ndarray,
    described: dict,
    angle_tol_deg: float = 5.0,
    distance_tol_px: float = 6.0,
) -> float:
    """Fraction of the model's lines that are explained by *different* detected
    lines.

    A match needs three things to agree, not one: the predicted line must run in
    the same direction as the detected line, pass close to it, and do so where
    that line actually has evidence rather than somewhere along its infinite
    extension. Counting distinct matches is what stops a degenerate hypothesis
    from scoring well by mapping every model line onto the same one or two
    detected lines.
    """
    projected = cv2.perspectiveTransform(
        _MODEL_ENDPOINTS.reshape(-1, 1, 2), homography
    ).reshape(-1, 2, 2)

    delta = projected[:, 1] - projected[:, 0]
    lengths = np.hypot(delta[:, 0], delta[:, 1])
    usable = lengths > 1e-6
    if not usable.any():
        return 0.0

    angles = np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) % 180
    midpoints = projected.mean(axis=1)

    angle_gap = np.abs(angles[:, None] - described["angle"][None, :])
    angle_gap = np.minimum(angle_gap, 180 - angle_gap)

    perpendicular = np.abs(
        described["a"][None, :] * midpoints[:, 0:1]
        + described["b"][None, :] * midpoints[:, 1:2]
        + described["c"][None, :]
    )

    offset = midpoints[:, None, :] - described["start"][None, :, :]
    along = (offset * described["direction"][None, :, :]).sum(axis=2) / described["length_sq"][None, :]

    ok = (
        (angle_gap <= angle_tol_deg)
        & (perpendicular <= distance_tol_px)
        & (along >= -0.15)
        & (along <= 1.15)
        & usable[:, None]
    )
    matched = {int(np.argmax(row)) for row in ok if row.any()}
    return len(matched) / len(ok)

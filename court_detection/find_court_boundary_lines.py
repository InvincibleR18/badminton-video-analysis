from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from .court_dimensions import BOUNDARY_CORNERS_M, SINGLES_SIDELINE_M, _MODEL_ENDPOINTS
from .line_merging import Line


# How many tying candidates to hand back. Each one drawn is a picture on disk, and a
# degenerate clip could tie hundreds of ways; the count of how many there were is
# reported whether or not they were all kept.
_MAX_TIED_KEPT = 8

# How far past the end of its paint a corner may sit and still count as on it, in
# court metres. Half the doubles alley, because the mistake this exists to catch is
# a boundary built on something one alley outside the real line: its corners then sit
# a whole alley past the paint. Measured on every clip, a real corner whose paint
# was detected sits within 5cm of it.
_CORNER_PAINT_TOL_M = SINGLES_SIDELINE_M / 2


class CourtCalibrationError(Exception):
    """Raised when no candidate boundary is convincing enough to trust.

    A tie carries the candidates that tied. A number cannot explain one: knowing two
    hypotheses account for the evidence equally well says nothing about which two,
    and that is the part worth looking at. Every other failure carries none.
    """

    def __init__(self, message: str, candidates: tuple[Court, ...] = ()):
        super().__init__(message)
        self.candidates = candidates


class Court(NamedTuple):
    homography: np.ndarray                       # court metres -> image pixels
    corners: tuple[tuple[float, float], ...]     # far-L, far-R, near-R, near-L
    boundary_lines: tuple[Line, Line, Line, Line]  # far, near, left, right
    score: float                                 # agreement of unused lines, 0..1
    runner_up_score: float
    corner_on_paint: tuple[bool, ...]            # per corner, in the order above
    # Every court that matched as many lines as this one, this one first, when it
    # was the corners that chose between them. Empty when the lines alone decided.
    tied_candidates: tuple[Court, ...] = ()


def intersect_lines(line_a: Line, line_b: Line) -> tuple[float, float] | None:
    """Where two lines cross, or None if they are parallel.

    The cross product is written out rather than handed to np.cross. Six multiplies
    and three subtractions do not need numpy, and building two arrays to get them
    costs 12.8 us a call against 0.43 us in plain floats - measured 30x. That matters
    only because of how often this runs: selecting a court from one background image
    calls this 711,436 times, which was 9 of the stage's 22 seconds.

    Bit-identical, not merely close. np.cross computes exactly these three
    expressions in this order, and IEEE-754 multiply and subtract are exact, so the
    doubles are the same doubles - checked against np.cross on 200,000 random line
    pairs plus parallel and degenerate cases, with zero mismatches.

    z first, so a parallel pair returns before the other two are computed.
    """
    z = line_a.a * line_b.b - line_a.b * line_b.a
    if abs(z) < 1e-9:
        return None
    x = line_a.b * line_b.c - line_a.c * line_b.b
    y = line_a.c * line_b.a - line_a.a * line_b.c
    return x / z, y / z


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


# How close a predicted line must pass to a detected one to count as explaining it,
# as a fraction of image width. 6px at 1280 wide, which is where it was measured.
#
# A fraction rather than a pixel count, for the same reason the line mask and the
# segment finder use fractions: the number is really "how far out of place a line can
# be and still be the same line", and that distance grows with the court's size in the
# picture. Fixed at 6px it silently tightened as footage got bigger - on a 2160x3840
# phone clip the court model landed dead on the paint and still scored 62.5%, because
# every prediction was two or three pixels further off than a number measured at 720p
# allowed, and the clip was reported as having no court at all.
MATCH_TOLERANCE_FRAC = 6.0 / 1280


def select_court_boundary(
    lines: list[Line],
    mask: np.ndarray,
    min_score: float = 0.80,
    min_margin: float = 0.05,
    match_tolerance_frac: float = MATCH_TOLERANCE_FRAC,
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

    When several guesses match the same number of lines, the one with the most
    corners on paint wins. The four chosen lines carry no information in where they
    are, but they do in where their paint stops: a real court's corners sit where
    its lines' paint meets, while a guess built on some other line has to run a
    boundary on past the end of its paint to reach it. On test_match2 the edge of
    the green mat sits one doubles alley outside each sideline, and a court
    stretched onto it matches all eight lines - its singles sidelines land on the
    real doubles sidelines, and a sideways stretch leaves every horizontal line
    where it was - but three of its four corners sit a whole alley past the end of
    the baselines' paint.

    That decides ties only, rather than being a rule every court must pass, because
    paint can go undetected right at a real corner. On professional_match2 the far
    baseline runs under floor lettering against the net's top tape and was found
    only partway, leaving the true far-right corner 2.2m past its paint. As a rule
    that would reject a court that is right; as a tie-break it only ever chooses
    between courts the lines already could not separate.

    Raises CourtCalibrationError if the best candidate is weak in absolute terms,
    ties with another on both lines and corners, or barely beats the next one,
    rather than returning an answer that looks valid but is not. A tie hands the
    tying candidates back with it, so the runner can draw them.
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
    match_tol_px = match_tolerance_frac * width

    # Guesses at the best line score so far. Only these have their corners checked:
    # a guess matching fewer lines cannot win whatever its corners say, and so few
    # reach the top that checking them costs nothing.
    best_score = -1.0
    tied: list[Court] = []        # to draw, at most _MAX_TIED_KEPT of them
    n_tied = 0                    # all of them, drawn or not
    leader: Court | None = None   # the most corners on paint among them
    n_leading = 0                 # how many share the leader's corner count
    runner_up = 0.0               # the best line score below best_score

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
                    score = _count_distinct_matches(
                        homography, described, distance_tol_px=match_tol_px
                    )
                    if score < best_score:
                        runner_up = max(runner_up, score)
                        continue

                    boundary = (far, near, left, right)
                    candidate = Court(
                        homography, tuple(corners), boundary, score, 0.0,
                        _corners_on_paint(corners, boundary, homography),
                    )
                    if score > best_score:
                        runner_up = max(runner_up, best_score)
                        best_score, tied, n_tied = score, [candidate], 1
                        leader, leader_rank, n_leading = candidate, _rank(candidate), 1
                        continue

                    # Every score counts matches over the same eight model lines, so
                    # reaching here means an exact tie rather than a float coin-toss.
                    n_tied += 1
                    if len(tied) < _MAX_TIED_KEPT:
                        tied.append(candidate)
                    rank = _rank(candidate)
                    if rank > leader_rank:
                        leader, leader_rank, n_leading = candidate, rank, 1
                    elif rank == leader_rank:
                        n_leading += 1

    if leader is None:
        raise CourtCalibrationError("no candidate produced a usable quadrilateral")

    best = leader._replace(runner_up_score=runner_up)
    if best.score < min_score:
        raise CourtCalibrationError(
            f"best court fit only explains {best.score:.1%} of the court lines it "
            f"was not built from (need {min_score:.0%}); the detected lines are "
            f"probably not a court"
        )
    # The leader is always among those drawn, even if it arrived after the drawing
    # list was full. Most corners on paint first, so when the corners decided, the
    # court chosen is the first picture.
    if not any(c is leader for c in tied):
        tied[-1] = leader
    tied_courts = tuple(
        c._replace(runner_up_score=runner_up)
        for c in sorted(tied, key=lambda c: tuple(-v for v in _rank(c)))
    )

    # A tie and a narrow margin are different failures. A narrow margin is a close
    # call between two courts the evidence ranks; a tie means neither the lines nor
    # the corners can separate them, which is a fact about the evidence rather than
    # about a threshold, so it is the one that hands its candidates back.
    if n_leading > 1:
        raise CourtCalibrationError(
            f"{n_leading} candidates explain the evidence equally well at "
            f"{best.score:.1%} with {sum(best.corner_on_paint)} of 4 corners on paint "
            f"and {_lines_between_corners(best.corners, best.boundary_lines)} of 4 "
            f"lines between their corners each ({n_tied} tied on lines alone); "
            f"nothing distinguishes them",
            candidates=tied_courts,
        )
    if best.score - runner_up < min_margin:
        raise CourtCalibrationError(
            f"best fit {best.score:.1%} is too close to the next best "
            f"{runner_up:.1%}; the evidence does not distinguish them"
        )
    return best._replace(tied_candidates=tied_courts if n_tied > 1 else ())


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


def _rank(court: Court) -> tuple[int, int]:
    """How good a candidate is once the line score has already tied, best last.

    Corners on paint first, because it is the stronger evidence: it asks where a
    line's paint stops, which a court built on the wrong lines cannot fake. Lines
    between their corners second, as the tie-break for when that comes out level -
    which happens when the same corners are off the paint in every candidate, so the
    count carries no information about which is right.
    """
    return (sum(court.corner_on_paint),
            _lines_between_corners(court.corners, court.boundary_lines))


def _lines_between_corners(
    corners: tuple[tuple[float, float], ...],
    boundary: tuple[Line, Line, Line, Line],
) -> int:
    """How many of the four boundary lines have their paint *between* the two corners
    they join, rather than off to one side of them.

    The third tie-break, used only when the lines and then the corners both come out
    level. A real boundary line's paint lies between its two corners: it may stop
    short of them, which is why the corner test alone can miss this, but it does not
    sit somewhere else entirely. A line borrowed from another part of the court is
    collinear enough to be chosen and then has its paint outside that span.

    Measured on rec_2 rally_05 and rally_08, where two candidates each explained all
    eight lines and each put two of four corners on paint, so the first two tests came
    out level and the search refused to choose. On both clips the two differ only in
    the far line, and they differ totally: one candidate's far paint is 100% between
    its corners and the other's is 0%, with the other three lines at 99% in both. The
    half-way threshold sits far from either, so it is not a delicate number.

    The corners are far-L, far-R, near-R, near-L, and boundary is far, near, left,
    right - so each line's own two corners are the pairs below.
    """
    pairs = {0: (0, 1), 1: (3, 2), 2: (0, 3), 3: (1, 2)}   # far, near, left, right
    between = 0
    for i, line in enumerate(boundary):
        (x1, y1), (x2, y2) = line.extent
        start = np.array([x1, y1], dtype=float)
        along = np.array([x2 - x1, y2 - y1], dtype=float)
        length = float(np.hypot(*along))
        if length < 1e-6:
            continue
        direction = along / length

        first, second = (np.array(corners[c], dtype=float) for c in pairs[i])
        a = float((first - start) @ direction)
        b = float((second - start) @ direction)
        low, high = min(a, b), max(a, b)

        # How much of the evidence, which runs from 0 to length, falls inside that.
        overlap = max(0.0, min(length, high) - max(0.0, low))
        if overlap / length > 0.5:
            between += 1
    return between


def _corners_on_paint(
    corners: list[tuple[float, float]],
    boundary: tuple[Line, Line, Line, Line],
    homography: np.ndarray,
) -> tuple[bool, ...]:
    """Whether each corner lies on the paint of both lines that meet there.

    A corner is where two infinite lines cross, so it lies exactly on both of them
    by construction. What can differ is whether each line's *paint* reaches it -
    the span its detected pixels covered - or the line had to be extended past its
    end to get there.

    Measured in court metres through this guess's own homography, so the
    tolerance means the same at any resolution, zoom or distance from the camera.
    """
    far, near, left, right = boundary
    to_court = np.linalg.inv(homography)
    return tuple(
        _metres_past_paint(corner, horizontal, to_court) <= _CORNER_PAINT_TOL_M
        and _metres_past_paint(corner, vertical, to_court) <= _CORNER_PAINT_TOL_M
        for corner, horizontal, vertical in zip(
            corners, (far, far, near, near), (left, right, right, left)
        )
    )


def _metres_past_paint(
    point: tuple[float, float], line: Line, to_court: np.ndarray
) -> float:
    """How far beyond the end of `line`'s paint `point` is, in court metres, for a
    point lying on the line. Zero when it is within the paint."""
    start, end = np.array(line.extent, dtype=np.float64)
    span = end - start
    along = (np.asarray(point, dtype=np.float64) - start) @ span / max(span @ span, 1e-9)
    if 0.0 <= along <= 1.0:
        return 0.0
    paint_end = start if along < 0 else end
    in_court = cv2.perspectiveTransform(
        np.array([[point, paint_end]], dtype=np.float64), to_court
    )[0]
    return float(np.hypot(*(in_court[0] - in_court[1])))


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
    distance_tol_px: float = 6.0,   # callers pass MATCH_TOLERANCE_FRAC * image width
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

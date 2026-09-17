"""Draw what court detection decided, so it can be checked by eye.

Both functions take an image and return an image. Writing them to disk is the
runner's job (GUIDELINES 1), which is what lets the single-clip runner and the
batch runner produce the same picture without either owning it.
"""

from __future__ import annotations

import cv2
import numpy as np

from .find_court_boundary_lines import Court
from .court_dimensions import court_model_lines, net_foot_line

# Enough points to follow the curve a perspective transform puts on a straight
# line. A straight line in metres is still straight in pixels under a homography,
# but sampling along it keeps the drawing correct if that ever stops being true.
_POINTS_PER_LINE = 60

YELLOW = (0, 255, 255)
MAGENTA = (255, 0, 255)
RED = (0, 0, 255)
CYAN = (255, 255, 0)


def _project(homography: np.ndarray, axis: str, value: float,
             start: float, end: float) -> np.ndarray:
    """One court line, in metres, mapped to image pixels."""
    steps = np.linspace(start, end, _POINTS_PER_LINE)
    points = (
        np.column_stack([np.full(_POINTS_PER_LINE, value), steps])
        if axis == "x"
        else np.column_stack([steps, np.full(_POINTS_PER_LINE, value)])
    )
    return cv2.perspectiveTransform(
        points.reshape(-1, 1, 2).astype(np.float64), homography
    ).reshape(-1, 2)


def draw_court_lines(image: np.ndarray, court: Court, colour: tuple = MAGENTA,
                     thickness: int = 1) -> np.ndarray:
    """The court's painted lines in magenta, drawn onto `image` in place.

    Magenta because nothing else on a badminton court is: the floor is green or blue,
    the paint is white, and the two players' skeletons are green and blue to match
    which end they are at. Yellow, which this used to be, is also the colour of the
    hit caption, so the one line telling you a hit was called competed with the
    scenery it was drawn over.

    Only the paint. Everything draw_court_model_overlay adds on top - the corner
    markers, the caption, the net's foot - is there to check the calibration, and
    this version goes under every frame of the demo video, where the play is what
    matters and a caption across the far court would sit on top of the players.

    colour and thickness are here for the demo video, which wants a heavier line -
    one pixel is right for checking whether the model sits on the paint and too thin
    to read on a screen across a room. The defaults are what every diagnostic uses.
    """
    for axis, value, start, end in court_model_lines():
        projected = _project(court.homography, axis, value, start, end)
        cv2.polylines(image, [projected.round().astype(np.int32)], False, colour,
                      thickness)
    return image


def draw_court_model_overlay(background: np.ndarray, court: Court) -> np.ndarray:
    """The court model drawn over the empty court, for comparison with the paint.

    The check this supports is whether the magenta lines sit on the white ones. They
    are drawn from the court's real dimensions through the homography, so anywhere
    they drift off the paint is where the homography is wrong.
    """
    overlay = draw_court_lines(background.copy(), court)

    # The net's foot, in yellow and twice as thick: on the court plane, so the
    # homography reaches it. It marks the halfway line dividing the near half from
    # the far half, and is a different colour from the court lines because it is a
    # different kind of thing - a line we derived, not one anybody painted.
    axis, value, start, end = net_foot_line()
    projected = _project(court.homography, axis, value, start, end)
    cv2.polylines(overlay, [projected.round().astype(np.int32)], False, YELLOW, 2)

    for i, (x, y) in enumerate(court.corners):
        cv2.circle(overlay, (int(round(x)), int(round(y))), 6, RED, -1)
        cv2.putText(overlay, str(i), (int(x) + 10, int(y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
    cv2.putText(overlay, "magenta = predicted court lines, white = real paint",
                (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, MAGENTA, 2)
    cv2.putText(overlay, "yellow = net FOOT (on the floor). net TOP is 1.55m up,",
                (18, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2)
    cv2.putText(overlay, "off the court plane, so this homography cannot place it.",
                (18, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2)
    return overlay


def draw_boundary_candidate(
    background: np.ndarray, court: Court, label: str
) -> np.ndarray:
    """One candidate boundary, with the four detected lines it was built from.

    For when the search cannot choose. draw_court_model_overlay alone cannot explain
    a tie, because the thing the tied candidates have in common is that they all sit
    on the paint - that is what tied them. What separates them is which four of the
    detected lines each one picked as the boundary, so those are drawn in cyan, and
    only along the span where each line actually has pixels behind it rather than
    along its infinite extension. A candidate built on something that is not a court
    line shows up as cyan lying somewhere there is no white paint.

    A corner that is not on the paint of both its lines - where a line had to be
    extended past the end of its paint to reach it - is ringed. Those rings are what
    the search counts to break a tie, so the picture shows the tie-break's evidence
    rather than just its result.

    Cyan because the other three colours in this picture are taken: magenta is the
    predicted paint, red the corners, yellow the net's foot.
    """
    overlay = draw_court_model_overlay(background, court)
    for name, line in zip(("far", "near", "left", "right"), court.boundary_lines):
        (x1, y1), (x2, y2) = line.extent
        cv2.line(overlay, (round(x1), round(y1)), (round(x2), round(y2)), CYAN, 2)
        cv2.putText(overlay, name, (round((x1 + x2) / 2) + 8, round((y1 + y2) / 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, CYAN, 2)
    for (x, y), on_paint in zip(court.corners, court.corner_on_paint):
        if not on_paint:
            cv2.circle(overlay, (round(x), round(y)), 16, CYAN, 2)
    cv2.putText(overlay, "cyan = the four detected lines chosen, ringed = corner off their paint",
                (18, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.6, CYAN, 2)
    cv2.putText(overlay, label, (18, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.6, CYAN, 2)
    return overlay


def zoom_court_corners(image: np.ndarray, points, half: int = 55, scale: int = 4):
    """Crops around each point, magnified and laid out side by side.

    At full frame scale a court line is one pixel wide and a gap between the
    prediction and the paint is invisible. Magnified, it is obvious.
    """
    height, width = image.shape[:2]
    panels = []
    for i, (x, y) in enumerate(points):
        cx, cy = int(round(x)), int(round(y))
        x0, y0 = max(0, cx - half), max(0, cy - half)
        crop = image[y0 : min(height, cy + half), x0 : min(width, cx + half)]
        if crop.size == 0:
            continue
        panel = cv2.resize(crop, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_NEAREST)
        cv2.putText(panel, f"corner {i}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)
        panels.append(cv2.copyMakeBorder(panel, 2, 2, 2, 2,
                                         cv2.BORDER_CONSTANT, value=(60, 60, 60)))
    tallest = max(p.shape[0] for p in panels)
    padded = [
        cv2.copyMakeBorder(p, 0, tallest - p.shape[0], 0, 0,
                           cv2.BORDER_CONSTANT, value=(20, 20, 20))
        for p in panels
    ]
    return np.hstack(padded)

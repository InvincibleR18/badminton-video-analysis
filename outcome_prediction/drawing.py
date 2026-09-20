"""Draw the landing and the call it produced, so both can be checked by eye.

Two pictures, because they answer different questions and neither answers the other's.

The video frame says whether the marker is on the shuttle: it is drawn over the actual
landing frame, with the court model under it, and if the detector was looking at a
shoulder that is immediately obvious.

The plan view says whether the call is right. In the video frame a shuttle 0.15m
inside a sideline at the far end of the court is a couple of pixels from the paint,
seen at a glancing angle, and no amount of staring settles it. Seen from above, with
the court drawn to scale and the measurement's own error drawn as a ring around the
point, there is nothing left to judge - the ring either crosses the line or it does
not.

Both take data and return an image; writing files is the runner's job (GUIDELINES 1).
"""

from __future__ import annotations

import cv2
import numpy as np

from court_detection import (
    COURT_LENGTH_M,
    COURT_WIDTH_M,
    Court,
    court_model_lines,
    draw_court_lines,
    in_bounds_region_m,
    net_foot_line,
)
from hit_attribution import FAR_COLOUR, NEAR_COLOUR
from hit_detection import ORANGE, draw_caption, banner_scale, draw_top_banner

from .landing_call import Call, CrossCheck, LandingPoint, Outcome

# The plan view's scale and border, in pixels per metre and metres. Everything in that
# picture is derived from these two, so the court cannot come out the wrong shape.
PLAN_PIXELS_PER_METRE = 50
PLAN_MARGIN_M = 1.5

# A band above the court for the captions. They cannot go over the picture: a landing
# past the far baseline is drawn at the top of it, which is exactly where a caption
# block would sit, and the first version of this hid the one thing the picture is for.
PLAN_HEADER_PX = 170

PLAN_BACKGROUND = (35, 35, 35)
PLAN_IN_BOUNDS = (45, 70, 45)       # the valid region, tinted so in/out reads at a glance
PLAN_PAINT = (255, 255, 255)
PLAN_NET = (0, 255, 255)
GREY = (150, 150, 150)
WHITE = (255, 255, 255)

# How the banner is sized and where it sits are hit_detection.drawing's, so that the
# demo video's hit labels come out the same size in the same place as this.
_FONT = cv2.FONT_HERSHEY_SIMPLEX

_WINNER_COLOUR = {"near": NEAR_COLOUR, "far": FAR_COLOUR}


def call_text(call: Call) -> str:
    """The call in one line: which way, by how much, and how sure.

    The margin is given twice, in metres and in grid steps, because neither means much
    without the other: 0.16m sounds decisive until it is also 0.9 of the smallest
    distance the detector can resolve there.
    """
    which = "IN" if call.inside else "OUT"
    marginal = " - MARGINAL" if call.marginal else ""
    return (f"{which} by {abs(call.margin_m):.2f}m "
            f"= {call.margin_steps:.1f} grid steps{marginal}")


def draw_winner_banner(image: np.ndarray, call: Call, outcome: Outcome,
                       top_px: int | None = None) -> np.ndarray:
    """Who won, big, across the top of the picture. Drawn in place.

    Big and centred because it is the answer, and everything else in these pictures is
    the working behind it. In the corner at caption size it read as one more diagnostic
    line among five, which is exactly what it is not.

    A marginal call says so directly underneath, in the same place, rather than as a
    word tucked into the end of the margin line. The whole point of the flag is that
    somebody looking at the answer sees the doubt attached to it.

    top_px places the top of the banner, for a picture that already has something at the
    top. Without it the banner sits a fixed fraction down from the top edge, which is
    what a video frame wants - the play is in the middle and the corners are free.
    """
    scale, thickness = banner_scale(image.shape[1])
    # No winner is a real result here, not a missing one: the shuttle landed out and
    # nobody was attributed the hit that sent it there. It says so in grey, in the
    # place the answer goes, rather than leaving the picture with nothing at the top
    # and the reader wondering whether the stage ran.
    head = "NO WINNER" if outcome.winner is None else f"{outcome.winner.upper()} WINS!"
    baseline_y, text_height = draw_top_banner(
        image, head, GREY if outcome.winner is None else _WINNER_COLOUR[outcome.winner],
        top_px, scale, thickness,
    )
    if outcome.winner is None:
        draw_top_banner(image, "LAST HIT NOT ATTRIBUTED",
                        GREY, baseline_y + text_height // 2,
                        scale * 0.35, max(1, thickness // 2))
        return image

    if call.marginal:
        # Short on purpose: it is centred under the banner and the caption stack runs
        # down the left, so a long line reaches across and sits on top of it. The
        # metres are already in that stack.
        draw_top_banner(image, f"TOO CLOSE TO CALL - {call.margin_steps:.1f} grid steps",
                        ORANGE, baseline_y + text_height // 2,
                        scale * 0.35, max(1, thickness // 2))
    return image


def draw_landing_call(
    frame: np.ndarray,
    court: Court,
    point: LandingPoint,
    call: Call | None,
    outcome: Outcome | None,
    cross: CrossCheck | None = None,
    trail: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """The landing frame with the court on it, the shuttle marked, and the call.

    call and outcome are None when the landing position was not trusted. The picture is
    still drawn, and is the more useful one of the two: it shows where the detector
    actually was when the rally ended.
    """
    panel = frame.copy()
    draw_court_lines(panel, court)

    # The last few frames of the shuttle's path, so the marker can be seen arriving
    # rather than judged on its own. A marker sitting off the end of its own trail is
    # the signature of the detector losing the shuttle at contact.
    for x, y in trail or []:
        cv2.circle(panel, (int(round(x)), int(round(y))), 3, GREY, -1)

    # An untrusted point is drawn differently on purpose. It is not a landing that
    # happened to be close - it is where the detector was looking while it had lost the
    # shuttle, and it is here as the evidence for refusing rather than as an answer.
    # Wearing the landing's own orange would say the opposite.
    x, y = int(round(point.x_px)), int(round(point.y_px))
    if point.trusted:
        cv2.circle(panel, (x, y), 18, ORANGE, 3)
        cv2.drawMarker(panel, (x, y), ORANGE, cv2.MARKER_CROSS, 14, 2)
    else:
        cv2.drawMarker(panel, (x, y), GREY, cv2.MARKER_TILTED_CROSS, 30, 2)
        draw_caption(panel, "detector was looking here, not at the shuttle",
                     (x + 20, y + 6), GREY, 0.5, 1)

    colour = ORANGE if point.trusted else GREY
    lines = [
        (f"landing frame {point.frame}  conf {point.confidence:.2f}", colour),
        (f"court ({point.x_m:.2f}, {point.y_m:.2f})m  {point.side} half", colour),
    ]
    if call is None or outcome is None:
        lines.append(("hit detection says the rally ended on this frame; the shuttle",
                      GREY))
        lines.append(("detector did not have the shuttle here, so no call is made",
                      GREY))
    else:
        lines.append((call_text(call), ORANGE))
        # Which of the two rules decided it, and therefore which measurement above is
        # load-bearing. An out call turns on the hit, so the frame it was read from is
        # what a reader has to check; an in call turns on the marker's position, and
        # naming a hit beside it would only invite the wrong thing to be checked.
        # Short, like the marginal line above: the banner is centred over this stack,
        # so anything much longer than the position lines runs underneath it. What the
        # rule means is in summary.txt, where there is room for a sentence.
        if cross is not None and outcome.decided_by == "last hitter":
            lines.append((f"decided by the hit at {cross.hit_frame}: "
                          f"{cross.hitter.upper()}", GREY))
        elif outcome.decided_by == "hitter unknown":
            lines.append(("no hit before the landing" if cross is None
                          or cross.hit_frame is None else
                          f"hit at {cross.hit_frame} named nobody", GREY))
        elif cross is not None and cross.verdict == "same side":
            lines.append((f"last hit {cross.hit_frame} {cross.hitter.upper()}: "
                          f"same side it landed on", GREY))
    for i, (text, colour) in enumerate(lines):
        draw_caption(panel, text, (12, 28 + i * 30), colour)
    if call is not None and outcome is not None:
        draw_winner_banner(panel, call, outcome)
    return panel


def _plan_size() -> tuple[int, int]:
    width = int(round((COURT_WIDTH_M + 2 * PLAN_MARGIN_M) * PLAN_PIXELS_PER_METRE))
    height = int(round((COURT_LENGTH_M + 2 * PLAN_MARGIN_M) * PLAN_PIXELS_PER_METRE))
    return width, height + PLAN_HEADER_PX


def _to_plan(x_m: float, y_m: float) -> tuple[int, int]:
    """Court metres to a pixel in the plan view.

    The far end is at the top, matching the camera's view of the court, so a landing
    in the top half of this picture is a landing in the top half of the video.
    """
    return (int(round((x_m + PLAN_MARGIN_M) * PLAN_PIXELS_PER_METRE)),
            int(round((y_m + PLAN_MARGIN_M) * PLAN_PIXELS_PER_METRE)) + PLAN_HEADER_PX)


def draw_court_plan(
    point: LandingPoint,
    call: Call | None,
    outcome: Outcome | None,
    singles: bool = True,
    nearby_m: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """The court from above, to scale, with the landing on it.

    The ring around the landing is one detector grid step converted to metres at that
    point - the finest distinction this measurement can support. A ring that crosses a
    line is a call that could go either way, which is the same thing call.marginal says
    in words.
    """
    width, height = _plan_size()
    plan = np.full((height, width, 3), PLAN_BACKGROUND, dtype=np.uint8)

    x_min, x_max, y_min, y_max = in_bounds_region_m(singles)
    cv2.rectangle(plan, _to_plan(x_min, y_min), _to_plan(x_max, y_max),
                  PLAN_IN_BOUNDS, -1)

    for axis, value, start, end in court_model_lines():
        first = (value, start) if axis == "x" else (start, value)
        second = (value, end) if axis == "x" else (end, value)
        cv2.line(plan, _to_plan(*first), _to_plan(*second), PLAN_PAINT, 1)

    axis, value, start, end = net_foot_line()
    cv2.line(plan, _to_plan(start, value), _to_plan(end, value), PLAN_NET, 2)

    # Where the shuttle was over the frames around the landing, so a position that is
    # jumping about is visible as such next to the one frame that was used.
    for x_m, y_m in nearby_m or []:
        cv2.circle(plan, _to_plan(x_m, y_m), 2, GREY, -1)

    at = _to_plan(point.x_m, point.y_m)
    mark = ORANGE if point.trusted else GREY
    if np.isfinite(point.uncertainty_m):
        cv2.circle(plan, at, int(round(point.uncertainty_m * PLAN_PIXELS_PER_METRE)),
                   mark, 1)
    cv2.circle(plan, at, 3, mark, -1)

    draw_caption(plan, "FAR end", (12, PLAN_HEADER_PX + 22), WHITE, 0.5, 1)
    draw_caption(plan, "NEAR end (camera)", (12, height - 12), WHITE, 0.5, 1)
    # The position label goes on whichever side of the point has room. A landing near
    # the right sideline is common and its label ran off the edge of the picture.
    label = f"({point.x_m:.2f}, {point.y_m:.2f})m"
    label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
    label_x = (at[0] - label_width - 12 if at[0] + label_width + 16 > width
               else at[0] + 10)
    draw_caption(plan, label, (label_x, at[1] + 4), mark, 0.5, 1)

    lines = [(f"frame {point.frame}  conf {point.confidence:.2f}  "
              f"ring = 1 detector grid step = {point.uncertainty_m:.2f}m", WHITE)]
    if call is None or outcome is None:
        lines.append(("position not trusted - no call", GREY))
    else:
        lines.append((f"{'singles' if singles else 'doubles'}: {call_text(call)}",
                      ORANGE))
    for i, (text, colour) in enumerate(lines):
        draw_caption(plan, text, (12, 26 + i * 26), colour, 0.5, 1)
    # Under the caption lines rather than over them: this picture's header is a band of
    # its own, so the banner gets a row in it instead of covering one.
    if call is not None and outcome is not None:
        draw_winner_banner(plan, call, outcome, top_px=26 + len(lines) * 26)
    return plan

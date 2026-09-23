"""The text and colours shared by the pictures drawn over a frame of play.

Draws in place; writing files is the runner's job (GUIDELINES 1).

Every caption is drawn on a dark chip. The court is green, the floor around it often
blue, and text in the colours these pictures use over those backgrounds is unreadable
in exactly the frames worth reading. A chip fixes that without giving up the colour
coding that ties a label to what it names.
"""

from __future__ import annotations

import cv2

YELLOW = (0, 255, 255)
CHIP = (0, 0, 0)

# The landing, wherever it is marked - landing.png, the court plan, the demo video. A
# colour kept for that one frame is what makes the frame that ends the rally findable
# by scrubbing rather than by reading.
ORANGE = (0, 140, 255)

WHITE = (255, 255, 255)

_FONT = cv2.FONT_HERSHEY_SIMPLEX

# The banner across the top of a picture: how big it is and where it sits.
#
# Sized from the width of whatever it is drawn on, so it comes out the same size
# relative to the picture on a 1280-wide video frame and on the much narrower plan
# view. 640 gives font scale 2.0 on 720p footage, which is about a 45-pixel-tall
# capital - readable while the video plays rather than only when paused.
BANNER_WIDTH_PER_SCALE = 640
BANNER_TOP_FRACTION = 0.06


def draw_caption(image, text: str, origin: tuple[int, int], colour: tuple,
                 scale: float = 0.7, thickness: int = 2) -> None:
    """One line of text on a dark chip, so it reads over any background."""
    (w, h), baseline = cv2.getTextSize(text, _FONT, scale, thickness)
    x, y = origin
    cv2.rectangle(image, (x - 4, y - h - 4), (x + w + 4, y + baseline + 2), CHIP, -1)
    cv2.putText(image, text, (x, y), _FONT, scale, colour, thickness, cv2.LINE_AA)


def banner_scale(width: int) -> tuple[float, int]:
    """The font scale and stroke thickness a top banner is drawn at, for this width."""
    return width / BANNER_WIDTH_PER_SCALE, max(2, round(width / 320))


def draw_top_banner(image, text: str, colour: tuple, top_px: int | None = None,
                    scale: float | None = None, thickness: int | None = None,
                    right_px: int | None = None) -> tuple[int, int]:
    """One line of large text across the top of a picture. Drawn in place.

    Big because what goes here is an answer, and everything else in these pictures is
    the working behind it. At caption size it reads as one more diagnostic line among
    five, which is exactly what it is not.

    Returns the baseline it was drawn at and the height of the text, which is what a
    caller needs to stack a second line underneath without knowing how the size was
    worked out. top_px places the top of the text, for a picture that already has
    something at the top; without it the banner sits a fixed fraction down from the
    top edge.

    Centred unless right_px is given, which right-aligns the text so it ends at that
    x. Centred is for a still being read on its own, where the middle is where the eye
    starts. A video wants the corner instead: the play is in the middle of the frame,
    so a centred banner sits exactly where the shuttle and the players are - which on
    phone footage, where the court fills more of the picture, covers them outright.
    The demo video therefore stacks its banners against the same right edge as the
    diagnostic panel; see demo_drawing.drawing._banner_style.

    Here rather than in outcome_prediction, where the winner's banner is, because
    the demo video puts its hit labels in the same place and they have to come out
    the same size. That is also why draw_caption lives here.
    """
    height, width = image.shape[:2]
    default_scale, default_thickness = banner_scale(width)
    scale = default_scale if scale is None else scale
    thickness = default_thickness if thickness is None else thickness

    (text_width, text_height), _ = cv2.getTextSize(text, _FONT, scale, thickness)
    top = int(round(height * BANNER_TOP_FRACTION)) if top_px is None else top_px
    baseline_y = top + text_height
    # max(0, ...) so a banner wider than the space it is aligned into is clipped at
    # the right edge rather than pushed off the left of the frame, where the start of
    # the text - the part that says which answer this is - would be the half lost.
    left = ((width - text_width) // 2 if right_px is None
            else max(0, right_px - text_width))
    draw_caption(image, text, (left, baseline_y), colour, scale, thickness)
    return baseline_y, text_height

"""Draw what the pipeline decided over a video frame, for checking by eye.

Takes an image and returns an image; writing the video is the runner's job
(GUIDELINES 1), the same arrangement as court_detection.drawing.

This is the one picture that answers every question the pipeline can currently be
asked - where the court is, where the players are, where the shuttle is, how sure the
detector was, whether this frame was called a hit and who the model says hit it - so
that checking a call does not mean holding three files side by side.

Every caption is drawn on a dark chip. The court is green, the near player's skeleton
is green, the far player's is blue, and text in any of those colours over any of
those backgrounds is unreadable in exactly the frames worth reading. A chip fixes
that without giving up the colour coding that ties a verdict to the body it names.
"""

from __future__ import annotations

import cv2

from court_detection import Court, draw_court_lines
from player_pose import PlayerPoses, draw_players
from shuttle_detection import ShuttlePeak

# A hit lasts one frame. The label is held slightly longer so it is not missed when
# stepping through, but short enough that it stays clear which frame was picked.
HIT_LABEL_FRAMES = 2

RED = (0, 0, 255)
YELLOW = (0, 255, 255)
CHIP = (0, 0, 0)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_caption(image, text: str, origin: tuple[int, int], colour: tuple,
                 scale: float = 0.7, thickness: int = 2) -> None:
    """One line of text on a dark chip, so it reads over any background."""
    (w, h), baseline = cv2.getTextSize(text, _FONT, scale, thickness)
    x, y = origin
    cv2.rectangle(image, (x - 4, y - h - 4), (x + w + 4, y + baseline + 2), CHIP, -1)
    cv2.putText(image, text, (x, y), _FONT, scale, colour, thickness, cv2.LINE_AA)


def review_frame(frame, peak: ShuttlePeak, lines: list[tuple[str, tuple]] | None = None,
                 court: Court | None = None, players: PlayerPoses | None = None):
    """One video frame with the court under it, the players on it, the shuttle marked
    and any captions stacked beside it.

    Full size rather than the network's 512x288, because the shuttle is a few pixels
    across and a shrunken frame cannot be used to check a call by eye.

    Drawn in that order deliberately: the court is scenery and goes at the bottom,
    the players are drawn over it, and the shuttle and its captions go on top so they
    are never hidden behind a skeleton - the shuttle is the smallest thing here and
    the one a call is checked against.

    lines is a list of (text, colour) drawn one under another, so that a frame can
    carry both what found the hit and who the model says hit it. Both are kept
    because they answer different questions and disagree in interesting ways.

    court and players are optional because a clip that lost either still needs this
    picture, and that is exactly the clip worth watching.
    """
    panel = frame.copy()
    if court is not None:
        draw_court_lines(panel, court)
    if players is not None:
        draw_players(panel, players)

    x, y = int(round(peak.x)), int(round(peak.y))
    cv2.circle(panel, (x, y), 14, RED, 2)
    draw_caption(panel, f"{peak.confidence:.2f}", (x + 20, y + 5), RED, 0.6)

    for i, (text, colour) in enumerate(lines or []):
        draw_caption(panel, text, (x + 20, y + 34 + i * 30), colour)

    draw_caption(panel, f"frame {peak.frame}", (12, 28), YELLOW)
    return panel


def hit_labels(events) -> dict[int, str]:
    """Which frames carry a label in the review video, and what it says."""
    labels: dict[int, str] = {}
    for event in events:
        for offset in range(HIT_LABEL_FRAMES):
            labels.setdefault(event.frame + offset, f"HIT {event.caught_by}")
    return labels

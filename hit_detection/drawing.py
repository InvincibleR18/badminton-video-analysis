"""Draw what the pipeline decided over a video frame, for checking by eye.

Takes an image and returns an image; writing the video is the runner's job
(GUIDELINES 1), the same arrangement as court_detection.drawing.

This is the one picture that answers every question the pipeline can currently be
asked - where the court is, where the shuttle is, how sure the detector was, and
whether this frame was called a hit - so that checking a call does not mean
holding three files side by side.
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


def review_frame(frame, peak: ShuttlePeak, label: str | None,
                 court: Court | None = None, players: PlayerPoses | None = None,
                 label_colour: tuple = YELLOW):
    """One video frame with the court under it, the players on it, and the shuttle
    marked.

    Full size rather than the network's 512x288, because the shuttle is a few pixels
    across and a shrunken frame cannot be used to check a call by eye.

    Drawn in that order deliberately: the court is scenery and goes at the bottom,
    the players are drawn over it, and the shuttle and its label go on top so they
    are never hidden behind a skeleton - the shuttle is the smallest thing here and
    the one a call is checked against.

    Both court and players are optional because a clip that lost either still needs
    this picture, and that is exactly the clip worth watching.
    """
    panel = frame.copy()
    if court is not None:
        draw_court_lines(panel, court)
    if players is not None:
        draw_players(panel, players)
    x, y = int(round(peak.x)), int(round(peak.y))
    cv2.circle(panel, (x, y), 14, RED, 2)
    cv2.putText(panel, f"{peak.confidence:.2f}", (x + 20, y + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
    if label is not None:
        cv2.putText(panel, label, (x + 20, y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, label_colour, 2)
    cv2.putText(panel, f"frame {peak.frame}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2)
    return panel


def hit_labels(events) -> dict[int, str]:
    """Which frames carry a label in the review video, and what it says."""
    labels: dict[int, str] = {}
    for event in events:
        for offset in range(HIT_LABEL_FRAMES):
            labels.setdefault(event.frame + offset, f"HIT {event.caught_by}")
    return labels

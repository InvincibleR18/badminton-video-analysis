"""Draw the network's raw output next to the frame it came from.

The heatmap is the only place the detector's uncertainty is visible. The track
keeps one position per frame, which cannot tell a shuttle the network never saw
from one it saw faintly and something brighter outscored - and that second case is
real: on one clip the shuttle left the picture and the brightest remaining spot was
a player's sock, reported with the same confidence a faint shuttle would get.

Takes images and returns an image; writing the video is the runner's job
(GUIDELINES 1), as in the other two stages.
"""

from __future__ import annotations

import cv2
import numpy as np

from .heatmaps import MODEL_HEIGHT, MODEL_WIDTH, ShuttlePeak

RED = (0, 0, 255)
YELLOW = (0, 255, 255)


def frame_beside_heatmap(frame, heatmap, frame_i: int, peak: ShuttlePeak):
    """The frame next to its heatmap, so the bright spot can be checked against the
    shuttle by eye. Both panels are at the size the network works at."""
    left = cv2.resize(frame, (MODEL_WIDTH, MODEL_HEIGHT))
    grey = (np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8)
    right = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)

    x = int(round(peak.x * MODEL_WIDTH / frame.shape[1]))
    y = int(round(peak.y * MODEL_HEIGHT / frame.shape[0]))
    for panel in (left, right):
        cv2.circle(panel, (x, y), 9, RED, 1)
        # Alongside the circle rather than in a corner, so the number is read
        # together with the position it belongs to. Flipped to the left of the
        # circle near the right edge so it stays on the panel.
        text_x = x + 14 if x < MODEL_WIDTH - 70 else x - 62
        cv2.putText(panel, f"{peak.confidence:.2f}", (text_x, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 1)

    panel = np.hstack([left, right])
    cv2.putText(panel, f"frame {frame_i}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, YELLOW, 1)
    return panel

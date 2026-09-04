"""Find the frames where the shuttle was hit, from its path alone.

Two modules:

    hits      the rules - what in the shuttle's motion counts as a hit, what
              counts as a serve, which hit was the shuttle reaching the floor,
              and how a burst of frames around one impact collapses to the
              single frame that is reported
    drawing   the result drawn over a video frame, for checking by eye

hits.py's docstring has the physics and every measured number behind the
thresholds. Neither module reads or writes files.
"""

from .hits import (
    MIN_TRACKED_CONFIDENCE,
    Event,
    HitCandidate,
    find_events,
    find_hit_candidates_by_velocity_change,
    find_landing,
    find_serve_by_first_flight,
    rounding_step,
)
from .drawing import (
    HIT_LABEL_FRAMES,
    ORANGE,
    YELLOW,
    draw_caption,
    hit_labels,
    review_frame,
)

__all__ = [
    "MIN_TRACKED_CONFIDENCE",
    "Event",
    "HitCandidate",
    "find_events",
    "find_hit_candidates_by_velocity_change",
    "find_landing",
    "find_serve_by_first_flight",
    "rounding_step",
    "HIT_LABEL_FRAMES",
    "ORANGE",
    "YELLOW",
    "draw_caption",
    "hit_labels",
    "review_frame",
]

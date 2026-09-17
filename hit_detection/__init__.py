"""Find the frames where the shuttle was hit, from its path alone.

Two modules:

    hits      the rules - what in the shuttle's motion counts as a hit, what
              counts as a serve, which hit was the shuttle reaching the floor,
              and how a burst of frames around one impact collapses to the
              single frame that is reported. Measuring the motion and judging it
              are separate: measure_motion_change reports what every frame did,
              find_hit_candidates_by_velocity_change keeps the frames that pass
    drawing   the captions, banner and colours the pictures of play share

hits.py's docstring has the physics and every measured number behind the
thresholds. Neither module reads or writes files.
"""

from .hits import (
    MIN_TRACKED_CONFIDENCE,
    Event,
    HitCandidate,
    MotionMeasurement,
    find_events,
    find_hit_candidates_by_velocity_change,
    find_landing,
    find_serve_by_first_flight,
    measure_motion_change,
    rounding_step,
)
from .drawing import (
    BANNER_TOP_FRACTION,
    ORANGE,
    WHITE,
    YELLOW,
    banner_scale,
    draw_caption,
    draw_top_banner,
)

__all__ = [
    "MIN_TRACKED_CONFIDENCE",
    "Event",
    "HitCandidate",
    "MotionMeasurement",
    "find_events",
    "find_hit_candidates_by_velocity_change",
    "find_landing",
    "find_serve_by_first_flight",
    "measure_motion_change",
    "rounding_step",
    "BANNER_TOP_FRACTION",
    "ORANGE",
    "WHITE",
    "YELLOW",
    "banner_scale",
    "draw_caption",
    "draw_top_banner",
]

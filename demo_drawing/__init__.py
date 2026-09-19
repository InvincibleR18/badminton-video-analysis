"""Draw the demo video's frames: what the pipeline does, for somebody not debugging it.

This package draws; it does not hold or write videos. run_pipeline.py writes those,
to out/Demo Videos/.

Sits above every other package - it imports from court_detection, shuttle_detection,
player_pose, hit_detection, hit_attribution and outcome_prediction, and nothing
imports it - so a choice made for the demo cannot change a stage's own pictures.

    drawing       the frame: court, players, the shuttle on its flight, the banner
    diagnostics   the panel in the corner holding every number the frame lost, and
                  the hand labels beside what each hit detector claimed

Neither reads or writes files.
"""

from .drawing import (
    COURT_COLOUR,
    COURT_THICKNESS,
    DEMO_MIN_HIT_PROBABILITY,
    DEMO_MIN_SHUTTLE_CONFIDENCE,
    HIT_BANNER_FRAMES,
    JOINT_COLOUR,
    LANDING_BANNER_SECONDS,
    PLAYER_FAR_COLOUR,
    PLAYER_NEAR_COLOUR,
    SHUTTLE_COLOUR,
    TRAIL_COLOURS,
    TRAIL_SECONDS,
    demo_banners,
    demo_frame,
    draw_shuttle,
    draw_verdict,
    flight_colours,
)
from .diagnostics import (
    HIT_ROW_HOLD_FRAMES,
    PANEL_TOP_FRACTION,
    diagnostic_rows,
    draw_diagnostic_panel,
    hit_timelines,
    model_by_frame,
    motion_by_frame,
)

__all__ = [
    "COURT_COLOUR",
    "COURT_THICKNESS",
    "DEMO_MIN_HIT_PROBABILITY",
    "DEMO_MIN_SHUTTLE_CONFIDENCE",
    "HIT_BANNER_FRAMES",
    "JOINT_COLOUR",
    "LANDING_BANNER_SECONDS",
    "PLAYER_FAR_COLOUR",
    "PLAYER_NEAR_COLOUR",
    "SHUTTLE_COLOUR",
    "TRAIL_COLOURS",
    "TRAIL_SECONDS",
    "demo_banners",
    "demo_frame",
    "draw_shuttle",
    "draw_verdict",
    "flight_colours",
    "HIT_ROW_HOLD_FRAMES",
    "PANEL_TOP_FRACTION",
    "diagnostic_rows",
    "draw_diagnostic_panel",
    "hit_timelines",
    "model_by_frame",
    "motion_by_frame",
]

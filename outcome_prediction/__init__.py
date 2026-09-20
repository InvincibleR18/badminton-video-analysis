"""Turn the landing into an answer: in or out, and which player won the rally.

The stages run in order:

    landing_point_in_court_metres     landing_call  - the landing pixel -> court metres
    call_in_or_out_by_court_bounds    landing_call  - inside the lines, and by how much
    check_last_hit_crossed_the_net    landing_call  - who hit it last, and from where
    decide_winner_from_landing_and_last_hitter
                                      landing_call  - which player that gives the rally

The hitter is found before the ruling rather than after it because the ruling reads it:
an out call is decided by who hit the shuttle out and not by where it came down.

This is the last stage of the pipeline and the only one that answers the question the
project exists for. Everything before it is measurement; this is the ruling.

It rests on one thing being true, which hit detection had to establish first: that the
landing frame is the frame the shuttle reached the floor. On the floor is the only
place the court's plane-to-plane homography can put the shuttle, so a landing frame
that is a few frames early puts a mid-air shuttle on the court and this stage will
place it confidently in the wrong spot. Nothing here can detect that; it is visible
only in the pictures drawing produces.

landing_call.py's docstring has what is measured, how well, and what is not.
"""

from .landing_call import (
    MARGINAL_STEPS,
    MIN_LANDING_CONFIDENCE,
    SINGLES,
    Call,
    CrossCheck,
    LandingPoint,
    Outcome,
    call_in_or_out_by_court_bounds,
    check_last_hit_crossed_the_net,
    decide_winner_from_landing_and_last_hitter,
    landing_point_in_court_metres,
    uncertainty_metres_from_detector_grid,
)
from .drawing import (
    GREY,
    call_text,
    draw_court_plan,
    draw_landing_call,
    draw_winner_banner,
)

__all__ = [
    "MARGINAL_STEPS",
    "MIN_LANDING_CONFIDENCE",
    "SINGLES",
    "Call",
    "CrossCheck",
    "LandingPoint",
    "Outcome",
    "call_in_or_out_by_court_bounds",
    "check_last_hit_crossed_the_net",
    "decide_winner_from_landing_and_last_hitter",
    "landing_point_in_court_metres",
    "uncertainty_metres_from_detector_grid",
    "GREY",
    "call_text",
    "draw_court_plan",
    "draw_landing_call",
    "draw_winner_banner",
]

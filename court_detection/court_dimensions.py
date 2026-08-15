from __future__ import annotations


import numpy as np


COURT_WIDTH_M = 6.10
COURT_LENGTH_M = 13.40
LINE_WIDTH_M = 0.04

# The net stands across the middle of the court. Its foot is on the court plane,
# so the homography can place it; its top edge is 1.55m up and therefore off the
# plane, which no plane-to-plane mapping can reach.
NET_DISTANCE_M = COURT_LENGTH_M / 2
NET_HEIGHT_CENTRE_M = 1.524
NET_HEIGHT_POSTS_M = 1.55

# Detected lines sit at the centre of the painted stripe, half a line-width
# inside the boundary, so that is what the homography must be anchored to.
_HALF_LINE = LINE_WIDTH_M / 2
BOUNDARY_CORNERS_M = (
    (_HALF_LINE, _HALF_LINE),                                  # far-left
    (COURT_WIDTH_M - _HALF_LINE, _HALF_LINE),                   # far-right
    (COURT_WIDTH_M - _HALF_LINE, COURT_LENGTH_M - _HALF_LINE),  # near-right
    (_HALF_LINE, COURT_LENGTH_M - _HALF_LINE),                  # near-left
)

# Lines *not* used to build the homography, so they are independent evidence
# that it is right. Each is (constant_axis, value, from, to) in metres.
VERIFICATION_LINES = (
    ("x", 0.46, 0.0, COURT_LENGTH_M),    # left singles sideline
    ("x", 5.64, 0.0, COURT_LENGTH_M),    # right singles sideline
    ("x", 3.05, 0.0, 4.72),              # centre line, far half
    ("x", 3.05, 8.68, COURT_LENGTH_M),   # centre line, near half
    ("y", 0.76, 0.0, COURT_WIDTH_M),     # far doubles long service
    ("y", 4.72, 0.0, COURT_WIDTH_M),     # far short service
    ("y", 8.68, 0.0, COURT_WIDTH_M),     # near short service
    ("y", 12.64, 0.0, COURT_WIDTH_M),    # near doubles long service
)
# Just the two endpoints of each verification line. Scoring compares whole lines
# against whole detected lines, so sampling points along them is not needed.
_MODEL_ENDPOINTS = np.array(
    [
        [[value, start], [value, end]] if axis == "x" else [[start, value], [end, value]]
        for axis, value, start, end in VERIFICATION_LINES
    ],
    dtype=np.float64,
)



def court_model_lines() -> tuple[tuple[str, float, float, float], ...]:
    """Every painted line of the court, for drawing a calibration overlay."""
    return VERIFICATION_LINES + (
        ("x", _HALF_LINE, 0.0, COURT_LENGTH_M),
        ("x", COURT_WIDTH_M - _HALF_LINE, 0.0, COURT_LENGTH_M),
        ("y", _HALF_LINE, 0.0, COURT_WIDTH_M),
        ("y", COURT_LENGTH_M - _HALF_LINE, 0.0, COURT_WIDTH_M),
    )


def net_foot_line() -> tuple[str, float, float, float]:
    """Where the net meets the floor. This is on the court plane, so the
    homography places it - unlike the net's top edge, which is not.

    It is drawn separately from the painted lines because there is no paint here
    to check it against: it marks the halfway line of the court, which divides
    the near player's half from the far player's half.
    """
    return ("y", NET_DISTANCE_M, 0.0, COURT_WIDTH_M)

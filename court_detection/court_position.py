"""Turn a point in the picture into a point on the court.

The homography maps court metres to image pixels; this is the way back. It applies
to one kind of point only - something lying on the floor. A player's feet are on the
floor. A shuttle in mid-air is not, and fed one this returns a confident wrong
answer, which is why the only moment of a rally it can place the shuttle is the
frame it reaches the ground.

Lives here rather than beside its first caller because it is a function of the
court, and the two stages that need it - which people are standing on the court, and
where the shuttle landed - have nothing else in common.
"""

from __future__ import annotations

import numpy as np

from .find_court_boundary_lines import Court


def to_court_metres(points_px: np.ndarray, court: Court) -> np.ndarray:
    """Image pixels to court metres, for points that are on the floor.

    Returns NaN for any point the mapping cannot place. That happens near the
    horizon, where the denominator of a perspective divide passes through zero and
    the metres either side of it are meaningless - a spectator high in the stand can
    otherwise come back as a plausible-looking position on the court.
    """
    points = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    inverse = np.linalg.inv(court.homography)
    homogeneous = np.hstack([points, np.ones((len(points), 1))]) @ inverse.T
    w = homogeneous[:, 2]
    metres = np.full((len(points), 2), np.nan)
    usable = np.abs(w) > 1e-9
    metres[usable] = homogeneous[usable, :2] / w[usable, None]
    return metres

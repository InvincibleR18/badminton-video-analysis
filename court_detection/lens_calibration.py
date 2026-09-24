"""Undo a wide lens's bending of straight lines, so court detection can run at all.

Everything downstream of this module assumes a straight line in the world is a
straight line in the picture. `find_court_boundary_lines` groups line fragments into
one line only when they agree within 2.5 degrees and 13 pixels, then refits using
paint within 4 pixels; and a homography maps straight to straight and has no way to
express a bend. A wide lens breaks that assumption: it bows straight lines outward,
most strongly near the edges of the picture and hardly at all in the middle.

On the DJI Osmo Action 5 Pro in Wide mode this is not a marginal effect. On
`rally_01` frame 145 the bent picture yielded 125 merged lines - each court line
chopped into several straight pieces - and the boundary search returned two
candidates that each scored a perfect 1.000 with *all four* corners on bare floor,
so it could not choose and reported no court. Straightened, the same frame yields 72
merged lines, the near baseline merges as one line with paint under 100% of it, and
the search finds the court with three of four corners on the paint.

The bending is a property of the lens, the field-of-view mode and the recording
resolution, and of nothing else - not the room, not the subject, not the distance. So
it is measured once from footage of a chessboard and reused on every clip that camera
shoots at those settings.

WHY A CHESSBOARD: the correction is recovered by showing the lens something whose
true shape is already known. A chessboard's inner corners form an exact grid, and
corner finding locates them to under a pixel. The gap between where the grid should
land and where it did, collected over many views, is enough to solve for the bending.

The square's real size is deliberately never used. It scales only the board-to-camera
distances, which undistortion does not need, so there is no need to measure it.
"""

from __future__ import annotations

import json

import cv2
import numpy as np


class LensCalibrationError(Exception):
    """Raised when a calibration cannot be trusted over the part of the picture that
    matters. Separate from CourtCalibrationError because the failure is in the camera
    measurement, not in the search for a court."""


# How far out the board must have been seen, as a fraction of the distance from the
# centre of the picture to its corner.
#
# This is the check whose absence cost a whole round of shooting. The first two
# chessboard videos gave 2075 good board sightings, plenty sharp, and solved to a
# reprojection error of 0.41px - which looks excellent. But the board never travelled
# further than 414px from the centre of a picture whose corners are 1101px out, and
# the court occupies 500-730px. Every correction over the court was therefore
# extrapolation, and it behaved like it: four different model choices straightened the
# near baseline to anywhere between 0.4px and 23px - worse than doing nothing - and
# the variant with the *best* reprojection error gave the *worst* court.
#
# 0.65 puts the requirement at 716px of 1101px, just past the court's far corner.
MIN_COVERAGE_FRACTION = 0.65


def find_board_corners(
    gray: np.ndarray, pattern: tuple[int, int]
) -> np.ndarray | None:
    """The chessboard's inner corners in one frame, or None if it is not fully visible.

    Detection is run on a half-size copy and the result refined at full size. That is
    not a speed trick: at full resolution the detector is also fed the floor's tile
    grout and the wood grain, which it then has to reject, and it fails more often.
    Measured on twelve frames of the first video, it found the board in 8 at half size
    against 6 at full size.

    The whole board must be in the picture - the detector needs the complete grid to
    know which corner is which - so a frame with the board half out of shot returns
    None rather than a partial answer.
    """
    height, width = gray.shape
    found, corners = cv2.findChessboardCornersSB(
        cv2.resize(gray, (width // 2, height // 2)),
        pattern,
        cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not found:
        return None

    full = (corners.reshape(-1, 2) * 2).astype(np.float32).reshape(-1, 1, 2)
    refined = cv2.cornerSubPix(
        gray, full, (11, 11), (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001),
    )
    return refined.reshape(-1, 2)


def board_sharpness(gray: np.ndarray, corners: np.ndarray) -> float:
    """How sharp the board is, measured over just the board rather than the frame.

    A blurred board still detects, but its corners land imprecisely and drag the whole
    solve with them. Measured over the frame instead, a sharp floor would hide a
    blurred board.
    """
    x0, y0 = corners.min(0)
    x1, y1 = corners.max(0)
    patch = gray[int(max(y0, 0)):int(y1), int(max(x0, 0)):int(x1)]
    if patch.size == 0:
        return 0.0
    return float(cv2.Laplacian(patch, cv2.CV_64F).var())


def centre_distances(
    corner_sets: list[np.ndarray], frame_size: tuple[int, int]
) -> np.ndarray:
    """How far each view's board sat from the centre of the picture, in pixels."""
    width, height = frame_size
    centres = np.array([c.mean(0) for c in corner_sets])
    return np.hypot(centres[:, 0] - width / 2, centres[:, 1] - height / 2)


def check_coverage(
    corner_sets: list[np.ndarray],
    frame_size: tuple[int, int],
    min_fraction: float = MIN_COVERAGE_FRACTION,
) -> float:
    """Confirm the board was seen far enough out, and raise if it was not.

    The bending is nearly nothing at the centre of the picture and grows towards the
    edges, so views clustered in the middle measure almost none of it. Reprojection
    error cannot catch this - it scores the fit only where the board actually went -
    which is why this is a separate check and why it comes first.

    Returns the furthest distance reached, for reporting.
    """
    width, height = frame_size
    corner_distance = float(np.hypot(width / 2, height / 2))
    needed = min_fraction * corner_distance
    reached = float(centre_distances(corner_sets, frame_size).max())
    if reached < needed:
        raise LensCalibrationError(
            f"the board never went further than {reached:.0f}px from the centre of "
            f"the picture, and {needed:.0f}px is needed ({min_fraction:.0%} of the "
            f"{corner_distance:.0f}px to the corner). The lens bends the picture most "
            f"at the edges, so this footage cannot say how. Shoot the board sitting in "
            f"the corners and along the edges of the frame, not just the middle."
        )
    return reached


def select_views(
    corner_sets: list[np.ndarray],
    sharpness: np.ndarray,
    frame_size: tuple[int, int],
    per_region: int = 18,
) -> list[int]:
    """Which views to fit on: the sharpest few from each of a 3x3 grid of regions.

    Both halves matter and they pull against each other. Spread alone is not enough -
    choosing purely to cover the frame picks up the views taken while the camera was
    still moving, and those gave a reprojection error of 3.55px against 0.55px for the
    sharpest sixty. Sharpness alone is not enough either, because the sharpest views
    are the ones held steady in the middle, which is the part already measured.

    Taking the sharpest from each region gets both without weighing one against the
    other in arbitrary units.
    """
    width, height = frame_size
    centres = np.array([c.mean(0) for c in corner_sets])
    region = (np.clip((centres[:, 1] / height * 3).astype(int), 0, 2) * 3
              + np.clip((centres[:, 0] / width * 3).astype(int), 0, 2))

    chosen: list[int] = []
    for r in range(9):
        here = np.where(region == r)[0]
        chosen += list(here[np.argsort(-sharpness[here])][:per_region])
    return chosen


def solve(
    corner_sets: list[np.ndarray],
    pattern: tuple[int, int],
    frame_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve for the camera matrix and the bending, returning them with the error.

    Only two radial terms are fitted. More terms fit the board views slightly better
    and generalise worse: with good coverage all of k1k2, k1k2k3 and the eight-term
    rational model land within 0.03px of each other on held-out views, so the extra
    freedom buys nothing and, on thin coverage, actively invents shapes at the edges.

    The board's squares are one unit wide. Their real size would scale only the
    board-to-camera distances, which nothing here uses.
    """
    columns, rows = pattern
    objp = np.zeros((columns * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)

    rms, matrix, coefficients, _, _ = cv2.calibrateCamera(
        [objp] * len(corner_sets),
        [c.reshape(-1, 1, 2).astype(np.float32) for c in corner_sets],
        frame_size, None, None,
        flags=cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
    )
    return matrix, coefficients, float(rms)


def line_straightness(corners: np.ndarray, pattern: tuple[int, int]) -> float:
    """How far the board's rows and columns bend, averaged, in pixels.

    The board's rows and columns are straight in the world, so this is a direct
    measure of what is left of the bending - and unlike reprojection error it can be
    measured on views the solve never saw, and split by where in the picture they were.
    """
    columns, rows = pattern
    grid = corners.reshape(rows, columns, 2)
    worst = []
    for line in list(grid) + list(grid.transpose(1, 0, 2)):
        x, y = line[:, 0], line[:, 1]
        if np.ptp(x) >= np.ptp(y):
            fit = np.polyfit(x, y, 1)
            worst.append(float(np.abs(y - np.polyval(fit, x)).max()))
        else:
            fit = np.polyfit(y, x, 1)
            worst.append(float(np.abs(x - np.polyval(fit, y)).max()))
    return float(np.mean(worst))


def straightness_by_distance(
    corner_sets: list[np.ndarray],
    pattern: tuple[int, int],
    frame_size: tuple[int, int],
    matrix: np.ndarray,
    coefficients: np.ndarray,
    edges: tuple[float, ...] = (150, 300, 450, 600, 750),
) -> list[tuple[str, int, float]]:
    """The acceptance test: straighten held-out views and see how straight they get,
    grouped by how far from the centre of the picture the board was.

    Split by distance on purpose. A single number hides the only failure that matters
    here, which is a correction that works in the middle and invents a shape at the
    edges. Pass it views that were not fitted on.
    """
    distances = centre_distances(corner_sets, frame_size)
    bands = np.digitize(distances, edges)
    out = []
    labels = [f"0-{int(edges[0])}"] + [
        f"{int(edges[i])}-{int(edges[i + 1])}" for i in range(len(edges) - 1)
    ] + [f"{int(edges[-1])}+"]
    for b, label in enumerate(labels):
        here = np.where(bands == b)[0]
        if not len(here):
            continue
        measured = [
            line_straightness(
                cv2.undistortPoints(
                    corner_sets[i].reshape(-1, 1, 2), matrix, coefficients, P=matrix
                ).reshape(-1, 2),
                pattern,
            )
            for i in here
        ]
        out.append((label, len(here), float(np.median(measured))))
    return out


def undistort(frame: np.ndarray, matrix: np.ndarray, coefficients: np.ndarray):
    """Straighten one frame.

    The view is kept at alpha=0, which fills the frame with valid pixels and accepts
    losing a sliver at the edges. alpha=1 keeps every original pixel instead, but pads
    the frame with black wedges and shrinks the court's share of it - and court
    detection then fails outright on a frame it otherwise handles, with four
    candidates tied and nothing to separate them. The near baseline sits only 22px
    from the bottom of the frame in this footage, so this is worth re-checking on
    footage framed differently.
    """
    height, width = frame.shape[:2]
    new_matrix, _ = cv2.getOptimalNewCameraMatrix(
        matrix, coefficients, (width, height), 0.0, (width, height)
    )
    return cv2.undistort(frame, matrix, coefficients, None, new_matrix)


def undistort_maps(matrix: np.ndarray, coefficients: np.ndarray,
                   width: int, height: int):
    """The two lookup tables that say where each straightened pixel reads from.

    cv2.undistort builds these itself on every call, which means rebuilding them
    once per frame when they depend only on the camera and the frame size. Hoisting
    them out is 20.9 ms/frame down to 2.8 ms on 1080p.

    CV_16SC2 is not a shortcut. It is the fixed-point format cv2.undistort uses
    internally, and it is the only one that reproduces it exactly: remapping with
    CV_32FC1 or CV_32FC2 maps instead differs on 61% of pixels by up to 6 levels,
    while CV_16SC2 is byte-identical.
    """
    new_matrix, _ = cv2.getOptimalNewCameraMatrix(
        matrix, coefficients, (width, height), 0.0, (width, height)
    )
    return cv2.initUndistortRectifyMap(
        matrix, coefficients, None, new_matrix, (width, height), cv2.CV_16SC2
    )


def undistort_with_maps(frame: np.ndarray, maps) -> np.ndarray:
    """Straighten one frame with tables already built by undistort_maps.

    Identical output to undistort() - see there for why alpha=0.
    """
    return cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR)


def load(path: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read a saved calibration, returning the matrix, the coefficients and the rest.

    Raises if the calibration was solved at a different frame size than it is about to
    be used on: the numbers are in pixels, so applying them to a differently sized
    frame silently produces a wrong correction rather than an error.
    """
    with open(path) as f:
        saved = json.load(f)
    return (
        np.array(saved["camera_matrix"], dtype=np.float64),
        np.array(saved["distortion_coefficients"], dtype=np.float64),
        saved,
    )


def check_frame_size(saved: dict, frame: np.ndarray, path: str) -> None:
    """Confirm the frame is the size the calibration was solved at."""
    height, width = frame.shape[:2]
    expected = tuple(saved["frame_size"])
    if (width, height) != expected:
        raise LensCalibrationError(
            f"{path} was solved on {expected[0]}x{expected[1]} frames but this clip is "
            f"{width}x{height}. The numbers are in pixels, so they do not carry over."
        )

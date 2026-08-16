"""Turn the shuttle track and the two players' joints into what the model reads.

The hit classifier is kwyoke's, trained on their data, so this file's only job is to
present our data in exactly the shape and units theirs was in. Every choice here is
theirs, not ours, and each one is copied from their code rather than reasoned out -
a plausible-looking substitute would load without error and quietly produce nonsense.

Three of those choices are easy to get wrong:

  Order.  Shuttle first, then all seventeen of the near player's joints, then all
          seventeen of the far player's. Seventy numbers per frame.
  Units.  Every number is a fraction of the frame - x divided by width, y by height.
          Our own stages all work in pixels, so the conversion happens here, at the
          one boundary that needs it.
  Zeros.  A missing detection is written as literally (0, 0). That is not a position
          near the top-left corner, it is the code the model was taught to read as
          "not detected", so nothing here may interpolate over a gap.

Their scale_Xdata does no scaling - the body of it is commented out and it returns
its input unchanged - so despite the mean and standard deviation sitting in its
signature, no standardisation is applied and none is applied here.
"""

from __future__ import annotations

import numpy as np

from player_pose import N_JOINTS, PlayerPoses
from shuttle_detection import ShuttlePeak

# Frames per window. The model never sees a single frame: a hit is a movement, and
# fourteen frames is a little under half a second at 30fps.
WINDOW_LEN = 14

# Which frame a window's answer is about. Their evaluation compares prediction i
# against ground-truth frame i + 13, so a window covering frames t..t+13 is making a
# claim about its own last frame. Off-by-one here shifts every hit by up to half a
# second and still looks superficially reasonable.
WINDOW_OFFSET = WINDOW_LEN - 1

N_FEATURES = 2 + 2 * N_JOINTS * 2   # shuttle xy, then two players' xy joints

# Below this the shuttle is reported as not detected rather than as a position.
#
# Our detector returns a position for every frame whether or not it found anything,
# and when it found nothing that position is the brightest patch of an empty picture,
# jumping hundreds of pixels between frames. Passing those through as real positions
# is worse than saying nothing, because the model was taught that (0,0) means "not
# detected" and has no code for "here is a number, ignore it".
#
# 0.5 is the threshold the rest of the project already uses for whether a frame is
# tracked, so this does not introduce a second definition.
#
# Zeroing here is not a loss at the moment that matters, even though that is exactly
# where our detector is least sure: in kwyoke's own training features the shuttle is
# missing on 22.7% of hit frames against 18.5% overall, so a gap at impact is normal
# in the data the model learned from. On the reference rally this zeroes 49% of
# frames against their 18.5%, which is a real difference in detector quality and is
# worth knowing, but it is a difference in degree rather than in kind.
MIN_SHUTTLE_CONFIDENCE = 0.5


def build_feature_frames(
    track: list[ShuttlePeak],
    players: list[PlayerPoses],
    frame_width: int,
    frame_height: int,
    min_shuttle_confidence: float = MIN_SHUTTLE_CONFIDENCE,
) -> np.ndarray:
    """One row of seventy numbers per frame, in the model's order and units.

    Both inputs are indexed by frame and must cover the same frames; they come from
    the same clip, so a mismatch means one stage failed and is worth raising over
    rather than padding around (GUIDELINES 12).
    """
    if len(track) != len(players):
        raise ValueError(
            f"shuttle track has {len(track)} frames but poses have {len(players)}"
        )

    scale = np.array([frame_width, frame_height], dtype=np.float64)
    features = np.zeros((len(track), N_FEATURES), dtype=np.float64)

    for i, (peak, entry) in enumerate(zip(track, players)):
        row = features[i]
        if peak.confidence >= min_shuttle_confidence:
            row[0:2] = np.array([peak.x, peak.y]) / scale

        for offset, person in ((2, entry.near), (2 + N_JOINTS * 2, entry.far)):
            if person is None:
                continue
            row[offset:offset + N_JOINTS * 2] = (person.joints / scale).ravel()

    return features


def window_features(
    features: np.ndarray, window_len: int = WINDOW_LEN, stride: int = 1
) -> np.ndarray:
    """Consecutive runs of frames, as (n_windows, window_len, n_features).

    Stride 1 gives a prediction anchored on every frame. They trained at stride 3,
    which is a quarter of the windows and a quarter of the work, but this model is
    fifteen thousand parameters and the whole clip runs in under a second either way.
    """
    if len(features) < window_len:
        return np.empty((0, window_len, features.shape[1]))
    starts = np.arange(0, len(features) - window_len + 1, stride)
    return np.stack([features[s:s + window_len] for s in starts])


def window_frame_numbers(
    n_frames: int, window_len: int = WINDOW_LEN, stride: int = 1
) -> np.ndarray:
    """Which frame each window is making a claim about.

    Kept beside the windowing rather than recomputed by callers, because the offset
    is the single easiest thing here to get wrong and it should have one home.
    """
    if n_frames < window_len:
        return np.empty(0, dtype=int)
    return np.arange(0, n_frames - window_len + 1, stride) + WINDOW_OFFSET

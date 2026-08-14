from __future__ import annotations


import numpy as np


# Which frames to hand to isolate_static_background_median, as arguments for
# sample_frames. It lives here rather than in each runner because the median is
# only as good as the frames chosen for it, and choosing them badly does not
# fail loudly - it quietly leaves a player standing in the picture.
#
# ASSUMPTION about the input: the still stretch is at the start of the clip.
# Before the serve the players hold position for seconds, and a median reports
# whatever more than half the frames agree on, so on one measured clip the near
# player occupied the same patch in 72% of all frames and the median showed the
# player rather than the floor. Restricting to the middle of the clip, where
# they are actually moving, drops that to a clean court. A clip that pauses at
# the end instead, or starts mid-rally, would need a different range.
BACKGROUND_SAMPLING = dict(n_samples=40, start_frac=0.55, end_frac=0.95)


def isolate_static_background_median(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of the given frames. Moving things (players, shuttle)
    get averaged out, leaving the static court (floor + lines) behind.

    Whether that works depends entirely on which frames are passed in, which
    this function cannot check. See BACKGROUND_SAMPLING above.
    """
    return np.median(np.stack(frames), axis=0).astype(np.uint8)

"""Find the shuttle in each frame of a rally video.

The stages run in order:

    read_all_frames                     (utils)
    sample_frames + isolate_static_
        background_median               (utils, court_detection) - the empty court
    detect_shuttle_heatmaps_tracknet    heatmaps - frames to per-frame heatmaps

The network needs an image of the empty court as one of its inputs, which is the
same thing court detection already builds, so that stage is reused rather than
repeated.

drawing puts a frame beside its heatmap, which is how a detection is checked.
"""

from .heatmaps import (
    MODEL_HEIGHT,
    MODEL_WIDTH,
    ShuttlePeak,
    detect_shuttle_heatmaps_tracknet,
    to_model_size,
)
from .drawing import frame_beside_heatmap

__all__ = [
    "MODEL_HEIGHT",
    "MODEL_WIDTH",
    "ShuttlePeak",
    "detect_shuttle_heatmaps_tracknet",
    "to_model_size",
    "frame_beside_heatmap",
]

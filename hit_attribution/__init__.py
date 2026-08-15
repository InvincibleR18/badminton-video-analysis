"""Say who hit the shuttle at each hit: the near player, the far player, or nobody.

The stages run in order:

    build_feature_frames   features       - shuttle + both players -> 70 numbers/frame
    window_features        features       - consecutive runs of 14 frames
    load_hit_classifier    hit_classifier - kwyoke's trained model
    predict_hit_classes    hit_classifier - nohit / near / far, per window

The model is not ours and was not trained here. features exists to present our data
in exactly the units and order theirs was in, and hit_classifier exists to run their
graph with their weights. Everything in both files that looks arbitrary is copied
from their code on purpose.

Before any of this is trusted on our own clips, it has to reproduce their published
score on their own published test data - see the plan. A wrong column order or a
wrong window alignment loads cleanly and returns confident nonsense, so agreement
with a number they published is the only thing that shows the wiring is right.
"""

from .features import (
    N_FEATURES,
    WINDOW_LEN,
    WINDOW_OFFSET,
    build_feature_frames,
    window_features,
    window_frame_numbers,
)
from .hit_classifier import (
    CLASS_NAMES,
    FAR_HIT,
    NEAR_HIT,
    NO_HIT,
    WEIGHTS_PATH,
    build_hit_classifier,
    load_hit_classifier,
    predict_hit_classes,
)

__all__ = [
    "N_FEATURES",
    "WINDOW_LEN",
    "WINDOW_OFFSET",
    "build_feature_frames",
    "window_features",
    "window_frame_numbers",
    "CLASS_NAMES",
    "FAR_HIT",
    "NEAR_HIT",
    "NO_HIT",
    "WEIGHTS_PATH",
    "build_hit_classifier",
    "load_hit_classifier",
    "predict_hit_classes",
]

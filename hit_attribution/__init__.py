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

VERIFIED. Fed their published features for their amateur singles test set, this code
reproduces their probabilities to within 1e-5 and 100% of argmax decisions, and
scores mAP 0.689 at IoU 0.05 and 0.647 at IoU 0.20 against their published 0.670.
Swapping near and far collapses that to 0.176, so the two are not interchangeable
and the convention here is the one the model was trained on.

WHAT THAT NUMBER IS MEASURED ON MATTERS, and it sets the bar for us. Their Drive
holds two versions of the same clips:

    domain.zip    poses annotated by hand   -> mAP 0.689
    filtered2/    poses from their detector -> mAP 0.460

Same model, same metric, same 35 clips; the only difference is where the joints came
from. The published 0.670 is the hand-annotated one. We will be feeding automatically
detected joints, so 0.46 is the honest thing to expect on amateur footage, not 0.67.
Their professional figure of 0.931 carries the same caveat.

The gap is not explained by missing detections - the hand-annotated set actually has
more gaps (6.8% of frames lack the far player, against 0% for the detector, which
always fills something in). It is the precision of the joints that the model is
sensitive to.
"""

from .attribution import (
    ATTRIBUTION_RADIUS_FRAMES,
    ATTRIBUTION_SEARCH_BAND,
    MODEL_HIT_MIN_RUN_FRAMES,
    MODEL_HIT_THRESHOLD,

    HitAttribution,
    alternation_breaks,
    anchor_frame,
    attribute_hit_events,
    detect_model_hits,
)
from .drawing import (
    FAR_COLOUR,
    NEAR_COLOUR,
    VERDICT_FRAMES,
    verdict_labels,
    verdict_text,
)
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
    "ATTRIBUTION_RADIUS_FRAMES",
    "ATTRIBUTION_SEARCH_BAND",
    "MODEL_HIT_MIN_RUN_FRAMES",
    "MODEL_HIT_THRESHOLD",

    "HitAttribution",
    "alternation_breaks",
    "anchor_frame",
    "attribute_hit_events",
    "detect_model_hits",
    "FAR_COLOUR",
    "NEAR_COLOUR",
    "VERDICT_FRAMES",
    "verdict_labels",
    "verdict_text",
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

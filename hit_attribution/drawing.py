"""Put the model's verdict on the review video, next to the hit it is about.

The verdict replaces the plain "HIT" caption rather than sitting somewhere else in
the frame, because the question being checked is whether *this* hit was attributed
to the right player, and that is easiest when the two are the same piece of text.

The colours match the skeletons in player_pose.drawing - green for near, blue for
far - so a verdict can be checked against the body it names without reading a word.
"""

from __future__ import annotations

from .attribution import HitAttribution
from .hit_classifier import CLASS_NAMES, NO_HIT

# How long a verdict stays on screen. Longer than the hit label alone, because a
# hit is over in a frame but reading a verdict and looking at the two players is
# not. Still short enough that two consecutive hits never share the screen: the
# closest events on the reference rally are 20 frames apart.
VERDICT_FRAMES = 12

# Bright and saturated, and always drawn on the dark chip that
# hit_detection.drawing.draw_caption puts behind every caption. The court is green
# and one of the skeletons is too, so a mid-tone colour on its own washes out over
# exactly the parts of the frame a verdict has to be read against.
NEAR_COLOUR = (0, 255, 0)        # green, matching the near player's skeleton
FAR_COLOUR = (255, 180, 0)       # azure, matching the far player's
NOHIT_COLOUR = (210, 210, 210)   # grey: no player named

_COLOURS = {"near": NEAR_COLOUR, "far": FAR_COLOUR, CLASS_NAMES[NO_HIT]: NOHIT_COLOUR}


def verdict_text(verdict: HitAttribution) -> str:
    """One line: who hit it, how sure, and how close the runner-up was.

    The margin is shown because a verdict is only worth trusting as far as it beats
    the alternative, and the two numbers together say more than either alone.
    """
    if verdict.n_windows == 0:
        return "no model output here"
    name = {"near": "NEAR", "far": "FAR"}.get(verdict.label, "NO HIT")
    return f"{name}  p={max(verdict.prob_nohit, verdict.prob_near, verdict.prob_far):.2f}  margin={verdict.margin:.2f}"


def verdict_labels(verdicts: list[HitAttribution]) -> dict[int, tuple[str, tuple]]:
    """Which frames carry a verdict, what it says, and in what colour.

    Same shape as hit_detection.hit_labels, so the runner can hand either to the
    review frame without knowing which it has.
    """
    labels: dict[int, tuple[str, tuple]] = {}
    for verdict in verdicts:
        text = verdict_text(verdict)
        colour = _COLOURS.get(verdict.label, NOHIT_COLOUR)
        for offset in range(VERDICT_FRAMES):
            labels.setdefault(verdict.frame + offset, (text, colour))
    return labels

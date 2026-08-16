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

# How long a verdict stays on screen, starting at the frame the hit was called.
#
# Two, matching hit_detection.HIT_LABEL_FRAMES. A hit is one frame and a caption held
# any longer stops saying which frame that was - it smears across the follow-through
# and reads as if the hit lasted a third of a second. Short enough to need stepping
# through rather than watching at speed, which is what checking a call is anyway.
VERDICT_FRAMES = 2

# Bright and saturated, and always drawn on the dark chip that
# hit_detection.drawing.draw_caption puts behind every caption. The court is green
# and one of the skeletons is too, so a mid-tone colour on its own washes out over
# exactly the parts of the frame a verdict has to be read against.
NEAR_COLOUR = (0, 255, 0)        # green, matching the near player's skeleton
FAR_COLOUR = (255, 180, 0)       # azure, matching the far player's
NOHIT_COLOUR = (210, 210, 210)   # grey: no player named

_COLOURS = {"near": NEAR_COLOUR, "far": FAR_COLOUR, CLASS_NAMES[NO_HIT]: NOHIT_COLOUR}


def verdict_text(verdict: HitAttribution) -> str:
    """One line: who hit it, and how sure.

    Only those two, because the three probabilities always sum to one, so the
    winner's share already says how much was left for everything else. The margin
    over the runner-up is a second view of the same thing and is kept in
    attribution.csv, where it can be sorted on, rather than on screen where it is one
    more number to read past.
    """
    if verdict.n_windows == 0:
        return "no model output here"
    name = {"near": "NEAR", "far": "FAR"}.get(verdict.label, "NO HIT")
    best = max(verdict.prob_nohit, verdict.prob_near, verdict.prob_far)
    return f"{name}  p={best:.2f}"


def verdict_labels(verdicts: list[HitAttribution], prefix: str = "",
                   show_run_length: bool = False) -> dict[int, tuple[str, tuple]]:
    """Which frames carry a verdict, what it says, and in what colour.

    prefix says which question the verdict answers, because the review video carries
    two of them at once: what the model says about a hit the trajectory found, and
    what the model claims on its own. Without a prefix the two are indistinguishable
    where they coincide, which is most of the time.

    show_run_length appends how many frames the model believed a hit for. Worth
    seeing on the model's own claims, where a run of one or two frames is the shape
    noise takes and a real hit runs six to ten; pointless on a verdict about a hit the
    trajectory found, where the run was not what decided anything.
    """
    labels: dict[int, tuple[str, tuple]] = {}
    for verdict in verdicts:
        text = prefix + verdict_text(verdict)
        if show_run_length:
            text += f"  ({verdict.n_windows}f)"
        colour = _COLOURS.get(verdict.label, NOHIT_COLOUR)
        for offset in range(VERDICT_FRAMES):
            labels.setdefault(verdict.frame + offset, (text, colour))
    return labels

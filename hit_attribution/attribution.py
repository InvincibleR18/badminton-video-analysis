"""Turn the model's per-window output into one verdict per hit we found.

Hit detection already decided *when* the shuttle was struck, from the shuttle's
motion. This asks the separate question of *who*, and it asks it only at those
frames rather than re-detecting hits, so the two signals stay independent and a
disagreement between them is visible instead of averaged away.

The model answers per window, and a window's answer is about its own last frame.
Those answers are not perfectly aligned with the moment of impact, so a verdict is
formed by pooling the windows around each event rather than reading a single one.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .hit_classifier import CLASS_NAMES, NO_HIT

# Where to look, relative to the frame the shuttle was struck, and how wide.
#
# The model gives one answer per frame, and a hit produces a run of them rather than
# one. Averaging that run around 298 ground-truth hits gives a clear one-sided shape:
#
#     offset   -8    -4    -2     0    +2    +4    +6    +8   +10
#     p(hit)  0.25  0.39  0.48  0.66  0.85  0.89  0.77  0.46  0.23
#
# It peaks four frames *after* impact. That is not a quirk to correct for, it is what
# the model is: an answer is about the last frame of the window it came from, and it
# takes a few frames of the shuttle leaving the racket before the evidence of a hit
# is inside that window at all.
#
# How wide to pool is a trade, and it was measured on 302 labelled hits against as
# many control frames chosen far from any hit:
#
#     rule                right player   said nothing   invented a hit
#     mean -1..+9             76.2%          15.9%           14.6%
#     mean +3..+5             78.5%          11.6%           18.5%
#     max over -1..+9         85.4%           2.0%           47.7%
#
# Three frames on the peak beat the wide average at the job that matters - naming the
# player - and halve the cases where a real hit is reported as nothing. Reaching wider
# only adds the tails of the response, which are mostly the background either side.
#
# Taking the single strongest frame instead is better still at finding hits, and
# unusable: it invents a hit at nearly half of the frames where nothing happened,
# because there is always some frame in an eleven-frame stretch that looks like
# something. That is the frame-619 failure, and it is the reason for pooling at all.
ATTRIBUTION_PEAK_OFFSET_FRAMES = 4
ATTRIBUTION_RADIUS_FRAMES = 1


class HitAttribution(NamedTuple):
    """Who the model says hit the shuttle at one of our detected hits.

    The three probabilities are pooled over the frames around the event and
    renormalised, so they still sum to one and can be read as the model's split.
    margin is the winner's lead over the runner-up: a verdict with a margin of 0.02
    is a coin toss the model happened to win, and is worth looking at by eye.
    """

    frame: int
    label: str                  # "nohit", "near" or "far"
    prob_nohit: float
    prob_near: float
    prob_far: float
    n_windows: int              # how many windows were pooled

    @property
    def margin(self) -> float:
        probs = sorted((self.prob_nohit, self.prob_near, self.prob_far), reverse=True)
        return probs[0] - probs[1]

    @property
    def is_player_hit(self) -> bool:
        return self.label != CLASS_NAMES[NO_HIT]


def attribute_hit_events(
    probs: np.ndarray,
    claim_frames: np.ndarray,
    event_frames: list[int],
    radius: int = ATTRIBUTION_RADIUS_FRAMES,
    peak_offset: int = ATTRIBUTION_PEAK_OFFSET_FRAMES,
) -> list[HitAttribution]:
    """One verdict per detected hit.

    probs and claim_frames come from the classifier and window_frame_numbers and are
    the same length: claim_frames[i] is the frame probs[i] is about.

    An event with no windows near it - which happens at the very start of a clip,
    where the first thirteen frames are covered by no window at all - gets a verdict
    of "nohit" with zero windows behind it, and n_windows says so rather than the
    caller having to infer it from suspiciously round probabilities.
    """
    verdicts = []
    for frame in event_frames:
        near_enough = np.abs(claim_frames - (frame + peak_offset)) <= radius
        pooled = probs[near_enough]
        if len(pooled) == 0:
            verdicts.append(HitAttribution(frame, CLASS_NAMES[NO_HIT], 1.0, 0.0, 0.0, 0))
            continue
        mean = pooled.mean(axis=0)
        mean = mean / mean.sum()
        verdicts.append(HitAttribution(
            frame=frame,
            label=CLASS_NAMES[int(np.argmax(mean))],
            prob_nohit=float(mean[0]),
            prob_near=float(mean[1]),
            prob_far=float(mean[2]),
            n_windows=int(len(pooled)),
        ))
    return verdicts


def alternation_breaks(verdicts: list[HitAttribution]) -> list[int]:
    """Which player hits repeat the previous one, which they should never do.

    Players take turns, so two consecutive hits by the same player means at least one
    of them is wrong, or a hit between them was missed. Reported rather than
    corrected: a rule that silently rewrites the answer also hides how often it had
    to, and we do not yet know which of the two explanations is the common one.
    """
    breaks = []
    previous = None
    for verdict in verdicts:
        if not verdict.is_player_hit:
            continue
        if verdict.label == previous:
            breaks.append(verdict.frame)
        previous = verdict.label
    return breaks

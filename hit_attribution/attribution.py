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

from .hit_classifier import CLASS_NAMES, FAR_HIT, NEAR_HIT, NO_HIT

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
# Rather than pool at that fixed +4, each hit picks its own anchor by looking at what
# the model actually did nearby, then averages two frames either side of it.
#
# Measured on 302 labelled hits against as many control frames chosen far from any
# hit, the second being the frame-619 failure in miniature:
#
#     anchor and width       right player   said nothing   invented a hit
#     fixed +4, +-1              78.5%          11.6%           18.5%
#     first over 0.95, +-2       85.1%           6.0%           38.7%
#     max(near, far), +-1        84.4%           4.0%           41.7%
#     max(near, far), +-2        83.1%           6.0%           37.7%
#
# Letting the hit choose its anchor is worth five to seven points, because a fixed
# offset is an average over responses that actually start early, late, or barely at
# all - the serve on the reference rally being one that started late and ran four
# frames instead of nine.
#
# The anchor is the frame most confident about a SPECIFIC player, not the frame most
# confident that something happened. Those sound alike and are not: near+far saturates
# at 1.0 across the whole response, so it cannot pick a spot inside it and lands
# wherever the response began. That matters because the model sweeps during a
# response. At the reference serve it reads near 0.79 at frame 331 and far 0.86 at
# 335, and the far player served - so anchoring at the start gets it exactly wrong,
# which is what "first over 0.95" did despite scoring a shade higher on their data.
# The two are within two hits of each other there, and only one of them is right on
# the case that can be checked by eye.
#
# The cost is real: searching a band for the best-looking frame finds one even where
# nothing happened, so false hits at quiet frames roughly double. The obvious remedy
# is to refuse to name anyone unless the pooled winner clears a bar, and the whole
# curve of that was measured:
#
#     anchor, width, bar     right    wrong   nothing   invented
#     fixed +4, +-1, none    78.5%     9.9%     11.6%     18.5%
#     player,   +-2, none    83.1%    10.9%      6.0%     37.7%
#     player,   +-2, 0.5     82.1%     9.9%      7.9%     37.1%
#     player,   +-2, 0.7     78.5%     8.3%     13.2%     23.2%
#     player,   +-2, 0.8     72.5%     6.3%     21.2%     16.2%
#     player,   +-2, 0.9     68.5%     5.0%     26.5%      9.9%
#     player,   +-3, 0.9     51.0%     2.3%     46.7%      6.3%
#
# No bar, deliberately. A bar buys accuracy only by refusing to answer: at 0.8 the
# share of answers that are correct rises from 88% to 92%, and the share of hits
# answered at all falls from 94% to 79%. That is a bad trade here, because the hit
# this pipeline exists to attribute is the last one of a rally, there is exactly one
# of it, and "no opinion" on that hit is no answer to who won.
#
# It also does not buy what it looks like it buys. The invented hits are mostly
# confident ones - a bar at 0.5 removes almost none of them - so what a bar actually
# discards is quiet real hits. The false ones only arrive where something asks about
# a frame with no hit in it, which for now is the landing, and there the trajectory
# tells hit from landing directly: at a hit the shuttle's motion reverses, at a
# landing it dies. That is a sharper instrument than a confidence threshold and it
# costs no recall.
#
# Worth revisiting if the deciding hit of a rally turns out to be an uncertain one
# more often than the average hit is.
ATTRIBUTION_SEARCH_BAND = (-1, 9)
ATTRIBUTION_RADIUS_FRAMES = 2

# What detect_model_hits requires before treating a run of frames as a hit of its
# own: how sure the model is that some player hit the shuttle, and how long it stays
# that sure. Measured on 365 hand-labelled hits across 28 clips of professional
# footage - "real" is the share of claims that landed on a labelled hit:
#
#     confidence  min run   hits found   of claims, real
#        0.80        1         98.9%          76.0%
#        0.80        4         97.0%          93.2%
#        0.90        4         95.3%          95.3%
#        0.95        3         95.3%          96.1%
#        0.95        5         86.3%          99.1%
#        0.99        4         79.2%          99.7%
#
# On that data 0.95 over three frames was the pick: both numbers above 95, and nothing
# else in the table beats it on one without giving up more on the other.
#
# Lowered to 0.90 on this project's own labelled clips, where the joints come from a
# pose detector rather than by hand - 8 clips, 94 hits, a hit counted as found within
# 4 frames of the label (evaluate/evaluate_hits.py). The trade measured there: 87 hits found
# against 86 at 0.95, and 17 claims matching no hit against 10. Of the 9 new unmatched
# claims, 3 fall before the serve and the rest 3-7 frames from a real hit or the
# landing. It also did not move claims earlier: at both values most found hits sit 2
# frames after the labelled impact.
#
# The run length earns its place. At a fixed 0.80, requiring four frames instead of
# one lifts the share of real claims from 76% to 93% and costs under two points of
# recall - more than raising the threshold to 0.95 does. A hit takes several frames
# to pass through a sliding window, so a real one is always a run; a single frame of
# doubt is what noise looks like.
#
# Measured on hand-annotated joints and shuttle, so treat these as the ceiling.
MODEL_HIT_THRESHOLD = 0.90
MODEL_HIT_MIN_RUN_FRAMES = 3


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


def anchor_frame(
    probs: np.ndarray,
    claim_frames: np.ndarray,
    frame: int,
    band: tuple[int, int] = ATTRIBUTION_SEARCH_BAND,
) -> int | None:
    """Which frame to pool around, for a hit called at `frame`.

    The frame in the band where the model is most confident about one particular
    player - the largest of near and far, not the largest of near plus far. The sum
    is 1 minus the chance nothing happened, so it pins to 1.0 across the whole
    response and picks out its beginning rather than its best part.

    None when the band lies outside the clip, which happens at the first thirteen
    frames, where no window has been computed yet.
    """
    in_band = (claim_frames >= frame + band[0]) & (claim_frames <= frame + band[1])
    if not in_band.any():
        return None
    idx = np.flatnonzero(in_band)
    best_player = np.maximum(probs[idx, NEAR_HIT], probs[idx, FAR_HIT])
    return int(claim_frames[idx[int(np.argmax(best_player))]])


def attribute_hit_events(
    probs: np.ndarray,
    claim_frames: np.ndarray,
    event_frames: list[int],
    radius: int = ATTRIBUTION_RADIUS_FRAMES,
) -> list[HitAttribution]:
    """One verdict per detected hit.

    probs and claim_frames come from the classifier and window_frame_numbers and are
    the same length: claim_frames[i] is the frame probs[i] is about.

    An event with no answers near it - which happens at the very start of a clip,
    where the first thirteen frames are covered by no window at all - gets a verdict
    of "nohit" with zero windows behind it, and n_windows says so rather than the
    caller having to infer it from suspiciously round probabilities.
    """
    verdicts = []
    for frame in event_frames:
        anchor = anchor_frame(probs, claim_frames, frame)
        pooled = probs[np.abs(claim_frames - anchor) <= radius] if anchor is not None \
            else probs[:0]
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


def detect_model_hits(
    probs: np.ndarray,
    claim_frames: np.ndarray,
    threshold: float = MODEL_HIT_THRESHOLD,
    min_run: int = MODEL_HIT_MIN_RUN_FRAMES,
    radius: int = ATTRIBUTION_RADIUS_FRAMES,
) -> list[HitAttribution]:
    """Every hit the model claims on its own, with nothing else consulted.

    This is the model used as a detector rather than as an answer to one: it finds
    its own hits instead of being asked about ours. Kept separate from
    attribute_hit_events on purpose, so the two can be drawn side by side and
    disagreements are visible rather than hidden by one gating the other.

    A claim is a run of consecutive frames where the model believes some player hit
    the shuttle. The run is reported at its first frame, which measured a median of
    one frame from the true impact on kwyoke's labelled data, so it lines up with
    what the trajectory reports without needing a correction applied to it.

    The verdict comes from pooling around the run's most player-confident frame, not
    from the first frame, because the model sweeps between near and far during a
    response - see anchor_frame.

    Runs shorter than min_run are dropped, because a hit takes several frames to pass
    through a sliding window and so always produces a run - a single frame of belief
    is the shape noise takes. n_windows carries the length of what survived.
    """
    believes = (probs[:, NEAR_HIT] + probs[:, FAR_HIT]) > threshold
    hits, i = [], 0
    while i < len(believes):
        if not believes[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(believes) and believes[j + 1]:
            j += 1
        if j - i + 1 < min_run:
            i = j + 1
            continue

        best = i + int(np.argmax(np.maximum(probs[i:j + 1, NEAR_HIT],
                                            probs[i:j + 1, FAR_HIT])))
        lo, hi = max(best - radius, 0), min(best + radius + 1, len(probs))
        mean = probs[lo:hi].mean(axis=0)
        mean = mean / mean.sum()
        hits.append(HitAttribution(
            frame=int(claim_frames[i]),
            label=CLASS_NAMES[int(np.argmax(mean))],
            prob_nohit=float(mean[0]),
            prob_near=float(mean[1]),
            prob_far=float(mean[2]),
            n_windows=j - i + 1,        # how long the run was
        ))
        i = j + 1
    return hits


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

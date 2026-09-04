"""Where the shuttle landed, whether that was in, and who won the rally.

This is the one moment of a rally the court homography can place the shuttle. It maps
the floor to the picture and back, so it applies to things lying on the floor, and the
shuttle is on the floor exactly once - when it gets there, which is the moment hit
detection calls the landing (see WHAT THIS DOES NOT DO in hit_detection/hits.py).
Every other frame, the shuttle is metres up in the air and this mapping would return a
confident wrong position.

WHAT IS BEING MEASURED, AND HOW WELL. The detector reports the shuttle on a 512x288
grid whatever the video size, so the position it gives is a rounded one, and how much
that rounding is worth on the court depends on where in the court the landing is - it
grows with distance from the camera and with how steeply the floor is foreshortened
there. Measured at the landing on the eight clips, all 1280x720: between 0.09m and
0.19m per grid step.

The calls this stage has to make are of that size. On the six of those clips that
produced a call, the landing was 0.15m to 1.64m from the nearest line that decided it -
three of the six within two grid steps of that line, and one inside a single step.

So every call carries how close it was, in metres and in grid steps, and one with less
than MARGINAL_STEPS of clearance is marked marginal. Marginal does not mean refused. The
landing is the last event of the rally and there is exactly one of it, so declining to
answer is no answer to who won - the same trade hit_attribution refused when it chose
not to put a confidence bar on its verdicts. What the flag buys is knowing which calls
to watch by eye first, and it is the honest label for a claim finer than the
measurement behind it.

WHAT IS NOT MEASURED, and would widen that band: the court fit's own error. The
homography is built from detected paint, and where that detection is off - issue 2 in
issues.md has it several pixels out at the far baseline on one clip - the landing
inherits the error with nothing here able to see it.

WHERE THE ANSWER COMES FROM. Two facts decide the rally: which half the shuttle landed
in, and whether it was inside the lines. Nothing else is needed, and in particular the
player who hit it is not - see decide_winner_from_landing for why, and for the one case
where that is wrong. Who hit it is recorded beside the answer for one purpose only: to
say whether the shuttle crossed the net on its last flight, which is the situation that
case arises in. It arbitrates nothing - see CrossCheck.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from court_detection import (
    Court,
    NET_DISTANCE_M,
    in_bounds_region_m,
    to_court_metres,
)
from hit_attribution import HitAttribution
from hit_detection import MIN_TRACKED_CONFIDENCE, Event, rounding_step
from shuttle_detection import ShuttlePeak

# The landing frame's own confidence has to clear this for its position to be used.
#
# Its OWN, not the neighbourhood median hit detection judges a candidate frame by. The
# difference is the point: the detector fails at the moment of impact because the
# shuttle blurs, so hit detection deliberately looks either side of a frame to decide
# *when* something happened. A position cannot be borrowed from the neighbours that
# way - it is the one thing that has to come from the frame itself.
#
# The bar is hit detection's, because it is the same question ("was the detector on the
# shuttle here") asked of one frame instead of a stretch. Measured at the landing across
# eight clips: 0.54 to 0.76 on the six where the detector was on the shuttle, and 0.10
# and 0.25 on the two where it was not - on professional_match23 the marker is on the far
# player's shoulder, and on test_match2 the track has been oscillating between two
# static points for the second half of the clip.
MIN_LANDING_CONFIDENCE = MIN_TRACKED_CONFIDENCE

# Which court the lines are read as. Singles, and it is an assumption about the input
# rather than something detected: the pose stage already assumes one player at each end
# (it picks a single near and a single far player), so a doubles clip is outside what
# the pipeline as a whole handles. Both margins are reported anyway, so a doubles rally
# shows up as a call that would flip rather than as a silent wrong answer.
SINGLES = True

# How much clearance a call needs before it stops being called marginal, in detector
# grid steps.
#
# The first step is the detector's own rounding: the landing position is reported on a
# grid, so a margin smaller than one step is finer than anything the measurement can
# distinguish.
#
# The second step is an ASSUMPTION, not a measurement, and is here because the margin is
# a distance between that position and a line the court model drew - so the model's
# error counts too, and it is not yet measured. issues.md has it several pixels out at
# the far baseline on one clip, which is the same order as the detector's step. One step
# of unmeasured allowance for it is a stand-in until the court fit's residual is measured
# and can be added properly.
#
# What it changes, measured on the six clips that produce a call: at one step only the
# reference clip's landing (0.9 steps) is flagged; at two, professional_match20 (1.7)
# joins it - the clip whose court model is known to be wrong. professional_match2 lands
# on the boundary at 2.012 and is not flagged, which is worth knowing when reading it:
# a call at 2.0 steps is no more solid than one at 1.9, and the flag is a line drawn
# through a continuum, not a property of the landing.
MARGINAL_STEPS = 2.0

_OPPOSITE = {"near": "far", "far": "near"}


class LandingPoint(NamedTuple):
    """Where the shuttle was when it reached the floor, in pixels and in court metres.

    uncertainty_m is what one step of the detector's grid is worth on the court here,
    which is the finest distinction this position can support.

    trusted says the detector was actually on the shuttle at this frame. An untrusted
    point is still returned, with its position, because the picture of where a bad
    landing landed is how that failure gets diagnosed - it is the caller's job not to
    call a rally on it.
    """

    frame: int
    x_px: float
    y_px: float
    confidence: float
    x_m: float
    y_m: float
    uncertainty_m: float
    trusted: bool

    @property
    def placed(self) -> bool:
        """Whether the homography could put this pixel on the court plane at all."""
        return bool(np.isfinite(self.x_m) and np.isfinite(self.y_m))

    @property
    def side(self) -> str:
        """Which half of the court it landed in, near the camera or far from it."""
        return "near" if self.y_m > NET_DISTANCE_M else "far"


class Call(NamedTuple):
    """In or out, and by how much.

    margin_m is positive inside the court and negative outside, and is the distance to
    the nearest line that matters - so it is both the verdict and how close it was.
    margin_steps is that same distance counted in detector grid steps.

    marginal says the margin is under MARGINAL_STEPS grid steps, i.e. the call is about
    as fine as the measurement it rests on. The verdict is still made: which side of the
    line the point fell on is the best answer available, and marginal is a warning
    attached to it rather than a refusal to give it.

    Both singles and doubles margins are kept so a clip where the two disagree - the
    shuttle in the doubles alley - is visible as such.
    """

    inside: bool
    side: str
    margin_m: float
    margin_steps: float
    marginal: bool
    singles_margin_m: float
    doubles_margin_m: float


class Outcome(NamedTuple):
    """Who won the rally, and the sentence saying why."""

    winner: str
    reason: str
    marginal: bool


class CrossCheck(NamedTuple):
    """Whether the last racket hit came from the other side of the net to the landing.

    verdict is "crossed", "same side", or "unknown" when there was no racket hit before
    the landing or the model named nobody at it.

    It is deliberately NOT a second opinion on the winner. An earlier version computed
    one - the hitter won if the shuttle landed in, lost if it landed out - and compared
    it with the geometry's answer. That comparison carried no information: written out
    over all eight combinations of landing side, in/out and hitter, the two answers
    agree in exactly the four rows where hitter and landing are on opposite sides and
    differ in exactly the four where they are the same, whatever in/out says. It was
    one bit wearing the costume of an independent derivation - and in the one ordinary
    case that produces a same-side landing, a shot into the net dropping in the
    hitter's own court, the "second opinion" was the wrong one while the geometry was
    right.

    So what is recorded is the bit itself, and it is about the two stages rather than
    about the rally.
    """

    hit_frame: int | None
    hitter: str | None
    verdict: str


def uncertainty_metres_from_detector_grid(
    court: Court, x_px: float, y_px: float, step_px: float
) -> float:
    """How far a point moves on the court when its pixel moves by one grid step.

    Computed at the point itself rather than taken as a constant, because it is not
    one: down the middle of the reference clip's court, one step is 0.076m at the near
    baseline, 0.122m at the net and 0.180m at the far baseline - two and a half times
    as much at the end where most of the close calls happen.

    The largest of the four one-step neighbours, so the number is the worst case rather
    than an average over directions that a call along one axis would not enjoy.
    """
    base = to_court_metres(np.array([[x_px, y_px]]), court)[0]
    if not np.isfinite(base).all():
        return float("nan")
    neighbours = to_court_metres(
        np.array([
            [x_px + step_px, y_px], [x_px - step_px, y_px],
            [x_px, y_px + step_px], [x_px, y_px - step_px],
        ]),
        court,
    )
    return float(np.nanmax(np.hypot(neighbours[:, 0] - base[0],
                                    neighbours[:, 1] - base[1])))


def landing_point_in_court_metres(
    track: list[ShuttlePeak],
    landing: Event,
    court: Court,
    frame_width: int,
    frame_height: int,
) -> LandingPoint:
    """Put the landing on the court.

    The position is taken from the landing frame itself and not smoothed with its
    neighbours. What surrounds a landing is not more of the same measurement: before it
    the shuttle is still falling, and after it the shuttle skids, tips over or is lost
    while the players walk through the frame. On the reference clip the frames after
    the landing drift 0.4m up the court, so averaging them in would move the answer
    away from the floor contact rather than towards it.
    """
    peak = track[landing.frame]
    x_m, y_m = to_court_metres(np.array([[peak.x, peak.y]]), court)[0]
    uncertainty = uncertainty_metres_from_detector_grid(
        court, peak.x, peak.y, rounding_step(frame_width, frame_height)
    )
    placed = bool(np.isfinite(x_m) and np.isfinite(y_m))
    return LandingPoint(
        frame=landing.frame,
        x_px=peak.x,
        y_px=peak.y,
        confidence=peak.confidence,
        x_m=float(x_m),
        y_m=float(y_m),
        uncertainty_m=uncertainty,
        trusted=placed and peak.confidence >= MIN_LANDING_CONFIDENCE,
    )


def _margin_to_bounds(x_m: float, y_m: float, singles: bool) -> float:
    """Distance to the nearest boundary: positive inside the court, negative outside."""
    x_min, x_max, y_min, y_max = in_bounds_region_m(singles)
    return float(min(x_m - x_min, x_max - x_m, y_m - y_min, y_max - y_m))


def call_in_or_out_by_court_bounds(point: LandingPoint, singles: bool = SINGLES) -> Call:
    """Was the landing inside the lines, and by how far.

    Raises on a point the homography could not place, rather than returning a call
    built on NaN - an in-or-out answer that came from an unplaceable position looks
    exactly like one that came from a real position.
    """
    if not point.placed:
        raise ValueError(
            f"landing at frame {point.frame} has no court position; "
            "the homography could not place its pixel"
        )
    singles_margin = _margin_to_bounds(point.x_m, point.y_m, singles=True)
    doubles_margin = _margin_to_bounds(point.x_m, point.y_m, singles=False)
    margin = singles_margin if singles else doubles_margin
    steps = abs(margin) / point.uncertainty_m if point.uncertainty_m > 0 else float("inf")
    return Call(
        inside=margin >= 0,
        side=point.side,
        margin_m=margin,
        margin_steps=steps,
        marginal=steps < MARGINAL_STEPS,
        singles_margin_m=singles_margin,
        doubles_margin_m=doubles_margin,
    )


def decide_winner_from_landing(call: Call) -> Outcome:
    """Who won, from where the shuttle landed and nothing else.

    Two rules, and between them they cover every rally that ends with the shuttle on
    the floor:

        landed IN on a side   the player on that side did not return it, so the other
                              player won
        landed OUT on a side  it was struck from the other side and sent out, so the
                              player on the side it landed on won

    The second rule reads the shuttle's own path backwards: a shuttle that lands out
    beyond a player's baseline or wide of their sideline got there by crossing the net
    towards them, which their opponent is the only person who could have done.

    A shot into the net needs no third rule. It drops on the hitter's own side and
    inside the lines, so the first rule applies and gives the hitter's opponent the
    rally, which is correct.

    THE ONE CASE THIS GETS WRONG is a mishit that lands out on the hitter's own side -
    a shuttle sliced off the frame backwards, say. The first rule's premise, that the
    shuttle arrived from the other side, is false there, and nothing about the landing
    point alone can tell. check_last_hit_crossed_the_net is what surfaces it: a mishit
    like that lands on the same side of the net as the player who hit it, which is the
    one thing that check looks for.
    """
    if call.inside:
        return Outcome(
            winner=_OPPOSITE[call.side],
            reason=(f"landed in, {call.margin_m:.2f}m inside the nearest line in the "
                    f"{call.side} half, so the {call.side} player did not return it"),
            marginal=call.marginal,
        )
    return Outcome(
        winner=call.side,
        reason=(f"landed out, {abs(call.margin_m):.2f}m past the nearest line in the "
                f"{call.side} half, so the {_OPPOSITE[call.side]} player hit it out"),
        marginal=call.marginal,
    )


def check_last_hit_crossed_the_net(
    events: list[Event],
    verdicts: list[HitAttribution] | None,
    landing: Event,
    point: LandingPoint,
) -> CrossCheck:
    """Did the last racket hit come from the other side of the net to the landing?

    The last racket hit of the rally is the event before the landing, and hit
    attribution has already said who played it. Comparing that side with the side the
    shuttle came down on asks one question and no more: did the shuttle cross the net
    on its last flight?

    Most rallies end with it crossing. A same-side landing has two kinds of cause and
    this cannot separate them:

        it really happened     a shot into the net drops back in the hitter's own
                               court, or a mishit goes backwards off the frame. Both
                               are ordinary, and the winner from the landing is right
        something is broken    the attributed hitter is wrong, or the court model is,
                               or the landing frame is. On professional_match20 it is
                               the court: the net is taken for the far baseline, so
                               every metre on that clip is misplaced

    Which is why this changes no verdict. It marks the rally as worth looking at, and
    the picture is what says which of the two it was.
    """
    before = [e for e in events if e.frame < landing.frame]
    if not before or verdicts is None:
        return CrossCheck(None, None, "unknown")

    last = before[-1]
    verdict = next((v for v in verdicts if v.frame == last.frame), None)
    if verdict is None or not verdict.is_player_hit:
        return CrossCheck(last.frame, verdict.label if verdict else None, "unknown")

    return CrossCheck(
        hit_frame=last.frame,
        hitter=verdict.label,
        verdict="crossed" if verdict.label != point.side else "same side",
    )

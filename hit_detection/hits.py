"""Find the frames where the shuttle was hit, from its path alone.

A shuttle left alone follows a smooth path. Anything that bends it or changes its
pace did so by touching it. Three separate things give a hit away, and a rally
contains hits that only one of them can see, so all three are checked and any one is
enough:

    the direction turned a lot   OR   the speed changed a lot
                                 OR   the shuttle fell down the picture and rose again

On one measured rally, five hits were caught by the direction alone - three of
those changed speed by 2%, 8% and 0% - and one was caught by the speed alone: an
overhead clear that met an already-falling shuttle, turning it only 52 degrees
while halving its speed. Neither check is redundant. The third is explained under
FALLING THEN RISING below, and catches events the first two are too blunt for: on
test match 3 the shuttle lands at frame 204 having turned 98.5 degrees and changed
speed by 43%, just under both thresholds.

HOW DIRECTION AND SPEED ARE MEASURED. At frame i, over a window of `span` frames:

    velocity_before = (position at i        - position at i - span) / span
    velocity_after  = (position at i + span - position at i       ) / span

Each is a pair - pixels across per frame, pixels down per frame. The speed is that
pair's length; the direction is the way it points; the turn is the angle between
the two pairs.

The window is a few frames wide rather than one, because the detector reports
position on a grid (see ROUNDING below) and over a single frame the real movement
can be smaller than one grid step, leaving a direction that is mostly rounding.
Widening it to 67ms removed about fifteen phantom direction flips from one rally.

WHY THE FIRST TWO CHECKS ARE FREE OF SCALE. An angle does not depend on how big
things look, and a percentage change of speed cancels whatever the local
pixels-per-metre is. The same stroke covers 12 pixels a frame at the far end of the
court and 78 near the camera, so any threshold in pixels per frame would demand far
more of the far stroke and miss it. Neither of these two does.

FALLING THEN RISING. The two checks above ask how *much* the motion changed, and both
need a large change before they can be trusted, because of the apex: at the top of a
high arc the shuttle is briefly almost still in the picture, and a little rounding
there reads as a large angle and a large percentage. The third check asks which *way*
the motion changed instead, and the apex cannot imitate it.

The camera stands above the court, so a point sits higher in the picture both when it
rises off the floor and when it moves further away. In free flight the shuttle crosses
the court at a steady rate, so the distance part of that moves one way only; and
gravity bends its height one way only, up then down and never the reverse. Two terms,
each turning at most once and only downward, can turn the shuttle's height in the
picture at most once, and always the same way: the shuttle climbs the picture, then
falls down it. That is the apex, and it is the only turn free flight can make.

The opposite - falling down the picture, then climbing back up - cannot be produced by
free flight, at any camera height or angle. Something pushed the shuttle up: the
floor, a racket, the net cord, a body. Because no innocent explanation exists, this
one needs no large change behind it, only enough vertical movement to be sure of the
two directions.

This is where the far court is lost without it. Everything there is small in the
picture - on test match 3 the shuttle lands travelling 3.5 pixels a frame and leaves
at 6.2 - so a hit shifts the velocity by less than the apex guard demands, and the
guard is the one quantity here that is not free of scale.

HOW FAR THIS REACHES. Two floors stop it, and a bounce gentler than either is still
missed. It must fall and rise by 2.5 pixels a frame each way, which is what makes the
two directions real rather than rounded; and the motion gate above still applies, so
one side or the other must reach 5 pixels a frame overall. The test match 3 landing
clears both with little to spare - 2.5 down, 5.0 up, 6.2 overall - so a slower bounce
than that, or one even further from the camera, would still go unseen.

ROUNDING. The detector always answers on a 512x288 grid whatever the video size, and
that answer is scaled up, so its position error in video pixels is width/512 across
and height/288 down. Two guards below are multiples of that step. They are the only
quantities here measured in pixels, because the thing they guard against - the
detector's own grid - is itself measured in pixels.

WHAT THIS DOES NOT DO: it says when the shuttle was hit, not by whom, and not by
what. The floor counts as a hit here, and so would the net. At the moment of contact
the shuttle is metres above the ground, and the court homography can only place
things lying on the ground - fed something in mid-air it returns a confident wrong
answer, and on one rally the near player's hit came out on the far side of the net.
Telling a racket from the floor, and one player from the other, needs the players
themselves.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from shuttle_detection import MODEL_HEIGHT, MODEL_WIDTH, ShuttlePeak

# Velocity is measured over this much time either side of a frame. See the module
# docstring for why a single frame is too short.
WINDOW_SECONDS = 0.067

# Only the strongest candidate within this much time is kept. Two things need this.
# The window above straddles the impact, so a real hit also lights up its
# neighbours. And a rally cannot contain hits closer together than this - the ten
# events of the measured rally were at least 0.63s apart.
REFRACTORY_SECONDS = 0.25

# A frame is ignored unless the shuttle moved at least this many grid steps per
# frame on at least one side.
#
# One side, not both. Requiring both would throw away every event that ends the
# shuttle's motion, and reaching the floor is exactly that: on the measured clip
# frame 619 turns 166 degrees and loses 76% of its speed, but its outgoing speed is
# 2.5 pixels per frame and a both-sides rule discarded it. What makes a change
# measurable is having one real velocity to measure it against. When both sides are
# near zero there is nothing to compare and the frame is noise.
MOTION_GATE_QUANTA = 2.0

# The velocity must also change by at least this many grid steps per frame in
# absolute terms. The first two checks below are relative, and a relative measure is
# only as trustworthy as the numbers underneath it. At the top of a high arc the
# shuttle is far away and briefly almost still in the picture, so a few pixels of
# rounding there reads as a large angle and a large percentage. On the measured clip
# that invented hits at frames 392, 417 and 446, whose velocity changed by 5.0 to 6.4
# pixels per frame. The real events are clear of it: the landing changed by 12.7 and
# every racket hit by 18.9 or more.
#
# This guard exists only to rule out the apex, so it is not applied to the third
# check, which the apex cannot reach. That exemption is the whole reason the third
# check earns its place: the guard is measured in pixels, and the far court has few.
MIN_CHANGE_QUANTA = 4.0

# How far the shuttle must fall down the picture and then climb back up before that
# counts, measured in grid steps over one window each way.
#
# Two steps, because of what the detector's rounding can do to a displacement. Each
# reported position is off by up to half a step, so a displacement measured between
# two of them is off by up to a whole one. Demanding two steps leaves at least one
# that rounding cannot account for, on each side, which is what makes both directions
# real rather than rounded. Measured at the test match 3 landing: two steps down, four
# steps up.
#
# Stated as a distance rather than a speed on purpose. The rounding this defends
# against is a fixed number of pixels regardless of how long the window is, so a speed
# threshold would guard a long window too tightly and a short one not at all.
MIN_VERTICAL_STEPS = 2.0

# The first two checks. Either one on its own is enough to call a hit.
#
# Both were measured on one rally, where every combination of 90-110 degrees with
# 40-50% returned the same ten events and no false ones. They sit in the middle of
# that range. The upper limit is set by the overhead clear at frame 568, which turns
# 52 degrees and changes speed by 56%: a speed threshold of 60% loses it.
MIN_TURN_DEGREES = 100.0
MIN_SPEED_CHANGE = 0.45

# A frame only counts if the detector was following the shuttle around it: the
# median confidence over this much time either side must clear the threshold.
#
# This is NOT a test of the frame's own confidence, and the difference matters. The
# detector fails at the moment of impact - the shuttle blurs - so a real hit can sit
# at confidence 0.24 with its neighbours at 0.7. Judging the frame by itself throws
# that hit away; judging the neighbourhood keeps it.
#
# What it does throw away is stretches with no shuttle in flight at all, where the
# reported position is the brightest point of an empty picture and jumps hundreds of
# pixels between frames. On the measured clip the first twelve seconds are the
# players standing before the serve, and without this the detector reported 25 hits
# there. Measured separation on that clip: the rolling median is 0.04 to 0.20 across
# every one of those false hits and 0.65 to 0.72 across all the real ones.
TRACKED_WINDOW_SECONDS = 0.5
MIN_TRACKED_CONFIDENCE = 0.4

# For the serve only. Before it, the shuttle sits in the server's hand: half seen
# and barely moving. In flight it is both clearly seen and fast. Neither test alone
# separates the two - the confidence in hand overlaps the surrounding noise, and
# stationary noise is slow as well - but together they do. Measured on one rally: at
# most 12.6 pixels per frame in the hand, at least 30 once struck.
SERVE_FLIGHT_QUANTA = 8.0
SERVE_FLIGHT_SECONDS = 0.1


class Event(NamedTuple):
    """One moment the shuttle was hit, after both rules have had their say.

    found_by names the rule or rules: "velocity_change" for the motion changing,
    "first_flight" for the motion starting, "both" when the two agree. caught_by
    names which checks fired within the velocity rule, or "serve" when only the
    flight rule found it.
    """

    frame: int
    found_by: str
    caught_by: str


class HitCandidate(NamedTuple):
    """One frame scored for whether the shuttle was hit there.

    Both measurements are kept, not just the verdict, so a missed hit says which
    check fell short rather than only that both did.

    caught_by names the check or checks that fired. change_px is how far the
    velocity moved in absolute terms, which is what candidates are ranked by.

    selected is False for frames that passed but lost to a stronger neighbour. They
    are returned rather than dropped so a wrong choice can be seen in the output
    instead of vanishing.
    """

    frame: int
    turn_degrees: float
    speed_change: float
    change_px: float
    speed_before: float
    speed_after: float
    confidence: float
    caught_by: str
    selected: bool


class MotionMeasurement(NamedTuple):
    """What the velocity rule measured at one frame, before it decided anything.

    Kept for every frame that can be measured at all, including the ones the gates
    throw out. find_hit_candidates_by_velocity_change used to measure and judge in
    one loop, so the only numbers that survived were for the frames that passed -
    28 of 651 on the reference clip. Anything wanting to show what the rule saw at
    an ordinary frame had to recompute it, and a second copy of a measurement drifts
    from the first.

    stopped_by names the first gate that rejected the frame - "untracked", "still"
    or "apex" - and is empty when it passed all three. caught_by names the checks
    that fired and is empty when none did. A frame is a candidate exactly when
    stopped_by is empty and caught_by is not.

    turn_degrees and speed_change are nan when the shuttle moved on neither side: an
    angle between two zero-length velocities has no value, and the relative speed
    change divides by the larger of the two speeds. The "still" gate is what keeps
    those frames out of the rule; nan is what the two numbers are worth if anything
    reads them anyway.

    confidence is the frame's own detector confidence; tracked_confidence is the
    rolling median over TRACKED_WINDOW_SECONDS, which is what the first gate tests.
    """

    frame: int
    confidence: float
    tracked_confidence: float
    speed_before: float
    speed_after: float
    change_px: float
    turn_degrees: float
    speed_change: float
    rose_after_falling: bool
    caught_by: str
    stopped_by: str


def rounding_step(frame_width: int, frame_height: int) -> float:
    """How far apart the positions the detector can report are, in video pixels.

    The detector always answers on a MODEL_WIDTH x MODEL_HEIGHT grid whatever the
    video size, so the step is width/MODEL_WIDTH across and height/MODEL_HEIGHT
    down. The larger of the two is returned because every use of this is a floor on
    what counts as real motion, and taking the smaller would admit movement that is
    rounding along the other axis.

    On 16:9 video the two are equal - 2.5 pixels for 1280x720 - so the choice only
    shows up on other shapes, where they differ by a third.
    """
    return max(frame_width / MODEL_WIDTH, frame_height / MODEL_HEIGHT)


def _velocity(x: np.ndarray, y: np.ndarray, start: int, span: int) -> tuple[float, float]:
    """Pixels moved per frame, averaged over span frames from start."""
    return (x[start + span] - x[start]) / span, (y[start + span] - y[start]) / span


def measure_motion_change(
    track: list[ShuttlePeak],
    fps: float,
    frame_width: int,
    frame_height: int,
) -> list[MotionMeasurement]:
    """Measure how the shuttle's motion changed, at every frame that has a change.

    The measuring half of find_hit_candidates_by_velocity_change, split out so the
    numbers behind a hit - and behind every frame that was not one - can be read
    without deriving them a second time. The gates are recorded here rather than
    applied; judging is the caller's job.

    track is one entry per frame as shuttle detection produces it. The window is
    given as a duration so it holds at any frame rate, and the pixel guards come
    from the detector's grid, which depends on the video's size.

    Frames within one window of either end of the clip cannot be measured - there is
    no before or after - and are left out, so this list is shorter than the track and
    each entry's frame says which frame it is about.
    """
    span = max(1, round(WINDOW_SECONDS * fps))
    step = rounding_step(frame_width, frame_height)

    x = np.array([p.x for p in track], dtype=np.float64)
    y = np.array([p.y for p in track], dtype=np.float64)
    n = len(track)
    if n < 2 * span + 1:
        raise ValueError(f"need more than {2 * span} frames to measure any, got {n}")

    tracked = _rolling_median_confidence(
        np.array([p.confidence for p in track], dtype=np.float64),
        max(1, round(TRACKED_WINDOW_SECONDS * fps / 2)),
    )

    measured: list[MotionMeasurement] = []
    for i in range(span, n - span):
        before_x, before_y = _velocity(x, y, i - span, span)
        after_x, after_y = _velocity(x, y, i, span)
        speed_before = float(np.hypot(before_x, before_y))
        speed_after = float(np.hypot(after_x, after_y))
        fastest = max(speed_before, speed_after)

        # Down the picture over the window before, and up it over the window after.
        # Free flight cannot do this at any camera angle, so a frame that does it is
        # excused the apex gate below - the gate has nothing left to protect against.
        rose_after_falling = bool(
            y[i] - y[i - span] >= MIN_VERTICAL_STEPS * step
            and y[i + span] - y[i] <= -MIN_VERTICAL_STEPS * step
        )
        change = float(np.hypot(after_x - before_x, after_y - before_y))

        if fastest == 0.0:
            turn_degrees = speed_change = float("nan")
        else:
            turn = np.degrees(
                np.arctan2(after_y, after_x) - np.arctan2(before_y, before_x)
            )
            turn_degrees = abs(float((turn + 180) % 360 - 180))
            speed_change = abs(speed_after - speed_before) / fastest

        # nan fails both comparisons, so a still frame catches nothing - which is
        # what the gate below would have concluded about it anyway.
        by = []
        if turn_degrees >= MIN_TURN_DEGREES:
            by.append("direction")
        if speed_change >= MIN_SPEED_CHANGE:
            by.append("speed")
        if rose_after_falling:
            by.append("rise")

        # The three gates in the order the rule applies them, so stopped_by names the
        # one that actually rejected the frame rather than the last one it failed.
        #
        # The whole window has to be tracked, not just its middle. The measurement
        # uses frames i-span to i+span, so a window with one foot in an untracked
        # stretch is measuring against a position that was never the shuttle. On the
        # measured clip that invented a hit at the first tracked frame, whose
        # incoming velocity came from two frames of noise 578 and 342 pixels apart.
        if min(tracked[i - span], tracked[i],
               tracked[i + span]) < MIN_TRACKED_CONFIDENCE:
            stopped_by = "untracked"
        elif fastest < MOTION_GATE_QUANTA * step:
            stopped_by = "still"
        elif change < MIN_CHANGE_QUANTA * step and not rose_after_falling:
            stopped_by = "apex"
        else:
            stopped_by = ""

        measured.append(MotionMeasurement(
            frame=track[i].frame,
            confidence=track[i].confidence,
            tracked_confidence=float(tracked[i]),
            speed_before=speed_before,
            speed_after=speed_after,
            change_px=change,
            turn_degrees=turn_degrees,
            speed_change=speed_change,
            rose_after_falling=rose_after_falling,
            caught_by="+".join(by),
            stopped_by=stopped_by,
        ))
    return measured


def find_hit_candidates_by_velocity_change(
    track: list[ShuttlePeak],
    fps: float,
    frame_width: int,
    frame_height: int,
) -> list[HitCandidate]:
    """Find the frames where the shuttle's motion changed enough to be a hit.

    The judging half: every measured frame that got past all three gates and tripped
    at least one check, with the strongest of each burst kept. The refractory is
    given as a duration so it holds at any frame rate.

    This finds hits by the motion *changing*. The serve changes nothing, because
    before it there is no motion at all; find_serve_by_first_flight covers that.
    """
    refractory = max(1, round(REFRACTORY_SECONDS * fps))
    passed = [
        HitCandidate(
            frame=m.frame,
            turn_degrees=m.turn_degrees,
            speed_change=m.speed_change,
            change_px=m.change_px,
            speed_before=m.speed_before,
            speed_after=m.speed_after,
            confidence=m.confidence,
            caught_by=m.caught_by,
            selected=False,
        )
        for m in measure_motion_change(track, fps, frame_width, frame_height)
        if not m.stopped_by and m.caught_by
    ]
    return _keep_strongest_per_cluster(passed, refractory)


def find_events(
    track: list[ShuttlePeak],
    fps: float,
    frame_width: int,
    frame_height: int,
) -> tuple[list[Event], list[HitCandidate]]:
    """Every moment the shuttle was hit, from both rules, merged.

    Returns the events and the full candidate table behind them, because a missed
    hit is diagnosed from the candidates that did not make it, not from the ones
    that did.

    The merge is the part worth stating. The two rules look at different evidence
    and can both fire on the same moment: a serve is the motion starting, and it is
    often also a large enough change to trip the velocity rule. Counting it twice
    would report two hits a frame apart, which is not physically possible - the
    smallest real gap measured is 19 frames. So a serve falling inside the
    refractory window of a velocity-change event is the same event, and is recorded
    once as found by both.
    """
    candidates = find_hit_candidates_by_velocity_change(
        track, fps, frame_width, frame_height
    )
    serve = find_serve_by_first_flight(track, fps, frame_width, frame_height)
    refractory = max(1, round(REFRACTORY_SECONDS * fps))

    events = [Event(c.frame, "velocity_change", c.caught_by)
              for c in candidates if c.selected]
    if serve is not None:
        near = [i for i, e in enumerate(events) if abs(e.frame - serve) < refractory]
        if near:
            # Same moment seen twice. Keep the velocity rule's frame, which is
            # measured from the shuttle's motion either side rather than from where
            # tracking happened to begin.
            at = near[0]
            events[at] = events[at]._replace(found_by="both")
        else:
            events.append(Event(serve, "first_flight", "serve"))
    return sorted(events), candidates


def find_landing(events: list[Event]) -> Event | None:
    """The moment the shuttle reached the floor: the last hit of the rally.

    The floor bends the shuttle's path exactly as a racket does, which is why hit
    detection has already found this moment - see WHAT THIS DOES NOT DO in the module
    docstring, where the floor is counted as a hit. Nothing in the motion itself
    separates the two. What separates them is position in the sequence: once the
    shuttle is on the ground the rally is over, so there is nothing left to detect
    after it.

    ASSUMPTION about the input: the clip holds a single rally and runs to the end of
    it. A clip cut mid-rally returns its last racket hit instead, and nothing here can
    tell the difference - the shape of a hit and the shape of a landing are the same.

    Returns None when there are no events at all, rather than raising: a clip where
    nothing was detected has no landing, and that is an answer.
    """
    return events[-1] if events else None


def find_serve_by_first_flight(
    track: list[ShuttlePeak],
    fps: float,
    frame_width: int,
    frame_height: int,
) -> int | None:
    """Find the serve: the frame just before the shuttle first flies.

    The serve cannot be found by looking for a change in motion, because before it
    there is no motion to change - the shuttle is held. What marks it is motion
    starting: the first stretch where the detector is both reasonably sure of the
    shuttle and the shuttle is moving fast.

    Both halves are needed. Confidence alone does not separate the serve from the
    noise around it, which reaches the same values. Speed alone does not either,
    because noise jumps further than any shuttle. Together they exclude the two
    traps on the measured clip: the shuttle held before play, seen clearly but
    still, and the detector locking onto a player's body, also clear and still.

    ASSUMPTION about the input: the clip holds a single rally, so the first flight
    in it is the serve. A clip that starts mid-rally returns the wrong frame.

    Returns None when no such stretch exists, rather than guessing.
    """
    needed = max(1, round(SERVE_FLIGHT_SECONDS * fps))
    reach = SERVE_FLIGHT_QUANTA * rounding_step(frame_width, frame_height)

    run_start = None
    for i in range(1, len(track)):
        moved = np.hypot(track[i].x - track[i - 1].x, track[i].y - track[i - 1].y)
        if track[i].confidence >= MIN_TRACKED_CONFIDENCE and moved >= reach:
            if run_start is None:
                run_start = i
            elif i - run_start + 1 >= needed:
                # The shuttle is already clear of the racket on the run's first
                # frame, so contact is the frame before it.
                return track[run_start - 1].frame if run_start > 0 else track[0].frame
        else:
            run_start = None
    return None


def _rolling_median_confidence(confidence: np.ndarray, half_width: int) -> np.ndarray:
    """Median confidence over a window centred on each frame.

    Median rather than mean so the single collapsed frame at an impact cannot drag
    its neighbourhood down, which is the whole reason for looking at the
    neighbourhood rather than the frame.
    """
    return np.array([
        np.median(confidence[max(0, i - half_width):i + half_width + 1])
        for i in range(len(confidence))
    ])


def _keep_strongest_per_cluster(
    passed: list[HitCandidate], refractory: int
) -> list[HitCandidate]:
    """Mark the largest change in each burst as selected.

    One hit lights up several frames. A hit at frame 384 is measured from frames 382
    to 386; frame 383 is measured from 381 to 385, which straddles the same impact.
    Left alone, one hit would be reported three or four times. This keeps the
    largest and marks the rest unselected.

    Largest means change_px, the raw size of the velocity change, with no scaling.
    That is safe here and only here: the frames in a burst are a frame or two apart,
    so the shuttle is in the same part of the picture at the same scale, and the
    comparison is between them rather than against any threshold.

    Walked largest-first rather than in frame order, so a weak early frame cannot
    claim a burst that a stronger later frame should own.
    """
    marked = list(passed)
    taken: list[int] = []
    for index in sorted(range(len(marked)), key=lambda i: -marked[i].change_px):
        frame = marked[index].frame
        if any(abs(frame - t) < refractory for t in taken):
            continue
        taken.append(frame)
        marked[index] = marked[index]._replace(selected=True)
    return marked

"""Draw the demo video's frames: what the pipeline found, drawn over the play.

The play is drawn clean and every number behind it goes in a panel in the corner (see
diagnostics.py), which one constant removes. What is left on the play itself is: where
the court is, where the players are and which end each is at, where the shuttle is and
where it has been, and one line across the top saying what just happened.

Three choices worth knowing, each because the video is watched rather than stepped
through:

    the shuttle vanishes below DEMO_MIN_SHUTTLE_CONFIDENCE rather than being drawn
    wherever the argmax of the noise landed - which is 39% of the reference clip and
    is what makes the marker hop about before the serve

    one banner, not a stack of captions, and only where the trajectory and the model
    agree - see demo_banners

    a hit's banner is held four frames and drawn into the top-right corner, above the
    diagnostic panel, in a thin stroke - it competes with the shuttle for exactly the
    frames a hit happens on, and the corner is the part of the frame the play is not in

THE PALETTE is two families and nothing else. The shuttle and the court it has to be
called against are one hue ramp - yellow lines, amber shuttle, deeper orange for the
landing - and the two players are two shades of blue. Nothing here is green, because
the floor usually is.

Takes images and data, returns images; writing the video is the runner's job
(GUIDELINES 1), the same arrangement as every other drawing module here.
"""

from __future__ import annotations

import cv2
import numpy as np

from court_detection import Court, draw_court_lines
from hit_attribution import HitAttribution
from hit_detection import ORANGE, WHITE, banner_scale, draw_top_banner
from outcome_prediction import Call, Outcome
from player_pose import PlayerPoses, draw_players_plain
from shuttle_detection import ShuttlePeak

# Below this the shuttle is not drawn at all.
#
# The detector answers every frame whether or not there is a shuttle in it - its
# answer is the brightest point of the heatmap, which on an empty picture is the
# brightest noise. On the reference clip 39.3% of frames are under 0.1, and they are
# not scattered: they are frames 41-322 and 339-370, almost exactly the stillness
# before the serve. That stretch is what makes the marker look like it is hopping
# between a player's sock and the umpire. Inside the rally itself the same rule hides
# 31 frames of 322, where a blink is honest and a jump to somewhere else is not.
DEMO_MIN_SHUTTLE_CONFIDENCE = 0.1

# How sure the model has to be before the demo names a player at a hit.
#
# The trajectory found the hit and the model is asked who made it, so a banner needs
# both to speak: the frame is one of our events, and the model's pooled answer for a
# specific player clears this. Below it the hit is real but unattributed, and the demo
# stays quiet rather than guessing on screen. On the reference clip that is exactly
# one of eleven - the serve at frame 329, where the model reads far 0.72.
DEMO_MIN_HIT_PROBABILITY = 0.85

# How long a hit's label stays up.
#
# Frames rather than a duration, which is against GUIDELINES code 7 and is the point:
# four frames is 0.13s at 30fps and 0.16s at 25, a flash either way, and what it has
# to be gone before is the shuttle arriving where it was drawn. The label sits across
# the top of the picture and the shuttle passes through there on every clear.
HIT_BANNER_FRAMES = 4

# The landing keeps a real hold instead. It is not one hit among many - it is the last
# frame of the rally and the thing the winner banner is the consequence of, so four
# frames of it would put the verdict on screen before anybody saw why.
LANDING_BANNER_SECONDS = 0.5

# How heavy the banner's stroke is - thinner than outcome_prediction's, which is
# sized for a still being read rather than a video being watched.
BANNER_THICKNESS_PER_WIDTH = 440

# The banner is in the TOP-RIGHT CORNER, right-aligned to the diagnostic panel's edge
# and hanging directly above the box.
#
# Centred across the top is what a still wants, and is what this did. But the middle
# of a video frame is where the play is, so "FAR WINS!" and its subtitle sat on top of
# the shuttle and the players at the one moment worth watching. Worst on the phone
# footage, where the court fills more of the frame than in broadcast. This does cover
# the scoreboard on broadcast clips; that footage is on the way out and its scoreboard
# is not what the demo is showing.
#
# Placed from the panel's top upwards, rather than from the top edge downwards, and
# this is the part worth keeping. The banner's size comes from the frame's WIDTH - the
# font scale is width/640 - while the panel's position comes from its HEIGHT. So the
# gap between them is a function of the aspect ratio, and no fixed "start this far
# down" fraction is right for all of it. The old 1% top was already 2px INTO the box
# at 720p and only got away with it because a centred banner was nowhere near the
# corner; on anything wider than 16:9 it would overlap outright. Hanging the block
# from the box is correct at any shape by construction.
#
# The block is sized for the two-line verdict even when the line being drawn is a
# one-line hit banner, so the big text keeps one position all video instead of
# dropping when the subtitle is not there.
BANNER_PANEL_GAP_PER_WIDTH = 200

# Caps and a descender: the tallest and the deepest the banner text gets, so a block
# measured from this holds any wording. The heads are all caps ("NEAR WINS!", "NO
# CALL") and the subtitles are sentences with descenders in them.
#
# The font has to match draw_caption's, which is what actually paints the text; the
# block would be measured in one typeface and drawn in another otherwise.
_BANNER_HEIGHT_REFERENCE = "Ay"
_FONT = cv2.FONT_HERSHEY_SIMPLEX

# How much smaller the verdict's subtitle is than its head. Named because the block
# above is measured with it and draw_verdict draws with it, and a block measured at
# one size and drawn at another is how the box gets overlapped again.
_NOTE_SCALE = 0.35

# What draw_caption paints beyond the text it is given, above the cap and below the
# descender. Counted into the block so the chip clears the box too, not just the text.
_CHIP_ABOVE, _CHIP_BELOW = 4, 2

# The court. Yellow because that is what a line judge's eye is trained on and because
# it is the one bright colour a green or blue floor does not already contain; two
# pixels because the demo is watched at size, while the 1px the diagnostics use is for
# checking whether the model sits on the paint.
COURT_COLOUR = (0, 255, 255)
COURT_THICKNESS = 2

# The shuttle, and the two players.
#
# The shuttle's amber is one step along the same ramp as the court's yellow, which is
# close - what separates them is that the lines are thin and still while the marker is
# a target cross that moves. The landing's orange is a further step, and is drawn
# larger again, because that one frame has to be findable by scrubbing.
#
# The two blues are assigned by who needs contrast where rather than by which is
# nicer. The near player is large and stands on bright floor, so they take the deeper
# blue; the far player is perhaps 60 pixels tall and is often against a dark crowd, so
# they take the lighter one.
SHUTTLE_COLOUR = (0, 170, 255)
LANDING_COLOUR = ORANGE
PLAYER_NEAR_COLOUR = (215, 115, 35)
PLAYER_FAR_COLOUR = (250, 185, 105)

# The joints, in neither player's colour. Drawn in the same blue as the bones they
# join, a skeleton reads as one solid stick figure; in white against it, the dots read
# as the seventeen points the model actually placed, which is what it produces - the
# bones are lines we chose to draw between them. Both players share it because which
# end a player is at is already carried by their limbs and their label.
JOINT_COLOUR = WHITE

# The trail changes colour at every hit, so a rally reads as a sequence of flights
# rather than one continuous smear. Chosen to avoid the court's yellow and both
# players' blue, and to stay visible over floor, crowd and advertising alike.
TRAIL_COLOURS = (
    (0, 170, 255),      # amber
    (200, 80, 255),     # magenta
    (240, 240, 240),    # white
    (60, 90, 255),      # red-orange
)

# How far back the trail reaches, and how faint its far end goes.
#
# Two seconds regardless of where the hits fall, which is about three flights, so the
# line shows the shape of a rally rather than of one stroke. The first version of this
# restarted the trail at every hit and was therefore never longer than a single flight,
# which is exactly what it looked like.
#
# Each segment keeps the colour of the flight it belongs to, so a trail spanning three
# flights is drawn in three colours and the change still lands on the hit.
#
# Both numbers are kanhaiyaagarwal/baddy-oss's, whose trail is deque(maxlen=fps*2) with
# alpha = 0.3 + 0.7 * (i / len(points)). A floor of 0.3 rather than near-nothing is
# what makes the old end of a long trail still readable; below about 0.2 the extra
# length buys nothing because it cannot be seen.
TRAIL_SECONDS = 2.0
TRAIL_MIN_ALPHA = 0.3

# Everything below is in pixels at 1280 wide and is scaled to the real frame, so the
# demo looks the same on any footage (GUIDELINES code 7).
_REFERENCE_WIDTH = 1280
_SHUTTLE_RADIUS = 9
_LANDING_RADIUS = 16
# The newest end of the trail. The oldest end tapers to one pixel, so the line thins
# as it fades rather than only dimming - which is what stops a long trail reading as
# a fence across the court.
_TRAIL_THICKNESS = 2

GREY = (150, 150, 150)

_PLAYER_COLOUR = {"near": PLAYER_NEAR_COLOUR, "far": PLAYER_FAR_COLOUR}


def _unit(width: int) -> float:
    """How much bigger this frame is than the size the sizes above were chosen at."""
    return width / _REFERENCE_WIDTH


def _banner_style(image) -> tuple[int, float, int, int]:
    """Where the demo's banner sits on this picture, at what size and weight.

    The top of the text, the font scale, the stroke, and the x the text ends at. The
    top is the top of the two-line verdict block, which is where a one-line hit
    banner starts too - see BANNER_PANEL_GAP_PER_WIDTH for why it is reserved either
    way, and for why the block hangs from the panel rather than from the top edge.
    """
    # Imported here rather than at the top of the file because diagnostics imports
    # this module for DEMO_MIN_SHUTTLE_CONFIDENCE, so a module-level import back into
    # it is a cycle. The banner wanting the panel's own numbers is worth this: the two
    # are meant to line up, and margins written out again here would only match the
    # panel at the one frame size they were measured at.
    from .diagnostics import PANEL_TOP_FRACTION, panel_right_edge

    height, width = image.shape[:2]
    scale, _ = banner_scale(width)
    thickness = max(2, round(width / BANNER_THICKNESS_PER_WIDTH))
    gap = round(width / BANNER_PANEL_GAP_PER_WIDTH)

    # The same stacking draw_verdict does: the head, then the subtitle half a head
    # below its baseline, plus what the chips paint past the glyphs at each end.
    (_, head), _ = cv2.getTextSize(_BANNER_HEIGHT_REFERENCE, _FONT, scale, thickness)
    (_, note), descender = cv2.getTextSize(_BANNER_HEIGHT_REFERENCE, _FONT,
                                           scale * _NOTE_SCALE,
                                           max(1, thickness // 2))
    block = _CHIP_ABOVE + head + head // 2 + note + descender + _CHIP_BELOW

    # The clamp is not hypothetical: on 16:9 the two-line block is about 15% of the
    # height, which is where the panel already starts, so the verdict lands flush
    # against the top edge and the chip loses its top few pixels - the text itself
    # does not. That is the same height the banner was drawn at before it moved into
    # the corner, so on broadcast and landscape phone footage this change is purely
    # horizontal. Portrait footage has room to spare and hangs properly off the box.
    # Without the clamp a frame wider still would compute a negative y and draw
    # nothing at all, which is the failure worth ruling out.
    top = max(0, round(height * PANEL_TOP_FRACTION) - gap - block)
    return top, scale, thickness, panel_right_edge(width)


def demo_banners(events, verdicts: list[HitAttribution] | None, landing,
                 fps: float) -> tuple[dict[int, tuple[str, tuple]], set[int]]:
    """What the one line across the top says, frame by frame.

    One banner per frame and never two. Three opinions of one event on screen at once -
    the trajectory's rule, the model asked about that frame, and the model's own
    unprompted claim - is the pipeline showing its plumbing; those numbers are what
    the diagnostic panel is for.

    So a banner appears only where the two independent signals agree: the frame is a
    hit the trajectory found, and the model names a player there with at least
    DEMO_MIN_HIT_PROBABILITY. Where they do not agree the demo says nothing, which is
    the honest version of one hit having two answers.

    Two events are named without the model's help. The landing is a hit by the floor,
    and no player made it, so it says LANDING. The serve is found by the shuttle's
    motion starting rather than changing (find_serve_by_first_flight), which is
    evidence of its own, so it says SERVE - with the player's name in front of it when
    the model clears the bar, and without when it does not.

    Returns the banners and the frames of the events that got one of their own, which
    is not the same as the frames that have a banner: a hit the model would not name
    can still fall under the previous hit's label.

    A later banner cuts the one before it short rather than waiting its turn. Hits
    come closer together than a banner lasts - nine frames apart at 25fps on
    professional_match18 - and a queue would show the second hit's label after the
    third hit had happened, or not at all.
    """
    by_frame = {v.frame: v for v in verdicts or []}
    banners: dict[int, tuple[str, tuple]] = {}
    named_at: set[int] = set()

    for event in sorted(events, key=lambda e: e.frame):
        if landing is not None and event.frame == landing.frame:
            continue                        # written last, so nothing can outrank it
        # A hit ends the previous hit's label whether or not this one gets a label of
        # its own. On professional_match18 frame 162 is a real hit the model will not
        # name - near 0.57 against nohit 0.43, and it repeats the player named nine
        # frames earlier, which cannot happen - and leaving 153's NEAR HIT standing
        # over it would put a name on a hit nothing named. Events run in ascending
        # order, so clearing this banner's own span is what truncates the one before.
        for offset in range(HIT_BANNER_FRAMES):
            banners.pop(event.frame + offset, None)

        verdict = by_frame.get(event.frame)
        named = (verdict is not None and verdict.is_player_hit
                 and max(verdict.prob_near, verdict.prob_far)
                 >= DEMO_MIN_HIT_PROBABILITY)
        colour = _PLAYER_COLOUR[verdict.label] if named else WHITE
        if event.found_by != "velocity_change":
            text = f"{verdict.label.upper()} SERVE" if named else "SERVE"
        elif named:
            text = f"{verdict.label.upper()} HIT"
        else:
            continue
        for offset in range(HIT_BANNER_FRAMES):
            banners[event.frame + offset] = (text, colour)
        named_at.add(event.frame)

    # Last of all: the landing is the frame the rally ended on, and a hit label
    # bleeding into it from an event a few frames earlier would cover the only banner
    # in the video that is not repeatable.
    if landing is not None:
        for offset in range(max(1, round(LANDING_BANNER_SECONDS * fps))):
            banners[landing.frame + offset] = ("LANDING", ORANGE)
        named_at.add(landing.frame)
    return banners, named_at


def flight_colours(events, landing, n_frames: int) -> list[tuple | None]:
    """Which flight each frame belongs to, as that flight's trail colour.

    A flight is the shuttle's path between one racket hit and the next, and the colour
    steps through TRAIL_COLOURS at each hit. The trail is not cut at a hit - it reaches
    a fixed two seconds back whatever happened in between - so a trail spanning three
    flights is drawn in three colours, and the boundary between them is the hit.

    None before the first hit, meaning no trail at all. That is the right answer there:
    before the serve the shuttle sits in a hand, and a line drawn through the
    detector's answers over that stretch is tracking noise, not a flight.

    The landing does not begin a flight. It ends one - so the frames after it keep the
    colour of the arrival rather than starting a fifth colour nothing flew in.
    """
    colours: list[tuple | None] = [None] * n_frames
    at = sorted({e.frame for e in events}
                - ({landing.frame} if landing is not None else set()))
    for k, frame in enumerate(at):
        end = at[k + 1] if k + 1 < len(at) else n_frames
        for i in range(max(frame, 0), min(end, n_frames)):
            colours[i] = TRAIL_COLOURS[k % len(TRAIL_COLOURS)]
    return colours


def _draw_fading_line(image, track: list[ShuttlePeak], start: int, index: int,
                      colours: list[tuple | None], thickness: int,
                      clear: tuple[int, int, int] | None = None) -> None:
    """The shuttle's path from `start` to `index`, fading and thinning toward the old end.

    A segment is drawn only where both of its ends were actually tracked and they are
    neighbouring frames, so a gap in the track stays a gap. Joining across one would
    draw a straight line the detector never reported, which is the one thing a picture
    of a tracker must not do.

    Each segment takes the colour of the flight its frames belong to, so a two-second
    trail that spans three flights comes out in three colours with the changes on the
    hits. Segments before the first hit have no flight and are skipped.

    The fade is real alpha, not a colour darkened toward black - a darkened line still
    reads as a line, and on a dark background it reads as a brighter one. cv2 cannot
    blend per segment, so the trail is built as a small colour image and a matching
    alpha, both the size of the trail's own bounding box, and composited in one blend.
    Two arrays rather than one mask because the colour now varies along the line.

    clear is (x, y, radius), a disc the trail is kept out of. The trail's newest end is
    the shuttle itself, so without it the line runs into the target ring and across the
    shuttle - the one thing in the picture the ring is there to leave visible. The disc
    is cut out of the alpha, so the line stops at the ring whatever angle it arrives at.
    """
    segments = []
    for i in range(start, index):
        first, second = track[i], track[i + 1]
        if min(first.confidence, second.confidence) < DEMO_MIN_SHUTTLE_CONFIDENCE:
            continue
        if colours[i + 1] is None:
            continue
        recency = (i + 1 - start) / max(index - start, 1)
        segments.append(((round(first.x), round(first.y)),
                         (round(second.x), round(second.y)),
                         TRAIL_MIN_ALPHA + (1.0 - TRAIL_MIN_ALPHA) * recency,
                         colours[i + 1]))
    if not segments:
        return

    height, width = image.shape[:2]
    margin = thickness + 2
    xs = [p[0] for a, b, _, _ in segments for p in (a, b)]
    ys = [p[1] for a, b, _, _ in segments for p in (a, b)]
    x0, y0 = max(0, min(xs) - margin), max(0, min(ys) - margin)
    x1, y1 = min(width, max(xs) + margin), min(height, max(ys) + margin)
    if x1 <= x0 or y1 <= y0:
        return

    # Oldest first, so where a rally crosses its own path the newer, brighter, thicker
    # segment is the one left showing.
    tint = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for a, b, weight, colour in segments:
        ends = ((a[0] - x0, a[1] - y0), (b[0] - x0, b[1] - y0))
        # Thin with age as well as fade, which is what keeps two seconds of line from
        # reading as a fence across the court.
        wide = max(1, round(thickness * weight))
        cv2.line(tint, *ends, colour, wide, cv2.LINE_AA)
        cv2.line(mask, *ends, round(weight * 255), wide, cv2.LINE_AA)
    if clear is not None:
        cx, cy, radius = clear
        cv2.circle(mask, (cx - x0, cy - y0), radius, 0, -1, cv2.LINE_AA)

    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    behind = image[y0:y1, x0:x1].astype(np.float32)
    image[y0:y1, x0:x1] = (behind * (1.0 - alpha)
                           + tint.astype(np.float32) * alpha).astype(np.uint8)


def _draw_target_cross(image, x: int, y: int, radius: int, colour: tuple,
                       unit: float) -> None:
    """A ring with four ticks outside it, on the shuttle.

    A plain filled circle says "something is here"; a target says "this is the thing
    being measured", which is what the shuttle is in this video. Nothing is drawn
    inside the ring. The shuttle is a few pixels across and the marker is there to
    point at it, not to cover it, so the ring and the ticks all sit clear of it.
    """
    thin = max(1, round(2 * unit))
    gap, tick = max(2, round(3 * unit)), max(3, round(6 * unit))
    cv2.circle(image, (x, y), radius, colour, thin, cv2.LINE_AA)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        cv2.line(image, (x + dx * (radius + gap), y + dy * (radius + gap)),
                 (x + dx * (radius + gap + tick), y + dy * (radius + gap + tick)),
                 colour, thin, cv2.LINE_AA)


def draw_shuttle(image, track: list[ShuttlePeak], index: int,
                 trail: tuple[list[tuple | None], int] | None = None,
                 landing: bool = False) -> None:
    """The shuttle where the detector has it, on the path that brought it there.

    trail is (a flight colour per frame, how many frames back to reach), or None to
    draw the marker alone.

    landing draws a larger target in LANDING_COLOUR instead of the usual one, and is for
    the single frame the rally ended on. The frames after it are not the landing and get
    the ordinary marker, wherever the detector has the shuttle by then.

    Nothing is drawn at all below DEMO_MIN_SHUTTLE_CONFIDENCE. No confidence printed
    beside it either - that number is what the panel's first row is for. Where the
    marker is drawn, the trail stops at its ring, so nothing covers the shuttle.
    """
    unit = _unit(image.shape[1])
    peak = track[index]
    shown = peak.confidence >= DEMO_MIN_SHUTTLE_CONFIDENCE
    centre = (round(peak.x), round(peak.y))
    radius = round((_LANDING_RADIUS if landing else _SHUTTLE_RADIUS) * unit)

    if trail is not None:
        colours, window = trail
        _draw_fading_line(image, track, max(0, index - window), index, colours,
                          max(1, round(_TRAIL_THICKNESS * unit)),
                          clear=(*centre, radius) if shown else None)

    if not shown:
        return
    colour = LANDING_COLOUR if landing else SHUTTLE_COLOUR
    _draw_target_cross(image, *centre, radius, colour, unit)


def draw_verdict(image, call: Call | None, outcome: Outcome | None,
                 reason: str = "the shuttle was not tracked at the landing") -> None:
    """Who won, in the top-right corner, with what the shuttle did underneath it.

    Its own wording rather than outcome_prediction.draw_winner_banner's, which reads
    "OUT by 0.16m = 0.9 grid steps" - exactly right in a diagnostic, where the grid
    step is the measurement's own resolution and the reader is checking the call
    against it, and meaningless to somebody being shown the system for the first time.

    call and outcome are None when there is no answer, and reason says why: the
    detector lost the shuttle at the landing, or a stage the call depends on - the
    court, the hits - produced nothing. That is drawn too, in grey and saying so: a
    demo that quietly ends with no answer looks like a bug, and one that says it has
    no answer and why looks like a system that knows when it does not.

    There is a second way to have no answer, and it wears the same grey. The call can
    be made and the rally still not awarded: the shuttle landed out, and an out call is
    decided by who hit it there, so a last hit that was not attributed to either player
    leaves nothing to decide it with. The call itself is still shown, because it was
    measured and is worth seeing - only the winner is missing.
    """
    top, scale, thickness, right = _banner_style(image)
    awarded = outcome is not None and outcome.winner is not None
    if outcome is None:
        head, note, colour = "NO CALL", reason, GREY
    elif not awarded:
        head = "NO WINNER"
        note = (f"shuttle landed {'IN' if call.inside else 'OUT'}, but the last hit "
                f"was not attributed to either player")
        colour = GREY
    else:
        head = f"{outcome.winner.upper()} WINS!"
        note = f"shuttle landed {'IN' if call.inside else 'OUT'}"
        if call.marginal:
            note += " - too close to call"
        colour = _PLAYER_COLOUR[outcome.winner]

    baseline_y, text_height = draw_top_banner(image, head, colour, top, scale,
                                              thickness, right_px=right)
    draw_top_banner(image, note, ORANGE if awarded else GREY,
                    baseline_y + text_height // 2, scale * _NOTE_SCALE,
                    max(1, thickness // 2), right_px=right)


def demo_frame(frame, track: list[ShuttlePeak], shuttle_index: int,
               court: Court | None = None, players: PlayerPoses | None = None,
               banner: tuple[str, tuple] | None = None, landing: bool = False,
               verdict: tuple | None = None,
               trail: tuple[list[tuple | None], int] | None = None):
    """One frame of the demo video, built up in the order things sit in depth.

    Court underneath because it is scenery, players over it, the shuttle over them
    because it is the smallest thing here, then the banner on top so it is never
    hidden behind a player.

    shuttle_index is which frame's shuttle position to draw: always this frame's own,
    after the landing as much as before it. The detector carries on answering once the
    shuttle is down - on the reference clip it spends the last thirty frames on the near
    player's head at confidence 0.7 - and showing that is the point. This used to be held
    at the landing so the marker would sit still under the verdict, which reads well only
    when the landing is right. A held marker cannot be told from a marker on a shuttle
    that really stayed there, so a landing found in the wrong place looked exactly like
    one found in the right place, and the video that would have shown the mistake was the
    one thing that could not.

    landing is true on the one frame the rally ended on and false everywhere else - a cue
    for that moment, like the banner above it, not a state the picture stays in.

    banner is the line across the top for this frame and verdict is the
    (call, outcome, reason) held to the end - see draw_verdict; where both apply the verdict
    wins, because it is the answer and the banner is an event on the way to it. Each
    is optional because a clip missing a stage still gets a video.

    The diagnostic panel is not drawn here. It is a layer the runner adds afterwards
    with diagnostics.draw_diagnostic_panel, so switching it off is not something this
    function has to know about.
    """
    image = frame.copy()
    if court is not None:
        draw_court_lines(image, court, COURT_COLOUR, COURT_THICKNESS)
    if players is not None:
        draw_players_plain(image, players, PLAYER_NEAR_COLOUR, PLAYER_FAR_COLOUR,
                           JOINT_COLOUR)
    draw_shuttle(image, track, shuttle_index, trail, landing)
    if verdict is not None:
        draw_verdict(image, *verdict)
    elif banner is not None:
        top, scale, thickness, right = _banner_style(image)
        draw_top_banner(image, banner[0], banner[1], top, scale, thickness,
                        right_px=right)
    return image

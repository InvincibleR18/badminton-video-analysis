"""The panel in the corner of the demo video: everything the play was cleared of.

The demo draws the play clean - court, players, shuttle, one banner - and every number
that used to sit on top of it comes here instead, in a translucent box in the
top-right. Nothing is thrown away, it is moved, and one constant in run_pipeline.py takes
the box away entirely.

The rows, top to bottom. First what was marked by hand:

    label       what was marked at this frame - serve, hit, net or landing, and the
                player. Only when the clip has a label file.

Then four rows, one per thing the clean view stopped showing, each labelled with the
model or rule that produced it:

    shuttle     TrackNetV3's confidence in this frame. This row is why the marker
                disappears: the demo hides the shuttle below 0.1 and the number
                saying so is here.
    motion      our own rule - how far the shuttle's direction turned, how much its
                speed changed and whether it fell and then rose, with which gate
                stopped the frame on the line underneath. Every frame, not only the
                ones that became hits; that is what measure_motion_change exists for.
    model       kwyoke's GRU, per frame, unprompted. Beside the rows above it, this is
                the whole "two independent signals" argument in three lines.
    poses       HRNet's mean joint score per player, and whether the pose is a real
                measurement or the last one carried forward.

Last, the two hit detectors, so a claim in evaluate/evaluate_hits.py can be checked by eye
against the label at the frame it is about:

    motion hit  a hit our motion rule reports, with the player the model attributes it
                to, or the landing - its last hit.
    model hit   a hit the model claims on its own: a run of frames above its threshold,
                reported at the run's first frame.

The label and both hit rows show what happened and at which frame, for
HIT_ROW_HOLD_FRAMES frames from that frame, in yellow on the frame itself. These are
exactly the frames the evaluation scores.

Takes data and an image, returns nothing and draws in place; writing files is the
runner's job (GUIDELINES 1).
"""

from __future__ import annotations

import cv2
import numpy as np

from hit_attribution import FAR_HIT, NEAR_HIT, NO_HIT, HitAttribution
from hit_detection import Event, MotionMeasurement, WHITE, YELLOW
from player_pose import PlayerPoses
from shuttle_detection import ShuttlePeak

from .drawing import DEMO_MIN_SHUTTLE_CONFIDENCE

# How big the text is, and therefore how wide the box is.
#
# This way round on purpose. The first version fixed the box at 40% of the frame and
# sized the font to make the widest possible row fill it - which meant every row
# shorter than that one left the difference as empty box, and the widest row is much
# longer than the rest, so the box ran 165 pixels further into the court than anything
# in it needed. Now the font comes from the frame, the box comes from the text, and
# the only space to the right of a row is the padding.
#
# The widest row still has to be stated rather than measured from the rows in hand: a
# box that resizes itself to its contents twitches every frame, and it has to be the
# widest the panel can EVER hold, not the widest seen so far, or the first untracked
# frame of a clip overflows it.
#
# What is in that widest row therefore decides the box's width, which is why the gate
# name and the hit's checks moved down to the motion row's second line - that line was
# reserved and blank except at hits, and putting them there took 240 units off the
# longest row for nothing.
PANEL_FONT_SCALE = 0.62
_LABEL_COLUMN_TEXT = "motion hit  "
_WIDEST_VALUES = (
    "conf 0.99   not drawn",
    "turn 180  speed 100%  rise yes",
    "HIT direction+speed+rise",
    "near 0.01  far 0.91  nohit 0.08",
    "near 0.83 carried  far 0.90 carried",
)

# How many frames a label or hit stays in its row, counting the frame it is about. Few,
# so a row has cleared well before the next hit, and what is showing is always the hit
# just passed rather than one from earlier in the flight.
HIT_ROW_HOLD_FRAMES = 4

# How much of the play shows through the box. Enough to read the text over, little
# enough that a player standing in that corner is still visible under it.
PANEL_OPACITY = 0.68

# How far down the frame the box starts - see draw_diagnostic_panel for the measured
# reason it is not flush into the corner.
PANEL_TOP_FRACTION = 0.15

PANEL_BACKGROUND = (28, 28, 28)
PANEL_BORDER = (90, 90, 90)
LABEL_COLOUR = (170, 170, 170)
GREY = (150, 150, 150)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def motion_by_frame(measurements: list[MotionMeasurement]) -> dict[int, MotionMeasurement]:
    """The motion measurements keyed by the frame each is about."""
    return {m.frame: m for m in measurements}


def model_by_frame(probs: np.ndarray, claim_frames: np.ndarray) -> dict[int, np.ndarray]:
    """The classifier's three probabilities keyed by the frame the window is about.

    Windows are 14 frames long and a window's answer is about its last one, so the
    first thirteen frames of a clip have no answer at all and are absent here rather
    than present as zeros - which would read as a confident "no hit".
    """
    return {int(frame): probs[i] for i, frame in enumerate(claim_frames)}


def hit_timelines(marks: list[dict] | None, events: list[Event],
                  verdicts: list[HitAttribution] | None, landing: Event | None,
                  model_hits: list[HitAttribution] | None) -> dict[str, list | None]:
    """What the label, the motion rule and the model each say, as (frame, text) in
    frame order, keyed by the row that shows it.

    None means there is nothing to compare against - no label file, or no model output
    because the clip had no poses - which the row says, rather than looking like a
    clip where nothing was found.

    The motion rule's player is the model's verdict at that frame, the same one the
    evaluation scores. verdicts are in the same order as events.
    """
    label = None if marks is None else [
        (m["frame"], f"{m['kind']} {m['player']}" if "player" in m else m["kind"])
        for m in sorted(marks, key=lambda m: m["frame"])
    ]
    motion = []
    for i, event in enumerate(events):
        if landing is not None and event == landing:
            motion.append((event.frame, "landing"))
        else:
            motion.append((event.frame,
                           "hit" if verdicts is None else f"hit {verdicts[i].label}"))
    model = None if model_hits is None else [(h.frame, f"hit {h.label}")
                                             for h in model_hits]
    return {"label": label, "motion hit": motion, "model hit": model}


def _hit_row(name: str, timeline: list | None, index: int) -> tuple[str, str, tuple]:
    """One of the comparison rows at this frame: the latest entry no older than
    HIT_ROW_HOLD_FRAMES, with its frame number."""
    if timeline is None:
        return name, "no label file" if name == "label" else "not available", GREY
    shown = [(frame, text) for frame, text in timeline
             if frame <= index < frame + HIT_ROW_HOLD_FRAMES]
    if not shown:
        return name, "-", GREY
    frame, text = shown[-1]
    return name, f"{text}  @{frame}", YELLOW if frame == index else WHITE


def _shuttle_row(peak: ShuttlePeak) -> tuple[str, str, tuple]:
    text = f"conf {peak.confidence:.2f}"
    if peak.confidence < DEMO_MIN_SHUTTLE_CONFIDENCE:
        return "shuttle", text + "   not drawn", GREY
    return "shuttle", text, WHITE


def _motion_rows(motion: MotionMeasurement | None,
                 is_event: bool) -> list[tuple[str, str, tuple]]:
    """The motion rule's numbers, then the verdict line under them.

    Always two rows, the second of them blank except at a hit. A box that grows a line
    whenever something happens moves its own bottom edge, and the corner of the picture
    pulling the eye at the moment of impact is the opposite of what this panel is for -
    the play is where to look then.
    """
    blank = ("", "", GREY)
    if motion is None:
        # Within one measuring window of either end of the clip there is no before or
        # after to compare, so the rule has nothing to say here.
        return [("motion", "no window here", GREY), blank]

    turn = "-" if np.isnan(motion.turn_degrees) else f"{motion.turn_degrees:.0f}"
    speed = "-" if np.isnan(motion.speed_change) else f"{motion.speed_change:.0%}"
    rise = "yes" if motion.rose_after_falling else "no"
    text = f"turn {turn}  speed {speed}  rise {rise}"
    # The tag goes on the second line rather than after the numbers. It is the longest
    # thing this row can say and the row is the widest in the panel, so putting it here
    # is what lets the box be as narrow as it now is.
    if motion.stopped_by:
        # Which gate rejected the frame, so a large turn that produced no hit says why.
        return [("motion", text, GREY), ("", f"[{motion.stopped_by}]", GREY)]
    if is_event:
        return [("motion", text, YELLOW), ("", f"HIT {motion.caught_by}", YELLOW)]
    if motion.caught_by:
        # It passed every gate and tripped a check, and still is not a hit: a stronger
        # frame within the refractory took the burst. Worth showing, because otherwise
        # the frames either side of a hit look identical to quiet ones.
        return [("motion", text, GREY), ("", "[suppressed]", GREY)]
    return [("motion", text, WHITE), blank]


def _model_row(probs: np.ndarray | None) -> tuple[str, str, tuple]:
    if probs is None:
        return "model", "no window yet", GREY
    text = (f"near {probs[NEAR_HIT]:.2f}  far {probs[FAR_HIT]:.2f}  "
            f"nohit {probs[NO_HIT]:.2f}")
    said_hit = probs[NEAR_HIT] + probs[FAR_HIT] > probs[NO_HIT]
    return "model", text, YELLOW if said_hit else WHITE


def _poses_row(players: PlayerPoses | None) -> tuple[str, str, tuple]:
    if players is None:
        return "poses", "not detected", GREY
    parts = []
    for person, carried, name in ((players.near, players.near_carried, "near"),
                                  (players.far, players.far_carried, "far")):
        if person is None:
            parts.append(f"{name} -")
        else:
            parts.append(f"{name} {person.mean_joint_score:.2f}"
                         + (" carried" if carried else ""))
    return "poses", "  ".join(parts), WHITE


def diagnostic_rows(index: int, track: list[ShuttlePeak],
                    players: PlayerPoses | None,
                    motion: dict[int, MotionMeasurement],
                    model: dict[int, np.ndarray],
                    event_frames: set[int],
                    hits: dict[str, list | None]) -> list[tuple[str, str, tuple]]:
    """The panel's contents for one frame: (label, value, colour) per line.

    hits comes from hit_timelines.

    A row is always present even when its stage has nothing to say at this frame - it
    carries a phrase saying so, or is blank - so the box holds one size for the whole
    video. A box that resizes draws the eye to the corner exactly when the play is
    what matters.
    """
    rows = [_hit_row("label", hits["label"], index)]
    rows.append(_shuttle_row(track[index]))
    rows += _motion_rows(motion.get(index), index in event_frames)
    rows.append(_model_row(model.get(index)))
    rows.append(_poses_row(players))
    rows.append(_hit_row("motion hit", hits["motion hit"], index))
    rows.append(_hit_row("model hit", hits["model hit"], index))
    return rows


# Padding and line spacing, in the same units as a text width measured at font scale
# 1.0, so that the box's proportions hold at any size.
_PADDING_AT_SCALE_1 = 16
_LINE_AT_SCALE_1 = 34

# The width PANEL_FONT_SCALE is the right size at. Everything scales from it, so the
# panel comes out the same size relative to the picture on any footage.
_REFERENCE_WIDTH = 1280


def _text_width(text: str, scale: float = 1.0) -> int:
    return cv2.getTextSize(text, _FONT, scale, 1)[0][0]


def _layout(width: int) -> tuple[float, int, int, int, int]:
    """How big the panel is on a frame this wide: scale, box width, padding, line,
    label column - all in pixels except the scale.

    The font is a fixed size relative to the frame, and the box is then exactly wide
    enough for the widest row the panel can ever hold, plus its padding. Nothing can
    overflow, nothing is a pixel number chosen by looking at one video, and no row
    leaves empty box to its right.
    """
    scale = PANEL_FONT_SCALE * width / _REFERENCE_WIDTH
    pad = round(_PADDING_AT_SCALE_1 * scale)
    label_column = round(_text_width(_LABEL_COLUMN_TEXT) * scale)
    widest = max(_text_width(v, scale) for v in _WIDEST_VALUES)
    # Summed from the rounded parts, not rounded from the sum: rounding each of the
    # three separately can add up to more than the whole, which at 1280 wide put the
    # longest row three pixels past the edge of a box that was meant to hold it.
    return (scale, 2 * pad + label_column + widest, pad,
            round(_LINE_AT_SCALE_1 * scale), label_column)


def panel_right_edge(width: int) -> int:
    """The x the panel's box ends at, so anything else in that corner lines up with it.

    The banner above the panel is the only caller. It asks rather than using a margin
    of its own because two numbers meant to be the same edge drift apart the first
    time one of them is tuned: the panel's margin is its padding, which is derived
    from the font scale, which is derived from the frame width - so writing "a small
    margin from the right" in the other file would line up at 1280 wide and nowhere
    else.

    Returned even when the panel is not drawn. The banner still wants this edge with
    SHOW_DIAGNOSTICS off, because the reason it is in the corner is the play in the
    middle of the frame, not the box underneath it.
    """
    _, _, pad, _, _ = _layout(width)
    return width - pad


def draw_diagnostic_panel(image, rows: list[tuple[str, str, tuple]],
                          frame: int | None = None) -> None:
    """The rows in a translucent box in the top-right corner. Drawn in place.

    frame is the video frame number, drawn at the right of the title row. It is here
    for labelling hits by hand, and it counts from 0 like every other frame number the
    pipeline writes - hits.csv, attribution.csv, track.csv - so
    a number read off this video can be looked up in those files as it is. It lives in
    the panel rather than on the picture so that SHOW_DIAGNOSTICS takes it away with
    everything else that is working rather than demo.

    Top-right, but below a band reserved for the banner rather than flush into the
    corner. The banner is now in this same corner, right-aligned to this box's edge
    and sitting directly above it, so the band is no longer a precaution about two
    things meeting - it is where the banner lives. PANEL_TOP_FRACTION clears the
    banner's cap and the verdict's subtitle underneath it, and the box is placed from
    that line rather than from the bottom edge, so it holds one position for the whole
    video instead of moving when the subtitle appears.

    Which also puts it clear of the court entirely, over the advertising boards on
    footage shot from behind a baseline. The bottom-right corner, where this used to
    be, is where the near player stands.

    Translucent rather than solid, so anything that does pass behind it is still
    visible through it.
    """
    width = image.shape[1]
    scale, box_width, pad, line, label_column = _layout(width)
    thickness = max(1, round(width / 1280))

    lines = 1 + len(rows)                            # title, then the rows
    box_height = 2 * pad + lines * line
    x1 = width - box_width - pad
    y1 = round(image.shape[0] * PANEL_TOP_FRACTION)
    x2, y2 = width - pad, y1 + box_height

    # Blended rather than filled, so the box dims the play behind it instead of
    # replacing it.
    behind = image[y1:y2, x1:x2]
    box = np.full(behind.shape, PANEL_BACKGROUND, dtype=np.uint8)
    image[y1:y2, x1:x2] = cv2.addWeighted(box, PANEL_OPACITY, behind,
                                          1 - PANEL_OPACITY, 0)
    cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), PANEL_BORDER, 1)

    y = y1 + pad + line - line // 4
    cv2.putText(image, "DIAGNOSTICS", (x1 + pad, y), _FONT, scale * 0.85,
                LABEL_COLOUR, thickness, cv2.LINE_AA)
    if frame is not None:
        # Right-aligned and in white rather than the title's grey, because when
        # labelling it is the one thing in the box being read on every frame.
        text = f"frame {frame}"
        text_width = cv2.getTextSize(text, _FONT, scale * 0.85, thickness)[0][0]
        cv2.putText(image, text, (x2 - pad - text_width, y), _FONT, scale * 0.85,
                    WHITE, thickness, cv2.LINE_AA)
    for label, value, colour in rows:
        y += line
        if not value:
            continue
        if label:
            cv2.putText(image, label, (x1 + pad, y), _FONT, scale, LABEL_COLOUR,
                        thickness, cv2.LINE_AA)
        cv2.putText(image, value, (x1 + pad + label_column, y), _FONT, scale, colour,
                    thickness, cv2.LINE_AA)

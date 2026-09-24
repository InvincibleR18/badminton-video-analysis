"""Label a rally by hand, so the pipeline's answers can be checked against it.

    venv/bin/python -m annotate.label_rally dataset/TrackNetV2_dataset/Professional/match1/video/1_01_00.mp4

A window plays the clip. Each marking key marks the frame on screen at that moment:

    space        play / pause
    left, right  one frame back / forward
    a, d         ten frames back / forward
    n            the near player hit the shuttle on this frame
    f            the far player hit the shuttle on this frame
    t            the shot that ends the rally hit the net on this frame
    l            the shuttle landed on this frame
    x            remove the mark on this frame
    q            finish

The slider under the video jumps anywhere in the clip. The window has to be in front
for the keys to reach it.

WHICH FRAME TO MARK.

    hit      the frame the racket touches the shuttle
    net      the first frame the shuttle hits the net, on the shot that does not get
             over. A shot that brushes the net and still goes over is not marked.
    landing  the first frame the shuttle touches the floor. After a net hit, mark this
             too if the shuttle drops to the floor; if it stays in the net, t alone.

Pause before marking rather than pressing the key as the hit goes past. People react
about 0.2 seconds late, which at 25-30 frames a second is 5-6 frames, so a mark made
during playback lands several frames after the moment it is meant for.

The first hit marked is saved as the serve - the serve is the rally's first racket
hit, so it needs no key of its own. A rally ends once, so it has at most one net hit
and one landing: pressing t or l on a new frame moves that mark there rather than
adding a second one.

FINISHING. q does not close the window straight away. The strip above the video asks
two questions, one key each:

    How did the rally end?   c correct   f fault
    Who won?                 n near     f far

Correct means the last shot came down inside the opponent's court; fault means it went
out or into the net. On a clip labelled before, Enter keeps the previous answer.

Then the labels are checked for things that cannot all be true - most likely a wrong
key. If there are none the window closes. If there are, they are listed in the strip:
q closes anyway, any other key goes back to marking to fix them, and the next q asks
the questions again with Enter keeping the answers just given.

WHERE IT SAVES. Beside the clip, under the clip's own name: rally_01.mp4 is labelled
into rally_01.labels.json in the same folder - see rally_labels_path. One file per
clip, and no folder has to exist first, so a clip is labellable wherever it was put.
The file is rewritten after every change and every answer, so closing the window early
loses nothing.

WHY FRAMES ARE COUNTED THIS WAY. The pipeline numbers frames by reading the video from
its first frame and counting, and a label can only be checked against it if frame 296
here is the same picture as frame 296 there. So this reads the clip with the same
function, start to finish, and never jumps to a time: jumping by time can land on a
neighbouring frame without saying so.

No stage of the pipeline reads these files, so no answer it gives can depend on them.
They are read by evaluate/evaluate_hits.py, which scores the pipeline against them, and drawn in
the demo video's diagnostic panel beside what the pipeline found.
"""

from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np

from hit_detection import ORANGE, YELLOW
from player_pose.drawing import FAR_COLOUR, NEAR_COLOUR
from utils import read_all_frames, rally_labels_path, read_rally_labels, write_rally_labels

WINDOW = "label rally"
SLIDER = "frame"

# The numbers OpenCV reports for the arrow keys. Letters have one number everywhere;
# arrow keys do not, each operating system uses its own, so macOS, Linux and Windows
# are all listed. Only waitKeyEx reports these in full - waitKey keeps the last 8 bits,
# which turns the macOS left arrow into 2.
LEFT_ARROW = {63234, 65361, 2424832}     # macOS, Linux, Windows
RIGHT_ARROW = {63235, 65363, 2555904}

# Return is 13 on macOS and Windows, and can arrive as 10 on Linux.
# Assumption: the macOS value is the standard one; not yet confirmed by a real press.
ENTER = {13, 10}

# What each marking key records on the frame on screen.
MARK_KEYS = {"n": "near", "f": "far", "t": "net", "l": "landing"}

# Jumping further than the arrow keys' one frame, as cut_rallies does with the same
# two letters. Ten is the useful size here: a hit is found by stepping until the
# shuttle changes direction, and a rally is a few hundred frames, so this crosses the
# gap between hits in a few presses without passing one. cut_rallies also has z and c
# for a hundred, which are not copied over: a clip is short enough not to need them,
# and c already answers the question this window asks at the end.
STEP_KEYS = {"a": -10, "d": 10}   # in frames

# The keys that answer each finishing question. f means fault in the first and far in
# the second: only one question is on screen at a time, and n and f already mean near
# and far while marking.
ANSWER_KEYS = {
    "result": {"c": "correct", "f": "fault"},
    "winner": {"n": "near", "f": "far"},
}
QUESTIONS = {
    "result": "How did the rally end?   c correct   f fault",
    "winner": "Who won?   n near   f far",
}

# A rally ends once: these can be on one frame each, and marking one again moves it.
ONE_PER_RALLY = {"net", "landing"}

# The review video's colours, so a mark here reads the same as the thing it is
# checked against there.
MARK_COLOUR = {"near": NEAR_COLOUR, "far": FAR_COLOUR, "net": YELLOW, "landing": ORANGE}
WHITE = (255, 255, 255)
GREY = (160, 160, 160)
RED = (80, 80, 255)
PANEL = (30, 30, 30)

KEYS_REMINDER = ("space play/pause   left/right 1 frame   a/d 10 frames   "
                 "n near hit   f far hit   t net hit   l landing   x remove   "
                 "q finish")

# Text size as a fraction of the frame's width, so the panel reads the same on a clip
# of any size. At 1280 wide this is a font scale of 0.8.
TEXT_SCALE_PER_WIDTH = 0.8 / 1280
FONT = cv2.FONT_HERSHEY_SIMPLEX

# How much smaller the key reminder is: it is read once, and at full size it is wider
# than the frame.
SMALL = 0.75

# Rows of marks the panel always has room for. Fixed so the window does not change
# size every time a row fills up; a longer rally grows it past this.
MIN_MARK_ROWS = 2

# How long a paused window waits for a key before redrawing, in milliseconds. Short
# enough that dragging the slider looks immediate.
PAUSED_WAIT_MS = 30


def marks_to_file(marks: dict[int, str]) -> list[dict]:
    """The marks as saved: in frame order, the earliest racket hit named the serve."""
    racket = [frame for frame, mark in marks.items() if mark in ("near", "far")]
    serve = min(racket, default=None)
    entries = []
    for frame in sorted(marks):
        mark = marks[frame]
        if mark in ("near", "far"):
            entries.append({"frame": frame, "kind": "serve" if frame == serve else "hit",
                            "player": mark})
        else:
            entries.append({"frame": frame, "kind": mark})
    return entries


def marks_from_file(entries: list[dict]) -> dict[int, str]:
    """Back to one mark per frame: near, far, net or landing."""
    return {entry["frame"]: entry.get("player", entry["kind"]) for entry in entries}


def describe(entry: dict) -> str:
    """One mark in words: 'serve 59 far', 'net 402'."""
    words = [entry["kind"], str(entry["frame"])]
    if "player" in entry:
        words.append(entry["player"])
    return " ".join(words)


def label_warnings(entries: list[dict], result: str | None, winner: str | None) -> list[str]:
    """Things in a finished label that cannot all be true, most likely a wrong key.

    Shown, not enforced: a rally can genuinely break a rule (a double hit is two hits
    by one player), and refusing to save would lose the labelling.
    """
    warnings = []
    hits = [e for e in entries if "player" in e]
    for before, after in zip(hits, hits[1:]):
        if before["player"] == after["player"]:
            warnings.append(
                f"hits at {before['frame']} and {after['frame']} are both "
                f"{before['player']} - in singles one player cannot hit twice in a row")

    endings = [e for e in entries if e["kind"] in ONE_PER_RALLY]
    if not endings:
        warnings.append("neither a landing nor a net hit is marked")
    else:
        end = min(e["frame"] for e in endings)
        for e in hits:
            if e["frame"] > end:
                warnings.append(f"{describe(e)} comes after the rally ended at {end}")
        net = [e["frame"] for e in endings if e["kind"] == "net"]
        landing = [e["frame"] for e in endings if e["kind"] == "landing"]
        if net and landing and landing[0] < net[0]:
            warnings.append(f"the landing at {landing[0]} comes before the net hit at "
                            f"{net[0]}")

    if hits and result and winner:
        last = hits[-1]["player"]
        other = "far" if last == "near" else "near"
        expected = last if result == "correct" else other
        if winner != expected:
            warnings.append(
                f"the last hit is {last} and the rally is marked {result}, which means "
                f"{expected} won, but the winner is marked {winner}")
    return warnings


def step_message(step: str, labels: dict, warnings: list[str]) -> list[tuple]:
    """What the strip says under the frame number at each step, as (text, colour,
    size) lines: the keys while marking, then a question, then any warnings."""
    if step == "marking":
        return [(KEYS_REMINDER, GREY, SMALL)]
    if step in QUESTIONS:
        previous = labels[step]
        keep = f"   Enter keeps {previous}" if previous else ""
        return [(QUESTIONS[step] + keep, WHITE, 1.0)]
    return ([(warning, RED, 1.0) for warning in warnings]
            + [("q close anyway   any other key: back to marking", GREY, SMALL)])


def _wrap(text: str, scale: float, thickness: int, width: int) -> list[str]:
    """Split text into lines no wider than width, breaking between words.

    Text that already fits comes back untouched: rebuilding it word by word would
    collapse the wide gaps that separate the options in a question.
    """
    if cv2.getTextSize(text, FONT, scale, thickness)[0][0] <= width:
        return [text]
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and cv2.getTextSize(candidate, FONT, scale, thickness)[0][0] > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return lines + [line] if line else lines


def compose_view(image: np.ndarray, shown: int, last: int, marks: dict[int, str],
                 labels: dict, playing: bool, message: list[tuple]) -> np.ndarray:
    """The frame with a strip above it: frame number, the message for this step (keys,
    a question or warnings), and every mark so far.

    The strip sits above the picture rather than over it, so no mark ever hides the
    shuttle it is about. The mark on the frame on screen is boxed - it is the one x
    would remove.
    """
    width = image.shape[1]
    scale = TEXT_SCALE_PER_WIDTH * width
    thickness = max(1, round(2 * scale))
    line_height = round(42 * scale)
    margin = round(16 * scale)
    gap = round(28 * scale)

    entries = marks_to_file(marks)
    on_screen = next((e for e in entries if e["frame"] == shown), None)

    # Each row is (size, pieces), and each piece (text, colour, boxed).
    status = [(f"frame {shown} / {last}", WHITE, False),
              ("playing" if playing else "paused", GREY, False)]
    if on_screen:
        status.append((f"this frame: {describe(on_screen)}",
                       MARK_COLOUR[marks[shown]], False))
    if labels["result"] and labels["winner"]:
        status.append((f"{labels['result']}, {labels['winner']} won", WHITE, False))
    rows = [(1.0, status)]
    for text, colour, size in message:
        for line in _wrap(text, scale * size, thickness, width - 2 * margin):
            rows.append((size, [(line, colour, False)]))

    # Lay the marks out left to right, starting a new row when the next one would run
    # off the right edge.
    mark_rows, row, x = [], [], margin
    for entry in entries:
        text = describe(entry)
        text_width = cv2.getTextSize(text, FONT, scale, thickness)[0][0]
        if row and x + text_width > width - margin:
            mark_rows.append(row)
            row, x = [], margin
        row.append((text, MARK_COLOUR[marks[entry["frame"]]], entry["frame"] == shown))
        x += text_width + gap
    if row:
        mark_rows.append(row)
    mark_rows += [[]] * (MIN_MARK_ROWS - len(mark_rows))
    rows += [(1.0, pieces) for pieces in mark_rows]

    panel = np.full((len(rows) * line_height + margin, width, 3), PANEL, dtype=np.uint8)
    for index, (size, pieces) in enumerate(rows):
        baseline = margin + (index + 1) * line_height - round(12 * scale)
        x = margin
        for text, colour, boxed in pieces:
            (text_width, text_height), _ = cv2.getTextSize(text, FONT, scale * size,
                                                           thickness)
            cv2.putText(panel, text, (x, baseline), FONT, scale * size, colour,
                        thickness, cv2.LINE_AA)
            if boxed:
                pad = round(6 * scale)
                cv2.rectangle(panel, (x - pad, baseline - text_height - pad),
                              (x + text_width + pad, baseline + pad), WHITE, thickness)
            x += text_width + gap
    return np.vstack([panel, image])


def window_closed() -> bool:
    """Whether the window has gone - closed with its red button rather than q.

    On macOS asking about a window that no longer exists raises instead of answering,
    so both count as closed.
    """
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def label_in_window(frames: list[np.ndarray], fps: float, marks: dict[int, str],
                    labels: dict, save) -> None:
    """Play the clip and turn key presses into marks, then ask how the rally ended and
    who won, all in the window, until the labels are finished or the window is closed.

    Edits marks and labels in place and calls save after every change. The window goes
    through steps: marking, then the result and winner questions, then warnings if
    there are any, from which any key but q goes back to marking.
    """
    last = len(frames) - 1
    state = {"frame": 0, "playing": False}
    step = "marking"
    warnings: list[str] = []

    def on_slider(position):
        state["frame"] = position

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.createTrackbar(SLIDER, WINDOW, 0, last, on_slider)

    while True:
        shown = state["frame"]
        started = time.monotonic()
        cv2.imshow(WINDOW, compose_view(frames[shown], shown, last, marks, labels,
                                        state["playing"],
                                        step_message(step, labels, warnings)))
        cv2.setTrackbarPos(SLIDER, WINDOW, shown)

        # While playing, wait out the rest of this frame's time so the clip plays at
        # its own speed; a key press ends the wait early.
        if state["playing"]:
            remaining = 1.0 / fps - (time.monotonic() - started)
            key = cv2.waitKeyEx(max(1, round(remaining * 1000)))
        else:
            key = cv2.waitKeyEx(PAUSED_WAIT_MS)

        if window_closed():
            break
        letter = chr(key).lower() if 0 <= key < 256 else None

        if step in ANSWER_KEYS:
            answers = ANSWER_KEYS[step]
            if letter in answers:
                labels[step] = answers[letter]
                save()
            elif not (key in ENTER and labels[step]):
                continue
            if step == "result":
                step = "winner"
                continue
            warnings = label_warnings(marks_to_file(marks), labels["result"],
                                      labels["winner"])
            if not warnings:
                break
            step = "warnings"
            continue

        if step == "warnings":
            if letter == "q":
                break
            if key != -1:
                step = "marking"
            continue

        # Marking.
        if letter == "q":
            if not marks:
                break
            state["playing"] = False
            step = "result"
            continue
        if letter == " ":
            # Play from the start again when already at the end, as a video player does.
            if not state["playing"] and shown == last:
                state["frame"] = 0
            state["playing"] = not state["playing"]
            continue
        if key in LEFT_ARROW or key in RIGHT_ARROW:
            state["playing"] = False
            move = -1 if key in LEFT_ARROW else 1
            state["frame"] = min(last, max(0, shown + move))
            continue
        if letter in STEP_KEYS:
            state["playing"] = False
            state["frame"] = min(last, max(0, shown + STEP_KEYS[letter]))
            continue

        if letter in MARK_KEYS:
            mark = MARK_KEYS[letter]
            if mark in ONE_PER_RALLY:
                for frame in [f for f, m in marks.items() if m == mark]:
                    del marks[frame]
            marks[shown] = mark
            save()
        elif letter == "x" and shown in marks:
            del marks[shown]
            save()

        # Move on only if the slider did not move the clip somewhere else meanwhile.
        if state["playing"] and state["frame"] == shown:
            if shown == last:
                state["playing"] = False
            else:
                state["frame"] = shown + 1

    cv2.destroyAllWindows()
    # macOS removes the window only once OpenCV next handles window events.
    for _ in range(5):
        cv2.waitKeyEx(10)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: venv/bin/python -m annotate.label_rally <path to the clip's .mp4>")
    video_path = sys.argv[1]
    path = rally_labels_path(video_path)

    print(f"reading {video_path}", flush=True)
    frames = read_all_frames(video_path)
    fps = cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FPS)
    if not frames or fps <= 0:
        raise ValueError(f"could not read frames and a frame rate from {video_path}")

    labels = {"frames": len(frames), "marks": [], "result": None, "winner": None}
    if os.path.exists(path):
        labels = read_rally_labels(path)
        # A different frame count means the labels were made on a different copy of
        # the clip, and every frame number in them could point at the wrong picture.
        if labels["frames"] != len(frames):
            raise ValueError(f"{path} was labelled on a clip of {labels['frames']} frames, "
                             f"but {video_path} has {len(frames)}")
        print(f"loaded {len(labels['marks'])} marks from {path}")
    marks = marks_from_file(labels["marks"])

    def save():
        labels["marks"] = marks_to_file(marks)
        write_rally_labels(path, labels)

    label_in_window(frames, fps, marks, labels, save)

    # A record in the terminal of what was saved; everything here was already shown
    # in the window.
    if not os.path.exists(path):
        print("no marks, nothing saved")
        return
    print(f"saved {path}")
    for entry in labels["marks"]:
        print(f"  {describe(entry)}")
    print(f"  result {labels['result']}, winner {labels['winner']}")
    for warning in label_warnings(labels["marks"], labels["result"], labels["winner"]):
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()

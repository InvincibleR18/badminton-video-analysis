"""Label a rally by hand, so the pipeline's answers can be checked against it.

    venv/bin/python label_rally.py dataset/TrackNetV2_dataset/Professional/match1/video/1_01_00.mp4

A window plays the clip. Each marking key marks the frame on screen at that moment:

    space        play / pause
    left, right  one frame back / forward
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

After q the terminal asks how the rally ended and who won. Correct means the last shot
came down inside the opponent's court; fault means it went out or into the net.

WHERE IT SAVES. In a labels folder beside the clip's video folder, one file per clip -
see rally_labels_path. The file is rewritten after every change, so closing the
window early loses nothing. Opening a clip that already has labels loads them for
correcting, and the questions offer the previous answers.

WHY FRAMES ARE COUNTED THIS WAY. The pipeline numbers frames by reading the video from
its first frame and counting, and a label can only be checked against it if frame 296
here is the same picture as frame 296 there. So this reads the clip with the same
function, start to finish, and never jumps to a time: jumping by time can land on a
neighbouring frame without saying so.

The pipeline never reads these files. Only the comparison against them does.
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
# Assumption: these are the published values; not yet confirmed by a real key press.
LEFT_ARROW = {63234, 65361, 2424832}     # macOS, Linux, Windows
RIGHT_ARROW = {63235, 65363, 2555904}

# What each marking key records on the frame on screen.
MARK_KEYS = {"n": "near", "f": "far", "t": "net", "l": "landing"}

# A rally ends once: these can be on one frame each, and marking one again moves it.
ONE_PER_RALLY = {"net", "landing"}

# The review video's colours, so a mark here reads the same as the thing it is
# checked against there.
MARK_COLOUR = {"near": NEAR_COLOUR, "far": FAR_COLOUR, "net": YELLOW, "landing": ORANGE}
WHITE = (255, 255, 255)
GREY = (160, 160, 160)
PANEL = (30, 30, 30)

# Text size as a fraction of the frame's width, so the panel reads the same on a clip
# of any size. At 1280 wide this is a font scale of 0.8.
TEXT_SCALE_PER_WIDTH = 0.8 / 1280
FONT = cv2.FONT_HERSHEY_SIMPLEX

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

    Printed, not enforced: a rally can genuinely break a rule (a double hit is two hits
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


def compose_view(image: np.ndarray, shown: int, last: int, marks: dict[int, str],
                 playing: bool) -> np.ndarray:
    """The frame with a panel above it: frame number, the keys, and every mark so far.

    The panel sits above the picture rather than over it, so no mark ever hides the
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

    status = [(f"frame {shown} / {last}", WHITE, False),
              ("playing" if playing else "paused", GREY, False)]
    if on_screen:
        status.append((f"this frame: {describe(on_screen)}",
                       MARK_COLOUR[marks[shown]], False))
    keys = [("space play/pause   left/right step   n near hit   f far hit   "
             "t net hit   l landing   x remove   q finish", GREY, False)]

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

    rows = [status, keys] + mark_rows
    panel = np.full((len(rows) * line_height + margin, width, 3), PANEL, dtype=np.uint8)
    for index, row in enumerate(rows):
        baseline = margin + (index + 1) * line_height - round(12 * scale)
        # The key reminder is smaller: it is read once, and at full size it is wider
        # than the frame.
        row_scale = scale * 0.75 if row is keys else scale
        x = margin
        for text, colour, boxed in row:
            (text_width, text_height), _ = cv2.getTextSize(text, FONT, row_scale, thickness)
            cv2.putText(panel, text, (x, baseline), FONT, row_scale, colour, thickness,
                        cv2.LINE_AA)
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


def mark_frames(frames: list[np.ndarray], fps: float, marks: dict[int, str],
                save) -> None:
    """Play the clip and turn key presses into marks until q or the window closes.

    Edits marks in place and calls save after every change.
    """
    last = len(frames) - 1
    state = {"frame": 0, "playing": False}

    def on_slider(position):
        state["frame"] = position

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.createTrackbar(SLIDER, WINDOW, 0, last, on_slider)

    while True:
        shown = state["frame"]
        started = time.monotonic()
        cv2.imshow(WINDOW, compose_view(frames[shown], shown, last, marks,
                                        state["playing"]))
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

        if letter == "q":
            break
        if letter == " ":
            # Play from the start again when already at the end, as a video player does.
            if not state["playing"] and shown == last:
                state["frame"] = 0
            state["playing"] = not state["playing"]
            continue
        if key in LEFT_ARROW or key in RIGHT_ARROW:
            state["playing"] = False
            step = -1 if key in LEFT_ARROW else 1
            state["frame"] = min(last, max(0, shown + step))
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


def ask(question: str, answers: dict[str, str], previous: str | None) -> str:
    """Ask in the terminal until one of the answers comes back. Enter keeps the
    previous answer when there is one."""
    keep = f" (Enter keeps {previous})" if previous else ""
    while True:
        reply = input(f"{question}{keep}: ").strip().lower()
        if not reply and previous:
            return previous
        if reply in answers:
            return answers[reply]
        print(f"  answer {' or '.join(dict.fromkeys(answers.values()))}")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: venv/bin/python label_rally.py <path to the clip's .mp4>")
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

    mark_frames(frames, fps, marks, save)

    if not marks:
        print("no marks" + (f"; {path} now holds none" if os.path.exists(path) else
                            ", nothing saved"))
        return

    labels["result"] = ask("Did the rally end correct or fault? [c/f]",
                           {"c": "correct", "correct": "correct",
                            "f": "fault", "fault": "fault"}, labels["result"])
    labels["winner"] = ask("Who won, near or far? [n/f]",
                           {"n": "near", "near": "near", "f": "far", "far": "far"},
                           labels["winner"])
    save()

    print(f"\nsaved {path}")
    for entry in labels["marks"]:
        print(f"  {describe(entry)}")
    print(f"  {labels['result']}, {labels['winner']} won")
    for warning in label_warnings(labels["marks"], labels["result"], labels["winner"]):
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()

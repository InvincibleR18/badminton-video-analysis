"""Cut a long match video into one video per rally, by hand, in a window.

    venv/bin/python -m annotate.cut_rallies <match video>

A phone records a whole session as one file. The pipeline answers one question -
who won this rally - so it wants one rally per file. This is the step in between.

    space        play / pause
    left, right  one frame back / forward
    a, d         ten frames back / forward
    z, c         a hundred frames back / forward
    s            the rally starts on this frame
    e            the rally ends on this frame
    x            remove the mark on this frame
    q            finish, and write the clips

The slider jumps anywhere in the match. The window has to be in front for the keys
to reach it.

WHAT TO MARK. Start a few frames before the serve and end a few frames after the
shuttle lands or the rally stops. A little slack at each end is free; a rally cut
tight enough to lose the serve or the landing costs the answer the pipeline exists
to give.

UNLIKE label_rally.py beside it, this does not load the video into memory. A match is far too
big for that: at 1080p and 60 frames a second, every minute of footage is 21 GB once
unpacked. Frames are read one at a time instead, which is why scrubbing with the
slider is slower than stepping through with the arrow keys.

THE CLIPS ARE RE-ENCODED rather than copied out. Copying can only cut where the
video already has a full frame stored, which on phone footage is every one to four
seconds, so the cut would land somewhere other than where you marked it. Re-encoding
cuts exactly on the marked frame. It is slower and needs ffmpeg installed.

WHERE THEY GO. Beside the match video, in a folder named after it, numbered in the
order they happen:

    holdings/session1.mp4  ->  holdings/session1_rallies/rally_01.mp4, rally_02.mp4, ...
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

WINDOW = "cut rallies"
SLIDER = "frame"

LEFT_ARROW = {63234, 65361, 2424832}     # macOS, Linux, Windows
RIGHT_ARROW = {63235, 65363, 2555904}

MARK_KEYS = {"s": "start", "e": "end"}
STEP_KEYS = {"a": -10, "d": 10, "z": -100, "c": 100}   # in frames

START_COLOUR = (120, 255, 120)
END_COLOUR = (120, 120, 255)
MARK_COLOUR = {"start": START_COLOUR, "end": END_COLOUR}
WHITE = (255, 255, 255)
GREY = (160, 160, 160)
PANEL = (30, 30, 30)

# Two lines - moving on one, marking on the other. All of it on one line runs off
# the side of the frame: the text is sized as a fraction of the width, so a longer
# line does not get more room by the video being bigger.
KEYS_REMINDER = (
    "space play/pause   left/right 1 frame   a/d 10 frames   z/c 100 frames",
    "s rally start   e rally end   x remove   q finish",
)

TEXT_SCALE_PER_WIDTH = 0.8 / 1280
FONT = cv2.FONT_HERSHEY_SIMPLEX
PAUSED_WAIT_MS = 30
RECENT_SHOWN = 3


def timestamp(frame: int, fps: float) -> str:
    """mm:ss.ss, because a frame number alone means nothing in an hour of footage."""
    seconds = frame / fps
    return f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"


def make_reader(capture):
    """A function returning the frame at an index, reading rather than holding.

    Seeking is the expensive part, so the common cases avoid it: asking for the frame
    already on screen returns it, and asking for the next one reads straight on, which
    is what playing the video does sixty times a second. Only a jump seeks.
    """
    state = {"at": -1, "frame": None}

    def frame_at(index: int):
        if index == state["at"] and state["frame"] is not None:
            return state["frame"]
        if index != state["at"] + 1:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            # Past the end, or a frame the file cannot give. Keep showing the last
            # good one rather than dying half way through an hour of marking.
            return state["frame"]
        state["at"], state["frame"] = index, frame
        return frame

    return frame_at


def pair_marks(marks: dict[int, str]) -> tuple[list[tuple[int, int]], list[str]]:
    """Marks in frame order turned into (start, end) pairs, and what did not pair.

    A start with no end, or an end with no start before it, is reported rather than
    guessed at: the guess would be a clip nobody asked for, cut somewhere arbitrary.
    """
    rallies: list[tuple[int, int]] = []
    problems: list[str] = []
    open_start = None

    for frame, kind in sorted(marks.items()):
        if kind == "start":
            if open_start is not None:
                problems.append(f"start at frame {open_start} never got an end")
            open_start = frame
        elif open_start is None:
            problems.append(f"end at frame {frame} has no start before it")
        else:
            rallies.append((open_start, frame))
            open_start = None

    if open_start is not None:
        problems.append(f"start at frame {open_start} never got an end")
    return rallies, problems


def compose_view(image: np.ndarray, shown: int, last: int, fps: float,
                 marks: dict[int, str], playing: bool) -> np.ndarray:
    """The frame with a strip above it: where you are, the keys, and the rallies so far.

    Above rather than over the picture, so nothing written here hides the court. Only
    the last few rallies are listed - a session has dozens and the useful ones to see
    are the one being marked and the one before it.
    """
    width = image.shape[1]
    scale = TEXT_SCALE_PER_WIDTH * width
    thickness = max(1, round(2 * scale))
    line_height = round(42 * scale)
    margin = round(16 * scale)
    gap = round(28 * scale)

    rallies, problems = pair_marks(marks)

    status = [(f"{timestamp(shown, fps)}   frame {shown} / {last}", WHITE),
              ("playing" if playing else "paused", GREY)]
    if shown in marks:
        status.append((f"this frame: rally {marks[shown]}", MARK_COLOUR[marks[shown]]))
    rows = [status] + [[(line, GREY)] for line in KEYS_REMINDER]

    counted = f"{len(rallies)} rall{'y' if len(rallies) == 1 else 'ies'} marked"
    rows.append([(counted, WHITE)]
                + [(f"({problem})", END_COLOUR) for problem in problems[:1]])

    for number, (start, end) in list(enumerate(rallies, 1))[-RECENT_SHOWN:]:
        rows.append([(f"rally {number:02d}", WHITE),
                     (f"{timestamp(start, fps)} -> {timestamp(end, fps)}", START_COLOUR),
                     (f"{(end - start + 1) / fps:.1f}s", GREY)])
    rows += [[]] * max(0, RECENT_SHOWN - len(rallies))

    panel = np.full((len(rows) * line_height + margin, width, 3), PANEL, dtype=np.uint8)
    for index, pieces in enumerate(rows):
        baseline = margin + (index + 1) * line_height - round(12 * scale)
        x = margin
        for text, colour in pieces:
            cv2.putText(panel, text, (x, baseline), FONT, scale, colour, thickness,
                        cv2.LINE_AA)
            x += cv2.getTextSize(text, FONT, scale, thickness)[0][0] + gap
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


def mark_in_window(frame_at, total: int, fps: float, marks: dict[int, str]) -> None:
    """Play the match and turn key presses into rally starts and ends.

    Edits marks in place. Returns when q is pressed or the window is closed; nothing
    is written until then.
    """
    last = total - 1
    state = {"frame": 0, "playing": False}

    def on_slider(position):
        state["frame"] = position

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.createTrackbar(SLIDER, WINDOW, 0, last, on_slider)

    while True:
        shown = state["frame"]
        started = time.monotonic()
        image = frame_at(shown)
        if image is None:
            break
        cv2.imshow(WINDOW, compose_view(image, shown, last, fps, marks,
                                        state["playing"]))
        cv2.setTrackbarPos(SLIDER, WINDOW, shown)

        # While playing, wait out the rest of this frame's time so the match plays at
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
            state["frame"] = min(last, max(0, shown + (-1 if key in LEFT_ARROW else 1)))
            continue
        if letter in STEP_KEYS:
            state["playing"] = False
            state["frame"] = min(last, max(0, shown + STEP_KEYS[letter]))
            continue

        if letter in MARK_KEYS:
            marks[shown] = MARK_KEYS[letter]
        elif letter == "x" and shown in marks:
            del marks[shown]

        # Move on only if the slider did not move the match somewhere else meanwhile.
        if state["playing"] and state["frame"] == shown:
            if shown == last:
                state["playing"] = False
            else:
                state["frame"] = shown + 1

    cv2.destroyAllWindows()
    # macOS removes the window only once OpenCV next handles window events.
    for _ in range(5):
        cv2.waitKeyEx(10)


def write_clip(video_path: str, start: int, end: int, fps: float, out_path: str) -> None:
    """One rally, cut exactly on the marked frames and re-encoded.

    -ss before -i so ffmpeg seeks to the start instead of decoding its way there,
    which on an hour of footage is the difference between seconds and minutes. Audio
    is dropped: nothing downstream reads it, and it only adds size.
    """
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-ss", f"{start / fps:.3f}", "-i", video_path,
         "-t", f"{(end - start + 1) / fps:.3f}",
         "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-an",
         out_path],
        check=True,
    )


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__.strip())
    video_path = sys.argv[1]

    # Checked before the window opens, not after: finding out that the clips cannot be
    # written is worth nothing once a whole match has already been marked by hand.
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is needed to cut the clips and is not on PATH; "
                         "install it with: brew install ffmpeg")

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise SystemExit(f"could not open {video_path}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not total or not fps:
        raise SystemExit(f"{video_path} reports {total} frames at {fps} fps; "
                         "OpenCV cannot read it")
    print(f"{video_path}: {total} frames, {fps:.2f} fps, "
          f"{timestamp(total - 1, fps)} long")

    marks: dict[int, str] = {}
    mark_in_window(make_reader(capture), total, fps, marks)
    capture.release()

    rallies, problems = pair_marks(marks)
    for problem in problems:
        print(f"  ignored: {problem}")
    if not rallies:
        raise SystemExit("no complete rallies were marked; nothing written")

    stem = os.path.splitext(os.path.basename(video_path))[0]
    out_dir = os.path.join(os.path.dirname(os.path.abspath(video_path)),
                           f"{stem}_rallies")
    os.makedirs(out_dir, exist_ok=True)

    # Written and reported one at a time, so a long cut can be checked while it runs
    # rather than only once it finishes (GUIDELINES 11).
    print(f"writing {len(rallies)} rallies to {out_dir}/")
    for number, (start, end) in enumerate(rallies, 1):
        out_path = f"{out_dir}/rally_{number:02d}.mp4"
        write_clip(video_path, start, end, fps, out_path)
        print(f"  rally_{number:02d}.mp4  {timestamp(start, fps)} -> "
              f"{timestamp(end, fps)}  {(end - start + 1) / fps:.1f}s", flush=True)
    print(f"done: {out_dir}/")


if __name__ == "__main__":
    main()

"""Live view from the Arducam, with recording.

    venv/bin/python test_arducam/live_view.py

Keys:  r  start / stop recording     s  save a still     q  quit

Everything lands in clips/, named by the time it was captured.
"""
import time
from collections import deque
from pathlib import Path

import cv2

from arducam import FPS, make_writer, open_camera

CLIPS = Path(__file__).parent / "clips"
PREVIEW_WIDTH = 960


def overlay(frame, fps, frames, started):
    """Preview copy, scaled down - the full-size frame is what gets recorded."""
    view = cv2.resize(frame, (PREVIEW_WIDTH, PREVIEW_WIDTH * frame.shape[0] // frame.shape[1]))
    if started:
        cv2.circle(view, (30, 30), 10, (0, 0, 255), -1)
        text, colour = f"REC  {time.time() - started:4.1f}s  {frames} frames", (0, 0, 255)
    else:
        text, colour = "r record    s still    q quit", (0, 255, 0)
    cv2.putText(view, text, (50, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    cv2.putText(view, f"{fps:5.1f} fps", (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0), 2)
    return view


def main():
    CLIPS.mkdir(exist_ok=True)
    cap = open_camera()
    print("r records, s saves a still, q quits")

    stamps = deque(maxlen=60)
    writer, path, frames, started = None, None, 0, 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        stamps.append(time.time())
        # Stamp clips with the rate actually achieved, so they play at true speed.
        fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else FPS

        if writer is not None:
            writer.write(frame)
            frames += 1

        cv2.imshow("Arducam live", overlay(frame, fps, frames, started))
        key = cv2.waitKey(1) & 0xFF

        if key == ord("r"):
            if writer is None:
                path = CLIPS / f"clip_{time.strftime('%H%M%S')}.mp4"
                writer = make_writer(path, fps, (frame.shape[1], frame.shape[0]))
                frames, started = 0, time.time()
                print(f"recording to {path} at {fps:.1f} fps")
            else:
                writer.release()
                writer = None
                print(f"  stopped: {frames} frames, {time.time() - started:.1f}s -> {path}")
                started = 0.0
        elif key == ord("s"):
            still = CLIPS / f"snap_{time.strftime('%H%M%S')}.png"
            cv2.imwrite(str(still), frame)
            print(f"saved {still}")
        elif key == ord("q"):
            break

    if writer is not None:
        writer.release()
        print(f"stopped on exit: {frames} frames -> {path}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

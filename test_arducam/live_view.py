"""Live view from the Arducam, with recording.

    venv/bin/python test_arducam/live_view.py

Keys:  r  start / stop recording     s  save a still     q  quit

Records 1280x720. The camera's fast mode is 1280x800 and its native 720 mode runs
at 10.7 fps, so the 16:9 frame is cropped out of the taller one - see crop_to_16_9
in arducam.py.

WHY THE CAMERA RUNS ON ITS OWN THREAD. cv2.waitKey drives the macOS window event
loop and costs about 10 ms a call. The camera also needs 10 ms a frame. Run both
on one thread and they add up to 20 ms, which is why previewing and capturing
together gave 50 fps out of a 100 fps camera. Measured, with everything else in
the loop ruled out first: reading alone gave 98 fps, and adding the crop, the
overlay drawing and H.264 encoding still gave 100. Only waitKey halved it.

So the camera is drained here on a thread that does nothing but read, crop and
write, and the main thread only draws. Recording keeps every frame the camera
produces; the preview takes whatever rate the window can manage.

Files are named clip_<date>_<time>_<seconds>.mp4. The duration is only known once
recording stops, so each clip is written to a placeholder name and renamed at the
end.
"""
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import cv2

from arducam import FPS, crop_to_16_9, make_writer, open_camera

CLIPS = Path(__file__).parent / "clips"
PREVIEW_WIDTH = 960


class Grabber(threading.Thread):
    """Reads the camera flat out, and writes the clip when one is recording."""

    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap = cap
        self.latest = None
        self.fps = float(FPS)
        self.frames = 0
        self.started = 0.0
        self._writer = None
        self._pending = None
        self._stamped = float(FPS)
        self._lock = threading.Lock()
        self._stopping = threading.Event()

    def run(self):
        stamps = deque(maxlen=300)
        while not self._stopping.is_set():
            ok, frame = self.cap.read()
            if not ok:
                break
            frame = crop_to_16_9(frame)
            self.latest = frame
            stamps.append(time.time())
            # This rate is what the clip gets stamped with, and a short window
            # jitters by 10% or more - enough to make a clip play visibly fast.
            # Hold the nominal rate, which is within 2% of the truth, until a
            # couple of seconds of frames have been seen.
            if len(stamps) >= 200 and stamps[-1] - stamps[0] > 1.5:
                self.fps = (len(stamps) - 1) / (stamps[-1] - stamps[0])
            # Held only long enough to keep a stop from closing the writer
            # between the check and the write.
            with self._lock:
                if self._writer is not None:
                    self._writer.write(frame)
                    self.frames += 1

    @property
    def recording(self):
        return self._writer is not None

    def start_recording(self):
        frame = self.latest
        if frame is None:
            return
        pending = CLIPS / ".pending.mp4"
        writer = make_writer(pending, self.fps, (frame.shape[1], frame.shape[0]))
        with self._lock:
            self._writer, self._pending = writer, pending
            self._stamped = self.fps
            self.frames, self.started = 0, time.time()
        print(f"recording {frame.shape[1]}x{frame.shape[0]} at {self.fps:.1f} fps")

    def stop_recording(self):
        """Close the clip and give it its real name, now the duration is known."""
        with self._lock:
            writer, pending, self._writer = self._writer, self._pending, None
            frames, started, stamped = self.frames, self.started, self._stamped
        if writer is None:
            return
        writer.release()
        elapsed = time.time() - started
        if not frames:
            pending.unlink(missing_ok=True)
            return
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(started))
        final = pending.with_name(f"clip_{stamp}_{round(elapsed)}.mp4")
        pending.replace(final)
        achieved = frames / elapsed
        note = ""
        if abs(achieved - stamped) / stamped > 0.005:
            note = (f" (retimed from {stamped:.1f})" if self._retime(final, stamped, achieved)
                    else f"  PLAYS {stamped / achieved:.2f}x FAST - ffmpeg unavailable")
        print(f"  stopped: {frames} frames, {elapsed:.1f}s = "
              f"{achieved:.1f} fps{note} -> {final.name}")

    @staticmethod
    def _retime(path, stamped, achieved):
        """Stretch the clip's timestamps to the rate it was really captured at.

        OpenCV needs a frame rate when the file is opened, but the true one is
        only known once recording ends, and the two differ by a couple of percent
        - the grabber thread loses a little speed to encoding and to competing
        with the preview for the interpreter lock.

        -itsscale rescales the timestamps on the way in and -c copy passes the
        frames through untouched. An earlier attempt that unwrapped the stream to
        raw H.264 and re-wrapped it at the new rate silently dropped 8 frames of
        every 600, which is worse than the timing error it fixed.
        """
        fixed = path.with_name(path.stem + "_retimed.mp4")
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                            "-itsscale", f"{stamped / achieved:.6f}",
                            "-i", str(path), "-c", "copy", str(fixed)],
                           check=True, timeout=120)
        except (subprocess.SubprocessError, FileNotFoundError, OSError):
            fixed.unlink(missing_ok=True)
            return False           # no ffmpeg, or it refused - keep the original
        fixed.replace(path)
        return True

    def close(self):
        self._stopping.set()
        self.join(timeout=2.0)


def overlay(frame, grabber):
    """Preview copy, scaled down - the full-size frame is what gets recorded."""
    view = cv2.resize(frame, (PREVIEW_WIDTH,
                              PREVIEW_WIDTH * frame.shape[0] // frame.shape[1]))
    if grabber.recording:
        cv2.circle(view, (30, 30), 10, (0, 0, 255), -1)
        text = f"REC  {time.time() - grabber.started:4.1f}s  {grabber.frames} frames"
        colour = (0, 0, 255)
    else:
        text, colour = "r record    s still    q quit", (0, 255, 0)
    cv2.putText(view, text, (50, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    cv2.putText(view, f"{grabber.fps:5.1f} fps   {frame.shape[1]}x{frame.shape[0]}",
                (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return view


def main():
    CLIPS.mkdir(exist_ok=True)
    grabber = Grabber(open_camera())
    grabber.start()
    while grabber.latest is None and grabber.is_alive():
        time.sleep(0.01)
    print("r records, s saves a still, q quits")

    while grabber.is_alive():
        frame = grabber.latest
        cv2.imshow("Arducam live", overlay(frame, grabber))
        key = cv2.waitKey(1) & 0xFF

        if key == ord("r"):
            grabber.stop_recording() if grabber.recording else grabber.start_recording()
        elif key == ord("s"):
            still = CLIPS / f"snap_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(still), frame)
            print(f"saved {still.name}")
        elif key == ord("q"):
            break

    grabber.stop_recording()
    grabber.close()
    grabber.cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

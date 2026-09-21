#!/usr/bin/env python3
"""
Badminton rally recorder (runs on the Mac).

Connects to the Raspberry Pi's camera stream, shows it in a window, and records
rallies straight to disk. Press the keys with the VIDEO WINDOW in front - not the
terminal. The window itself shows whether it is recording.

    r   start recording a rally
    s   stop and SAVE it as an .mp4
    x   stop and throw it away
    q   quit (a rally in progress is saved first)

Saving is a repackaging, not a re-encode: the bytes written are exactly the bytes the
Pi's encoder produced, so it is instant and loses nothing. The picture on screen is
decoded separately and only for looking at.

THREE THREADS, because the recording must not depend on the window keeping up.
The reader thread does nothing but take bytes off the network and put them in the
file. The decoder thread does nothing but turn bytes into pictures. The main thread
does nothing but draw - and drawing is the slow part, because cv2.waitKey drives the
macOS window event loop at about 10 ms a call. If drawing shared a thread with
reading, a slow window would stall the recording.

Needs: ffmpeg (Homebrew) and the project venv's OpenCV.
"""

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np

# H.264 carries its picture in "NAL units", each introduced by the byte pattern
# 00 00 01. The byte after it says what the unit holds: its low 5 bits are the type.
# Three types matter here.
NAL_SPS = 7      # describes the picture size and format
NAL_PPS = 8      # describes how the following pictures are coded
NAL_IDR = 5      # a complete picture, decodable without any earlier one

# A decoder needs SPS and PPS before it can read anything, and its first picture must
# be an IDR. A file that starts anywhere else will not open. So a recording starts at
# the first IDR after r is pressed, with the most recent SPS and PPS pasted in front.


def find_tool(name):
    path = shutil.which(name)
    if path:
        return path
    for folder in ("/opt/homebrew/bin", "/usr/local/bin"):
        candidate = os.path.join(folder, name)
        if os.path.exists(candidate):
            return candidate
    return None


def scan_nals(buf, start=0):
    """Yield (offset, nal_type, header_byte) for every NAL unit starting in buf.

    offset points at the start code itself, including its leading zero byte when the
    stream uses the four-byte form, so bytes copied from offset are byte-exact.
    """
    i = start
    while True:
        j = buf.find(b"\x00\x00\x01", i)
        if j < 0 or j + 3 >= len(buf):
            return
        header = buf[j + 3]
        at = j - 1 if j > 0 and buf[j - 1] == 0 else j
        yield at, header & 0x1F, header
        i = j + 3


def trim_partial_end(path):
    """The last bytes received are usually half of a picture, and may be headers of a
    picture that never arrived. Cut back to the last complete one so the file ends
    cleanly."""
    size = os.path.getsize(path)
    tail_len = min(size, 2_000_000)
    with open(path, "r+b") as f:
        f.seek(size - tail_len)
        tail = f.read(tail_len)
        cut = len(tail)
        first = True
        while True:
            i = tail.rfind(b"\x00\x00\x01", 0, cut)
            if i <= 0 or i + 3 >= len(tail):
                break
            nal_type = tail[i + 3] & 0x1F
            # always drop the last (possibly unfinished) unit, then any loose
            # headers (SEI 6, SPS 7, PPS 8, AUD 9) left stranded in front of it
            if first or nal_type in (6, 7, 8, 9):
                cut = i
                first = False
                continue
            break
        f.truncate(size - tail_len + cut)


class Recorder:
    """Owns the network connection, the file being written, and the recording state.

    Everything here runs on the reader thread except the key handlers, which the main
    thread calls. The lock covers the handful of fields both touch.
    """

    def __init__(self, sock, out_dir, fps, ffmpeg, decoder_stdin):
        self.sock = sock
        self.out_dir = out_dir
        self.fps = fps
        self.ffmpeg = ffmpeg
        self.decoder_stdin = decoder_stdin

        self.lock = threading.Lock()
        self.state = "idle"        # idle -> waiting (for a keyframe) -> recording
        self.started_at = 0.0
        self.written = 0
        self.message = ""
        self.message_until = 0.0
        self.saved_count = 0
        self.stream_ended = False

        self.file = None
        self.path = None
        self.buf = b""             # only held while waiting for a keyframe
        self.sps = None            # most recent SPS unit seen, complete
        self.pps = None            # most recent PPS unit seen, complete
        self.seen_idr = False
        self.jobs = []             # background ffmpeg remuxes

    # ---- said on screen -------------------------------------------------------

    def say(self, text, seconds=4.0):
        with self.lock:
            self.message = text
            self.message_until = time.time() + seconds
        print(text)

    def status(self):
        """What the main thread should draw. Returns (state, seconds, megabytes, message)."""
        with self.lock:
            secs = time.time() - self.started_at if self.state == "recording" else 0.0
            msg = self.message if time.time() < self.message_until else ""
            return self.state, secs, self.written / 1e6, msg

    # ---- keys -----------------------------------------------------------------

    def start(self):
        with self.lock:
            if self.state != "idle":
                return
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.path = os.path.join(self.out_dir, f"rally_{stamp}.h264")
            self.file = open(self.path, "wb")
            self.written = 0
            self.buf = b""
            self.state = "waiting"

    def stop(self, save):
        with self.lock:
            if self.state == "idle":
                return
            was_recording = self.state == "recording"
            secs = time.time() - self.started_at if was_recording else 0.0
            self.file.close()
            path, self.state, self.buf = self.path, "idle", b""

        if not save:
            os.remove(path)
            self.say("Rally discarded.")
            return
        if not was_recording:
            os.remove(path)
            self.say("Nothing recorded - no keyframe arrived. Is the stream alive?", 6)
            return

        trim_partial_end(path)
        mp4_path = path[:-5] + ".mp4"
        job = subprocess.Popen(
            [self.ffmpeg, "-y", "-loglevel", "error", "-framerate", str(self.fps),
             "-i", path, "-c", "copy", mp4_path])
        with self.lock:
            self.saved_count += 1
            n = self.saved_count
        self.jobs.append((job, path, mp4_path))
        self.say(f"Saved rally {n}  ({secs:.1f} s)")

    def poll_jobs(self):
        for item in self.jobs[:]:
            job, raw_path, mp4_path = item
            if job.poll() is None:
                continue
            self.jobs.remove(item)
            if job.returncode == 0:
                os.remove(raw_path)
                self.say(f"Written: {os.path.basename(mp4_path)}")
            else:
                self.say(f"Conversion failed. Raw file kept: {raw_path}", 8)

    # ---- the reader thread ----------------------------------------------------

    def read_forever(self):
        while True:
            try:
                chunk = self.sock.recv(65536)
            except OSError:
                chunk = b""
            if not chunk:
                with self.lock:
                    self.stream_ended = True
                return

            if self.decoder_stdin is not None:
                try:
                    self.decoder_stdin.write(chunk)
                except (BrokenPipeError, OSError, ValueError):
                    self.decoder_stdin = None

            with self.lock:
                state = self.state
            if state == "recording":
                self.file.write(chunk)
                with self.lock:
                    self.written += len(chunk)
            elif state == "waiting":
                self._look_for_keyframe(chunk)
            else:
                self._remember_headers(chunk)

    def _remember_headers(self, chunk):
        """While idle, keep the latest SPS and PPS so a recording can start the moment
        a keyframe arrives, even if the Pi only ever sent them once at the start."""
        self.buf = (self.buf + chunk)[-262144:]
        marks = list(scan_nals(self.buf))
        for k, (at, nal_type, _) in enumerate(marks):
            if nal_type not in (NAL_SPS, NAL_PPS):
                continue
            end = marks[k + 1][0] if k + 1 < len(marks) else None
            if end is None:
                continue                      # unit not complete yet; catch it next time
            unit = self.buf[at:end]
            if nal_type == NAL_SPS:
                self.sps = unit
            else:
                self.pps = unit

    def _look_for_keyframe(self, chunk):
        self.buf += chunk
        marks = list(scan_nals(self.buf))
        for k, (at, nal_type, _) in enumerate(marks):
            if nal_type in (NAL_SPS, NAL_PPS):
                end = marks[k + 1][0] if k + 1 < len(marks) else None
                if end is not None:
                    unit = self.buf[at:end]
                    if nal_type == NAL_SPS:
                        self.sps = unit
                    else:
                        self.pps = unit
            elif nal_type == NAL_IDR:
                if self.sps is None or self.pps is None:
                    continue                  # cannot make a playable file yet
                head = b"" if self.buf[at:].startswith(self.sps) else self.sps + self.pps
                body = head + self.buf[at:]
                self.file.write(body)
                with self.lock:
                    self.written = len(body)
                    self.started_at = time.time()
                    self.state = "recording"
                    self.seen_idr = True
                self.buf = b""
                return
        self.buf = self.buf[-262144:]


def draw_overlay(frame, state, secs, mb, message, saved, fps):
    """Everything the operator needs is on the picture, because nobody watches a
    terminal while aiming a camera."""
    h, w = frame.shape[:2]
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 62), (0, 0, 0), -1)
    cv2.rectangle(bar, (0, h - 34), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(bar, 0.55, frame, 0.45, 0, frame)

    if state == "recording":
        # a filled red disc, the one thing readable from across a court
        cv2.circle(frame, (30, 31), 13, (0, 0, 255), -1)
        cv2.putText(frame, f"REC  {secs:5.1f}s", (54, 41),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(frame, f"{mb:.0f} MB", (w - 130, 41),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (0, 0, 255), 4)
    elif state == "waiting":
        cv2.circle(frame, (30, 31), 13, (0, 200, 255), -1)
        cv2.putText(frame, "starting...", (54, 41),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
    else:
        cv2.circle(frame, (30, 31), 13, (120, 220, 120), -1)
        cv2.putText(frame, "LIVE   press R to record", (54, 41),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 220, 120), 2)

    cv2.putText(frame, f"{fps} fps   saved: {saved}", (w - 260, h - 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.putText(frame, "R record    S save    X discard    Q quit", (12, h - 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    if message:
        cv2.putText(frame, message, (12, 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    return frame


def main():
    ap = argparse.ArgumentParser(description="Badminton rally recorder")
    ap.add_argument("--host", default="192.168.0.116", help="Raspberry Pi address")
    ap.add_argument("--port", type=int, default=8888)
    ap.add_argument("--fps", type=int, default=50, help="must match the Pi's FPS in stream.sh")
    ap.add_argument("--size", default="1456x816", help="must match the Pi's output in stream.sh")
    ap.add_argument("--out", default="camera/arducam_b0445/clips",
                    help="folder for saved rallies (relative paths are from the repo root)")
    args = ap.parse_args()

    src_w, src_h = (int(v) for v in args.size.lower().split("x"))

    # THE WINDOW SHOWS WHAT THE MODEL WILL SEE, not what the sensor sends. The shuttle
    # network is fed 16:9, so a 4:3 stream has a 16:9 band taken out of its middle and
    # only that is drawn - aim the court into this and the crop is right by
    # construction. If the Pi is already cropping, the stream arrives at 16:9 and
    # nothing more is taken. The FILE always gets the stream untouched either way.
    # rounded down to a multiple of 16, matching stream.sh: H.264 cannot encode an
    # odd number of rows, so the Pi sends 816 rather than 16:9's exact 819.
    crop_h = min(src_h, round(src_w * 9 / 16) // 16 * 16)
    crop_y = (src_h - crop_h) // 2
    view_w, view_h = src_w // 2, crop_h // 2
    if crop_h < src_h:
        vf = f"crop={src_w}:{crop_h}:0:{crop_y},scale={view_w}:{view_h}"
        print(f"stream is {src_w}x{src_h}; showing the middle 16:9 band "
              f"({src_w}x{crop_h}, {src_h - crop_h} rows hidden)")
    else:
        vf = f"scale={view_w}:{view_h}"
        print(f"stream is already 16:9 at {src_w}x{src_h}")

    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)

    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        print("ffmpeg not found. Install it with:  brew install ffmpeg")
        return 1

    print(f"Connecting to the Pi at {args.host}:{args.port} ...")
    try:
        import socket
        sock = socket.create_connection((args.host, args.port), timeout=8)
    except OSError as err:
        print(f"Could not connect: {err}")
        print("Is the stream running on the Pi, and is the Pi's address right?")
        return 1
    sock.settimeout(None)

    # ffmpeg turns the H.264 into plain pictures for the window. This is the only
    # thing the picture is used for; the file gets the original bytes.
    decoder = subprocess.Popen(
        [ffmpeg, "-loglevel", "error", "-fflags", "nobuffer", "-flags", "low_delay",
         "-f", "h264", "-i", "pipe:0",
         "-vf", vf, "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL)

    rec = Recorder(sock, out_dir, args.fps, ffmpeg, decoder.stdin)
    threading.Thread(target=rec.read_forever, daemon=True).start()

    frame_bytes = view_w * view_h * 3
    latest = {"frame": None}

    def decode_forever():
        while True:
            raw = decoder.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                return
            latest["frame"] = np.frombuffer(raw, np.uint8).reshape(view_h, view_w, 3)

    threading.Thread(target=decode_forever, daemon=True).start()

    print("Connected.  Click the VIDEO window, then: r record, s save, x discard, q quit")
    window = "Badminton live"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    blank = np.zeros((view_h, view_w, 3), np.uint8)

    try:
        while True:
            frame = latest["frame"]
            if frame is None:
                shown = blank.copy()
                cv2.putText(shown, "waiting for the first picture...", (20, view_h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            else:
                state, secs, mb, message = rec.status()
                shown = draw_overlay(frame.copy(), state, secs, mb, message,
                                     rec.saved_count, args.fps)

            cv2.imshow(window, shown)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("r"):
                rec.start()
            elif key == ord("s"):
                rec.stop(save=True)
            elif key == ord("x"):
                rec.stop(save=False)
            elif key == ord("q"):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

            rec.poll_jobs()
            with rec.lock:
                ended = rec.stream_ended
            if ended:
                print("The stream from the Pi ended.")
                break
    except KeyboardInterrupt:
        pass
    finally:
        rec.stop(save=True)
        for job, _, _ in rec.jobs[:]:
            job.wait()
        rec.poll_jobs()
        cv2.destroyAllWindows()
        try:
            decoder.stdin.close()
        except OSError:
            pass
        decoder.terminate()
        sock.close()
        print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

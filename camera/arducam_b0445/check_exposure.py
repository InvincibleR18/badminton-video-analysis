#!/usr/bin/env python3
"""
Exposure and flicker check (runs on the Mac). Point it at the Pi's stream, and it
reports whether the picture is bright enough, whether any of it is clipped, and
whether the hall lights are making it blink.

    venv/bin/python camera/arducam_b0445/check_exposure.py --seconds 10

Run it after changing GAIN, SHUTTER or FPS in stream.sh, so the setting is chosen
from a measurement rather than from how the live window looks.

WHAT IT CAN AND CANNOT SEE. Mains here is 50 Hz, so the lights pulse at 100 Hz -
far faster than any frame rate here can sample, so the pulsing itself is invisible.
What is visible is the BEAT between that 100 Hz and the frame rate: sample a 100 Hz
pulse 60 times a second and the brightness you catch crawls around the cycle, and
the picture swings at 20 Hz. At 50 fps every frame lands on the same point in the
cycle and there is no beat. So a steady reading here means the frame rate and the
lights agree - it does not mean the lights are steady.
"""

import argparse
import os
import shutil
import socket
import subprocess
import queue
import sys
import threading
import time

import numpy as np

BARS = " .:-=+*#%@"


class _TimedReader:
    """Reads exact-sized frames from a pipe, giving up after a deadline instead of
    blocking forever when the stream stops arriving."""

    def __init__(self, stream):
        self.stream = stream
        self.buf = bytearray()
        self.chunks = queue.Queue()
        self.done = False
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        while True:
            c = self.stream.read(65536)
            if not c:
                self.chunks.put(None)
                return
            self.chunks.put(c)

    def read(self, n, timeout):
        while len(self.buf) < n:
            if self.done or timeout <= 0:
                return None
            try:
                c = self.chunks.get(timeout=min(timeout, 2.0))
            except queue.Empty:
                return None
            if c is None:
                self.done = True
                return None
            self.buf.extend(c)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out


def find_tool(name):
    path = shutil.which(name)
    if path:
        return path
    for folder in ("/opt/homebrew/bin", "/usr/local/bin"):
        candidate = os.path.join(folder, name)
        if os.path.exists(candidate):
            return candidate
    return None


def sparkline(values, width=72):
    """One character per column, so the shape of any swing is visible in a terminal."""
    if len(values) > width:
        edges = np.linspace(0, len(values), width + 1).astype(int)
        values = np.array([values[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
    lo, hi = float(np.min(values)), float(np.max(values))
    if hi - lo < 1e-9:
        return BARS[len(BARS) // 2] * len(values)
    scaled = (np.asarray(values) - lo) / (hi - lo) * (len(BARS) - 1)
    return "".join(BARS[int(round(v))] for v in scaled)


def measure(host, port, fps, src_w, src_h, seconds, ffmpeg):
    """Decode the stream for a while and return per-frame brightness and clipping."""
    w, h = src_w // 4, src_h // 4          # a quarter is plenty for a brightness figure
    sock = socket.create_connection((host, port), timeout=8)
    dec = subprocess.Popen(
        [ffmpeg, "-loglevel", "error", "-f", "h264", "-i", "pipe:0",
         "-vf", f"scale={w}:{h}", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def pump():
        try:
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                dec.stdin.write(chunk)
        except (OSError, ValueError):
            pass
    threading.Thread(target=pump, daemon=True).start()

    want = int(fps * seconds)
    frame_bytes = w * h
    means, high, low, stamps = [], [], [], []
    print(f"reading {seconds:.0f} s from {host}:{port} ...")

    # Stop on wall clock as well as on frame count. The Pi drops off the network
    # without warning, and a plain read on a stream that has gone quiet never
    # returns - the tool would hang instead of reporting what it did collect.
    deadline = time.time() + seconds * 2 + 10
    reader = _TimedReader(dec.stdout)
    while len(means) < want and time.time() < deadline:
        raw = reader.read(frame_bytes, deadline - time.time())
        if raw is None or len(raw) < frame_bytes:
            break
        stamps.append(time.time())
        f = np.frombuffer(raw, np.uint8)
        means.append(f.mean())
        high.append((f >= 250).mean() * 100)      # blown out to pure white
        low.append((f <= 5).mean() * 100)         # crushed to pure black
    sock.close()
    try:
        dec.stdin.close()
    except OSError:
        pass
    dec.terminate()
    return np.array(means), np.array(high), np.array(low), np.array(stamps)


def measured_fps(stamps):
    """The frame rate actually arriving, rather than the one asked for. The first
    frames come in a burst as ffmpeg's buffer drains, so the opening tenth is
    dropped."""
    if len(stamps) < 20:
        return None
    s = stamps[len(stamps) // 10:]
    span = s[-1] - s[0]
    return (len(s) - 1) / span if span > 0.5 else None


def trend(means, fps):
    """How far brightness moves from one end of the window to the other, as a
    percentage of the mean, by fitting a straight line through it. A drift shows up
    here; a rhythm averages out and does not."""
    t = np.arange(len(means)) / fps
    slope = np.polyfit(t, means, 1)[0]
    return slope * (t[-1] - t[0]) / max(means.mean(), 1e-9) * 100


def dominant_swing(means, fps):
    """The strongest repeating brightness swing: its frequency in Hz and its size as a
    percentage of average brightness. A steady picture has nothing above the noise."""
    x = means - means.mean()
    if len(x) < 16:
        return None, 0.0
    window = np.hanning(len(x))
    spectrum = np.abs(np.fft.rfft(x * window))
    freqs = np.fft.rfftfreq(len(x), 1.0 / fps)
    spectrum[0] = 0.0                              # ignore the overall level
    k = int(np.argmax(spectrum))
    # amplitude back out of the windowed transform, as a share of mean brightness
    amp = spectrum[k] * 4.0 / len(x)
    return float(freqs[k]), float(amp / max(means.mean(), 1e-9) * 100)


def main():
    ap = argparse.ArgumentParser(description="Exposure and flicker check")
    ap.add_argument("--host", default="192.168.0.116")
    ap.add_argument("--port", type=int, default=8888)
    ap.add_argument("--fps", type=int, default=50, help="must match stream.sh")
    ap.add_argument("--size", default="1456x816", help="must match stream.sh")
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()

    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        print("ffmpeg not found. Install it with:  brew install ffmpeg")
        return 1
    src_w, src_h = (int(v) for v in args.size.lower().split("x"))

    try:
        means, high, low, stamps = measure(args.host, args.port, args.fps,
                                           src_w, src_h, args.seconds, ffmpeg)
    except OSError as err:
        print(f"Could not connect: {err}")
        print("Is the stream running on the Pi? It serves one client at a time -")
        print("stop rally_recorder.py first.")
        return 1

    if len(means) < 8:
        print(f"Only {len(means)} frames arrived. The stream is not delivering; "
              f"check ~/stream.log on the Pi.")
        return 1

    swing = (means.max() - means.min()) / max(means.mean(), 1e-9) * 100
    real_fps = measured_fps(stamps)
    # every frequency below is derived from the rate actually arriving, because a
    # wrong rate scales them all by the same wrong factor
    freq, depth = dominant_swing(means, real_fps or args.fps)

    # The slowest thing a window can show is one cycle across the whole window. A
    # drift slower than that is reported AS that, so a reading sitting on the floor
    # means "it drifted", not "it oscillates at this rate".
    duration = len(means) / (real_fps or args.fps)
    floor = 1.0 / duration
    drift = trend(means, real_fps or args.fps)
    on_floor = freq is not None and freq <= floor * 1.6

    print(f"\n{len(means)} frames")
    if real_fps is None:
        print(f"  frame rate           could not be measured; assuming {args.fps}")
    else:
        print(f"  frame rate           {real_fps:.1f} fps measured "
              f"(stream.sh says {args.fps})")
        if abs(real_fps - args.fps) > max(2.0, args.fps * 0.08):
            print(f"  ** MISMATCH: the Pi is not sending {args.fps} fps. Either stream.sh\n"
                  f"     was not restarted, or the encoder cannot keep up. Saved videos\n"
                  f"     will play at the wrong speed until these agree.")
    print()
    print(f"  brightness (0-255)   mean {means.mean():6.1f}   "
          f"min {means.min():6.1f}   max {means.max():6.1f}")
    print(f"  frame-to-frame swing {swing:5.1f} % of mean")
    print(f"  clipped to white     {high.mean():5.2f} % of pixels")
    print(f"  crushed to black     {low.mean():5.2f} % of pixels")
    print(f"  slowest rate this window can show: {floor:.2f} Hz "
          f"(one cycle across {duration:.0f} s)")
    print(f"\n  brightness over time (left = oldest):\n  |{sparkline(means)}|\n")

    # --- what to do about it -------------------------------------------------
    verdict = []
    if depth > 2.0 and freq is not None and not on_floor:
        if freq >= 1.0:
            verdict.append(
                f"BLINKING at {freq:.1f} Hz, swinging {depth:.1f} % of mean brightness.\n"
                f"    The frame rate and the lights disagree outright. Set FPS=50 in\n"
                f"    stream.sh (or 25) and pass a matching --fps here.")
        else:
            verdict.append(
                f"SLOW RHYTHM at {freq:.2f} Hz, swinging {depth:.1f} % of mean.\n"
                f"    Real and repeating, but far too slow to be the frame rate against\n"
                f"    the lights. Something in the camera is cycling - pin AWBGAINS in\n"
                f"    stream.sh and measure again.")
    elif depth > 2.0 and on_floor:
        verdict.append(
            f"DRIFTING: brightness slid {drift:+.0f} % across these {duration:.0f} s\n"
            f"    (range {means.min():.0f} to {means.max():.0f}, {swing:.0f} % of mean).\n"
            f"    This sits on the slowest rate a {duration:.0f} s window can show, so\n"
            f"    whatever cycle exists is slower than the window. Run --seconds\n"
            f"    {int(duration * 2)} to see past it: a real rhythm keeps its frequency\n"
            f"    when the window grows, a drift just moves to the new floor.\n"
            f"\n"
            f"    Two causes, and stream.sh says which to suspect:\n"
            f"      GAIN or AWBGAINS empty (automatic, the default) -> the camera is\n"
            f"        adapting, which is its job. Expected if the scene changed. Pin\n"
            f"        them only if it drifts while nothing in front of it moves.\n"
            f"      both pinned -> nothing in the camera is adjusting, so it is the\n"
            f"        light. With mains at 50 Hz the lights pulse every 10 ms, and an\n"
            f"        exposure shorter than that catches one slice of the pulse; the\n"
            f"        slice creeps because the camera clock and the grid are not locked.\n"
            f"        Raspberry Pi's own guidance is blunt about this: with an exposure\n"
            f"        under one half-cycle there is little to do but change the light.\n"
            f"        SHUTTER 10000 would fix it and blur a smash across 80 cm, so the\n"
            f"        answer is a brighter or better-driven hall, not a setting.")
    elif swing > 15.0:
        verdict.append(f"UNSTEADY: brightness ranges over {swing:.0f} % of its mean with no\n"
                       f"    single rhythm. Something is changing the scene or the camera\n"
                       f"    is still adjusting itself.")
    else:
        verdict.append(f"Brightness is steady ({swing:.1f} % range): the frame rate and the "
                       f"lights agree.")

    if means.mean() < 60:
        verdict.append(f"UNDER-EXPOSED at mean {means.mean():.0f}. Raise GAIN in stream.sh "
                       f"a step at a time,\n    then run this again. Raise SHUTTER only if "
                       f"gain gets noisy first - it costs blur.")
    elif means.mean() > 190:
        verdict.append(f"OVER-EXPOSED at mean {means.mean():.0f}. Lower GAIN.")
    else:
        verdict.append(f"Exposure level is usable (mean {means.mean():.0f}).")

    if high.mean() > 1.0:
        verdict.append(f"{high.mean():.1f} % of pixels are pure white - detail is gone there. "
                       f"If that is\n    the shuttle against a light ceiling, lower GAIN.")
    if low.mean() > 20.0:
        verdict.append(f"{low.mean():.0f} % of pixels are pure black. Expected if the hall has "
                       f"dark surroundings;\n    a problem if it is court.")

    print("  " + "\n  ".join(verdict))
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())

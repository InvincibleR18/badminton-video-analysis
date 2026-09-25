"""Find the shuttle in every frame using the pretrained TrackNetV3 network.

The network is given a run of consecutive frames and returns one heatmap per
frame: a picture where each pixel holds a number from 0 to 1 saying how likely
the shuttle is at that pixel. It works on a run of frames rather than one frame
because a fast shuttle is barely visible on its own - a faint smear a few pixels
across, among dozens of similar smudges - while over a run of frames it is the
one smudge that moves steadily, and that is what identifies it.

The trained weights come from https://github.com/qaz812345/TrackNetV3.

We deliberately do not use their second network, InpaintNet, which fills gaps in
a trajectory by inventing positions that make the path look plausible. Later
steps need to find the moment a trajectory stops being smooth, and that
network's whole purpose is to make trajectories smooth.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
import time
from typing import NamedTuple

import numpy as np

import timing
import torch
from PIL import Image

from .tracknet_model import TrackNet

# The size the network works at, from utils/general.py of TrackNetV3. Every
# frame is squashed to this regardless of the video's own size, so any position
# the network reports is a position in an image this size and has to be scaled
# back up before it means anything.
# Eight is where the resize stops getting faster on this machine's eight
# performance cores; the two efficiency cores add nothing measurable.
RESIZE_THREADS = 8

MODEL_WIDTH = 512
MODEL_HEIGHT = 288


class ShuttlePeak(NamedTuple):
    """The brightest point of one frame's heatmap.

    x and y are in the original video's pixels, so they line up with the court
    homography. confidence is the heatmap value there: near 1 means the network
    is sure, near 0 means it found nothing and this is the brightest of the
    noise.
    """

    frame: int
    x: float
    y: float
    confidence: float


def to_model_size(image_bgr: np.ndarray) -> np.ndarray:
    """Convert one BGR image to what the network expects: RGB at 512x288.

    Two details here are easy to get wrong and neither raises an error, they
    just quietly make detection worse:

    - OpenCV reads frames as blue-green-red; the network was trained on
      red-green-blue.
    - The resize is done by Pillow, whose default filter is bicubic. cv2.resize
      defaults to bilinear, which would hand the network slightly different
      pixels than it was trained on.
    """
    # ascontiguousarray is not tidying up. [:, :, ::-1] returns a view that reads
    # the original memory backwards, and Pillow documents that a non-contiguous
    # object falls back to tobytes() + frombuffer() - a slow path that also holds
    # the interpreter lock, so threads cannot help either. Measured on a 1920x1080
    # frame: 37.9 ms/frame as a view against 21.7 ms as a contiguous array, and
    # 22.7 ms against 3.7 ms across eight threads. The pixels are identical; only
    # the route Pillow takes to read them changes.
    rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
    resized = Image.fromarray(rgb).resize(size=(MODEL_WIDTH, MODEL_HEIGHT))
    return np.array(resized)


def _input_channels(seq_len: int, bg_mode: str) -> int:
    """How many channels the first layer takes, which depends on how the
    background image is fed in. Mirrors get_model() in utils/general.py of
    TrackNetV3, so the released weights fit.
    """
    if bg_mode == "subtract":
        return seq_len
    if bg_mode == "subtract_concat":
        return seq_len * 4
    if bg_mode == "concat":
        return (seq_len + 1) * 3
    return seq_len * 3


def _window_weights(seq_len: int) -> np.ndarray:
    """How much to trust a frame's prediction based on where it sat in the
    window. Mirrors get_ensemble_weight(mode='weight') in test.py of TrackNetV3.

    A frame at the edge of a window only has neighbouring frames on one side, so
    the network has less to go on than for a frame in the middle. For 8 frames
    this gives 1,2,3,4,4,3,2,1: the middle counts four times as much as the ends.
    """
    weight = np.ones(seq_len, dtype=np.float32)
    for i in range(math.ceil(seq_len / 2)):
        weight[i] = i + 1
        weight[seq_len - i - 1] = i + 1
    return weight / weight.sum()


def _window_starts(n_frames: int, seq_len: int, step: int) -> list[int]:
    """Where each window of frames begins.

    step=1 slides one frame at a time, so every frame gets predicted seq_len
    times, once from each position in the window. step=seq_len predicts each
    frame exactly once and costs seq_len times less.

    A final window is added flush with the end of the clip if the regular stride
    does not reach it, so no frames at the end are left unpredicted.
    """
    starts = list(range(0, n_frames - seq_len + 1, step))
    last = n_frames - seq_len
    if starts and starts[-1] != last:
        starts.append(last)
    return starts


def _build_window(frames_chw: np.ndarray, median_chw: np.ndarray,
                  start: int, seq_len: int, bg_mode: str) -> np.ndarray:
    """Stack one window of frames into the array the network takes.

    For bg_mode 'concat', which is what the released weights use, the background
    image goes first and then the frames, all as colour channels of one image:
    3 + 8*3 = 27 channels. Dividing by 255 is the only scaling applied - there
    is no mean or standard deviation step.
    """
    window = frames_chw[start:start + seq_len]
    stacked = window.reshape(-1, MODEL_HEIGHT, MODEL_WIDTH)
    if bg_mode == "concat":
        stacked = np.concatenate((median_chw, stacked), axis=0)
    elif bg_mode:
        raise NotImplementedError(
            f"bg_mode {bg_mode!r} is not implemented; the released TrackNetV3 "
            f"weights use 'concat'"
        )
    return stacked.astype(np.float32) / 255.0


def detect_shuttle_heatmaps_tracknet(
    frames: list[np.ndarray],
    median: np.ndarray,
    weights_path: str,
    window_step: int = 1,
    device: str = "mps",
    batch_size: int = 8,
    check_against_cpu: bool = True,
) -> tuple[np.ndarray, list[ShuttlePeak]]:
    """Run the network over every frame and return its raw output.

    frames and median are full-size BGR, as OpenCV reads them. Returns the
    heatmaps, one 288x512 array of floats per frame, and the brightest point of
    each in original video pixels.

    The heatmaps are returned unrounded. TrackNetV3's own script immediately
    does `heatmap > 0.5`, which reduces the network's confidence to a yes/no;
    later steps need to know which detections are shaky, because a position
    that is wrong by a few pixels for a couple of frames looks exactly like a
    sudden change of direction.

    device is passed through with no fall back to the CPU on purpose. If the GPU
    cannot run an operation, that should be an error naming the operation, not a
    silent slowdown. Do not set PYTORCH_ENABLE_MPS_FALLBACK, which turns exactly
    that error into a silent slowdown.
    """
    with timing.span("shuttle.load_model"):
        checkpoint = torch.load(weights_path, map_location="cpu")
        settings = checkpoint["param_dict"]
        seq_len, bg_mode = settings["seq_len"], settings["bg_mode"]
        print(f"  checkpoint: seq_len={seq_len} bg_mode={bg_mode!r} "
              f"-> {_input_channels(seq_len, bg_mode)} input channels")

        model = TrackNet(in_dim=_input_channels(seq_len, bg_mode), out_dim=seq_len)
        model.load_state_dict(checkpoint["model"])
        model.eval().to(device)

    n_frames = len(frames)
    if n_frames < seq_len:
        raise ValueError(f"need at least {seq_len} frames, got {n_frames}")
    height, width = frames[0].shape[:2]

    # Channels-first, which is the layout the network wants, done once up front
    # rather than per window: about 290 MB for 650 frames.
    # Across threads because every frame is independent and, now that to_model_size
    # hands Pillow a contiguous array, the resize releases the interpreter lock:
    # measured 8 threads at 3.7 ms/frame against 21.7 on one. map keeps the input
    # order, so the stack is the same array it always was.
    with timing.span("shuttle.resize"):
        with ThreadPoolExecutor(max_workers=RESIZE_THREADS) as pool:
            frames_chw = np.stack(list(
                pool.map(lambda f: np.moveaxis(to_model_size(f), -1, 0), frames)
            )).astype(np.uint8)
    median_chw = np.moveaxis(to_model_size(median), -1, 0).astype(np.uint8)

    starts = _window_starts(n_frames, seq_len, window_step)
    weights = _window_weights(seq_len)

    # A full forward pass on the CPU, every rally, to print one diagnostic number.
    # Timed separately so the cost of that canary is visible rather than hidden
    # inside the stage total.
    if check_against_cpu:
        with timing.span("shuttle.cpu_check"):
            _report_gpu_agrees_with_cpu(
                model,
                _build_window(frames_chw, median_chw, starts[0], seq_len, bg_mode),
                device,
            )

    # Every frame is predicted once per window it appears in. Accumulate the
    # weighted predictions and divide by the weight actually accumulated, which
    # also handles frames near the ends that appear in fewer windows.
    total = np.zeros((n_frames, MODEL_HEIGHT, MODEL_WIDTH), dtype=np.float32)
    weight_used = np.zeros(n_frames, dtype=np.float32)

    started = time.perf_counter()
    for batch_no, batch_start in enumerate(range(0, len(starts), batch_size)):
        batch = starts[batch_start:batch_start + batch_size]
        with timing.span("shuttle.build"):
            stacked = np.stack([
                _build_window(frames_chw, median_chw, s, seq_len, bg_mode)
                for s in batch
            ])
        with timing.span("shuttle.copy"):
            on_device = torch.from_numpy(stacked).to(device)
        with timing.span("shuttle.forward", gpu=True):
            with torch.no_grad():
                predicted = model(on_device).cpu().numpy()

        with timing.span("shuttle.accumulate"):
            for window_start, heatmaps in zip(batch, predicted):
                for position in range(seq_len):
                    frame_i = window_start + position
                    total[frame_i] += heatmaps[position] * weights[position]
                    weight_used[frame_i] += weights[position]

        if batch_no == 0:
            _report_speed(started, len(batch), len(starts), n_frames, seq_len)

    with timing.span("shuttle.peaks"):
        total /= weight_used[:, None, None]

    # One heatmap pixel stands for a block of x_scale by y_scale video pixels,
    # so scaling the index alone lands on that block's top-left corner. Adding
    # half a pixel before scaling and taking half a pixel off after moves it to
    # the block's centre, which is what the index actually represents.
        x_scale, y_scale = width / MODEL_WIDTH, height / MODEL_HEIGHT
        peaks = []
        for frame_i, heatmap in enumerate(total):
            y, x = np.unravel_index(int(heatmap.argmax()), heatmap.shape)
            peaks.append(ShuttlePeak(frame_i,
                                     (x + 0.5) * x_scale - 0.5,
                                     (y + 0.5) * y_scale - 0.5,
                                     float(heatmap[y, x])))
    return total, peaks


def _report_gpu_agrees_with_cpu(model, window: np.ndarray, device: str) -> None:
    """Run one window on both the chosen device and the CPU and print how far
    apart the answers are.

    Apple's GPU can give slightly different numbers from the CPU for the same
    computation, and occasionally wrong ones. This costs one extra pass, once,
    and turns that from something we would debug much later into a number we see
    now. Small differences are normal; a large one means the GPU result cannot
    be trusted.
    """
    if device == "cpu":
        return
    batch = torch.from_numpy(window[None])
    with torch.no_grad():
        on_device = model(batch.to(device)).cpu().numpy()
        on_cpu = model.to("cpu")(batch).numpy()
    model.to(device)
    print(f"  {device} vs cpu on the first window: largest difference "
          f"{np.abs(on_device - on_cpu).max():.2e}")


def _report_speed(started: float, windows_done: int, windows_total: int,
                  n_frames: int, seq_len: int) -> None:
    """Print how long one window took and what that means for the whole clip,
    both ways of stepping, so a long run is a decision rather than a surprise.
    """
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    per_window = (time.perf_counter() - started) / windows_done
    sliding = n_frames - seq_len + 1
    once = math.ceil(n_frames / seq_len)
    print(f"  {per_window:.3f}s per window -> this run "
          f"{per_window * windows_total / 60:.1f} min "
          f"({windows_total} windows). Sliding one frame at a time would be "
          f"{per_window * sliding / 60:.1f} min, predicting each frame once "
          f"{per_window * once / 60:.1f} min.")

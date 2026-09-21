"""Turn a clip filmed with the phone upright into a 16:9 one the models can read.

    venv/bin/python -m annotate.portrait_to_landscape <clip.mp4 or folder of clips>

WHY. The shuttle network takes a fixed 512x288 picture and squeezes whatever it is
given into that box, whatever shape it arrived in. A 2160x3840 portrait frame is
squeezed 0.237x across but 0.075x down - 3.16x harder vertically - so the court
arrives short and fat and the shuttle arrives as a horizontal streak. Neither is a
shape the network was trained on. The landscape clips from the same phone and the same
hall find their court and call a winner, so the shape is what stops the portrait ones
being read at all.

WHAT IT DOES. Two steps, in this order:

    crop   CROP_TOP_FRAC off the top and CROP_BOTTOM_FRAC off the bottom. On a phone
           held upright most of the frame above and below the court is wall, ceiling
           and floor barrier. Most, not all - see the warning below.
    pad    scale what is left to TARGET_HEIGHT and centre it on a TARGET_ASPECT
           canvas, with black down either side.

Black rather than a stretched or mirrored edge: mirroring would hand a shuttle
detector a second shuttle, and stretching would hand a court detector more floor and
more lines. Black is what a letterboxed broadcast already looks like and invents
nothing.

The crop decides how much of the final width the picture can fill, and no choice of
output size changes it. At 15% off each end a 9:16 frame becomes 0.804 wide-to-tall,
against 1.778 for 16:9, so the picture fills 45% of the width and the bars take the
rest. Cropping more would fill more, up to the point where the court itself is cut.

**THE TOP CROP IS THE DANGEROUS ONE, AND 15% IS ALREADY TOO MUCH HERE.** The wall
above the court is not empty - a high clear goes up it, and from a camera at court
level near one baseline, the top of that arc is the highest thing in the picture, far
above the far baseline. Measured on the three rec_2 rallies, where the cut lands at
row 576 of 3840: the tracked shuttle reaches row 579 on rally_02, three rows below the
cut, and 37 of rally_03's 233 tracked frames sit in the top 50 pixels of the finished
frame. So the shuttle is leaving the top of frame at the apex of a clear - and the
apex is exactly where hit detection looks for the turn that identifies a stroke. Judge
the top crop against the highest point the shuttle reaches, not against where the
court paint stops; the bottom crop has no equivalent trap, because nothing in the
game goes below the floor.

SEEING WHAT WAS CUT. Two pictures per clip under CHECK_DIR, both taken from the middle
of the rally so there are players in them: one of the source frame with the removed
bands tinted, and one of the same frame as it comes out. The crop is a judgement about
this camera position and that judgement should be checked by eye, not by argument.

WHERE THEY GO. A folder is rewritten into a sibling folder with OUT_SUFFIX appended
and the clip names kept; a single clip is rewritten beside itself with OUT_SUFFIX on
its name:

    .../rec_2_portrait_rallies/rally_01.mp4
    -> .../rec_2_portrait_rallies_16x9/rally_01.mp4

A new path rather than overwriting, because the pipeline names a clip's output folder
and its cached shuttle track after its path: a new path keeps the earlier run of the
untouched footage sitting on disk to compare against, and cannot be handed its cache.

Re-encoded with ffmpeg, which must be installed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import NamedTuple

import cv2
import numpy as np

from hit_detection import draw_caption

# How much of the frame's height to throw away at each end, as a fraction, so the
# numbers hold on footage of any size (GUIDELINES, code 7). Two constants rather than
# one because the two ends are not the same problem: below the court is floor and
# barrier and nothing in the game reaches it, while above the court is the space a
# clear flies through.
#
# 0.15 at the top is known to be too much on the rec_2 footage - it clips the shuttle
# at the apex; the module docstring has the measurement. It is left at the value those
# runs were made with rather than quietly changed, so their output stays explainable.
# Lower it before trusting a new run on this camera.
CROP_TOP_FRAC = 0.15
CROP_BOTTOM_FRAC = 0.15

# The canvas the cropped picture is centred on. 1080 tall to match the landscape clips
# already in the dataset, which is what makes the two comparable; the pipeline holds a
# whole clip in memory at once, and the longest of these rallies is 1.75 GB at this
# size against 3.1 GB at 1440.
TARGET_HEIGHT = 1080
TARGET_ASPECT = 16 / 9

OUT_SUFFIX = "_16x9"
CHECK_DIR = "out/portrait_to_landscape"

# The removed bands, shown in red over the source frame at this strength. Tinted
# rather than blacked out: what was cut is the thing being judged, so it has to stay
# visible underneath.
CUT_COLOUR = (0, 0, 255)
CUT_STRENGTH = 0.45
KEPT_COLOUR = (0, 255, 255)

# draw_caption's defaults are for a 1280-wide picture. These clips are 2160 wide.
CAPTION_REFERENCE_WIDTH = 1280


def _even(value: float) -> int:
    """The nearest even whole number. Odd widths and heights are not representable in
    the colour layout h264 uses here, and an odd offset shifts colour against
    brightness by half a pixel."""
    return 2 * round(value / 2)


class Geometry(NamedTuple):
    """Where the crop cuts and where the picture then sits on the canvas, in pixels.

    Every number is computed from the source's own size, never hard-coded, so the
    constants above give the right answer on a clip of any resolution (GUIDELINES,
    code 7).
    """

    source_width: int
    source_height: int
    cut_top: int                 # rows removed above, and the crop's own y
    cut_bottom: int              # rows removed below
    crop_width: int
    crop_height: int
    scaled_width: int            # the cropped picture, resized to the canvas height
    scaled_height: int
    canvas_width: int
    canvas_height: int
    pad_x: int                   # black bar either side of the picture
    picture_share: float         # of the final width, how much is picture not bar


def plan_geometry(width: int, height: int) -> Geometry:
    """The crop and the padding for one source size, or a refusal.

    Refuses rather than producing something odd (GUIDELINES, code 12). A source
    already as wide as the target needs no letterboxing and would come out cropped
    for nothing; a crop that overshoots past the target shape would need bars above
    and below instead of at the sides, which is not what this tool does and not what
    footage from an upright phone ever needs.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"a clip cannot be {width}x{height}")
    if width / height >= TARGET_ASPECT:
        raise ValueError(
            f"{width}x{height} is already {width / height:.3f} wide-to-tall, at or "
            f"past the {TARGET_ASPECT:.3f} this pads towards; nothing to do"
        )

    cut_top = _even(CROP_TOP_FRAC * height)
    cut_bottom = _even(CROP_BOTTOM_FRAC * height)
    crop_width = _even(width)
    crop_height = _even(height - cut_top - cut_bottom)
    if crop_height <= 0:
        raise ValueError(
            f"cutting {CROP_TOP_FRAC:.0%} and {CROP_BOTTOM_FRAC:.0%} off a "
            f"{height}-tall clip leaves {crop_height} rows"
        )
    if crop_width / crop_height > TARGET_ASPECT:
        raise ValueError(
            f"the crop leaves {crop_width}x{crop_height}, which is wider than "
            f"{TARGET_ASPECT:.3f} and would need bars above and below rather than at "
            f"the sides; cut less off the ends"
        )

    canvas_height = _even(TARGET_HEIGHT)
    canvas_width = _even(TARGET_HEIGHT * TARGET_ASPECT)
    scaled_width = _even(crop_width * canvas_height / crop_height)
    return Geometry(
        source_width=width, source_height=height,
        cut_top=cut_top, cut_bottom=cut_bottom,
        crop_width=crop_width, crop_height=crop_height,
        scaled_width=scaled_width, scaled_height=canvas_height,
        canvas_width=canvas_width, canvas_height=canvas_height,
        pad_x=_even((canvas_width - scaled_width) / 2),
        picture_share=scaled_width / canvas_width,
    )


def describe_geometry(geometry: Geometry) -> str:
    """One line saying what happens to this clip, printed before it happens."""
    return (
        f"{geometry.source_width}x{geometry.source_height} -> cut {geometry.cut_top} "
        f"off the top and {geometry.cut_bottom} off the bottom "
        f"({CROP_TOP_FRAC:.0%}/{CROP_BOTTOM_FRAC:.0%}) -> "
        f"{geometry.crop_width}x{geometry.crop_height} -> scaled to "
        f"{geometry.scaled_width}x{geometry.scaled_height} on a "
        f"{geometry.canvas_width}x{geometry.canvas_height} canvas, bars "
        f"{geometry.pad_x} either side, picture {geometry.picture_share:.1%} of the "
        f"width"
    )


def crop_and_pad(frame: np.ndarray, geometry: Geometry) -> np.ndarray:
    """One frame through the same crop, scale and pad ffmpeg applies to the clip.

    Kept here so the picture that shows what was cut is made by this code rather than
    by decoding the file ffmpeg wrote, which would only prove the decoder works.
    cv2.INTER_AREA matches the area flag given to ffmpeg: it averages whole source
    pixels instead of sampling them, so at a 2.5x reduction a court line two pixels
    wide, or a shuttle, cannot fall between samples and disappear.
    """
    cropped = frame[geometry.cut_top:geometry.cut_top + geometry.crop_height,
                    0:geometry.crop_width]
    scaled = cv2.resize(cropped, (geometry.scaled_width, geometry.scaled_height),
                        interpolation=cv2.INTER_AREA)
    canvas = np.zeros((geometry.canvas_height, geometry.canvas_width, 3),
                      dtype=frame.dtype)
    canvas[:, geometry.pad_x:geometry.pad_x + geometry.scaled_width] = scaled
    return canvas


def draw_what_was_cut(frame: np.ndarray, geometry: Geometry) -> np.ndarray:
    """The source frame with the two removed bands tinted and named. Not in place."""
    picture = frame.copy()
    scale = 0.7 * geometry.source_width / CAPTION_REFERENCE_WIDTH
    thickness = max(2, round(2 * geometry.source_width / CAPTION_REFERENCE_WIDTH))
    line = max(2, round(3 * geometry.source_width / CAPTION_REFERENCE_WIDTH))
    bottom_start = geometry.cut_top + geometry.crop_height

    bands = ((0, geometry.cut_top, CROP_TOP_FRAC),
             (bottom_start, geometry.source_height, CROP_BOTTOM_FRAC))
    for top, end, fraction in bands:
        band = picture[top:end]
        tint = np.full_like(band, CUT_COLOUR)
        picture[top:end] = cv2.addWeighted(band, 1 - CUT_STRENGTH, tint,
                                           CUT_STRENGTH, 0)
        draw_caption(picture, f"cut rows {top}-{end - 1} ({fraction:.0%})",
                     (int(0.03 * geometry.source_width), top + int(1.6 * 30 * scale)),
                     CUT_COLOUR, scale, thickness)

    cv2.line(picture, (0, geometry.cut_top), (geometry.source_width, geometry.cut_top),
             KEPT_COLOUR, line)
    cv2.line(picture, (0, bottom_start - 1),
             (geometry.source_width, bottom_start - 1), KEPT_COLOUR, line)
    draw_caption(
        picture,
        f"kept rows {geometry.cut_top}-{bottom_start - 1}: "
        f"{geometry.crop_width}x{geometry.crop_height}",
        (int(0.03 * geometry.source_width), geometry.cut_top + int(2.4 * 30 * scale)),
        KEPT_COLOUR, scale, thickness,
    )
    return picture


def write_landscape_clip(video_path: str, geometry: Geometry, out_path: str) -> None:
    """The whole clip, cropped and letterboxed, re-encoded.

    Same encode settings cut_rallies.py uses, so a clip that has been through both
    tools has been through one quality of encode. Audio is dropped: nothing downstream
    reads it. No frame rate is given, so ffmpeg keeps the source's own timing and its
    frame count - which the caller then checks, because a clip that comes back a
    different length quietly invalidates every frame number measured against it.
    """
    filters = (
        f"crop={geometry.crop_width}:{geometry.crop_height}:0:{geometry.cut_top},"
        f"scale={geometry.scaled_width}:{geometry.scaled_height}:flags=area,"
        f"pad={geometry.canvas_width}:{geometry.canvas_height}:{geometry.pad_x}:0:black"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path,
         "-vf", filters, "-pix_fmt", "yuv420p",
         "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-an",
         out_path],
        check=True,
    )


def open_clip(video_path: str) -> tuple[cv2.VideoCapture, int, int, int]:
    """A clip's reader and its size and length, or a refusal naming the file."""
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise SystemExit(f"could not open {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not frames or not width or not height:
        capture.release()
        raise SystemExit(f"{video_path} reports {frames} frames at {width}x{height}; "
                         "OpenCV cannot read it")
    return capture, width, height, frames


def read_middle_frame(capture: cv2.VideoCapture, frames: int) -> np.ndarray | None:
    """A frame from the middle of the rally. The middle rather than the first, because
    the point of the picture is to see whether the crop takes anything off a player,
    and at the start of a rally both of them are standing still waiting to serve."""
    capture.set(cv2.CAP_PROP_POS_FRAMES, frames // 2)
    ok, frame = capture.read()
    return frame if ok else None


def clips_and_destination(target: str) -> tuple[list[str], str]:
    """Which clips to convert and where they go."""
    if os.path.isdir(target):
        folder = os.path.normpath(os.path.abspath(target))
        clips = sorted(f"{folder}/{name}" for name in os.listdir(folder)
                       if name.lower().endswith(".mp4"))
        if not clips:
            raise SystemExit(f"no .mp4 files in {target}")
        return clips, folder + OUT_SUFFIX
    if os.path.isfile(target):
        return [os.path.abspath(target)], os.path.dirname(os.path.abspath(target))
    raise SystemExit(f"{target} is neither a clip nor a folder of clips")


def out_path_for(clip: str, out_dir: str, one_file: bool) -> str:
    """Where one converted clip goes: its own name inside the new folder, or its name
    with the suffix on it when a single clip was given and there is no new folder."""
    stem, extension = os.path.splitext(os.path.basename(clip))
    name = f"{stem}{OUT_SUFFIX}{extension}" if one_file else f"{stem}{extension}"
    return f"{out_dir}/{name}"


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__.strip())
    target = sys.argv[1]

    # Checked before any decoding, not after: finding out that nothing can be written
    # is worth nothing once the work has been done.
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is needed to re-encode the clips and is not on PATH; "
                         "install it with: brew install ffmpeg")

    clips, out_dir = clips_and_destination(target)
    one_file = len(clips) == 1 and os.path.isfile(target)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(CHECK_DIR, exist_ok=True)
    print(f"{len(clips)} clip(s) -> {out_dir}/")

    # One clip at a time, each written and reported before the next starts, so a long
    # run can be checked while it is still going (GUIDELINES 11).
    for clip in clips:
        capture, width, height, frames = open_clip(clip)
        geometry = plan_geometry(width, height)
        middle = read_middle_frame(capture, frames)
        capture.release()

        print(f"  {os.path.basename(clip)}: {describe_geometry(geometry)}", flush=True)

        out_path = out_path_for(clip, out_dir, one_file)
        write_landscape_clip(clip, geometry, out_path)

        # The post-condition worth checking. A clip that comes back a different length
        # or a different size still plays, and the pipeline would run on it - and every
        # frame number read off it afterwards would be against a clip that is not this
        # one (GUIDELINES, code 12).
        written, out_width, out_height, out_frames = open_clip(out_path)
        written.release()
        if (out_width, out_height) != (geometry.canvas_width, geometry.canvas_height):
            raise SystemExit(f"{out_path} came out {out_width}x{out_height}, not "
                             f"{geometry.canvas_width}x{geometry.canvas_height}")
        if out_frames != frames:
            raise SystemExit(f"{out_path} has {out_frames} frames, not the "
                             f"{frames} of {clip}")

        if middle is not None:
            name = f"{os.path.basename(out_dir)}_" \
                   f"{os.path.splitext(os.path.basename(out_path))[0]}"
            cv2.imwrite(f"{CHECK_DIR}/{name}_crop.png",
                        draw_what_was_cut(middle, geometry))
            cv2.imwrite(f"{CHECK_DIR}/{name}_result.png",
                        crop_and_pad(middle, geometry))

        print(f"    wrote {out_path}  {out_frames} frames", flush=True)

    print(f"done: {out_dir}/ ; what was cut, in {CHECK_DIR}/")


if __name__ == "__main__":
    main()

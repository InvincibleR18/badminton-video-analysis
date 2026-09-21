# Arducam OV9281 — retired

The **previous** match camera: a monochrome OV9281 USB module, replaced by the
Arducam B0445 in September 2026. Nothing here is imported by the pipeline, and
**none of these scripts can drive the B0445.**

They open a USB video device through macOS AVFoundation. The B0445 connects by
ribbon cable to a Raspberry Pi and has no USB plug, so there is nothing for them to
open. Every resolution and frame rate quoted inside them is this old camera's.

See [`../arducam_b0445/`](../arducam_b0445/) for the camera actually in use.

## What is here

| file | what it does |
| --- | --- |
| `arducam.py` | finds and opens the USB camera; shared by the rest |
| `live_view.py` | live view — `r` records a clip, `s` saves a still, `q` quits |
| `camera_check.py` | live focus score, for setting an M12 lens by hand |
| `check_colour.py` | decides whether the sensor is colour or monochrome |

Clips and stills land in `clips/`, which is gitignored.

## Kept for two things worth reusing

**The focus score in `camera_check.py`.** It measures how sharp the picture is by
how strongly brightness changes between neighbouring pixels — a blurred picture has
gentle changes, a sharp one has abrupt ones — and displays it live. Both cameras have
a manual M12 lens that is set by turning the barrel, and watching a number climb is a
far better way to find the sharpest point than judging a picture by eye.

**The threading split in `live_view.py`.** One thread does nothing but take frames
from the camera; a separate one does nothing but draw them. Drawing a window on
macOS costs about 10 ms per frame, and with both jobs on one thread that cost is
paid out of the camera's time — which halved a 100 fps camera to 50.

## The one lesson that carries over

**Stamp a clip with the frame rate actually achieved, not the rate requested.** A clip
recorded at 96 fps but labelled 100 plays slightly fast; one that dropped to 10 fps and
still claimed 100 plays ten times too fast. Every speed and direction measurement the
pipeline makes is per frame, so a wrong rate silently corrupts all of them.

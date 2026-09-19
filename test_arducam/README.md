# Camera rig

Bringing up the match camera. Nothing here is imported by the pipeline.

## The camera

**Arducam B0445**, ordered September 2026. Everything below is from the datasheet -
the module is not in hand and none of it is measured yet.

| | |
|---|---|
| sensor | Sony IMX296, **colour**, global shutter, 1/2.9", 3.45 um pixels |
| resolution | 1456x1088 (1.58 MP), 4:3 |
| frame rate | 60 fps at full resolution; higher only on a cropped region |
| connection | **MIPI CSI-2 ribbon cable, not USB** |
| cables in the box | 15-pin and 22-pin, so it fits both Pi 4 and Pi 5 |
| lens | M12 mount, 6 mm F/2.0, manual focus - 45 deg horizontal, 33 deg vertical |
| software | libcamera / Picamera2 on Raspberry Pi OS, no extra driver |

A ribbon-cable camera has no USB plug, so **it cannot be connected to the laptop at
all**. Whatever records match footage is now a Raspberry Pi.

## Two things to settle before shooting

**The bundled 6 mm lens is too narrow for a court.** The sensor is 1456 x 3.45 um =
5.0 mm wide, so its horizontal field of view is 2 x atan(5.0 / (2 x 6)) = 45 deg. A
field that wide spans the court's 6.10 m width only at 7.4 m from it, which is more
run-back than a hall usually leaves behind a baseline. A 2.8 mm M12 lens gives 84 deg
and spans 6.10 m at 3.4 m. The mount is standard M12, so the lens is a cheap separate
swap - and a wider lens bows straight lines outward, which `court_detection` cannot
tolerate without a one-time chessboard calibration, so budget for that either way.

**The frame is 4:3 and the shuttle network wants 16:9.** Every frame is scaled to
512x288 before detection. Squashing 1456x1088 into that compresses the vertical axis
33% more than the horizontal, a distortion the network never saw in training, so the
16:9 frame has to be cut out of the 4:3 one: 1456x819, which costs 269 rows.

## What this folder holds

Scripts written for the **previous** camera - a monochrome OV9281 USB module, now
retired. They open a USB video device through macOS AVFoundation, so none of them can
drive the B0445, and the resolutions and frame rates quoted in them are that camera's.
They are kept only for the parts worth reusing on the Pi: the Laplacian-variance focus
score for setting an M12 lens by hand, and the separation of a thread that only drains
the camera from a thread that only draws the preview.

| file | what it does |
| --- | --- |
| `arducam.py` | finds and opens the USB camera; shared by the rest |
| `live_view.py` | live view - `r` records a clip, `s` saves a still, `q` quits |
| `camera_check.py` | live focus score, for setting the M12 lens by hand |
| `check_colour.py` | decides whether the sensor is colour or monochrome |

Clips and stills land in `clips/`, which is gitignored.

## The one lesson that carries over

**Stamp a clip with the frame rate actually achieved, not the rate requested.** A clip
recorded at 96 fps but labelled 100 plays slightly fast; one that dropped to 10 fps and
still claimed 100 plays ten times too fast. Every speed and direction measurement the
pipeline makes is per frame, so a wrong rate silently corrupts all of them.

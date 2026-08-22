# Arducam test rig

Bringing up the Arducam global-shutter USB camera. Nothing here is imported by the
pipeline; it exists to prove the camera works and to get the lens and exposure right
before any real footage is shot.

## Scripts

| file | what it does |
| --- | --- |
| `arducam.py` | finds and opens the camera; shared by the rest |
| `live_view.py` | live view - `r` records a clip, `s` saves a still, `q` quits |
| `camera_check.py` | live focus score, for setting the M12 lens by hand |
| `check_colour.py` | decides whether the sensor is colour or monochrome |

```sh
venv/bin/python test_arducam/live_view.py
```

Clips and stills land in `clips/`, which is gitignored.

## What arrived

The module reports itself over USB as:

```
Arducam OV9281 USB Camera   serial UC762   vendor 0x0c45 (Sonix)
```

**This is the monochrome OV9281, not the colour OV9782 that was ordered.** Two
independent things agree on that. A face in frame reads at saturation 13 out of 255,
where a colour sensor puts skin at 80-140. And the small amount of chroma present is
as strong away from brightness edges as on them - real colour clusters on coloured
objects, JPEG ringing clusters on edges, and noise is flat everywhere. It is flat.

Modes offered: 320x240, 640x480, 800x600, 1280x720, 1280x800, each at 100 or 120 fps.
It negotiates at USB 2.0 speed (480 Mb/s) through the JST-to-USB-A lead, enough for
1280x800 at 100 fps but with no headroom, so avoid hubs.

## Three things learned the hard way

**Device indices move.** AVFoundation renumbered the camera from index 1 to index 0
inside one session, with an iPhone Continuity Camera taking the other slot - opening
index 1 blindly captured from the phone. `open_camera` probes for a device offering
1280x800 instead of trusting an index.

**Auto-exposure eats the frame rate.** In a dim room the camera stretches its shutter
to about 93 ms per frame and delivery collapses to roughly 10 fps, smearing anything
that moves. Asking for 100 fps explicitly via `CAP_PROP_FPS` forces exposure back down
to ~10 ms and the full rate returns. For shuttle tracking the target is 1-4 ms, which
needs bright hall lighting on top of the frame-rate request.

**Clips must be stamped with the rate actually achieved**, not the rate requested. A
clip recorded at 96 fps but labelled 100 plays slightly fast; one that dropped to 10
fps and still claimed 100 plays ten times too fast.

## Still to do

The wide M12 lens bows straight lines outward (barrel distortion). `court_detection`
maps the court to a flat rectangle, and that maths assumes straight lines stay
straight, so this camera needs a one-time chessboard calibration before its footage
can be used for court geometry.

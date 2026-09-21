# Camera

Bringing up the camera that shoots match footage. Nothing in here is imported by the
pipeline — it only produces the video the pipeline later reads.

| folder | camera | state |
| --- | --- | --- |
| [`arducam_b0445/`](arducam_b0445/) | Arducam B0445 — Sony IMX296, colour, global shutter, 1456x1088 at 60 fps, on a Raspberry Pi | **in use** |
| [`arducam_ov9281/`](arducam_ov9281/) | Arducam OV9281 — monochrome, USB, opened directly from the Mac | retired |

The change between them is bigger than a change of sensor. The OV9281 plugged into the
laptop over USB, so one script on the Mac both drove the camera and saved the video.
The B0445 connects by ribbon cable, which no laptop has a socket for, so the camera now
hangs off a Raspberry Pi: the Pi encodes the picture and sends it over Wi-Fi, and the
Mac only watches and records what arrives.

Start at [`arducam_b0445/README.md`](arducam_b0445/README.md) — it has the full
setup and the steps for a recording session.

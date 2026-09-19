"""Finding and opening the RETIRED Arducam OV9281 global-shutter USB camera.

This drives the mono USB module the project started with, not the Arducam B0445
now in use. The B0445 is a MIPI CSI-2 ribbon-cable camera with no USB plug: it
attaches only to a Raspberry Pi and is driven by libcamera/Picamera2, so nothing
in this file can open it, and every resolution and frame rate below is the old
camera's. Kept for `sharpness`, which is camera-agnostic.

AVFoundation renumbers capture devices between calls - the Arducam has been
seen at index 0 and index 1 in the same session, with an iPhone Continuity
Camera taking the other slot - so the device is found by the resolution it
offers rather than by a fixed index.
"""
import cv2

WIDTH, HEIGHT, FPS = 1280, 800, 100
MAX_INDEX = 5


def open_camera(width=WIDTH, height=HEIGHT, fps=FPS):
    """Return a VideoCapture on the first device offering the given mode.

    Setting the frame rate matters as much as the resolution: left to itself
    the camera stretches its exposure to brighten a dim scene, which drags
    delivery down to about 10 fps and smears anything moving.
    """
    silent = False
    for index in range(MAX_INDEX):
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        ok, frame = cap.read()
        if ok and (frame.shape[1], frame.shape[0]) == (width, height):
            print(f"camera on device {index}, {width}x{height} requested at {fps} fps")
            return cap
        # A device that opens but hands back nothing is the wedge described below,
        # and is worth telling apart from no device being there at all.
        silent = silent or not ok
        cap.release()

    if silent:
        raise SystemExit(
            "a camera opened but handed back no frames. The USB link wedges now and "
            "then - macOS keeps listing the name while nothing comes down the wire. "
            "Unplug the camera and plug it back in; if the name persists and it still "
            "gives nothing, run 'sudo killall VDCAssistant' to reset the camera daemon."
        )
    raise SystemExit(
        f"no device offered {width}x{height}. Is the Arducam plugged in, and has "
        "the terminal been granted camera access in System Settings > Privacy?"
    )


def sharpness(frame):
    """Variance of the Laplacian: higher means crisper edges, so better focus."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(grey, cv2.CV_64F).var()


def make_writer(path, rate, size):
    """Open a video file for writing, preferring H.264 so it plays anywhere."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), rate, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise SystemExit(f"could not open a video writer for {path}")


def crop_to_16_9(frame):
    """Centre-crop to 16:9, the shape the rest of the pipeline expects.

    The camera's only fast mode is 1280x800, which is 16:10. Its native 1280x720
    mode delivers 10.7 fps where 1280x800 gives 97 - measured back to back in one
    session - so 16:9 has to be cut out of the taller frame rather than asked for.

    Cropping rather than resizing is the point: shuttle_detection/heatmaps.py
    scales every frame to 512x288, which is 16:9. Squashing 1280x800 into that
    compresses the vertical axis 11% more than the horizontal, a distortion
    TrackNet never saw in training. Taking 40 rows off the top and bottom costs a
    little vertical view and leaves the geometry honest.
    """
    height, width = frame.shape[:2]
    wanted = width * 9 // 16
    if height <= wanted:
        return frame
    top = (height - wanted) // 2
    return frame[top:top + wanted]

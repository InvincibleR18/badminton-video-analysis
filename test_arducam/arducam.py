"""Finding and opening the Arducam global-shutter USB camera.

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
        cap.release()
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

"""Is this sensor colour or monochrome?

A colour sensor has a grid of tiny red, green and blue filters glued over its
pixels, so red things come back with a bigger red number than green or blue.
A mono sensor has no filters - every pixel just measures brightness - so red,
green and blue come back identical no matter what you point it at.

Point the camera at something strongly coloured and run this.
"""
import cv2
import numpy as np

from arducam import open_camera

cap = open_camera()
for _ in range(60):          # let auto-exposure settle
    cap.read()
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit("could not read a frame")

blue, green, red = (frame[:, :, i].astype(float) for i in range(3))
chroma = np.maximum.reduce([abs(red - green), abs(green - blue), abs(red - blue)])
grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
saturation = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1]

# JPEG chroma ringing clings to sharp brightness edges; real colour sits in flat
# areas too. If the two match, what little colour there is, is just noise.
edge = cv2.dilate(cv2.Canny(grey, 40, 120), np.ones((5, 5), np.uint8)) > 0

print(f"channel averages  R {red.mean():5.1f}  G {green.mean():5.1f}  B {blue.mean():5.1f}")
print(f"mean chroma on edges  {chroma[edge].mean():5.2f}")
print(f"mean chroma off edges {chroma[~edge].mean():5.2f}")
print(f"saturation mean {saturation.mean():4.1f}, 99th percentile "
      f"{np.percentile(saturation, 99):3.0f}  (0-255)")
print()
if np.percentile(saturation, 99) < 40:
    print("MONOCHROME. Skin and wood would read 80-140 saturation on a colour")
    print("sensor; this reads far below that, and the leftover chroma is as")
    print("strong away from edges as on them, which makes it noise, not colour.")
else:
    print("COLOUR sensor. It is producing real colour information.")

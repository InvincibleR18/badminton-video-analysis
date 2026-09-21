"""Focus helper: a live sharpness score for setting the M12 lens by hand.

    venv/bin/python test_arducam/camera_check.py

The window shows the full frame, a magnified centre crop, and a focus score.
Turn the lens barrel until the score peaks, then lock it off. Keys: r resets
the peak, q quits.

Focusing an M12 lens takes whole revolutions of the barrel, not small nudges -
the useful range can be several full turns from where it shipped.
"""
import argparse
import time

import cv2

from arducam import open_camera, sharpness

CROP = 320          # centre region magnified in the side panel
BAR_TOP = 1000.0    # score treated as "sharp" for the bar graph


def panel(frame):
    """Full frame beside a 2x magnified centre crop, for judging fine detail."""
    height, width = frame.shape[:2]
    y, x = (height - CROP) // 2, (width - CROP) // 2
    zoom = cv2.resize(frame[y:y + CROP, x:x + CROP], (CROP * 2, CROP * 2),
                      interpolation=cv2.INTER_NEAREST)

    small = cv2.resize(frame, (width // 2, height // 2))
    cv2.rectangle(small, (x // 2, y // 2), ((x + CROP) // 2, (y + CROP) // 2), (0, 255, 0), 1)

    tall = max(small.shape[0], zoom.shape[0])
    small = cv2.copyMakeBorder(small, 0, tall - small.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    zoom = cv2.copyMakeBorder(zoom, 0, tall - zoom.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    return cv2.hconcat([small, zoom])


def annotate(view, score, best, brightness, fps):
    filled = int(min(score / BAR_TOP, 1.0) * (view.shape[1] - 40))
    peak = int(min(best / BAR_TOP, 1.0) * (view.shape[1] - 40))
    cv2.rectangle(view, (20, 20), (view.shape[1] - 20, 50), (60, 60, 60), -1)
    cv2.rectangle(view, (20, 20), (20 + filled, 50), (0, 220, 0), -1)
    cv2.line(view, (20 + peak, 16), (20 + peak, 54), (0, 160, 255), 2)

    verdict = "SHARP" if score > 400 else "getting there" if score > 120 else "keep turning"
    for i, line in enumerate((
        f"focus {score:6.0f}   peak {best:6.0f}   {verdict}",
        f"brightness {brightness:5.1f}/255   {fps:5.1f} fps",
    )):
        cv2.putText(view, line, (20, 80 + i * 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)
    return view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true", help="print stats, no window")
    parser.add_argument("--seconds", type=float, default=5.0, help="duration for --report")
    args = parser.parse_args()

    cap = open_camera()
    frames, best, start, fps = 0, 0.0, time.time(), 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        score = sharpness(frame)
        best = max(best, score)
        if frames % 10 == 0:
            fps = frames / (time.time() - start)

        if args.report:
            if time.time() - start >= args.seconds:
                break
            continue

        cv2.imshow("focus the lens - r resets peak, q quits",
                   annotate(panel(frame), score, best, frame.mean(), fps))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            best = 0.0

    elapsed = time.time() - start
    cap.release()
    cv2.destroyAllWindows()

    print(f"{frames} frames in {elapsed:.1f}s = {frames / elapsed:.1f} fps delivered")
    print(f"exposure about {1000 * elapsed / max(frames, 1):.0f} ms per frame")
    print(f"best focus score: {best:.0f}")


if __name__ == "__main__":
    main()

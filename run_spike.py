import csv
import os

import cv2
import numpy as np

from utils import sample_frames
from court_detection import (
    BACKGROUND_SAMPLING,
    isolate_static_background_median,
    create_line_mask_by_local_contrast,
    detect_line_segments_hough,
    merge_collinear_segments,
    select_court_boundary,
    court_model_lines,
    net_foot_line,
    CourtCalibrationError,
)

VIDEO_PATH = "TrackNetV2_dataset/Professional/match1/video/1_01_00.mp4"
OUT_DIR = "out/court_detection"


def save_frames(frames, out_dir: str, prefix: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for i, frame in enumerate(frames):
        cv2.imwrite(f"{out_dir}/{prefix}_{i:02d}.png", frame)


def draw_infinite_line(image, a: float, b: float, c: float, color, thickness=2) -> None:
    """Draw a*x + b*y + c = 0 clipped to the image borders."""
    height, width = image.shape[:2]
    points = []
    if abs(b) > 1e-9:
        for x in (0.0, width - 1.0):
            points.append((x, -(a * x + c) / b))
    if abs(a) > 1e-9:
        for y in (0.0, height - 1.0):
            points.append((-(b * y + c) / a, y))
    inside = [
        p for p in points if -1 <= p[0] <= width and -1 <= p[1] <= height
    ]
    if len(inside) >= 2:
        p0, p1 = inside[0], inside[-1]
        cv2.line(
            image,
            (int(round(p0[0])), int(round(p0[1]))),
            (int(round(p1[0])), int(round(p1[1]))),
            color,
            thickness,
        )


def zoom_panels(image, points, half: int = 55, scale: int = 4):
    """Crops around each point, magnified and laid out side by side."""
    height, width = image.shape[:2]
    panels = []
    for i, (x, y) in enumerate(points):
        cx, cy = int(round(x)), int(round(y))
        x0, y0 = max(0, cx - half), max(0, cy - half)
        crop = image[y0 : min(height, cy + half), x0 : min(width, cx + half)]
        if crop.size == 0:
            continue
        panel = cv2.resize(crop, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_NEAREST)
        cv2.putText(panel, f"corner {i}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)
        panels.append(cv2.copyMakeBorder(panel, 2, 2, 2, 2,
                                         cv2.BORDER_CONSTANT, value=(60, 60, 60)))
    tallest = max(p.shape[0] for p in panels)
    padded = [
        cv2.copyMakeBorder(p, 0, tallest - p.shape[0], 0, 0,
                           cv2.BORDER_CONSTANT, value=(20, 20, 20))
        for p in panels
    ]
    return np.hstack(padded)


def main():
    bg_dir = f"{OUT_DIR}/background"
    frames = sample_frames(VIDEO_PATH, **BACKGROUND_SAMPLING)
    save_frames(frames, f"{bg_dir}/inputs", "input_frame")

    bg = isolate_static_background_median(frames)
    cv2.imwrite(f"{bg_dir}/background.png", bg)
    print(f"saved {bg_dir}/background.png + {len(frames)} input frames to {bg_dir}/inputs/")

    mask_dir = f"{OUT_DIR}/mask"
    os.makedirs(mask_dir, exist_ok=True)
    mask = create_line_mask_by_local_contrast(bg)
    cv2.imwrite(f"{mask_dir}/mask.png", mask)
    print(f"saved {mask_dir}/mask.png")

    lines_dir = f"{OUT_DIR}/lines"
    os.makedirs(lines_dir, exist_ok=True)
    segments = detect_line_segments_hough(mask)
    overlay = bg.copy()
    for x1, y1, x2, y2 in segments:
        cv2.line(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.imwrite(f"{lines_dir}/lines.png", overlay)
    print(f"saved {lines_dir}/lines.png ({len(segments)} segments)")

    merged = merge_collinear_segments(segments, mask)
    merged_overlay = bg.copy()
    for line in merged:
        (x1, y1), (x2, y2) = line.extent
        cv2.line(
            merged_overlay,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            (0, 255, 255),
            2,
        )
    cv2.imwrite(f"{lines_dir}/merged_lines.png", merged_overlay)
    print(f"saved {lines_dir}/merged_lines.png ({len(merged)} lines)")

    csv_path = f"{lines_dir}/merged_lines.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["index", "angle_deg", "x1", "y1", "x2", "y2", "length_px",
             "n_segments", "support_px", "coverage", "a", "b", "c"]
        )
        for i, line in enumerate(merged):
            (x1, y1), (x2, y2) = line.extent
            writer.writerow([
                i,
                round(np.degrees(np.arctan2(-line.a, line.b)) % 180, 2),
                round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                round(float(np.hypot(x2 - x1, y2 - y1)), 1),
                line.n_segments,
                round(line.support_px, 1),
                round(line.coverage, 3),
                round(line.a, 6), round(line.b, 6), round(line.c, 3),
            ])
    print(f"saved {csv_path}")

    court_dir = f"{OUT_DIR}/court"
    os.makedirs(court_dir, exist_ok=True)
    court = select_court_boundary(merged, mask)

    overlay = bg.copy()
    for axis, value, start, end in court_model_lines():
        steps = np.linspace(start, end, 60)
        pts = (
            np.column_stack([np.full(60, value), steps])
            if axis == "x"
            else np.column_stack([steps, np.full(60, value)])
        )
        projected = cv2.perspectiveTransform(
            pts.reshape(-1, 1, 2).astype(np.float64), court.homography
        ).reshape(-1, 2)
        cv2.polylines(
            overlay, [projected.round().astype(np.int32)], False, (0, 255, 255), 1
        )
    # The net's foot, in magenta: on the court plane, so the homography reaches
    # it. It marks the halfway line dividing the near half from the far half.
    axis, value, start, end = net_foot_line()
    steps = np.linspace(start, end, 60)
    pts = np.column_stack([steps, np.full(60, value)])
    projected = cv2.perspectiveTransform(
        pts.reshape(-1, 1, 2).astype(np.float64), court.homography
    ).reshape(-1, 2)
    cv2.polylines(overlay, [projected.round().astype(np.int32)], False, (255, 0, 255), 2)

    for i, (x, y) in enumerate(court.corners):
        cv2.circle(overlay, (int(round(x)), int(round(y))), 6, (0, 0, 255), -1)
        cv2.putText(overlay, str(i), (int(x) + 10, int(y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(overlay, "yellow = predicted court lines, white = real paint",
                (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(overlay, "magenta = net FOOT (on the floor). net TOP is 1.55m up,",
                (18, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    cv2.putText(overlay, "off the court plane, so this homography cannot place it.",
                (18, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    cv2.imwrite(f"{court_dir}/court.png", overlay)

    # Magnified corners, so any gap between prediction and paint is visible
    # rather than lost in a 1px line at full frame scale.
    cv2.imwrite(f"{court_dir}/court_corners_zoom.png",
                zoom_panels(overlay, court.corners, half=55, scale=4))

    far, near, left, right = court.boundary_lines
    print(f"saved {court_dir}/court.png")
    print(f"  score={court.score:.1%}  runner-up={court.runner_up_score:.1%}")
    print(f"  far boundary   y~{(far.extent[0][1] + far.extent[1][1]) / 2:.1f}")
    print(f"  near boundary  y~{(near.extent[0][1] + near.extent[1][1]) / 2:.1f}")
    print(f"  corners (far-L, far-R, near-R, near-L):")
    for x, y in court.corners:
        print(f"    ({x:7.1f}, {y:7.1f})")


if __name__ == "__main__":
    main()

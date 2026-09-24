from __future__ import annotations

import csv
import json
import os

import cv2
import numpy as np

from player_pose import JOINT_NAMES, PersonPose, PlayerPoses
from shuttle_detection import ShuttlePeak


def sample_frames(
    video_path: str, n_samples: int = 40, start_frac: float = 0.0, end_frac: float = 1.0
) -> list[np.ndarray]:
    """Sample n_samples frames evenly spaced within [start_frac, end_frac] of the
    clip's duration. Defaults to the whole clip; narrow the range to avoid
    low-motion stretches (e.g. pre-serve setup) that would otherwise be
    over-represented relative to how little they actually vary."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = int(start_frac * (total - 1))
    end = int(end_frac * (total - 1))
    idxs = np.linspace(start, end, min(n_samples, end - start + 1)).astype(int)

    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


def read_all_frames(video_path: str) -> list[np.ndarray]:
    """Every frame of the clip, in order.

    sample_frames spreads a fixed number of samples over the clip, which is what
    building a background image wants. Finding the shuttle wants the opposite:
    consecutive frames, because a fast shuttle is barely visible in any single
    frame and is identified by how it moves from one frame to the next.

    Holds the whole clip in memory: about 1.8 GB for 650 frames of 1280x720.
    Fine for one rally, not for a whole match.

    Raises when nothing could be read, rather than returning an empty list. OpenCV
    reports a path it cannot open the same way it reports the end of a video - by
    returning no frame - so a misspelt path comes back from here as a clip with no
    frames in it, and the caller's first look at frame zero then fails with an index
    error naming neither the file nor the reason (GUIDELINES 12).
    """
    cap = cv2.VideoCapture(video_path)
    opened = cap.isOpened()
    frames = []
    while opened:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        missing = "" if os.path.exists(video_path) else " - the file does not exist"
        raise ValueError(f"no frames could be read from {video_path}{missing}")
    return frames


def write_shuttle_track(path: str, track: list[ShuttlePeak]) -> None:
    """One row per frame: where the shuttle was and how sure the detector was.

    Rounded, because the detector reports on a grid a couple of pixels wide and
    printing more digits than that suggests a precision it does not have.
    """
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "x", "y", "confidence"])
        for peak in track:
            out.writerow([peak.frame, round(peak.x, 1), round(peak.y, 1),
                          round(peak.confidence, 4)])


def read_shuttle_track(path: str) -> list[ShuttlePeak]:
    """Read back what write_shuttle_track wrote.

    Finding the shuttle takes minutes and the steps after it take seconds, so
    keeping the track on disk is what makes those steps worth iterating on.
    """
    with open(path) as f:
        return [
            ShuttlePeak(int(row["frame"]), float(row["x"]), float(row["y"]),
                        float(row["confidence"]))
            for row in csv.DictReader(f)
        ]


# Two rows per frame, near then far, whether or not the player was found. A row per
# player only when present would make a missing player indistinguishable from a
# missing frame, and missing players are the thing this file is used to diagnose.
_POSE_HEADER = (
    ["frame", "role", "present", "carried", "n_on_court", "x1", "y1", "x2", "y2"]
    + [f"{name}_{suffix}" for name in JOINT_NAMES for suffix in ("x", "y", "score")]
)


def write_player_poses(path: str, players: list[PlayerPoses]) -> None:
    """Both players' joints for every frame, in the video's pixels.

    Pixels rather than fractions of the frame, so this lines up with the shuttle
    track and the court homography without conversion. The one model that wants
    fractions converts them itself, where that requirement belongs.
    """
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(_POSE_HEADER)
        for entry in players:
            for role, person, carried in (
                ("near", entry.near, entry.near_carried),
                ("far", entry.far, entry.far_carried),
            ):
                row = [entry.frame, role, int(person is not None), int(carried),
                       entry.n_on_court]
                if person is None:
                    out.writerow(row + [""] * (len(_POSE_HEADER) - len(row)))
                    continue
                row += [round(v, 1) for v in person.box]
                for (x, y), score in zip(person.joints, person.joint_scores):
                    row += [round(float(x), 1), round(float(y), 1), round(float(score), 4)]
                out.writerow(row)


def read_player_poses(path: str) -> list[PlayerPoses]:
    """Read back what write_player_poses wrote.

    The joint models take minutes per clip, the same as the shuttle network, so the
    same caching argument applies: everything after this stage is worth iterating on
    only if it does not have to be re-run.
    """
    def person(row) -> PersonPose | None:
        if row["present"] != "1":
            return None
        return PersonPose(
            box=tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2")),
            joints=np.array([[float(row[f"{n}_x"]), float(row[f"{n}_y"])]
                             for n in JOINT_NAMES]),
            joint_scores=np.array([float(row[f"{n}_score"]) for n in JOINT_NAMES]),
        )

    by_frame: dict[int, dict] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            entry = by_frame.setdefault(frame, {"n_on_court": int(row["n_on_court"])})
            entry[row["role"]] = person(row)
            entry[f"{row['role']}_carried"] = row["carried"] == "1"

    return [
        PlayerPoses(frame=frame, near=entry["near"], far=entry["far"],
                    near_carried=entry["near_carried"],
                    far_carried=entry["far_carried"],
                    n_on_court=entry["n_on_court"])
        for frame, entry in sorted(by_frame.items())
    ]


def rally_labels_path(video_path: str) -> str:
    """Where a clip's hand-made labels live: beside the clip, under the clip's own
    name.

        .../rec_1_rallies/rally_01.mp4  ->  .../rec_1_rallies/rally_01.labels.json
        .../match1/video/1_01_00.mp4    ->  .../match1/video/1_01_00.labels.json

    The rule asks nothing of the folder, so a clip is labellable wherever it sits.
    This replaced a rule that wrote into a labels folder beside a folder called
    video, which is how the TrackNet dataset is laid out and nothing else is: a
    rally cut from a session recording lands in <session>_rallies/ and had no such
    folder, so it could not be labelled at all without building one by hand for
    every session. The TrackNet labels were moved to this rule rather than kept
    working under the old one, so there is a single convention and no code anywhere
    asks which dataset a clip came from.

    The .labels.json suffix rather than a plain .json leaves the clip's name free for
    other per-clip files later without either of them having to move again, and says
    what the file is when read in a folder listing next to the clip.

    Total: every video path has a label path, and this never raises. A clip with no
    labels yet is one whose label file does not exist, which is the caller's check -
    it is not a clip the rule cannot describe.
    """
    return os.path.splitext(os.path.normpath(video_path))[0] + ".labels.json"


def write_rally_labels(path: str, labels: dict) -> None:
    """Save a clip's labels: its frame count, the marks in frame order, and how the
    rally ended.

    One mark per line rather than the standard JSON layout, which spreads each mark
    over five lines and makes a rally of twenty hits unreadable by eye. Written to a
    temporary file and then renamed over the real one, so a crash part-way through a
    save leaves the previous labels intact instead of half a file.
    """
    lines = ",\n".join(f"    {json.dumps(mark)}" for mark in labels["marks"])
    marks = "[\n" + lines + "\n  ]" if lines else "[]"
    text = (
        "{\n"
        f'  "frames": {labels["frames"]},\n'
        f'  "marks": {marks},\n'
        f'  "result": {json.dumps(labels["result"])},\n'
        f'  "winner": {json.dumps(labels["winner"])}\n'
        "}\n"
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".saving"
    with open(temporary, "w") as f:
        f.write(text)
    os.replace(temporary, path)


def read_rally_labels(path: str) -> dict:
    """Read back what write_rally_labels wrote."""
    with open(path) as f:
        return json.load(f)

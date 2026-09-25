"""Check the pipeline's hits against the hand labels.

    venv/bin/python -m evaluate.evaluate_hits

Every clip with a label file (made with annotate/label_rally.py) is checked, so a newly
labelled clip is picked up without editing anything here.

TWO WAYS OF FINDING HITS, compared separately.

    motion  The trajectory rule in hit_detection: a hit is where the shuttle's path
            turns, changes speed, or falls and then rises. It says when, not who - the
            player for each motion hit is the model's verdict at that frame. Its last
            hit is the pipeline's landing, so that one is taken out of the hit
            comparison and checked as a landing instead.
    model   kwyoke's hit model used as a detector on its own. It gives a probability
            of a hit for every frame; frames in a row where near + far is above
            MODEL_HIT_THRESHOLD form a run, a run of at least MODEL_HIT_MIN_RUN_FRAMES
            is one hit, placed at the run's first frame, and the player is read around
            the run's most player-confident frame. See detect_model_hits.

HOW A DETECTION IS SCORED. A detected hit is correct if it is within
HIT_TOLERANCE_SECONDS of a labelled hit (the serve counts as a hit). Each detection
pairs with at most one label and each label with at most one detection, closest pairs
first, so one detection cannot count for two labels. Labels left without a detection
are missed; detections left without a label are extra. Of the correct ones, the report
counts how many name the right player. The motion landing must be exactly the
labelled landing frame. Net hits are listed but not compared - nothing in the pipeline
detects them yet.

For every labelled hit it also records which methods found it - both, motion only,
model only, or neither. That says whether the two fail on the same hits, where
combining them cannot help, or on different ones, where one can cover for the other.

WHAT IT READS. The label files; the shuttle track and poses the pipeline saved under
out/<clip>/, so a clip must have been through run_pipeline.py once; and the frame
size and frame rate from the video's header. Motion hits and the model's output are
recomputed with the current code rather than read from the pipeline's last run, so the
report cannot describe a version of the code that no longer exists.

WHAT IT WRITES, under out/evaluation/:

    hits.csv      one row per labelled mark and per detection that matched no label:
                  what was labelled, what each method found for it, and whether that
                  was right
    summary.csv   the count tables, one under another - motion, model, and which
                  method found each labelled hit - each with a row per clip and one
                  for all clips

The terminal gets the counts as tables.
"""

from __future__ import annotations

import csv
import os
from typing import NamedTuple

import cv2

from hit_attribution import (
    attribute_hit_events,
    build_feature_frames,
    detect_model_hits,
    load_hit_classifier,
    predict_hit_classes,
    window_features,
    window_frame_numbers,
)
from hit_detection import find_events, find_landing
from run_pipeline import DATASET_ROOT, OUT_ROOT, clip_label
from utils import (
    rally_labels_path,
    read_player_poses,
    read_rally_labels,
    read_shuttle_track,
)

HITS_CSV = f"{OUT_ROOT}/evaluation/hits.csv"
SUMMARY_CSV = f"{OUT_ROOT}/evaluation/summary.csv"

# How far a detected hit may be from the labelled frame and still count. 0.15 s is 4
# frames at both 25 and 29.97 frames a second, the two rates in the dataset. Kept in
# seconds so a clip at another rate gets the same time rather than the same count of
# frames - 4 frames of a 100 fps camera would be 0.04 s.
#
# Why 4 frames is safe: the closest two labelled hits in the dataset are 11 frames
# apart, so a window of 4 either side of one hit never reaches the next, and a
# detection cannot be close enough to two hits to be credited to the wrong one. Who
# hit the shuttle does not change within 4 frames, which is what the hits are used for.
# The landing gets no such allowance: its frame decides where the shuttle is read,
# and a shuttle still falling is in a different place.
HIT_TOLERANCE_SECONDS = 0.15

HITS_FIELDS = ["clip", "labelled", "frame", "player",
               "motion_frame", "motion_player", "motion_result", "motion_offset",
               "motion_right_player",
               "model_frame", "model_player", "model_result", "model_offset",
               "model_right_player",
               "found_by"]

# The count tables, as (title, [(heading, field of summary_row)]). The same tables go
# to the terminal and, one under another, to summary.csv.
#
# Titles are kept no longer than a clip name. In summary.csv a title shares the first
# column with the clip names, and a spreadsheet makes a column as wide as its longest
# entry, so one long title widens the whole column.
SUMMARY_TABLES = [
    ("MOTION HITS", [("labelled", "labelled_hits"), ("correct", "motion_correct"),
                     ("right player", "motion_right_player"),
                     ("missed", "motion_missed"), ("extra", "motion_extra"),
                     ("landing", "motion_landing")]),
    ("MODEL HITS", [("labelled", "labelled_hits"), ("correct", "model_correct"),
                    ("right player", "model_right_player"),
                    ("missed", "model_missed"), ("extra", "model_extra")]),
    ("FOUND BY (any player named)",
     [("labelled", "labelled_hits"), ("both", "found_by_both"),
      ("motion only", "found_by_motion_only"), ("model only", "found_by_model_only"),
      ("neither", "found_by_neither")]),
]


class Detection(NamedTuple):
    """One detected hit and the player named for it: near, far or nohit."""

    frame: int
    player: str


class ClipResult(NamedTuple):
    """Everything the report says about one clip."""

    clip: str
    tolerance: int                      # frames
    marks: list[dict]                   # every labelled mark, in frame order
    hits: list[dict]                    # the labelled serve and hits
    labelled_landing: int | None
    motion: list[Detection]             # motion hits, landing taken out
    motion_pairs: dict[int, int]        # index into hits -> index into motion
    motion_landing: int | None
    model: list[Detection]
    model_pairs: dict[int, int]
    source: str = ""                    # the collection, for the subtotal rows


def pair_hits(labelled: list[int], detected: list[int], tolerance: int) -> dict[int, int]:
    """Pair labelled hit frames with detected ones: index into labelled -> index into
    detected.

    Closest pairs are taken first, and a label or detection already paired is not
    used again. Where one detection is equally close to two labels, the earlier label
    gets it.
    """
    candidates = sorted(
        (abs(d - l), l, i, j)
        for i, l in enumerate(labelled)
        for j, d in enumerate(detected)
        if abs(d - l) <= tolerance
    )
    pairs: dict[int, int] = {}
    for _, _, i, j in candidates:
        if i not in pairs and j not in pairs.values():
            pairs[i] = j
    return pairs


def evaluate_clip(clip: str, labels: dict, tolerance: int, motion: list[Detection],
                  motion_landing: int | None, model: list[Detection],
                  source: str = "") -> ClipResult:
    """Score one clip's motion hits, motion landing and model hits against its labels.

    motion must not include the landing: it is scored as a landing, not as a hit.
    """
    marks = sorted(labels["marks"], key=lambda m: m["frame"])
    hits = [m for m in marks if m["kind"] in ("serve", "hit")]
    landing = next((m["frame"] for m in marks if m["kind"] == "landing"), None)

    hit_frames = [h["frame"] for h in hits]
    return ClipResult(
        clip=clip, tolerance=tolerance, marks=marks, hits=hits, labelled_landing=landing,
        motion=motion,
        motion_pairs=pair_hits(hit_frames, [d.frame for d in motion], tolerance),
        motion_landing=motion_landing,
        model=model,
        model_pairs=pair_hits(hit_frames, [d.frame for d in model], tolerance),
        source=source,
    )


def method_counts(hits: list[dict], detected: list[Detection],
                  pairs: dict[int, int]) -> dict:
    """Correct, right player, missed and extra for one method on one clip, plus the
    frame offset of every correct pair (detected minus labelled)."""
    return {
        "labelled": len(hits),
        "correct": len(pairs),
        "right_player": sum(detected[j].player == hits[i]["player"]
                            for i, j in pairs.items()),
        "missed": len(hits) - len(pairs),
        "extra": len(detected) - len(pairs),
        "offsets": [detected[j].frame - hits[i]["frame"] for i, j in pairs.items()],
    }


def found_by(r: ClipResult, i: int) -> str:
    """Which methods found labelled hit i: both, motion only, model only or neither."""
    motion, model = i in r.motion_pairs, i in r.model_pairs
    if motion and model:
        return "both"
    if motion:
        return "motion only"
    return "model only" if model else "neither"


def agreement_counts(r: ClipResult) -> dict[str, int]:
    """How many labelled hits each combination of methods found."""
    found = [found_by(r, i) for i in range(len(r.hits))]
    return {name: found.count(name)
            for name in ("both", "motion only", "model only", "neither")}


def landing_text(r: ClipResult) -> str:
    """How the motion landing compares with the labelled one, in words."""
    if r.labelled_landing is None:
        return "not labelled"
    if r.motion_landing is None:
        return "not detected"
    offset = r.motion_landing - r.labelled_landing
    return "exact" if offset == 0 else f"off by {offset:+d}"


def _detection_cells(prefix: str, hit: dict | None, detected: list[Detection],
                     j: int | None) -> dict:
    """The four columns one method fills for one row."""
    if j is None:
        return {f"{prefix}_result": "missed"} if hit else {}
    d = detected[j]
    cells = {f"{prefix}_frame": d.frame, f"{prefix}_player": d.player}
    if hit is None:
        cells[f"{prefix}_result"] = "extra"
    else:
        cells.update({f"{prefix}_result": "found",
                      f"{prefix}_offset": d.frame - hit["frame"],
                      f"{prefix}_right_player": "yes" if d.player == hit["player"] else "no"})
    return cells


def hit_rows(r: ClipResult) -> list[dict]:
    """hits.csv's rows for one clip, in frame order: every labelled mark with what each
    method found for it, and every detection that matched no label."""
    rows = []   # (frame, row); labelled rows go in first, so at an equal frame the
                # stable sort keeps them above the extras
    index_of_hit = {h["frame"]: i for i, h in enumerate(r.hits)}
    for mark in r.marks:
        row = {"clip": r.clip, "labelled": mark["kind"], "frame": mark["frame"],
               "player": mark.get("player", "")}
        if mark["kind"] in ("serve", "hit"):
            i = index_of_hit[mark["frame"]]
            row.update(_detection_cells("motion", mark, r.motion, r.motion_pairs.get(i)))
            row.update(_detection_cells("model", mark, r.model, r.model_pairs.get(i)))
            row["found_by"] = found_by(r, i)
        elif mark["kind"] == "landing" and r.motion_landing is not None:
            row.update({"motion_frame": r.motion_landing,
                        "motion_result": "exact" if r.motion_landing == mark["frame"]
                        else "off",
                        "motion_offset": r.motion_landing - mark["frame"]})
        rows.append((mark["frame"], row))

    for prefix, detected, pairs in (("motion", r.motion, r.motion_pairs),
                                    ("model", r.model, r.model_pairs)):
        paired = set(pairs.values())
        for j, d in enumerate(detected):
            if j not in paired:
                row = {"clip": r.clip, "labelled": "none"}
                row.update(_detection_cells(prefix, None, detected, j))
                rows.append((d.frame, row))
    if r.labelled_landing is None and r.motion_landing is not None:
        rows.append((r.motion_landing, {"clip": r.clip, "labelled": "none",
                                        "motion_frame": r.motion_landing,
                                        "motion_result": "landing"}))
    rows.sort(key=lambda pair: pair[0])
    return [row for _, row in rows]


def summary_row(r: ClipResult) -> dict:
    """One clip's counts, keyed by the fields SUMMARY_TABLES shows."""
    motion = method_counts(r.hits, r.motion, r.motion_pairs)
    model = method_counts(r.hits, r.model, r.model_pairs)
    agree = agreement_counts(r)
    return {
        "clip": r.clip, "tolerance_frames": r.tolerance, "labelled_hits": len(r.hits),
        **{f"motion_{k}": motion[k] for k in ("correct", "right_player", "missed", "extra")},
        "motion_landing": landing_text(r),
        **{f"model_{k}": model[k] for k in ("correct", "right_player", "missed", "extra")},
        **{f"found_by_{name.replace(' ', '_')}": n for name, n in agree.items()},
    }


def group_row(results: list[ClipResult], name: str) -> dict:
    """The counts for a group of clips together, under one name."""
    rows = [summary_row(r) for r in results]
    counted = {field for _, columns in SUMMARY_TABLES for _, field in columns}
    total = {field: sum(row[field] for row in rows)
             for field in counted - {"motion_landing"}}
    exact = sum(row["motion_landing"] == "exact" for row in rows)
    tolerances = sorted({r.tolerance for r in results})
    return {"clip": name,
            "tolerance_frames": " / ".join(str(t) for t in tolerances),
            **total, "motion_landing": f"{exact}/{len(rows)} exact"}


def total_row(results: list[ClipResult]) -> dict:
    """The counts for all clips together."""
    return group_row(results, "all clips")


def footer_rows(results: list[ClipResult]) -> list[dict]:
    """The rows under the per-clip ones: a subtotal per collection, then the total.

    The subtotals are here because the footage now comes from cameras at different
    frame rates, and a single pooled total averages that difference away - which is
    the thing these tables are read to see. With one collection there is nothing to
    split and only the total is added.
    """
    sources = sorted({r.source for r in results if r.source})
    rows = [group_row([r for r in results if r.source == s], s) for s in sources]
    return (rows if len(sources) > 1 else []) + [total_row(results)]


def tolerance_note(results: list[ClipResult]) -> str:
    """The line that heads the counts, saying what counted as correct."""
    return (f"A hit counts as correct within {HIT_TOLERANCE_SECONDS} s of the label "
            f"({total_row(results)['tolerance_frames']} frames on these clips); the "
            f"landing must be exact.")


def _offsets_text(offsets: list[int], tolerance: int) -> str:
    return "  ".join(f"{o:+d}:{offsets.count(o)}" if o else f"0:{offsets.count(o)}"
                     for o in range(-tolerance, tolerance + 1))


def _table(title: str, columns: list[tuple[str, str]], rows: list[dict]) -> list[str]:
    """A plain text table: a title, a header, and one line per row. columns are
    (heading, field). Each column is as wide as its widest entry, plus a gap."""
    width = max(len(row["clip"]) for row in rows) + 2
    widths = [max(len(h), *(len(str(row[field])) for row in rows)) + 3
              for h, field in columns]
    lines = [title, f"{'':<{width}}" + "".join(f"{h:>{w}}"
                                               for (h, _), w in zip(columns, widths))]
    for row in rows:
        lines.append(f"{row['clip']:<{width}}" +
                     "".join(f"{str(row[field]):>{w}}"
                             for (_, field), w in zip(columns, widths)))
    return lines


def format_tables(results: list[ClipResult]) -> str:
    """The counts for the terminal: one table per method, one for which methods found
    each labelled hit, and how far off the correct hits were."""
    if not results:
        return "No clips could be checked.\n"
    rows = [summary_row(r) for r in results] + footer_rows(results)
    tolerance = max(r.tolerance for r in results)

    lines = [tolerance_note(results), ""]
    for title, columns in SUMMARY_TABLES:
        lines += _table(title, columns, rows)
        lines.append("")
    lines.append("Frame offsets of correct hits (detected minus labelled):")
    for name, detected_of, pairs_of in (("motion", lambda r: r.motion, lambda r: r.motion_pairs),
                                        ("model", lambda r: r.model, lambda r: r.model_pairs)):
        offsets = [o for r in results
                   for o in method_counts(r.hits, detected_of(r), pairs_of(r))["offsets"]]
        lines.append(f"  {name:<8}{_offsets_text(offsets, tolerance)}")
    return "\n".join(lines) + "\n"


def write_summary_csv(path: str, results: list[ClipResult]) -> None:
    """The count tables stacked in one sheet: what counts as correct, then each table
    as a title row, a heading row and a row per clip, with a blank row between tables.

    The note is two short rows rather than tolerance_note's one sentence, for the same
    reason the titles are short - see SUMMARY_TABLES.
    """
    rows = [summary_row(r) for r in results] + footer_rows(results)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow([f"hit counts within {total_row(results)['tolerance_frames']} frames"])
        out.writerow(["landing must be exact"])
        for title, columns in SUMMARY_TABLES:
            out.writerow([])
            out.writerow([title])
            out.writerow(["clip"] + [heading for heading, _ in columns])
            for row in rows:
                out.writerow([row["clip"]] + [row[field] for _, field in columns])


def write_csv(path: str, fields: list[str], rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def labelled_clips() -> list[str]:
    """Every clip under dataset/ that has been labelled by hand, in path order.

    Walks for videos and keeps the ones with a label file beside them, rather than
    walking for label files and working back to the clip. Two reasons. The search is
    no longer anchored to a folder name, so a clip counts wherever it sits and
    footage from a new camera is picked up by being labelled rather than by being
    put somewhere; the old search looked under dataset/TrackNetV2_dataset only, so a
    labelled clip from any other camera was silently not evaluated. And there is no
    second path rule to keep in step with rally_labels_path - going this direction
    the clip is what we start from, so nothing has to reconstruct it.

    Extensions are compared lowercased because this dataset holds both .mp4 and
    .MP4, and a glob for one of them matches the other only on a case-insensitive
    filesystem, which is a property of the machine and not of the code.
    """
    clips = []
    for folder, _, names in os.walk(DATASET_ROOT):
        for name in names:
            if os.path.splitext(name)[1].lower() != ".mp4":
                continue
            path = os.path.join(folder, name)
            if os.path.exists(rally_labels_path(path)):
                clips.append(path)
    return sorted(clips)


def source_of(video_path: str) -> str:
    """The collection a clip belongs to: the first folder below dataset/.

    Used only to group the count tables. Clips from one collection share a camera, a
    frame rate and a hall, so a subtotal per collection is the comparison worth
    having - a DJI row beside a TrackNet row is a 60 fps row beside a 30 fps one.
    """
    parts = os.path.relpath(video_path, DATASET_ROOT).split(os.sep)
    return parts[0] if len(parts) > 1 else ""


def detect_clip(video_path: str, labels: dict, classifier) -> tuple:
    """Read one clip's saved track and poses and find its hits both ways.

    Returns the tolerance in frames, the motion hits with the landing taken out, the
    motion landing's frame (None if nothing was detected), and the model's own hits.
    """
    clip = clip_label(video_path)
    track_path = f"{OUT_ROOT}/{clip}/shuttle_detection/track.csv"
    poses_path = f"{OUT_ROOT}/{clip}/player_pose/poses.csv"
    for path in (video_path, track_path, poses_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} does not exist - run run_pipeline.py on "
                                    f"this clip first")

    video = cv2.VideoCapture(video_path)
    fps = video.get(cv2.CAP_PROP_FPS)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video.release()

    track = read_shuttle_track(track_path)
    # A different length means the saved track came from a different copy of the clip
    # than the one labelled, and every frame number could point at another picture.
    if len(track) != labels["frames"]:
        raise ValueError(f"the saved track has {len(track)} frames but the clip was "
                         f"labelled with {labels['frames']}")
    players = read_player_poses(poses_path)

    events, _ = find_events(track, fps, width, height)
    landing = find_landing(events)

    features = build_feature_frames(track, players, width, height)
    claim_frames = window_frame_numbers(len(features))
    probs = predict_hit_classes(classifier, window_features(features))

    racket = [e.frame for e in events if e != landing]
    verdicts = attribute_hit_events(probs, claim_frames, racket)
    motion = [Detection(v.frame, v.label) for v in verdicts]
    model = [Detection(h.frame, h.label) for h in detect_model_hits(probs, claim_frames)]
    return (round(HIT_TOLERANCE_SECONDS * fps), motion,
            landing.frame if landing else None, model)


def main():
    videos = labelled_clips()
    clips = sorted((clip_label(v), v) for v in videos)
    print(f"{len(clips)} labelled clip(s); loading the hit model", flush=True)
    classifier = load_hit_classifier()

    results = []
    for n, (clip, video_path) in enumerate(clips, 1):
        labels = read_rally_labels(rally_labels_path(video_path))
        try:
            tolerance, motion, motion_landing, model = detect_clip(
                video_path, labels, classifier)
        except (FileNotFoundError, ValueError) as error:
            print(f"[{n}/{len(clips)}] {clip} SKIPPED: {error}", flush=True)
            continue
        results.append(evaluate_clip(clip, labels, tolerance, motion, motion_landing,
                                     model, source_of(video_path)))
        print(f"[{n}/{len(clips)}] {clip}", flush=True)

    print("\n" + format_tables(results))
    # Nothing scored means every clip was skipped, which is a fault in what is on
    # disk rather than a result. Writing here would replace the last good report with
    # an empty file, so a transient fault would cost the report as well - and the
    # report is what says whether the pipeline got better or worse.
    if not results:
        print(f"nothing scored; {HITS_CSV} and {SUMMARY_CSV} left as they were")
        return
    write_csv(HITS_CSV, HITS_FIELDS, [row for r in results for row in hit_rows(r)])
    write_summary_csv(SUMMARY_CSV, results)
    print(f"saved {HITS_CSV} and {SUMMARY_CSV}")


if __name__ == "__main__":
    main()

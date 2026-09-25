"""Run the whole pipeline over one clip or many, and write everything worth looking at.

This is the only runner. For each clip it runs every stage - court, shuttle, players,
hits, who made them, where the rally ended and who won - leaves behind the
intermediate pictures that explain how each stage reached its answer, and draws all
of it into one demo video. Every stage that can run does: one that fails costs its own
output and whatever needs it, and the video is still written with what was found.
Nothing is behind a switch: while the pipeline is still being built, the intermediate
output is the point, and a diagnostic you have to remember to turn on is one you look
at after the run that needed it.

HOW TO RUN IT, from the repository root:

    venv/bin/python run_pipeline.py                     the clips in CLIPS below
    venv/bin/python run_pipeline.py <clip.mp4> [...]    exactly the clips given

WHAT IT WRITES. The demo videos go together in out/Demo Videos/, one per clip and
named after it, because they are watched in a sitting rather than looked up one at a
time. Everything else is per clip, under out/<clip>/:

    background/               the empty court, and the 40 frames it is a median of
    court_detection/          line mask, raw segments, merged lines, and the model
                              drawn over the paint - or, when two candidate courts
                              explained the paint equally well, one picture each
    shuttle_detection/        the track, and the network's heatmaps beside the
                              frames they came from
    player_pose/              both players' joints, frame by frame. Drawn in the
                              demo video rather than in a video of its own
    hit_detection/            every candidate frame with the numbers behind it,
                              and which ones became events
    hit_attribution/          who the model says hit each one, and its raw
                              per-window output for the whole clip
    outcome_prediction/       where the landing was on the court, whether it was in,
                              and who won - as a frame, as a plan view and in words

and out/summary.csv, one row per clip. Read that first: ten folders of pictures are
not scannable, one table is. A run replaces the rows of the clips it ran and keeps the
rest, so running one clip does not empty the table.

THE TWO NETWORK STAGES ARE CACHED, because they take minutes per clip and
everything after them takes seconds. If out/<clip>/shuttle_detection/track.csv or
out/<clip>/player_pose/poses.csv exists it is reused and that network is skipped.
For the shuttle that also means heatmaps.mp4 is left as the first run wrote it - the
heatmaps are far too large to keep on disk and are gone once the run that made them
ends. Delete the clip's folder to force a fresh run of everything.
"""

from __future__ import annotations

import csv
import os
import random
import sys
import traceback
from glob import glob

import cv2
import numpy as np

import timing

from court_detection import (
    BACKGROUND_SAMPLING,
    Court,
    CourtCalibrationError,
    create_line_mask_by_local_contrast,
    detect_line_segments_hough,
    draw_boundary_candidate,
    draw_court_model_overlay,
    isolate_static_background_median,
    merge_collinear_segments,
    select_court_boundary,
    to_court_metres,
    zoom_court_corners,
)
from demo_drawing import (
    LANDING_BANNER_SECONDS,
    TRAIL_SECONDS,
    demo_banners,
    demo_frame,
    diagnostic_rows,
    draw_diagnostic_panel,
    flight_colours,
    hit_timelines,
    model_by_frame,
    motion_by_frame,
)
from court_detection.lens_calibration import (
    check_frame_size,
    load as load_calibration,
    undistort,
    undistort_maps,
    undistort_with_maps,
)
from hit_attribution import (
    alternation_breaks,
    attribute_hit_events,
    build_feature_frames,
    detect_model_hits,
    load_hit_classifier,
    predict_hit_classes,
    window_features,
    window_frame_numbers,
)
from hit_detection import (
    find_events,
    find_landing,
    measure_motion_change,
)
from outcome_prediction import (
    SINGLES,
    call_in_or_out_by_court_bounds,
    check_last_hit_crossed_the_net,
    decide_winner_from_landing_and_last_hitter,
    draw_court_plan,
    draw_landing_call,
    landing_point_in_court_metres,
)
from player_pose import (
    PlayerPoses,
    assign_near_far,
    carry_forward_missing,
    detect_person_boxes_yolox,
    estimate_joints,
    keep_boxes_on_court,
)
from shuttle_detection import (
    MODEL_HEIGHT,
    MODEL_WIDTH,
    detect_shuttle_heatmaps_tracknet,
    frame_beside_heatmap,
)
from utils import (
    rally_labels_path,
    read_all_frames,
    read_player_poses,
    read_rally_labels,
    read_shuttle_track,
    sample_frames,
    write_player_poses,
    write_shuttle_track,
)

# Where footage lives. DATASET_ROOT holds every collection - the TrackNet clips and
# the rallies cut from our own recordings alike - and is what a search across all
# footage walks; DATASET is the TrackNet collection inside it, which the default
# CLIPS list and the reference clip are quoted against.
DATASET_ROOT = "dataset"
DATASET = f"{DATASET_ROOT}/TrackNetV2_dataset"
OUT_ROOT = "out"

# The stages, in the order they run. Named once because three things iterate them:
# the timing columns, the printed line, and the performance report.
STAGES = ("load", "court", "shuttle", "poses", "hits", "attr", "outcome", "demo")
DEMO_ROOT = f"{OUT_ROOT}/Demo Videos"
WEIGHTS_PATH = "weights/ckpts/TrackNet_best.pt"
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# The folders clips are kept in. A clip is labelled by its path below whichever of
# these holds it - innermost first, so a dataset clip is named below DATASET and not
# below the recordings folder that also contains it. Order here does not matter; the
# longest matching root wins.
#
# This is the whole reason the list exists: a label is both an output folder and the
# key that clip's cached network output is stored under, so two clips sharing one is
# not a cosmetic clash, it is one clip silently reported with another's answers.
# Naming from a path below a declared root keeps a label as unique as the file is.
CLIP_ROOTS = (DATASET, DATASET_ROOT)

# The one rally every threshold in this project was measured against. Written down
# once, because four scripts each holding their own copy of it is four things to
# remember when the dataset moves - which has already happened once.
REFERENCE_CLIP = f"{DATASET}/Professional/match1/video/1_01_00.mp4"

# Which clips to run when none are given on the command line.
#
# A list runs exactly those clips. None instead samples a spread across the
# dataset, described under MATCHES_PER_CATEGORY below. Use [REFERENCE_CLIP] while
# changing a threshold, since that is the rally the thresholds came from and it
# runs in seconds off the cache; then set it back to find out whether the change
# survives contact with other footage.
#
# The reference clip goes first, so the first result of a batch is the rally every
# threshold was measured on (GUIDELINES, working practices 12). The seven after it are
# written out rather than sampled, because they are now the footage the project's
# findings are attached to - thresholds are quoted against frame numbers inside them,
# so a sample that quietly returned different clips would strand every one of those
# references. They are exactly what the sampler below chose before the amateur footage
# was dropped; see MATCHES_PER_CATEGORY for why dropping a category could not be done
# by editing that dict alone.
CLIPS: list[str] | None = [
    REFERENCE_CLIP,
    f"{DATASET}/Professional/match18/video/3_16_17.mp4",
    f"{DATASET}/Professional/match20/video/2_07_08.mp4",
    f"{DATASET}/Professional/match23/video/1_11_08.mp4",
    f"{DATASET}/Professional/match2/video/1_06_08.mp4",
    f"{DATASET}/Test/match1/video/1_07_04.mp4",
    f"{DATASET}/Test/match2/video/1_19_15.mp4",
    f"{DATASET}/Test/match3/video/1_08_09.mp4",
]

# The translucent box in the top-right of the demo video, holding the shuttle's
# confidence, our motion rule's numbers, the model's per-frame answer and the pose
# scores. False gives the clean video with nothing on it but the play.
SHOW_DIAGNOSTICS = True

# How long the demo video holds its last frame at the end, carrying the verdict.
#
# The landing is the last thing that happens in a rally, so there is barely any video
# after it - on the reference clip it is frame 619 of 651, which is 1.07 seconds, and
# the LANDING banner takes half of that. Without a hold the answer the whole video
# builds up to is on screen for less time than it takes to read.
END_HOLD_SECONDS = 2.5

# One window predicted per this many frames. 1 slides one frame at a time, so every
# frame is predicted 8 times and averaged; 8 predicts each frame once and is 8x
# faster.
WINDOW_STEP = 1

# How many frames either side of the landing are drawn beside it, in the frame and in
# the plan view. Enough to see the shuttle arrive and what it did after touching down,
# few enough that the landing marker is not lost in a crowd of dots.
LANDING_CONTEXT_FRAMES = 4

# How many match folders to take from each category when CLIPS is None, and one
# clip from each folder. Clips inside a match share a venue, a court and a camera,
# so ten clips from one match would test almost nothing.
#
# Not uniformly at random across all 29 folders: Professional holds 23 of them, so
# uniform sampling would give about eight Professional clips and quite possibly no
# Test at all. The test footage is the part most likely to defeat court detection,
# which is the thing worth finding out. Test has exactly three folders, so all of
# them are taken.
#
# Amateur was dropped from here. Note what that cost, because the same trap is
# waiting for the next edit: choose_clips draws every category from one seeded
# stream, in this dict's order, so removing a category changes what every *later*
# category draws. Dropping Amateur did not leave the seven Test and Professional
# clips alone - it replaced all seven. That is why CLIPS above is now written out
# instead. Editing this dict silently rechooses clips; expect to re-run everything.
MATCHES_PER_CATEGORY = {"Test": 3, "Professional": 4}

# Fixed so the same clips come back on a re-run and results are comparable.
SEED = 0


def choose_clips(dataset: str, wanted: dict[str, int], seed: int) -> list[str]:
    """One clip from each of several match folders, spread across the categories."""
    rng = random.Random(seed)
    chosen = []
    for category, how_many in wanted.items():
        folders = sorted(glob(f"{dataset}/{category}/*/"))
        if not folders:
            raise FileNotFoundError(f"no match folders under {dataset}/{category}")
        picked = folders if len(folders) <= how_many else rng.sample(folders, how_many)
        for folder in sorted(picked):
            clips = sorted(glob(f"{folder}video/*.mp4"))
            if not clips:
                raise FileNotFoundError(f"no clips under {folder}video/")
            chosen.append(rng.choice(clips))
    # Alphabetical by the folder each clip writes to, so which clips are finished at
    # any moment is predictable and someone can start watching the early ones while
    # the rest are still running (GUIDELINES, working practices 11). The sampling
    # above is what picks them; this only decides the order they are worked through.
    return sorted(chosen, key=clip_label)


def demo_video_path(clip: str) -> str:
    """Where a clip's demo video goes: all of them in one folder, named after the clip.

    Together rather than one inside each clip's folder, because these are watched in a
    sitting, one after another, and a folder each turns that into eight trips through
    eight identically named files. Named after the clip folder so the name says which
    clip it is without opening it, and so the order they sort in is the order the batch
    ran in.
    """
    os.makedirs(DEMO_ROOT, exist_ok=True)
    return f"{DEMO_ROOT}/{clip}.mp4"


def clip_path_parts(video_path: str) -> list[str]:
    """The path components that identify a clip, from its collection root down.

    Every component below the root is kept. The rule this replaced took three fixed
    positions from the end of the path - the two folders above the clip and its
    filename - and that is what let four different rallies share one name:
    rec_1_rallies/rally_01.mp4 and rec_2_rallies/rally_01.mp4 differ only in a
    component those positions skipped. The second clip run then found the first one's
    cached track and poses already sitting in the folder, reused them, and was
    reported with the first one's shuttle, hits and winner. A path names one file, so
    a label built from the whole path names one clip.

    'video' is the one component dropped, because it names a kind of file rather than
    a clip: the TrackNet dataset keeps each match's clips in a video/ folder, so the
    component is present on every one of those paths and absent from every other
    camera's, and it separates no two clips from each other. Dropping it is also what
    keeps every TrackNet clip's output folder named exactly as it already is, and
    those names are what the cached shuttle track and poses are stored under.

    Note this is no longer tied to where a clip's hand labels live. Labels now sit
    beside the clip under its own name (utils.rally_labels_path), which asks nothing
    of the folder; 'video' is dropped here purely because it does not identify a
    clip.
    """
    path = os.path.normpath(os.path.abspath(os.path.splitext(video_path)[0]))
    roots = sorted((os.path.abspath(root) for root in CLIP_ROOTS), key=len, reverse=True)
    below = next((os.path.relpath(path, root) for root in roots
                  if path.startswith(root + os.sep)), None)
    if below is None:
        # Not in a declared collection: name it from where it sits in the project,
        # and from its whole path if it is not in the project either. Either way the
        # label still comes from the entire path and so is still unique to the clip.
        below = os.path.relpath(path, REPO_ROOT)
        if below.startswith(os.pardir):
            below = path.lstrip(os.sep)
    return [part for part in below.split(os.sep) if part != "video"]


def clip_label(video_path: str) -> str:
    """A folder name that says where the clip came from without needing a lookup, and
    that no other clip can share. See clip_path_parts for how it is built."""
    return "_".join(clip_path_parts(video_path)).lower()


def check_labels_are_distinct(clips: list[str]) -> None:
    """Stop before any work if two of the clips would write to one folder.

    A label is built from a whole path and so cannot normally repeat; this is the
    assertion that nothing has slipped through the one component clip_path_parts
    drops. It is worth asserting rather than trusting because the failure is silent:
    two clips sharing a folder do not overwrite each other loudly, they share the
    cached shuttle track and poses, and whichever runs second is reported with the
    first one's answers (GUIDELINES 12).
    """
    by_label: dict[str, list[str]] = {}
    for path in clips:
        by_label.setdefault(clip_label(path), []).append(path)
    clashes = {label: paths for label, paths in by_label.items() if len(paths) > 1}
    if clashes:
        detail = "\n".join(
            f"  {label}\n" + "\n".join(f"    {path}" for path in paths)
            for label, paths in sorted(clashes.items())
        )
        raise SystemExit(f"these clips would share one output folder:\n{detail}")


def calibration_for(video_path: str):
    """The lens correction for the camera that shot this clip, or None for a camera
    that does not need one.

    Matched by folder name: a clip under dataset/<camera>/ uses
    camera/<camera>/lens_calibration.json when that file exists. So the DJI clips are
    straightened and the phone and dataset clips are left exactly as they were, with
    no list of which is which to keep in step - adding a calibrated camera is adding
    its file.

    Deliberately silent when there is no file. Most cameras here do not bend lines
    enough to matter, and a missing calibration is the normal case, not a fault.
    """
    parts = clip_path_parts(video_path)
    path = f"camera/{parts[0]}/lens_calibration.json" if parts else ""
    if not path or not os.path.exists(path):
        return None
    matrix, coefficients, saved = load_calibration(path)
    return matrix, coefficients, saved, path


def run_background(video_path: str, out_dir: str, calibration=None):
    """The empty court, and the frames it was built from.

    Its own folder because both of the stages after it need this image: court
    detection looks for lines in it, and the shuttle network takes it as an input.

    The input frames are kept because the median is only as good as they are. When
    a player stands still through the whole clip they survive into the background,
    and the only way to see that is to look at what went in.

    Straightening happens here rather than on the median afterwards, so the frames
    written to inputs/ are the ones the median was actually taken over. A background
    in different geometry from the frames would put the court lines in one place and
    the play in another.
    """
    inputs_dir = f"{out_dir}/inputs"
    os.makedirs(inputs_dir, exist_ok=True)

    with timing.span("load.background.sample"):
        frames = sample_frames(video_path, **BACKGROUND_SAMPLING)
    if calibration is not None:
        with timing.span("load.background.undistort"):
            matrix, coefficients = calibration[0], calibration[1]
            maps = undistort_maps(matrix, coefficients,
                                  frames[0].shape[1], frames[0].shape[0])
            frames = [undistort_with_maps(frame, maps) for frame in frames]
    # Forty full-size PNGs, written so the median can be checked against what went
    # into it. A diagnostic, not an input to any stage - and timed separately
    # because PNG encoding is not cheap and nothing downstream needs it.
    with timing.span("load.background.write_pngs"):
        for i, frame in enumerate(frames):
            cv2.imwrite(f"{inputs_dir}/input_frame_{i:02d}.png", frame)

    with timing.span("load.background.median"):
        background = isolate_static_background_median(frames)
        cv2.imwrite(f"{out_dir}/background.png", background)
    return background


def run_court(background, out_dir: str, row: dict) -> Court | None:
    """Find the court, writing the output of each step along the way.

    Court detection is four steps and its answer is a single picture, so when that
    picture is wrong there is no way to tell which step went wrong. Each one leaves
    its output here: the mask says whether the paint was found at all, the raw
    segments whether Hough split one line into forty, and the merged lines what the
    boundary search actually had to choose between.

    Returns the court, or None when no set of four lines explained the others well
    enough to trust. That is a legitimate outcome rather than a crash, and it is
    recorded in the table.

    Whenever several courts matched as many lines as the best - whether the corners
    then chose between them or not - each is drawn. The other failures are a number
    the table already carries, but a tie is a question about which courts were
    confused for each other, and that only a picture answers.
    """
    os.makedirs(out_dir, exist_ok=True)
    # Every picture below is written only on the path that produces it: the tied
    # candidates only when courts tied, the court only when one was found. Left
    # alone, a failing run keeps showing the court a previous run found, and the
    # folder reads as a success with a stale answer in it - which has already sent
    # us chasing a corner that had moved days earlier. Clear them first so the
    # folder only ever holds what this run actually decided.
    for stale in (glob(f"{out_dir}/tied_candidate_*.png")
                  + glob(f"{out_dir}/court.png")
                  + glob(f"{out_dir}/court_corners_zoom.png")):
        os.remove(stale)

    with timing.span("court.mask"):
        mask = create_line_mask_by_local_contrast(background)
    with timing.span("court.draw"):
        cv2.imwrite(f"{out_dir}/mask.png", mask)

    with timing.span("court.segments"):
        segments = detect_line_segments_hough(mask)
    with timing.span("court.draw"):
        picture = background.copy()
        for x1, y1, x2, y2 in segments:
            cv2.line(picture, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.imwrite(f"{out_dir}/segments.png", picture)

    with timing.span("court.merge"):
        merged = merge_collinear_segments(segments, mask)
    picture = background.copy()
    for line in merged:
        (x1, y1), (x2, y2) = line.extent
        cv2.line(picture, (int(round(x1)), int(round(y1))),
                 (int(round(x2)), int(round(y2))), (0, 255, 255), 2)
    cv2.imwrite(f"{out_dir}/merged_lines.png", picture)
    write_merged_lines_csv(f"{out_dir}/merged_lines.csv", merged)

    row["segments"] = len(segments)
    row["lines_found"] = len(merged)

    try:
        with timing.span("court.select"):
            court = select_court_boundary(merged, mask)
    except CourtCalibrationError as error:
        row["court_ok"] = 0
        row["error"] = f"court: {error}"
        write_tied_candidates(background, error.candidates, out_dir, decided=False)
        return None

    if court.tied_candidates:
        write_tied_candidates(background, court.tied_candidates, out_dir, decided=True)

    overlay = draw_court_model_overlay(background, court)
    cv2.imwrite(f"{out_dir}/court.png", overlay)
    # Magnified corners, so any gap between prediction and paint is visible rather
    # than lost in a 1px line at full frame scale.
    cv2.imwrite(f"{out_dir}/court_corners_zoom.png",
                zoom_court_corners(overlay, court.corners))
    row["court_ok"] = 1
    row["court_score"] = round(court.score, 3)
    row["court_runner_up"] = round(court.runner_up_score, 3)
    return court


def write_tied_candidates(background, candidates, out_dir: str, decided: bool):
    """One picture per court that matched as many lines as the best.

    When the corners decided between them, the first is the court that was chosen.
    How many tied belongs in the error or the table, not the captions: only the first
    few are drawn, so a total written here would be wrong exactly when it mattered.
    """
    for i, candidate in enumerate(candidates, start=1):
        if not decided:
            verdict = "undecided"
        else:
            verdict = "CHOSEN" if i == 1 else "not chosen"
        cv2.imwrite(
            f"{out_dir}/tied_candidate_{i}.png",
            draw_boundary_candidate(
                background,
                candidate,
                f"candidate {i}: lines {candidate.score:.3f}, "
                f"{sum(candidate.corner_on_paint)} of 4 corners on paint - {verdict}",
            ),
        )


def run_shuttle(frames, background, fps: float, out_dir: str, row: dict):
    """Find the shuttle in every frame, reusing the track if it is already there.

    The heatmap video is only written when the network actually runs. Heatmaps are
    a 288x512 picture per frame and are not kept, so once a track is cached the
    only way back to them is to delete it - and the video from that first run is
    still sitting here.
    """
    os.makedirs(out_dir, exist_ok=True)
    track_path = f"{out_dir}/track.csv"

    if os.path.exists(track_path):
        track = read_shuttle_track(track_path)
        # A cache is only the right answer for the clip it was made from. Labels are
        # unique per file now, so this can no longer be another clip's track, but it
        # can still be this path's own track from before the clip was re-cut. Reusing
        # one that is the wrong length is what turns a stale cache into a landing
        # frame the clip does not have, which fails much later and says nothing.
        if len(track) != len(frames):
            raise ValueError(
                f"cached track covers {len(track)} frames but the clip has "
                f"{len(frames)}; delete {out_dir} to detect the shuttle again"
            )
        print("    shuttle: reusing cached track")
    else:
        heatmaps, track = detect_shuttle_heatmaps_tracknet(
            frames, background, WEIGHTS_PATH, window_step=WINDOW_STEP
        )
        with timing.span("shuttle.write_track"):
            write_shuttle_track(track_path, track)
        # A diagnostic video, the only place the detector's uncertainty is visible.
        # Timed apart from the detection because it is the one part of this stage
        # nothing downstream reads.
        with timing.span("shuttle.heatmap_video"):
            writer = cv2.VideoWriter(
                f"{out_dir}/heatmaps.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps,
                (MODEL_WIDTH * 2, MODEL_HEIGHT),
            )
            for i, (frame, heatmap, peak) in enumerate(zip(frames, heatmaps, track)):
                writer.write(frame_beside_heatmap(frame, heatmap, i, peak))
            writer.release()

    confidence = np.array([p.confidence for p in track])
    row["shuttle_median_conf"] = round(float(np.median(confidence)), 3)
    row["shuttle_tracked_frac"] = round(float((confidence >= 0.5).mean()), 3)
    return track


def run_poses(frames, court, fps: float, out_dir: str, row: dict):
    """Find both players' joints in every frame, reusing them if already there.

    Cached like the shuttle track and for the same reason: the two networks together
    take minutes per clip while everything after them takes seconds.

    No overlay video of its own: the demo video carries the same skeletons alongside
    the court, the shuttle and the verdict, and one video that answers every question
    beats two that each answer part of one.

    A court is required, and the caller must not call this without one. Who is
    playing is decided by who is standing on the court, and with no court that
    question has no answer - see keep_boxes_on_court for what accepting a guess
    instead actually cost.
    """
    os.makedirs(out_dir, exist_ok=True)
    poses_path = f"{out_dir}/poses.csv"

    if os.path.exists(poses_path):
        players = read_player_poses(poses_path)
        if len(players) != len(frames):        # see run_shuttle for why this is checked
            raise ValueError(
                f"cached poses cover {len(players)} frames but the clip has "
                f"{len(frames)}; delete {out_dir} to find the joints again"
            )
        print("    poses: reusing cached poses")
    else:
        boxes_per_frame = detect_person_boxes_yolox(frames)
        with timing.span("poses.filter_court"):
            on_court = [keep_boxes_on_court(b, court) for b in boxes_per_frame]
        people_per_frame = estimate_joints(frames, on_court)

        with timing.span("poses.assign"):
            assignments = []
            for i, (kept, people) in enumerate(zip(on_court, people_per_frame)):
                near, far = assign_near_far(people, court)
                assignments.append(
                    PlayerPoses(frame=i, near=near, far=far, n_on_court=len(kept))
                )
            players = carry_forward_missing(assignments)
        with timing.span("poses.write"):
            write_player_poses(poses_path, players)

    def seen(role: str) -> float:
        """Frames where this player was actually detected, not carried over."""
        return float(np.mean([
            getattr(p, role) is not None and not getattr(p, f"{role}_carried")
            for p in players
        ]))

    # The far player is small in frame and is where this stage fails first, so their
    # confidence gets its own column rather than being averaged in with the near
    # player's and hidden.
    far_scores = [p.far.mean_joint_score for p in players
                  if p.far is not None and not p.far_carried]
    row["pose_near_seen"] = round(seen("near"), 3)
    row["pose_far_seen"] = round(seen("far"), 3)
    row["pose_far_conf"] = round(float(np.median(far_scores)), 3) if far_scores else ""
    row["pose_on_court_median"] = int(np.median([p.n_on_court for p in players]))
    return players


def run_hits(track, fps: float, width: int, height: int, out_dir: str, row: dict):
    """Find the hits, say which one was the landing, and record why each candidate
    frame passed or failed."""
    os.makedirs(out_dir, exist_ok=True)

    events, candidates = find_events(track, fps, width, height)
    landing = find_landing(events)
    write_hits_csv(f"{out_dir}/hits.csv", events, candidates, track, landing)

    at = [e.frame for e in events]
    gaps = [b - a for a, b in zip(at, at[1:])]
    serve = next((e.frame for e in events if e.found_by != "velocity_change"), None)
    with open(f"{out_dir}/summary.txt", "w") as f:
        f.write(f"serve: {serve if serve is not None else 'not found'}\n")
        f.write(f"{len(events)} events at frames: {at}\n")
        # Players take turns, so a gap far shorter than the rest is a sign of an
        # invented event, and one far longer is a sign of a missed one.
        f.write(f"gaps between events: {gaps}\n")
        f.write(f"{sum(1 for c in candidates if not c.selected)} candidates "
                f"suppressed as neighbours of a stronger frame\n")
        # The confidence goes beside the frame because the landing is the one event
        # nothing downstream can cross-check: it is the last thing in the clip, so
        # there is no following hit to disagree with it.
        if landing is None:
            f.write("landing: not found, no events\n")
        else:
            f.write(f"landing: frame {landing.frame}, found by {landing.caught_by}, "
                    f"shuttle confidence {track[landing.frame].confidence:.2f}\n")

    row["serve_frame"] = serve if serve is not None else ""
    row["n_events"] = len(events)
    row["event_frames"] = " ".join(str(f) for f in at)
    row["smallest_gap"] = min(gaps) if gaps else ""
    row["landing_frame"] = landing.frame if landing else ""
    row["landing_conf"] = (round(track[landing.frame].confidence, 3) if landing else "")
    return events, landing


def run_attribution(track, players, events, width, height, out_dir, row):
    """Ask the model who hit the shuttle at each hit we already found.

    Not cached: the classifier is fifteen thousand parameters and the whole clip goes
    through it in about a second, so there is nothing to save and a stale file would
    be worse than useless.

    Returns the verdicts, the model's own hits, and the raw per-window output with
    the frame each window is about. The last two are returned rather than only
    written to disk because the demo video shows the model's answer at every frame,
    not only at the hits, and re-running the classifier to get back a number this
    function already has would be a second copy of it.
    """
    os.makedirs(out_dir, exist_ok=True)

    features = build_feature_frames(track, players, width, height)
    windows = window_features(features)
    claim_frames = window_frame_numbers(len(features))
    probs = predict_hit_classes(load_hit_classifier(), windows)

    verdicts = attribute_hit_events(probs, claim_frames, [e.frame for e in events])
    breaks = alternation_breaks(verdicts)
    # What the model claims with nothing else consulted. Written and drawn beside the
    # verdicts rather than instead of them: the verdicts answer our hits, these are
    # its own, and the whole point is to see where the two disagree.
    model_hits = detect_model_hits(probs, claim_frames)

    with open(f"{out_dir}/attribution.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "label", "p_nohit", "p_near", "p_far", "margin",
                      "n_windows"])
        for v in verdicts:
            out.writerow([v.frame, v.label, round(v.prob_nohit, 4),
                          round(v.prob_near, 4), round(v.prob_far, 4),
                          round(v.margin, 4), v.n_windows])

    # The model is a hit detector as well as an attributor, so what it says away from
    # our events is worth keeping: where it fires and we found nothing is where the
    # two disagree, and that is the interesting place to look.
    np.save(f"{out_dir}/window_probs.npy", probs)

    with open(f"{out_dir}/model_hits.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "label", "p_nohit", "p_near", "p_far", "run_frames",
                      "matches_our_event"])
        ours = [e.frame for e in events]
        for h in model_hits:
            near = [e for e in ours if -1 <= h.frame - e <= 9]
            out.writerow([h.frame, h.label, round(h.prob_nohit, 4),
                          round(h.prob_near, 4), round(h.prob_far, 4), h.n_windows,
                          near[0] if near else ""])

    called = [f"{v.frame}:{v.label}" for v in verdicts]
    with open(f"{out_dir}/summary.txt", "w") as f:
        f.write(f"{len(verdicts)} events attributed\n")
        f.write(f"  {' '.join(called)}\n")
        f.write(f"near {sum(v.label == 'near' for v in verdicts)}, "
                f"far {sum(v.label == 'far' for v in verdicts)}, "
                f"nohit {sum(v.label == 'nohit' for v in verdicts)}\n")
        # Players take turns, so a repeat means a wrong call or a missed hit.
        f.write(f"alternation breaks at frames: {breaks}\n")
        f.write(f"lowest margins: "
                f"{sorted((round(v.margin, 3), v.frame) for v in verdicts)[:3]}\n")

    row["attr_near"] = sum(v.label == "near" for v in verdicts)
    row["attr_far"] = sum(v.label == "far" for v in verdicts)
    row["attr_nohit"] = sum(v.label == "nohit" for v in verdicts)
    row["attr_breaks"] = len(breaks)
    row["attr_min_margin"] = round(min((v.margin for v in verdicts), default=0), 3)
    row["model_hits"] = len(model_hits)
    row["model_hits_unmatched"] = sum(
        not any(-1 <= h.frame - e.frame <= 9 for e in events) for h in model_hits
    )
    return verdicts, model_hits, probs, claim_frames


def run_outcome(frames, track, events, landing, verdicts, court, out_dir: str,
                row: dict):
    """Put the landing on the court, call it in or out, and say who won.

    Returns the landing point, the call and the winner for the demo video to carry
    from the landing to the end of the clip. The call and the winner are None when the
    detector was not on the shuttle at the landing frame; the point is returned anyway,
    because where the detector was looking instead is how that failure gets recognised.
    """
    os.makedirs(out_dir, exist_ok=True)
    height, width = frames[0].shape[:2]

    point = landing_point_in_court_metres(track, landing, court, width, height)
    call = outcome = cross = None
    if point.trusted:
        call = call_in_or_out_by_court_bounds(point, SINGLES)
        # The hitter before the ruling, because the ruling reads it: an out call is
        # decided by who hit the shuttle out, not by which half it came down in.
        cross = check_last_hit_crossed_the_net(events, verdicts, landing, point)
        outcome = decide_winner_from_landing_and_last_hitter(call, cross)

    # The frames either side of the landing, drawn beside it in both pictures. A
    # position that is jumping between two places looks exactly like a good one when
    # only the chosen frame is shown.
    context = range(max(0, landing.frame - LANDING_CONTEXT_FRAMES),
                    min(len(track), landing.frame + LANDING_CONTEXT_FRAMES + 1))
    trail = [(track[i].x, track[i].y) for i in context]
    nearby = to_court_metres(np.array(trail), court)

    cv2.imwrite(f"{out_dir}/landing.png",
                draw_landing_call(frames[landing.frame], court, point, call, outcome,
                                  cross, trail))
    cv2.imwrite(f"{out_dir}/court_plan.png",
                draw_court_plan(point, call, outcome, SINGLES,
                                [(float(x), float(y)) for x, y in nearby
                                 if np.isfinite(x) and np.isfinite(y)]))

    with open(f"{out_dir}/summary.txt", "w") as f:
        f.write(f"landing: frame {point.frame}, shuttle confidence "
                f"{point.confidence:.2f}\n")
        f.write(f"court position: ({point.x_m:.2f}, {point.y_m:.2f})m, "
                f"{point.side} half\n")
        f.write(f"one detector grid step here: {point.uncertainty_m:.2f}m\n")
        if call is None:
            f.write(f"no call: the detector was not on the shuttle at this frame "
                    f"(confidence {point.confidence:.2f}), so its position cannot be "
                    f"used\n")
        else:
            f.write(f"call ({'singles' if SINGLES else 'doubles'}): "
                    f"{'IN' if call.inside else 'OUT'} by {abs(call.margin_m):.2f}m "
                    f"= {call.margin_steps:.1f} grid steps"
                    f"{' - MARGINAL' if call.marginal else ''}\n")
            f.write(f"margin to singles bounds {call.singles_margin_m:+.2f}m, "
                    f"to doubles bounds {call.doubles_margin_m:+.2f}m\n")
            named = "NO WINNER" if outcome.winner is None else outcome.winner.upper()
            f.write(f"winner: {named} - {outcome.reason}\n")
            # Which rule it came from, so the line above can be checked against the
            # right evidence: an in call is only as good as the marker's position, an
            # out call only as good as the attribution at one frame.
            f.write(f"decided by: {outcome.decided_by}\n")
            if cross.verdict == "unknown":
                f.write("last racket hit: not attributed to either player\n")
            else:
                if cross.verdict == "crossed":
                    what = "crossed the net on its last flight"
                else:
                    what = "came down on the side it was hit from"
                f.write(f"last racket hit: frame {cross.hit_frame}, attributed "
                        f"{cross.hitter.upper()}; the landing is in the {point.side} "
                        f"half, so the shuttle {what}\n")
        # The neighbouring frames, so a suspect position is judged against what the
        # detector said either side of it without opening the track.
        f.write("track around the landing:\n")
        for i, (x_m, y_m) in zip(context, nearby):
            f.write(f"  {i:5d} ({track[i].x:7.1f}, {track[i].y:7.1f})px  "
                    f"conf {track[i].confidence:.2f}  "
                    f"({x_m:6.2f}, {y_m:6.2f})m\n")

    row["landing_x_m"] = round(point.x_m, 2) if point.placed else ""
    row["landing_y_m"] = round(point.y_m, 2) if point.placed else ""
    row["landing_side"] = point.side if point.placed else ""
    row["uncertainty_m"] = round(point.uncertainty_m, 3) if point.placed else ""
    if call is not None:
        row["call"] = "in" if call.inside else "out"
        row["marginal"] = int(call.marginal)
        row["margin_m"] = round(call.margin_m, 2)
        row["margin_steps"] = round(call.margin_steps, 1)
        row["winner"] = outcome.winner or ""
        row["winner_rule"] = outcome.decided_by
        row["last_hitter"] = cross.hitter or ""
        row["last_hit_crossed_net"] = cross.verdict
    return point, call, outcome


def write_demo_video(frames, fps: float, track, court, players, events, landing,
                     verdicts, model_hits, probs, claim_frames, call, outcome,
                     no_call: str, marks, path: str) -> None:
    """The clip's one video: the play, with everything the pipeline found drawn on it.

    Whatever the stages found is drawn and whatever they did not is left out, so a clip
    that lost its court still gets a video with the shuttle, its flights and its hits -
    which is exactly the clip worth watching. Only the shuttle track is required: every
    frame is built around it, and it is what the diagnostic panel's first row reads.

    marks are the clip's hand labels, or None when it has none. They are drawn in the
    diagnostic panel beside what the pipeline found and nowhere else.

    court, players, verdicts, model_hits and probs are None when their stage did not
    run, events is
    empty and landing None when no hit was found, and call and outcome are None when
    there is no answer - with no_call saying why, which is what the video then ends on.
    """
    height, width = frames[0].shape[:2]

    # What the top line says, frame by frame, and from which frame the verdict replaces
    # it. The LANDING banner gets its full hold first: it is what the verdict is the
    # consequence of, and the two on screen together would be one covering the other.
    banners, _ = demo_banners(events, verdicts, landing, fps)
    verdict_from = (None if landing is None
                    else landing.frame + max(1, round(LANDING_BANNER_SECONDS * fps)))

    # Which flight each frame belongs to, and how far back the trail reaches. The trail
    # is not cut at a hit - it spans a fixed two seconds, so it usually covers three
    # flights and draws each of them in its own colour.
    trail = (flight_colours(events, landing, len(frames)),
             max(1, round(TRAIL_SECONDS * fps)))

    poses_by_frame = {p.frame: p for p in players or []}
    motion = motion_by_frame(measure_motion_change(track, fps, width, height))
    model = {} if probs is None else model_by_frame(probs, claim_frames)
    event_frames = {e.frame for e in events}
    hits = hit_timelines(marks, events, verdicts, landing, model_hits)

    # Drawing and encoding are timed apart because they are different problems:
    # every frame's overlays are independent of every other frame's, while the
    # encoder must be fed in order. Only one of the two could ever be parallelised,
    # and the split says which is worth the attempt.
    def compose(index: int, show_verdict: bool):
        with timing.span("demo.draw"):
            image = demo_frame(
                frames[index], track, index, court,
                poses_by_frame.get(index), banners.get(index),
                landing=landing is not None and index == landing.frame,
                verdict=(call, outcome, no_call) if show_verdict else None,
                trail=trail,
            )
            if SHOW_DIAGNOSTICS:
                draw_diagnostic_panel(image, diagnostic_rows(
                    index, track, poses_by_frame.get(index), motion, model,
                    event_frames, hits), frame=index)
        return image

    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (width, height))
    for index in range(len(frames)):
        image = compose(index, verdict_from is not None and index >= verdict_from)
        with timing.span("demo.encode"):
            writer.write(image)
    # The verdict is forced on for the hold rather than inherited from the last frame,
    # because a landing in the final half second never reaches verdict_from at all and
    # that is exactly the clip whose ending needs to be readable. A clip with no landing
    # never reaches it either, and the hold is the one place that says why.
    closing = compose(len(frames) - 1, True)
    with timing.span("demo.encode"):
        for _ in range(round(END_HOLD_SECONDS * fps)):
            writer.write(closing)
        writer.release()


def read_labels_for_panel(video_path: str, n_frames: int, row: dict) -> list[dict] | None:
    """The clip's hand labels, for drawing in the demo video's diagnostic panel only.

    No stage reads them - they are there so what the pipeline found can be checked by
    eye against what really happened, at the frame it happened. None when the clip has
    no label file, or when the file was made on a copy of the clip with a different
    number of frames, where every frame number in it could point at another picture.
    """
    path = rally_labels_path(video_path)
    if not os.path.exists(path):
        return None
    labels = read_rally_labels(path)
    if labels["frames"] != n_frames:
        row["error"] = (row["error"] + " | " if row["error"] else "") + \
            f"labels: made on {labels['frames']} frames, clip has {n_frames}; not drawn"
        return None
    return labels["marks"]


def write_merged_lines_csv(path: str, merged) -> None:
    """The lines the boundary search chose between, with the evidence for each."""
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["index", "angle_deg", "x1", "y1", "x2", "y2", "length_px",
                      "n_segments", "support_px", "coverage", "a", "b", "c"])
        for i, line in enumerate(merged):
            (x1, y1), (x2, y2) = line.extent
            out.writerow([
                i,
                round(float(np.degrees(np.arctan2(-line.a, line.b)) % 180), 2),
                round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                round(float(np.hypot(x2 - x1, y2 - y1)), 1),
                line.n_segments, round(line.support_px, 1), round(line.coverage, 3),
                round(line.a, 6), round(line.b, 6), round(line.c, 3),
            ])


def write_hits_csv(path: str, events, candidates, track, landing=None) -> None:
    """Every frame that got past the gates, and what became of it.

    The events are listed too, including a serve the velocity rule never saw, so
    the file explains the video on its own. A missed hit is diagnosed from the rows
    that did not make it, which is why the rejected candidates are here.

    The landing is a column rather than a file of its own. It is one of these rows -
    the last event - and pulling it out would leave the reader comparing two files to
    answer what its neighbours looked like, which is the question actually asked when
    a landing looks wrong.
    """
    found_by = {e.frame: e.found_by for e in events}
    at_landing = landing.frame if landing is not None else None
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "found_by", "caught_by", "turn_deg", "speed_change",
                      "change_px", "speed_before", "speed_after", "confidence",
                      "selected", "landing"])
        for event in (e for e in events if e.found_by == "first_flight"):
            out.writerow([event.frame, event.found_by, event.caught_by, "", "", "",
                          "", "", round(track[event.frame].confidence, 4), 1,
                          int(event.frame == at_landing)])
        for c in sorted(candidates, key=lambda c: c.frame):
            out.writerow([c.frame, found_by.get(c.frame, "") if c.selected else "",
                          c.caught_by, round(c.turn_degrees, 1),
                          round(c.speed_change, 3), round(c.change_px, 1),
                          round(c.speed_before, 1), round(c.speed_after, 1),
                          round(c.confidence, 4), int(c.selected),
                          int(c.selected and c.frame == at_landing)])


def write_performance(path: str, clip: str, frames: int, spans) -> None:
    """One row per timed region of this clip, plus a readable table for the run.

    Written after every clip rather than at the end, for the same reason the
    summary is: a run that dies half way keeps what it measured.

    The CSV is the record; performance.txt beside it is the thing to actually read,
    because a breakdown is only useful aggregated across clips - one clip's numbers
    are dominated by how long that rally happened to be.
    """
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["clip"] != clip]
    for label in spans.labels():
        elapsed = spans.elapsed(label)
        rows.append({
            "clip": clip,
            "frames": frames,
            "stage": label.split(".")[0],
            "label": label,
            "depth": label.count("."),
            "elapsed_s": round(elapsed, 3),
            "cpu_s": round(spans.cpu(label), 3),
            "cores": round(spans.cpu(label) / elapsed, 2) if elapsed > 1e-9 else 0,
            "gpu_s": round(spans.gpu_within(label), 3),
            "calls": spans.calls(label),
        })
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    write_performance_table(path.replace(".csv", ".txt"), rows)


def write_performance_table(path: str, rows: list[dict]) -> None:
    """The run's breakdown, every stage and its sub-stages, as text.

    Sub-stages are indented under their stage and do not necessarily sum to it -
    where they fall short, the gap is work inside the stage that no sub-span
    covers, and that gap is printed rather than left for the reader to notice.
    """
    clips = {r["clip"] for r in rows}
    # One frame count per clip, not per row, or every sub-span would count it again.
    frames = sum({r["clip"]: int(r["frames"]) for r in rows}.values())
    total = sum(float(r["elapsed_s"]) for r in rows if int(r["depth"]) == 0)

    def gather(label):
        picked = [r for r in rows if r["label"] == label]
        return (sum(float(r["elapsed_s"]) for r in picked),
                sum(float(r["cpu_s"]) for r in picked),
                sum(float(r["gpu_s"]) for r in picked),
                sum(int(r["calls"]) for r in picked))

    lines = [
        f"{len(clips)} clip(s), {frames} frames, {total / 60:.1f} min of stage time",
        "",
        f"{'stage / sub-stage':32} {'min':>7} {'share':>7} {'s/clip':>8} "
        f"{'ms/frame':>9} {'cores':>6} {'gpu %':>6} {'calls':>7}",
        "-" * 96,
    ]
    for stage in STAGES:
        elapsed, cpu, gpu, calls = gather(stage)
        if not elapsed:
            continue
        lines.append(
            f"{stage:32} {elapsed / 60:7.2f} {100 * elapsed / total:6.1f}% "
            f"{elapsed / len(clips):8.1f} {elapsed / frames * 1000:9.1f} "
            f"{cpu / elapsed:6.2f} {100 * gpu / elapsed:5.0f}% {calls:7d}")
        subs = sorted({r["label"] for r in rows if r["stage"] == stage
                       and int(r["depth"]) > 0},
                      key=lambda name: -gather(name)[0])
        covered = 0.0
        for name in subs:
            e, c, g, n = gather(name)
            covered += e
            lines.append(
                f"  {name[len(stage) + 1:]:30} {e / 60:7.2f} "
                f"{100 * e / total:6.1f}% {e / len(clips):8.1f} "
                f"{e / frames * 1000:9.1f} {c / e if e else 0:6.2f} "
                f"{100 * g / e if e else 0:5.0f}% {n:7d}")
        if subs and elapsed - covered > 0.05 * elapsed:
            gap = elapsed - covered
            lines.append(f"  {'(not covered by a sub-span)':30} {gap / 60:7.2f} "
                         f"{100 * gap / total:6.1f}% {gap / len(clips):8.1f} "
                         f"{gap / frames * 1000:9.1f}")
    lines += ["-" * 96,
              f"{'TOTAL':32} {total / 60:7.2f} {100.0:6.1f}% "
              f"{total / len(clips):8.1f} {total / frames * 1000:9.1f}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_summary(path: str, rows: list[dict]) -> None:
    """The table across clips, one row per clip, rewritten after each clip finishes.

    rows replace whatever the file already holds for the same clips, and every other
    row is kept, so a run of one clip updates that clip's row instead of leaving a
    table of one. A kept row is from whichever run last did that clip, possibly on
    older code, and a column added since then is blank in it.
    """
    fresh = {row["clip"] for row in rows}
    kept = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            kept = [row for row in csv.DictReader(f) if row["clip"] not in fresh]
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), restval="",
                             extrasaction="ignore")
        out.writeheader()
        out.writerows(sorted(kept + rows, key=lambda row: row["clip"]))


def process_clip(video_path: str) -> dict:
    """Every stage for one clip, timed.

    The stages are wrapped rather than re-indented into a timing block so that
    this file's diff stays about timing. The spans go to their own file beside
    the clip's other output, because a single duration column can never show two
    stages that ran at once, and showing that is the point of recording spans.
    """
    spans = timing.Spans()
    with timing.clip(spans):
        row = _run_stages(video_path)
    row["t_wall"] = round(spans.wall(), 1)
    for name in STAGES:
        seconds = spans.elapsed(name)
        row[f"t_{name}"] = round(seconds, 1) if seconds else ""
        cpu = spans.cpu(name)
        row[f"c_{name}"] = round(cpu, 1) if seconds else ""
    row["cpu_total"] = round(spans.total_cpu(), 1)
    # Average cores in use across the clip. 1.0 means everything ran on one core;
    # higher means a thread pool did something. This is the column that says
    # whether nine of the ten cores are idle.
    row["cores"] = round(spans.total_cpu() / spans.wall(), 2) if spans.wall() else ""
    row["gpu_busy"] = round(spans.gpu_busy(), 1)
    row["gpu_idle"] = round(spans.gpu_idle(), 1)
    row["overlap"] = round(spans.overlap(), 1)
    row["run_peak_rss_gb"] = round(spans.run_peak_rss_gb(), 2)
    spans.write(f"{OUT_ROOT}/{row['clip']}/timing_spans.csv")
    write_performance(f"{OUT_ROOT}/performance.csv", row["clip"],
                      int(row["frames"] or 0), spans)
    return row


def _run_stages(video_path: str) -> dict:
    """Every stage for one clip. Never raises: a failure becomes a row.

    The stages are guarded separately because they are independent. Hit detection
    needs only the track, the frame rate and the frame size; the shuttle network
    needs the empty court but not the homography. So a clip whose court cannot be
    found still gets its shuttle and its hits, and its demo video without the court
    lines - which is exactly the clip where seeing them matters. Only losing the frames
    or the shuttle track stops a clip early, because every later stage and the video
    are built on those.
    """
    # From the same components the label is built from, so the three columns always
    # agree with the folder and with each other. Short paths simply have less to say
    # rather than reaching past the start of the path for something to put here.
    parts = clip_path_parts(video_path)
    row = {
        "clip": clip_label(video_path),
        "category": parts[-3] if len(parts) >= 3 else "",
        "match": parts[-2] if len(parts) >= 2 else "",
        "frames": "", "fps": "", "segments": "", "lines_found": "", "court_ok": "",
        "court_score": "", "court_runner_up": "", "shuttle_median_conf": "",
        "shuttle_tracked_frac": "", "pose_near_seen": "", "pose_far_seen": "",
        "pose_far_conf": "", "pose_on_court_median": "", "serve_frame": "",
        "n_events": "", "event_frames": "", "smallest_gap": "",
        "landing_frame": "", "landing_conf": "", "attr_near": "",
        "attr_far": "", "attr_nohit": "", "attr_breaks": "", "attr_min_margin": "",
        "model_hits": "", "model_hits_unmatched": "",
        "landing_x_m": "", "landing_y_m": "", "landing_side": "", "call": "",
        "marginal": "", "margin_m": "", "margin_steps": "", "uncertainty_m": "",
        "winner": "", "winner_rule": "", "last_hitter": "",
        "last_hit_crossed_net": "", "error": "",
        # Seconds per stage, plus what the clip cost as a whole. t_wall is the
        # clock on the wall; the stage columns sum to it only while the pipeline
        # is serial, and the gap once it is not is the overlap that bought the
        # speed. gpu_idle is wall clock minus the time the GPU was busy.
        "t_wall": "", "t_load": "", "t_court": "", "t_shuttle": "", "t_poses": "",
        "t_hits": "", "t_attr": "", "t_outcome": "", "t_demo": "",
        # c_* is CPU seconds for the same stage. t_ minus c_ is time the stage
        # spent waiting rather than computing - on the GPU, on disk, or on swap.
        "c_load": "", "c_court": "", "c_shuttle": "", "c_poses": "",
        "c_hits": "", "c_attr": "", "c_outcome": "", "c_demo": "",
        "cpu_total": "", "cores": "",
        "gpu_busy": "", "gpu_idle": "", "overlap": "", "run_peak_rss_gb": "",
    }
    out_dir = f"{OUT_ROOT}/{row['clip']}"

    try:
      with timing.span('load'):
        with timing.span("load.decode"):
            frames = read_all_frames(video_path)
            fps = cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FPS)
        # Before any stage looks at them, so every stage sees one geometry. Correcting
        # only for the court would leave the homography in straightened coordinates
        # and the shuttle and players in bent ones, and the two would disagree
        # silently.
        calibration = calibration_for(video_path)
        if calibration is not None:
            check_frame_size(calibration[2], frames[0], calibration[3])
            print(f"    straightened with {calibration[3]}", flush=True)
            # In place, one frame at a time, rather than building a whole second
            # list and then rebinding. A 1080p frame is 5.9 MB decoded, so the
            # list-comprehension form held both copies at once and doubled the
            # peak: 13 GB for the 1161-frame rally on a 16 GB machine, which is
            # what sent it into swap and made its shuttle stage take 1255s where a
            # 1202-frame rally took 210s. Replacing each element as it is
            # straightened keeps at most one extra frame alive.
            with timing.span("load.undistort"):
                maps = undistort_maps(calibration[0], calibration[1],
                                      frames[0].shape[1], frames[0].shape[0])
                for i, frame in enumerate(frames):
                    frames[i] = undistort_with_maps(frame, maps)
        height, width = frames[0].shape[:2]
        row["frames"], row["fps"] = len(frames), round(fps, 2)
        # Re-read from the video rather than reusing the frames already in memory.
        # That shortcut is what once put a player in this picture: the median is
        # only as good as the frames chosen for it, and BACKGROUND_SAMPLING chooses
        # them deliberately.
        background = run_background(video_path, f"{out_dir}/background", calibration)
    except Exception as error:  # nothing downstream can run without these
        row["error"] = f"load: {error}"
        return row

    try:
        with timing.span('court'):
            court = run_court(background, f"{out_dir}/court_detection", row)
    except Exception:
        court = None
        row["error"] = f"court: {traceback.format_exc(limit=1).strip()}"

    try:
        with timing.span('shuttle'):
            track = run_shuttle(frames, background, fps,
                                f"{out_dir}/shuttle_detection", row)
    except Exception:
        row["error"] = (row["error"] + " | " if row["error"] else "") + \
            f"shuttle: {traceback.format_exc(limit=1).strip()}"
        return row

    # No court, no poses and no attribution. Both stages answer "which of these
    # people is playing", and without the homography that question cannot be asked -
    # only guessed at, which is worse than declining.
    players = None
    if court is None:
        row["error"] = (row["error"] + " | " if row["error"] else "") + \
            "poses: skipped, no court"
    else:
        try:
            with timing.span('poses'):
                players = run_poses(frames, court, fps, f"{out_dir}/player_pose", row)
        except Exception:
            row["error"] = (row["error"] + " | " if row["error"] else "") + \
                f"poses: {traceback.format_exc(limit=1).strip()}"

    hits_ok = True
    try:
        with timing.span('hits'):
            events, landing = run_hits(track, fps, width, height,
                                       f"{out_dir}/hit_detection", row)
    except Exception:
        hits_ok, events, landing = False, [], None
        row["error"] = (row["error"] + " | " if row["error"] else "") + \
            f"hits: {traceback.format_exc(limit=1).strip()}"

    verdicts = model_hits = probs = claim_frames = None
    if players is not None and court is not None and hits_ok:
        try:
            with timing.span('attr'):
                verdicts, model_hits, probs, claim_frames = run_attribution(
                    track, players, events, width, height,
                    f"{out_dir}/hit_attribution", row)
        except Exception:
            row["error"] = (row["error"] + " | " if row["error"] else "") + \
                f"attribution: {traceback.format_exc(limit=1).strip()}"

    # The one stage that answers who won. It needs the court to place the landing and a
    # landing to place, so a clip missing either gets no verdict rather than a guess.
    # no_call is what the video ends on when there is no answer, so it has to name the
    # stage that stopped the answer rather than only saying there is none.
    call = outcome = None
    no_call = "the shuttle was not tracked at the landing"
    if court is None or landing is None:
        no_call = ("no court was found" if court is None
                   else "hit detection failed" if not hits_ok
                   else "no hit was found")
        row["error"] = (row["error"] + " | " if row["error"] else "") + \
            f"outcome: skipped, no {'court' if court is None else 'landing'}"
    else:
        try:
            with timing.span('outcome'):
                _, call, outcome = run_outcome(
                    frames, track, events, landing, verdicts, court,
                    f"{out_dir}/outcome_prediction", row)
        except Exception:
            no_call = "the outcome stage failed"
            row["error"] = (row["error"] + " | " if row["error"] else "") + \
                f"outcome: {traceback.format_exc(limit=1).strip()}"

    try:
      with timing.span('demo'):
        write_demo_video(frames, fps, track, court, players, events, landing, verdicts,
                         model_hits, probs, claim_frames, call, outcome, no_call,
                         read_labels_for_panel(video_path, len(frames), row),
                         demo_video_path(row["clip"]))
    except Exception:
        row["error"] = (row["error"] + " | " if row["error"] else "") + \
            f"demo: {traceback.format_exc(limit=1).strip()}"
    return row


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    clips = sys.argv[1:] or (CLIPS if CLIPS is not None else choose_clips(
        DATASET, MATCHES_PER_CATEGORY, SEED
    ))
    check_labels_are_distinct(clips)
    print(f"{len(clips)} clip(s):")
    for path in clips:
        print(f"  {path}")

    rows = []
    for i, path in enumerate(clips, 1):
        print(f"\n[{i}/{len(clips)}] {clip_label(path)}", flush=True)
        row = process_clip(path)
        rows.append(row)
        # Written after every clip rather than at the end, so a run that is still
        # going can still be read, and one that dies half way keeps what it had.
        write_summary(f"{OUT_ROOT}/summary.csv", rows)
        print(f"    court {row['court_ok'] or 'FAILED'} score={row['court_score']}  "
              f"shuttle conf={row['shuttle_median_conf']}  "
              f"pose near/far seen={row['pose_near_seen']}/{row['pose_far_seen']} "
              f"far conf={row['pose_far_conf']}  "
              f"serve={row['serve_frame']}  events={row['n_events']}  "
              f"landing={row['landing_frame'] or 'none'}  "
              f"near/far/nohit={row['attr_near']}/{row['attr_far']}/"
              f"{row['attr_nohit']} breaks={row['attr_breaks']}  "
              f"call={row['call'] or 'none'}"
              f"{' (marginal)' if row['marginal'] == 1 else ''}  "
              f"winner={row['winner'] or 'none'} "
              f"(by {row['winner_rule'] or '-'})  "
              f"{row['error']}", flush=True)
        # The time line is separate from the result line above because it answers a
        # different question, and because a run being read for results should not
        # have to step over seconds-per-stage to find the winner.
        print(f"    {row['t_wall']}s total | load {row['t_load']} court {row['t_court']} "
              f"shuttle {row['t_shuttle']} poses {row['t_poses']} demo {row['t_demo']} "
              f"| cpu {row['cpu_total']}s ({row['cores']} cores) "
              f"gpu {row['gpu_busy']}s idle {row['gpu_idle']}s "
              f"| run peak {row['run_peak_rss_gb']} GB", flush=True)

    print(f"\nsaved {OUT_ROOT}/summary.csv; demo videos in {DEMO_ROOT}/")

    failed = [r["clip"] for r in rows if r["court_ok"] != 1]
    print(f"court found on {len(rows) - len(failed)}/{len(rows)} clips"
          + (f"; failed: {', '.join(failed)}" if failed else ""))

    # The answer the whole pipeline exists for, gathered in one place. A star marks a
    # call closer to the line than the measurement behind it - those are the ones to
    # watch first.
    called = [r for r in rows if r["winner"]]
    print(f"winner called on {len(called)}/{len(rows)} clips"
          + ("; " + ", ".join(
              f"{r['clip']}: {r['call']} -> {r['winner']}"
              + ("*" if r["marginal"] == 1 else "") for r in called) if called else ""))

    # A clip that measured the landing and still could not award the rally. It is its
    # own line rather than part of the count above, because the reason is specific and
    # fixable: the shuttle landed out and hit attribution named nobody at the last hit,
    # so there is no player to lose the point.
    unawarded = [r["clip"] for r in rows if r["winner_rule"] == "hitter unknown"]
    if unawarded:
        print(f"landed out with no attributed hitter, so no winner: "
              f"{', '.join(unawarded)}")


if __name__ == "__main__":
    main()

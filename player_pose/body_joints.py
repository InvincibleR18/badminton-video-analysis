"""Find people in each frame and place their seventeen body joints.

Two models, run in that order, because that is what a top-down pose estimator is:
a detector says where the people are, and a second network looks at each person's
crop on its own and finds the joints in it. The crop is resized up to 384x288
before the joint network sees it, which is the whole reason to do it this way - the
far player is perhaps sixty pixels tall in the frame, and a model that reads the
whole frame at once has only those sixty pixels to work with, while this one gets a
384-pixel-tall picture of them.

The two are kept as separate functions rather than one call because something has
to happen in between: nineteen people are visible in a broadcast frame of the
reference clip and only two of them are playing. Dropping the boxes that are not on
the court first means the joint network runs a few times per frame instead of
nineteen, and that filter needs the court, which is not this module's business (see
near_and_far).

Both models are ONNX and run under onnxruntime, so nothing here depends on torch.
That is deliberate: the shuttle network owns the torch dependency and this stage
having its own runtime keeps the two from constraining each other's versions.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

import timing

# Both models are downloaded on first use, and this is what decides where to. Without
# it they land in ~/.cache/rtmlib, which is invisible from the project - the shuttle
# network's weights are in weights/, and a second set of weights living somewhere
# else entirely is a thing nobody finds when they need to. rtmlib reads TORCH_HOME
# when it picks a download directory, so setting it here puts everything in one
# place: weights/hub/checkpoints/.
#
# Set before importing rtmlib is not required - it reads the variable at download
# time, not import time - but it is set here anyway so the two lines stay together.
WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
os.environ.setdefault("TORCH_HOME", str(WEIGHTS_DIR))

from rtmlib import RTMPose, YOLOX  # noqa: E402  (must follow TORCH_HOME)

# COCO's seventeen joints, in the order every model here reports them.
JOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
N_JOINTS = len(JOINT_NAMES)
LEFT_ANKLE, RIGHT_ANKLE = 15, 16

# Which person detector and which joint model. The detector reads the whole frame
# every frame, so its cost is fixed and a middling one is the right trade; the joint
# model only ever sees the handful of boxes left after the court filter, so the
# largest one is close to free and is worth it for the far player.
#
# 384x288 is also the input size the model this feeds - kwyoke's hit detector - was
# trained against, via HRNet-w48 at the same resolution. Different joint models place
# a wrist a pixel or two differently and those offsets are part of what a downstream
# model learns, so matching the resolution costs nothing and removes one way for this
# to be subtly wrong.
DETECTOR_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "yolox_m_8xb8-300e_humanart-c2c7a14a.zip"
)
DETECTOR_INPUT_SIZE = (640, 640)
POSE_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip"
)
POSE_INPUT_SIZE = (288, 384)

# A detection below this is not passed on. Deliberately low: the court filter in
# assignment is what actually removes the crowd, and it can only remove people it was
# given. A missed player cannot be recovered later, a spectator can.
MIN_BOX_SCORE = 0.3

# Below this a joint is reported but should not be trusted as a measurement. Taken
# from kwyoke, who used the same figure when building the data their model learned
# from, so what goes downstream is filtered the way that model expects.
MIN_JOINT_SCORE = 0.3

# Where the two networks run. rtmlib maps "mps" onto onnxruntime's CoreML provider,
# which puts them on the Apple GPU and Neural Engine instead of the CPU cores.
#
# Measured on the reference clip: 329 -> 35 ms/frame for the detector and 463 -> 55
# for the joints, so a clip goes from about 516 seconds to 59. Nine times, and it is
# the difference between a ten-clip run taking an afternoon and taking ten minutes.
#
# Checked before adopting, because a different execution provider is free to compute
# something slightly different. Boxes agree to 0.4px. Joints agree to 1.8px on the
# two players - and disagree by up to 46px on the crowd, where the model is guessing
# at a half-occluded spectator and the argmax of a flat distribution can land
# anywhere. That is fine here only because the court filter throws those away before
# anything reads them; it would not be fine in a pipeline that used every detection.
POSE_DEVICE = "mps"

# HRNet-w48 at the same 384x288, which is the model kwyoke actually used, run through
# MMPose. Config and weights are vendored into weights/hrnet rather than left in a
# cloned mmpose checkout, so this does not depend on a directory nobody owns.
HRNET_CONFIG = WEIGHTS_DIR / "hrnet" / "td-hm_hrnet-w48_8xb32-210e_coco-384x288.py"
HRNET_WEIGHTS = WEIGHTS_DIR / "hrnet" / "hrnet_w48.pth"

# Which joint model the pipeline uses: "rtmpose" or "hrnet".
#
# They are interchangeable - same seventeen joints, same order, same 384x288 crop -
# and the only reason to prefer one is what it does to the near/far verdicts
# downstream, which is a different question from which places joints better. HRNet is
# what kwyoke trained that model on, so its joint placements are the ones it learned
# to read; RTMPose is newer, and about twice as fast here.
POSE_MODEL = "hrnet"


class PersonPose(NamedTuple):
    """One person in one frame.

    Everything is in the original video's pixels, like ShuttlePeak, so it lines up
    with the court homography without conversion. The one model downstream that
    wants fractions of the frame instead does that conversion itself, at the point
    where it is needed and documented.

    The detector reports no confidence of its own - it returns boxes and nothing
    else - so mean_joint_score is the only measure of how sure anything is that this
    is a person, and it is what assignment ranks people by.
    """

    box: tuple[float, float, float, float]   # x1, y1, x2, y2
    joints: np.ndarray                        # (17, 2)
    joint_scores: np.ndarray                  # (17,)

    @property
    def height_px(self) -> float:
        """How tall this person is in the picture. A stand-in for how far away they
        are, and the only scale this module has: a pixel means something different in
        the near court and the far court, so anything measured in pixels has to be
        divided by this before the two halves can be compared."""
        return self.box[3] - self.box[1]

    @property
    def mean_joint_score(self) -> float:
        return float(np.mean(self.joint_scores))


# Both networks are built once per process and kept, rather than once per clip.
#
# A run over the whole dataset does every clip in one process, and rebuilding these
# each time is pure repetition: measured about 10.8s to load HRNet's weights and
# about 5s for onnxruntime to compile the detector for CoreML, per clip. Across 31
# rallies that is roughly eight minutes spent loading the same two files.
#
# Keyed by nothing because nothing varies - the weights, the input sizes and the
# device are all module constants. Holding them costs about 350 MB, against frames
# that already run to gigabytes.
_detector = None
_joint_model = None


def detect_person_boxes_yolox(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Every person the detector can find in each frame, as (n, 4) boxes.

    x1, y1, x2, y2 in pixels, empty when nothing was found. Everyone is returned,
    players and crowd alike; sorting out which two are playing needs the court and
    happens in assignment.
    """
    global _detector
    if _detector is None:
        with timing.detail("poses.load_detector"):
            _detector = YOLOX(
                onnx_model=DETECTOR_URL,
                model_input_size=DETECTOR_INPUT_SIZE,
                score_thr=MIN_BOX_SCORE,
                backend="onnxruntime",
                device=POSE_DEVICE,
            )
    detector = _detector
    with timing.detail("poses.detect", gpu=True):
        return [
            np.asarray(detector(frame), dtype=np.float64).reshape(-1, 4)
            for frame in frames
        ]


def estimate_joints(
    frames: list[np.ndarray], boxes_per_frame: list[np.ndarray],
    model: str = POSE_MODEL,
) -> list[list[PersonPose]]:
    """Seventeen joints for each box handed in, from whichever model is selected.

    The two produce the same thing in the same format, so everything downstream is
    written against this rather than against either of them.
    """
    if model == "hrnet":
        return estimate_joints_hrnet(frames, boxes_per_frame)
    return estimate_joints_rtmpose(frames, boxes_per_frame)


# How many person crops go to the joint model in one call.
#
# Measured on this machine: 85.1 ms per person at batch 1, 62.5 at 2, 51.8 at 4,
# 48.7 at 8, 39.8 at 16. A 384x288 crop is far too small to fill the GPU on its
# own, so the win here is real - unlike the shuttle network, whose 288x512 input
# already saturates it and which gains 5% from the same change.
#
# 16 costs about 21 MB of crops in flight, which is nothing beside the frames
# already held, and is where the curve flattens.
POSE_BATCH = 16


def estimate_joints_hrnet(
    frames: list[np.ndarray], boxes_per_frame: list[np.ndarray]
) -> list[list[PersonPose]]:
    """Seventeen joints per box, from HRNet-w48 384x288 through MMPose.

    Imported inside the function because MMPose pulls in torch, mmcv and mmdet, and a
    run using RTMPose should not pay for that or fail if it is missing.

    Crops from many frames go to the network together rather than one frame at a
    time. This is inference_topdown's own code path with the batch made bigger:
    the same transform pipeline produces the crops, so what the network sees is
    unchanged, and only how many it sees at once differs. Two costs go away.

    The first is the GPU being fed a single 384x288 crop at a time, which does not
    come close to filling it.

    The second is that inference_topdown rebuilds the whole transform pipeline on
    every call - once per frame, so several hundred times a rally - along with
    re-setting the global registry scope. Both are hoisted out here and done once.
    """
    import torch
    from mmengine.dataset import Compose, pseudo_collate
    from mmengine.registry import init_default_scope
    from mmpose.apis import init_model

    global _joint_model
    if _joint_model is None:
        with timing.detail("poses.load_hrnet"):
            model = init_model(str(HRNET_CONFIG), str(HRNET_WEIGHTS),
                               device=POSE_DEVICE)
            scope = model.cfg.get("default_scope", "mmpose")
            if scope is not None:
                init_default_scope(scope)
            _joint_model = (model, Compose(model.cfg.test_dataloader.dataset.pipeline))
    model, pipeline = _joint_model

    # One entry per person to find, flattened across frames so a batch can span
    # them. Frames with nobody on court contribute nothing and keep their empty
    # list, which is what the old loop did by skipping them.
    jobs = [(i, box) for i, boxes in enumerate(boxes_per_frame)
            for box in np.asarray(boxes)[:, :4]]
    people_per_frame: list[list[PersonPose]] = [[] for _ in frames]

    for start in range(0, len(jobs), POSE_BATCH):
        chunk = jobs[start:start + POSE_BATCH]
        with timing.detail("poses.crop"):
            data_list = []
            for frame_i, box in chunk:
                data_info = dict(img=frames[frame_i])
                data_info["bbox"] = box[None]                      # shape (1, 4)
                data_info["bbox_score"] = np.ones(1, dtype=np.float32)
                data_info.update(model.dataset_meta)
                data_list.append(pipeline(data_info))
            batch = pseudo_collate(data_list)

        with timing.detail("poses.joints", gpu=True):
            with torch.no_grad():
                found = model.test_step(batch)

        # Results come back in the order they were sent, and jobs were built in
        # frame order, so appending here rebuilds each frame's list in its
        # original box order.
        for (frame_i, box), result in zip(chunk, found):
            people_per_frame[frame_i].append(PersonPose(
                box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                joints=np.asarray(result.pred_instances.keypoints[0],
                                  dtype=np.float64),
                joint_scores=np.asarray(result.pred_instances.keypoint_scores[0],
                                        dtype=np.float64),
            ))
    return people_per_frame


def estimate_joints_rtmpose(
    frames: list[np.ndarray], boxes_per_frame: list[np.ndarray]
) -> list[list[PersonPose]]:
    """Seventeen joints for each box handed in, from RTMPose-x 384x288.

    Takes the boxes rather than finding them, so the caller can cut the list down to
    the people who might be playing first. One PersonPose per box, in the order the
    boxes were given.
    """
    pose_model = RTMPose(
        onnx_model=POSE_URL,
        model_input_size=POSE_INPUT_SIZE,
        backend="onnxruntime",
        device=POSE_DEVICE,
    )
    people_per_frame = []
    for frame, boxes in zip(frames, boxes_per_frame):
        if len(boxes) == 0:
            people_per_frame.append([])
            continue
        joints, scores = pose_model(frame, bboxes=boxes[:, :4].tolist())
        people_per_frame.append([
            PersonPose(
                box=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                joints=np.asarray(person_joints, dtype=np.float64),
                joint_scores=np.asarray(person_scores, dtype=np.float64),
            )
            for b, person_joints, person_scores in zip(boxes, joints, scores)
        ])
    return people_per_frame

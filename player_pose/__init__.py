"""Find the two players in a rally video and place their body joints.

The stages run in order:

    detect_person_boxes_yolox   body_joints  - everyone on screen, as boxes
    keep_boxes_on_court         near_and_far - drop the crowd, using the court
    estimate_joints             body_joints  - seventeen joints per surviving box
    assign_near_far             near_and_far - which two are playing, and which is which
    carry_forward_missing       near_and_far - fill gaps where a player was lost

So: body_joints runs the two neural networks and knows nothing about badminton.
near_and_far knows about badminton and runs no networks - it is the module that
decides, from the court, which of the people on screen are the two playing and
which end each is at.

The court filter sits in the middle rather than at the end because the joint model
is the expensive part and runs once per box: filtering first takes the reference
clip's nineteen people down to a handful.

This exists to feed hit attribution, which needs both players' joints and the
shuttle in the same frame to say who hit it. drawing puts both skeletons over a
frame, which is how the assignment is checked.
"""

from .body_joints import (
    JOINT_NAMES,
    POSE_DEVICE,
    POSE_MODEL,
    LEFT_ANKLE,
    MIN_JOINT_SCORE,
    N_JOINTS,
    RIGHT_ANKLE,
    PersonPose,
    detect_person_boxes_yolox,
    estimate_joints,
    estimate_joints_hrnet,
    estimate_joints_rtmpose,
)
from .near_and_far import (
    ON_COURT_MARGIN_END_M,
    ON_COURT_MARGIN_SIDE_M,
    PlayerPoses,
    assign_near_far,
    box_ground_point,
    carry_forward_missing,
    is_on_court,
    keep_boxes_on_court,
    metres_outside_court,
    pose_ground_point,
    to_court_metres,
)
from .drawing import SKELETON, draw_players, draw_players_plain, pose_frame

__all__ = [
    "JOINT_NAMES",
    "POSE_DEVICE",
    "POSE_MODEL",
    "LEFT_ANKLE",
    "MIN_JOINT_SCORE",
    "N_JOINTS",
    "RIGHT_ANKLE",
    "PersonPose",
    "detect_person_boxes_yolox",
    "estimate_joints",
    "estimate_joints_hrnet",
    "estimate_joints_rtmpose",
    "ON_COURT_MARGIN_END_M",
    "ON_COURT_MARGIN_SIDE_M",
    "PlayerPoses",
    "assign_near_far",
    "box_ground_point",
    "carry_forward_missing",
    "is_on_court",
    "keep_boxes_on_court",
    "metres_outside_court",
    "pose_ground_point",
    "to_court_metres",
    "SKELETON",
    "draw_players",
    "draw_players_plain",
    "pose_frame",
]

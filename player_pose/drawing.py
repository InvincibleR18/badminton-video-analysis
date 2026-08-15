"""Draw the two players over a frame, so the assignment can be checked by eye.

Takes an image and returns an image; writing the video is the runner's job
(GUIDELINES 1), the same arrangement as court_detection.drawing.

This picture exists to answer three questions, and it is built around them. Do the
joints sit on the actual limbs. Does the far player's skeleton hold together at the
size they appear. And do near and far ever swap - which is why the two are drawn in
different colours and labelled, rather than both being drawn in green.

Joints the model is unsure of are drawn hollow. A skeleton drawn solid everywhere
looks equally trustworthy everywhere, and the far player's wrist is the joint most
likely to be a guess and the one the hit detector leans on hardest.
"""

from __future__ import annotations

import cv2
import numpy as np

from .body_joints import MIN_JOINT_SCORE, PersonPose
from .near_and_far import PlayerPoses, pose_ground_point

# How the seventeen joints connect up into a body.
SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4),                    # head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),           # shoulders and arms
    (5, 11), (6, 12), (11, 12),                        # torso
    (11, 13), (13, 15), (12, 14), (14, 16),            # legs
)

NEAR_COLOUR = (80, 220, 80)      # green
FAR_COLOUR = (240, 160, 60)      # blue
CARRIED_COLOUR = (0, 165, 255)   # orange: this pose is a repeat, not a measurement
WHITE = (255, 255, 255)


def _draw_person(image, person: PersonPose, colour, label: str) -> None:
    joints = person.joints
    confident = person.joint_scores >= MIN_JOINT_SCORE

    for a, b in SKELETON:
        if confident[a] and confident[b]:
            cv2.line(image, tuple(np.round(joints[a]).astype(int)),
                     tuple(np.round(joints[b]).astype(int)), colour, 2)

    for i, (point, sure) in enumerate(zip(joints, confident)):
        centre = tuple(np.round(point).astype(int))
        # Hollow when the model is unsure, so a guessed wrist is visibly a guess.
        cv2.circle(image, centre, 3, colour, -1 if sure else 1)

    x1, y1, x2, y2 = (int(round(v)) for v in person.box)
    cv2.rectangle(image, (x1, y1), (x2, y2), colour, 1)
    cv2.putText(image, label, (x1, max(y1 - 8, 14)), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, colour, 2)

    # The point the court test actually used. If a skeleton looks right but the
    # player was put in the wrong half, this is the thing to look at.
    ground = pose_ground_point(person)
    if ground is not None:
        cv2.drawMarker(image, (int(round(ground[0])), int(round(ground[1]))),
                       colour, cv2.MARKER_TILTED_CROSS, 12, 2)


def draw_players(image: np.ndarray, players: PlayerPoses) -> np.ndarray:
    """Both players' skeletons, drawn onto `image` in place.

    No caption and no copy, so the review video can lay this over the court and the
    shuttle without three captions fighting for the same corner. The same split as
    court_detection.drawing, which has draw_court_lines for going under play and
    draw_court_model_overlay for the standalone picture.
    """
    for person, carried, name, colour in (
        (players.near, players.near_carried, "NEAR", NEAR_COLOUR),
        (players.far, players.far_carried, "FAR", FAR_COLOUR),
    ):
        if person is None:
            continue
        label = f"{name} {person.mean_joint_score:.2f}"
        if carried:
            label += " (carried)"
        _draw_person(image, person, CARRIED_COLOUR if carried else colour, label)
    return image


def pose_frame(frame: np.ndarray, players: PlayerPoses) -> np.ndarray:
    """One video frame with both players' skeletons drawn, labelled and captioned.

    The standalone picture for this stage. The caption carries what only this stage
    knows - how many people survived the court filter, and whether a player is
    missing entirely - which is what the pose overlay is watched for.
    """
    panel = draw_players(frame.copy(), players)

    missing = [
        name for person, name in ((players.near, "NEAR"), (players.far, "FAR"))
        if person is None
    ]
    caption = f"frame {players.frame}  on court: {players.n_on_court}"
    if missing:
        caption += f"  MISSING: {' '.join(missing)}"
    cv2.putText(panel, caption, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    return panel

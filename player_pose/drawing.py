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
HALO_COLOUR = (0, 0, 0)          # the outline that makes a skeleton read over any kit

# How heavy draw_players_plain draws a body. Thin, because it is drawn over play that
# somebody is watching rather than a still being read: a heavier skeleton hides the
# limb it is describing. The halo adds one pixel each side of a bone, so a body reads
# at three pixels rather than the two it is drawn at.
PLAIN_LINE_THICKNESS = 2
PLAIN_JOINT_RADIUS = 3
HALO_MARGIN = 1


def _draw_skeleton(image, person: PersonPose, colour, hollow_unsure: bool = True,
                   thickness: int = 2, joint_radius: int = 3,
                   halo: bool = False, joint_colour: tuple | None = None) -> None:
    """The seventeen joints and the bones between them, and nothing else.

    Split out of _draw_person so the demo video can draw the same body without the
    box, the label's score and the ground marker that go with it here.

    halo outlines every bone and joint in black first, in one pass before any colour
    is drawn, so a later bone's outline cannot cut across an earlier bone's line. It
    exists because a skeleton has to be visible over whatever the players are wearing,
    and kit colour is not something this code gets to choose: on professional_match18
    the near player wears light blue and a blue skeleton drawn straight onto it
    disappears. With the outline the same colour reads over any shirt.

    Off by default, and with it the antialiasing too, so every diagnostic picture is
    drawn exactly as it was before this existed.

    joint_colour separates the dots from the bones. Drawn in the same colour they
    disappear into the limb and the skeleton reads as one solid stick figure; in a
    different one the joints read as what they are, the seventeen points the model
    actually placed, with the bones as lines drawn between them. None keeps them the
    same, which is what every diagnostic picture wants.
    """
    joints = person.joints
    confident = person.joint_scores >= MIN_JOINT_SCORE
    bones = [(a, b) for a, b in SKELETON if confident[a] and confident[b]]
    line_type = cv2.LINE_AA if halo else cv2.LINE_8
    joint_colour = colour if joint_colour is None else joint_colour

    passes = ([(HALO_COLOUR, thickness + HALO_MARGIN, HALO_COLOUR,
                joint_radius + HALO_MARGIN)] if halo else [])
    passes.append((colour, thickness, joint_colour, joint_radius))

    for bone_colour, bone_thickness, dot_colour, dot_radius in passes:
        for a, b in bones:
            cv2.line(image, tuple(np.round(joints[a]).astype(int)),
                     tuple(np.round(joints[b]).astype(int)), bone_colour,
                     bone_thickness, line_type)

        for point, sure in zip(joints, confident):
            centre = tuple(np.round(point).astype(int))
            # Hollow when the model is unsure, so a guessed wrist is visibly a guess.
            cv2.circle(image, centre, dot_radius, dot_colour,
                       -1 if sure or not hollow_unsure else 1, line_type)


def _draw_person(image, person: PersonPose, colour, label: str) -> None:
    _draw_skeleton(image, person, colour)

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

    No caption and no copy, so a caller can lay this over the court and the shuttle
    without captions fighting for the same corner. The same split as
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


def draw_players_plain(image: np.ndarray, players: PlayerPoses,
                       near_colour: tuple = NEAR_COLOUR,
                       far_colour: tuple = FAR_COLOUR,
                       joint_colour: tuple = WHITE) -> np.ndarray:
    """Both players' skeletons and which end they are at, for the demo video.

    Four things draw_players shows are left out, and they are the four this stage is
    watched for rather than shown with: the joint score in the label, the person box,
    the ground point the court test used, and the hollow joints marking a guess. Each
    answers a question about whether the pose is right, which is not the question a
    demo is answering - and all four are still available, as numbers, in the demo's
    diagnostic panel.

    A carried pose is drawn in its player's own colour rather than the orange
    draw_players gives it. Orange there means "this is a repeat, not a measurement",
    which is worth a colour when checking the stage; in a demo it is a body that
    changes colour for a few frames for no visible reason.

    The label and the skeleton are both outlined in black rather than sitting on a
    chip, because an outline is what makes one palette work over any floor and any
    kit, which a chip behind a label cannot do for the body itself.

    The joints are a different colour from the bones - white by default, against the
    two player colours. Drawn in the same colour they vanish into the limb and the
    whole thing reads as one stick figure; different, they read as the seventeen
    points the model actually placed, which is what a pose estimator produces.

    The colours are parameters because the caller owns its own palette. The defaults
    for near and far are this module's, which every diagnostic picture uses and which
    must not move; the demo video passes a different pair.
    """
    for person, name, colour in ((players.near, "NEAR", near_colour),
                                 (players.far, "FAR", far_colour)):
        if person is None:
            continue
        _draw_skeleton(image, person, colour, hollow_unsure=False,
                       thickness=PLAIN_LINE_THICKNESS,
                       joint_radius=PLAIN_JOINT_RADIUS, halo=True,
                       joint_colour=joint_colour)
        x1, y1 = int(round(person.box[0])), int(round(person.box[1]))
        at = (x1, max(y1 - 10, 20))
        for outline, width in ((True, PLAIN_LINE_THICKNESS + 3), (False, 2)):
            cv2.putText(image, name, at, cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                        (0, 0, 0) if outline else colour, width, cv2.LINE_AA)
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

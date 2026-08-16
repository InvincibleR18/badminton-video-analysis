"""Decide which two of the people on screen are the players, and which is which.

A broadcast frame holds the crowd, the line judges, the umpire and two players, and
everything downstream is written in terms of "the near player" and "the far player".
Getting this wrong is the failure that matters most in this stage, because it is
silent: a spectator's skeleton is a perfectly good skeleton, and nothing after this
can tell that it belongs to the wrong person.

The court is what separates them. Feet are the only part of a person that is
actually on the floor, so a foot is the only point the court homography applies to -
a bounding box includes raised arms and a racket and sticks out well past the lines.
Map a person's feet into court metres and a spectator lands in the tenth row.

Which of the two is near is then decided by comparing them to each other rather than
against the halfway line. Both are shifted the same way by the one thing that breaks
the mapping - a jumping player's feet are off the floor, and the homography reads
height as distance, so it puts them further up the court than they are - and a
comparison between two people survives that, where a fixed line does not.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from court_detection import COURT_LENGTH_M, COURT_WIDTH_M, Court, NET_DISTANCE_M

from .body_joints import LEFT_ANKLE, MIN_JOINT_SCORE, RIGHT_ANKLE, PersonPose

# How far outside the painted lines someone can be and still be taken for a player.
# In metres rather than pixels precisely so that it means the same thing at both ends
# of the court, where a metre is a very different number of pixels.
#
# The two directions get different margins because the game is not symmetric and
# neither is who stands where. Lengthwise, a player chasing a clear steps well behind
# their own baseline, so that margin has to be generous. Sideways, it is the feet that
# matter and they stay close to the sideline even on a wide lunge - it is the racket
# that reaches, and the racket is not what is being measured here. Sideways is also
# where the officials are: on the reference clip the umpire's chair puts him 1.71m
# outside the left sideline, close enough to the net that a single symmetric margin
# wide enough for a deep retrieval also swallows him.
#
# He was, on that frame, rejected anyway - his joints scored 0.53 against the players'
# 0.79 and 0.78. That is not a margin worth relying on, because the far player is the
# one whose score collapses when they are small or half-occluded, and losing that
# comparison would put the umpire's skeleton in the far player's place with nothing
# downstream able to tell.
ON_COURT_MARGIN_SIDE_M = 1.5
ON_COURT_MARGIN_END_M = 2.5


class PlayerPoses(NamedTuple):
    """The two players in one frame, either of which may be missing.

    carried says the pose is not from this frame at all - it is the last one we had,
    repeated because the detector lost the player. Recorded rather than hidden
    because a run where half the frames are carried is a broken run that would
    otherwise look fine.
    """

    frame: int
    near: PersonPose | None
    far: PersonPose | None
    near_carried: bool = False
    far_carried: bool = False
    n_on_court: int = 0     # people who passed the court filter, before picking two


def box_ground_point(box: np.ndarray) -> tuple[float, float]:
    """Where a person stands, guessed from their box alone: bottom edge, centre.

    Used to filter boxes before the joint model has run, so the joint model only has
    to look at people who might be playing. Cruder than pose_ground_point - a box
    around someone leaning forward has its bottom edge under their feet either way -
    but it only has to be good enough to tell the court from the tenth row.
    """
    x1, y1, x2, y2 = box[:4]
    return (float(x1 + x2) / 2.0, float(y2))


def pose_ground_point(person: PersonPose) -> tuple[float, float] | None:
    """Where a person stands, from their ankles.

    The midpoint of the two when both are visible, the single visible one when only
    one is, and None when neither is - which happens when the legs are cut off or
    occluded, and is worth reporting rather than guessing at.
    """
    confident = [
        i for i in (LEFT_ANKLE, RIGHT_ANKLE)
        if person.joint_scores[i] >= MIN_JOINT_SCORE
    ]
    if not confident:
        return None
    point = person.joints[confident].mean(axis=0)
    return (float(point[0]), float(point[1]))


def to_court_metres(
    points_px: np.ndarray, court: Court
) -> np.ndarray:
    """Image pixels to court metres, for points that are on the floor.

    Returns NaN for any point the mapping cannot place. That happens near the
    horizon, where the denominator of a perspective divide passes through zero and
    the metres either side of it are meaningless - a spectator high in the stand can
    otherwise come back as a plausible-looking position on the court.
    """
    points = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    inverse = np.linalg.inv(court.homography)
    homogeneous = np.hstack([points, np.ones((len(points), 1))]) @ inverse.T
    w = homogeneous[:, 2]
    metres = np.full((len(points), 2), np.nan)
    usable = np.abs(w) > 1e-9
    metres[usable] = homogeneous[usable, :2] / w[usable, None]
    return metres


def is_on_court(
    metres: np.ndarray,
    side_margin_m: float = ON_COURT_MARGIN_SIDE_M,
    end_margin_m: float = ON_COURT_MARGIN_END_M,
) -> np.ndarray:
    """Which of these court positions are close enough to the court to be a player."""
    x, y = metres[:, 0], metres[:, 1]
    within = (
        (x >= -side_margin_m) & (x <= COURT_WIDTH_M + side_margin_m)
        & (y >= -end_margin_m) & (y <= COURT_LENGTH_M + end_margin_m)
    )
    return within & ~np.isnan(x) & ~np.isnan(y)


def keep_boxes_on_court(
    boxes: np.ndarray,
    court: Court,
    side_margin_m: float = ON_COURT_MARGIN_SIDE_M,
    end_margin_m: float = ON_COURT_MARGIN_END_M,
) -> np.ndarray:
    """The boxes worth running the joint model on.

    A court is required. There was a version of this that kept every box when the
    court was missing, on the reasoning that keeping everything is more honest than
    guessing. It is not: it hands the choice of who the players are to a confidence
    ranking that was never meant to tell a player from a spectator, and on one clip
    with the court missing that picked two of ten people and tracked them all the way
    through, producing nineteen hits for the near player and three for the far one.

    Without the court there is no way to know who is standing on it, so the caller
    should skip the clip rather than accept an answer built on a guess.
    """
    if len(boxes) == 0:
        return boxes
    ground = np.array([box_ground_point(b) for b in boxes])
    metres = to_court_metres(ground, court)
    return boxes[is_on_court(metres, side_margin_m, end_margin_m)]


def metres_outside_court(person: PersonPose, court: Court) -> float:
    """How far beyond the painted lines this person is standing, in metres.

    Zero for anyone inside the court. This is what separates a player from an
    official, and it does so on the one thing that is actually different about them:
    the players are on the court and everybody else is beside it.
    """
    point = pose_ground_point(person) or box_ground_point(np.array(person.box))
    x, y = to_court_metres(np.array([point]), court)[0]
    if np.isnan(x) or np.isnan(y):
        return float("inf")
    return float(np.hypot(max(0.0, -x, x - COURT_WIDTH_M),
                          max(0.0, -y, y - COURT_LENGTH_M)))


def assign_near_far(
    people: list[PersonPose], court: Court
) -> tuple[PersonPose | None, PersonPose | None]:
    """Of the people handed in, which is the near player and which the far one.

    The two candidates standing furthest inside the court are taken to be the
    players, with joint confidence only breaking ties among people equally inside.
    They are then ordered by how far up the court their feet map to.

    Confidence alone was the rule here and it was wrong. On professional_match2 frame
    115 three people passed the court filter: the near player at 0.84, the umpire at
    0.61, and the real far player at 0.32 - small, distant and moving. Taking the two
    most confident handed the far player's place to the umpire for the rest of the
    clip. A seated official under good light will out-score a player in motion as
    often as not, so confidence was never measuring the thing that distinguishes them.

    Where they stand does measure it. In that frame both players were inside the
    painted lines and the umpire was 1.27m outside the sideline, which is the whole
    difference between them and does not depend on how well either was lit.

    When only one person is present there is nobody to compare against, so the
    halfway line has to be used instead, and its weakness applies: a player who is
    airborne near the net can be read as being on the wrong side.
    """
    if not people:
        return None, None

    ranked = sorted(
        people, key=lambda p: (metres_outside_court(p, court), -p.mean_joint_score)
    )[:2]

    def depth(person: PersonPose) -> float:
        """How far up the court, in metres. Larger means nearer the camera."""
        point = pose_ground_point(person) or box_ground_point(np.array(person.box))
        metres = to_court_metres(np.array([point]), court)[0]
        return point[1] if np.isnan(metres[1]) else metres[1]

    if len(ranked) == 1:
        person = ranked[0]
        return (person, None) if depth(person) > NET_DISTANCE_M else (None, person)

    first, second = sorted(ranked, key=depth, reverse=True)
    return first, second


def carry_forward_missing(assignments: list[PlayerPoses]) -> list[PlayerPoses]:
    """Fill a frame's missing player with the last one we saw, and say so.

    A detector that drops a player for three frames would otherwise punch a hole in
    the sequence, and the model downstream reads fourteen consecutive frames at a
    time, so one hole spoils fourteen windows. Repeating the last pose is what
    kwyoke did when building the data that model learned from, so it is also what it
    expects to see.

    Nothing is carried backwards. Before the first sighting of a player there is
    nothing to carry, and those frames keep a missing player, which the feature
    builder writes as zeros - the code the model was taught means "not detected".
    """
    filled = []
    last_near: PersonPose | None = None
    last_far: PersonPose | None = None
    for entry in assignments:
        near, far = entry.near, entry.far
        near_carried = far_carried = False
        if near is None and last_near is not None:
            near, near_carried = last_near, True
        if far is None and last_far is not None:
            far, far_carried = last_far, True
        if entry.near is not None:
            last_near = entry.near
        if entry.far is not None:
            last_far = entry.far
        filled.append(entry._replace(
            near=near, far=far, near_carried=near_carried, far_carried=far_carried
        ))
    return filled

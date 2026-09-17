"""The two players' colours, for any picture that names one of them.

outcome_prediction's winner banner is drawn in these, so the name on it matches the
player it is about.
"""

# Bright and saturated, and always drawn on the dark chip that
# hit_detection.drawing.draw_caption puts behind every caption. The court is green,
# so a mid-tone colour on its own washes out over exactly the part of the frame a
# name has to be read against.
NEAR_COLOUR = (0, 255, 0)        # green, matching player_pose's near skeleton
FAR_COLOUR = (255, 180, 0)       # azure, matching its far one

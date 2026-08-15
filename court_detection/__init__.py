"""Find a badminton court in a video and map it to real-world coordinates.

The stages run in order:

    sample_frames                       (utils)
    isolate_static_background_median    background   - remove the players
    create_line_mask_by_local_contrast  line_mask    - find line pixels
    detect_line_segments_hough          line_segments - pixels to segments
    merge_collinear_segments            line_merging - segments to lines
    select_court_boundary               boundary     - lines to a homography

Court geometry shared by the last two stages lives in court_model, and drawing
what was found - over the empty court, or over a frame of play - in drawing.
"""

from .background import BACKGROUND_SAMPLING, isolate_static_background_median
from .line_mask import create_line_mask_by_local_contrast
from .line_segments import detect_line_segments_hough
from .line_merging import Line, merge_collinear_segments
from .court_model import (
    COURT_WIDTH_M,
    COURT_LENGTH_M,
    LINE_WIDTH_M,
    BOUNDARY_CORNERS_M,
    VERIFICATION_LINES,
    court_model_lines,
    net_foot_line,
    NET_DISTANCE_M,
    NET_HEIGHT_POSTS_M,
)
from .boundary import (
    Court,
    CourtCalibrationError,
    intersect_lines,
    select_court_boundary,
)
from .drawing import draw_court_lines, draw_court_model_overlay, zoom_court_corners

__all__ = [
    "BACKGROUND_SAMPLING",
    "isolate_static_background_median",
    "create_line_mask_by_local_contrast",
    "detect_line_segments_hough",
    "merge_collinear_segments",
    "Line",
    "COURT_WIDTH_M",
    "COURT_LENGTH_M",
    "LINE_WIDTH_M",
    "BOUNDARY_CORNERS_M",
    "VERIFICATION_LINES",
    "court_model_lines",
    "net_foot_line",
    "NET_DISTANCE_M",
    "NET_HEIGHT_POSTS_M",
    "Court",
    "CourtCalibrationError",
    "intersect_lines",
    "select_court_boundary",
    "draw_court_lines",
    "draw_court_model_overlay",
    "zoom_court_corners",
]

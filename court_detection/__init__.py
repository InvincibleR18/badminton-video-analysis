"""Find a badminton court in a video and map it to real-world coordinates.

The stages run in order:

    sample_frames                       (utils)
    isolate_static_background_median    background     - remove the players
    create_line_mask_by_local_contrast  line_mask      - find line pixels
    detect_line_segments_hough          line_segments  - pixels to segments
    merge_collinear_segments            line_merging   - segments to lines
    select_court_boundary               find_court_boundary_lines
                                                       - lines to a homography

Two modules are easy to confuse, so: court_dimensions is what a badminton court
*is* - its measurements in metres, the same for every court in the world, no
picture involved. find_court_boundary_lines is how we find *this* court in *this*
video: of all the lines detected on the floor, which four are the outer boundary,
and what homography maps the real court onto them. The first is a fact, the
second is a search.

court_position is the mapping run backwards: a point in the picture to a point on
the court, for the one kind of point that is on the floor.

drawing puts what was found over the empty court, or over a frame of play.
"""

from .background import BACKGROUND_SAMPLING, isolate_static_background_median
from .line_mask import create_line_mask_by_local_contrast
from .line_segments import detect_line_segments_hough
from .line_merging import Line, merge_collinear_segments
from .court_dimensions import (
    COURT_WIDTH_M,
    COURT_LENGTH_M,
    LINE_WIDTH_M,
    SINGLES_SIDELINE_M,
    BOUNDARY_CORNERS_M,
    VERIFICATION_LINES,
    court_model_lines,
    in_bounds_region_m,
    net_foot_line,
    NET_DISTANCE_M,
    NET_HEIGHT_POSTS_M,
)
from .find_court_boundary_lines import (
    Court,
    CourtCalibrationError,
    intersect_lines,
    select_court_boundary,
)
from .court_position import to_court_metres
from .drawing import (
    draw_boundary_candidate,
    draw_court_lines,
    draw_court_model_overlay,
    zoom_court_corners,
)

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
    "SINGLES_SIDELINE_M",
    "BOUNDARY_CORNERS_M",
    "VERIFICATION_LINES",
    "court_model_lines",
    "in_bounds_region_m",
    "net_foot_line",
    "NET_DISTANCE_M",
    "NET_HEIGHT_POSTS_M",
    "Court",
    "CourtCalibrationError",
    "intersect_lines",
    "select_court_boundary",
    "to_court_metres",
    "draw_boundary_candidate",
    "draw_court_lines",
    "draw_court_model_overlay",
    "zoom_court_corners",
]

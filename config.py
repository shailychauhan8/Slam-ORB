"""
config.py — Central configuration for the Visual SLAM pipeline.

Adjust these values to tune detection sensitivity, matcher type,
camera intrinsics, and visualisation behaviour.
"""

# ──────────────────────────────────────────────────────────────
# Input source
# ──────────────────────────────────────────────────────────────
# 0 = default webcam  |  "path/to/video.mp4"  |  "path/to/frames/%04d.png"
SOURCE = 0

# ──────────────────────────────────────────────────────────────
# ORB detector parameters
# ──────────────────────────────────────────────────────────────
ORB_N_FEATURES     = 3000   # max keypoints per frame
ORB_SCALE_FACTOR   = 1.2    # pyramid scale factor
ORB_N_LEVELS       = 8      # number of pyramid levels
ORB_EDGE_THRESHOLD = 31     # border width where features are NOT detected
ORB_PATCH_SIZE     = 31     # patch size used by the oriented BRIEF descriptor

# ──────────────────────────────────────────────────────────────
# Feature matcher
# ──────────────────────────────────────────────────────────────
MATCHER             = "BF"   # "BF" (Brute-Force Hamming) or "FLANN"
LOWE_RATIO          = 0.75   # ratio-test threshold for good matches
MIN_GOOD_MATCHES    = 20     # minimum matches required for motion estimation

# ──────────────────────────────────────────────────────────────
# Camera intrinsics (defaults for a typical 640×480 webcam)
# Replace with your calibrated values for higher accuracy.
# ──────────────────────────────────────────────────────────────
FRAME_WIDTH  = 640
FRAME_HEIGHT = 480
FOCAL_LENGTH = 718.856      # px — approximate for 640×480
PP_X         = FRAME_WIDTH  / 2.0    # principal point x
PP_Y         = FRAME_HEIGHT / 2.0    # principal point y

# ──────────────────────────────────────────────────────────────
# Motion estimation
# ──────────────────────────────────────────────────────────────
# "ESSENTIAL" uses the Essential matrix (calibrated camera, pure rotation+translation).
# "HOMOGRAPHY" falls back to homography for planar scenes.
MOTION_METHOD      = "ESSENTIAL"
RANSAC_THRESHOLD   = 1.0     # px threshold for RANSAC inlier/outlier classification
RANSAC_CONFIDENCE  = 0.999   # confidence level for RANSAC

# ──────────────────────────────────────────────────────────────
# Trajectory plot
#   The 2-D top-down plot uses x (right) and z (forward) components.
# ──────────────────────────────────────────────────────────────
TRAJ_WIN_SIZE = 700          # side length (px) of the trajectory canvas
TRAJ_SCALE    = 2.0          # world-units → pixels scaling factor

# ──────────────────────────────────────────────────────────────
# Display
# ──────────────────────────────────────────────────────────────
SHOW_KEYPOINTS      = True   # draw keypoint circles on the live frame
SHOW_MATCHES        = True   # show feature-match window
MAX_DRAW_MATCHES    = 50     # max match lines to draw (performance)
WINDOW_SCALE        = 1.0    # resize display windows (0.5 = half size)

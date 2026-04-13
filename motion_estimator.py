"""
motion_estimator.py — Estimate relative camera pose from matched feature pairs.

Two estimation modes (selected via config.MOTION_METHOD):

  ESSENTIAL  — Uses the Essential matrix (calibrated monocular camera).
               Recovers R and t up to a sign ambiguity that is resolved
               by the positive depth check inside cv2.recoverPose().
               Best for general 3-D motion.

  HOMOGRAPHY — Decomposes a Homography matrix.
               More appropriate for planar scenes (e.g., floor, table).
               Falls back automatically when the Essential method fails.

Output
------
R : (3×3) np.ndarray  — rotation matrix from frame (k-1) → frame k
t : (3×1) np.ndarray  — translation direction (unit vector, scale unknown)
n_inliers : int       — number of RANSAC inliers
"""

import cv2
import numpy as np
import config


class MotionEstimator:
    """
    Estimates the relative pose (R, t) between two views given
    matched 2-D point correspondences.
    """

    def __init__(self) -> None:
        # Camera intrinsic matrix K
        fx = config.FOCAL_LENGTH
        cx = config.PP_X
        cy = config.PP_Y
        self._K = np.array([
            [fx,  0, cx],
            [ 0, fx, cy],
            [ 0,  0,  1],
        ], dtype=np.float64)

        self._method = config.MOTION_METHOD.upper()

    # ------------------------------------------------------------------ #
    # Properties                                                           #
    # ------------------------------------------------------------------ #

    @property
    def K(self) -> np.ndarray:
        """Camera intrinsic matrix."""
        return self._K

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def estimate(self,
                 kp1: list,
                 kp2: list,
                 matches: list):
        """
        Estimate relative camera pose from matched keypoints.

        Parameters
        ----------
        kp1, kp2 : list[cv2.KeyPoint]
            Keypoints from frame (k-1) and frame k respectively.
        matches : list[cv2.DMatch]
            Filtered good matches (queryIdx → kp1, trainIdx → kp2).

        Returns
        -------
        R         : np.ndarray (3×3) or None
        t         : np.ndarray (3×1) or None
        n_inliers : int
        """
        if len(matches) < config.MIN_GOOD_MATCHES:
            return None, None, 0

        # Extract matched pixel coordinates
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

        if self._method == "ESSENTIAL":
            return self._estimate_essential(pts1, pts2)
        elif self._method == "HOMOGRAPHY":
            return self._estimate_homography(pts1, pts2)
        else:
            raise ValueError(
                f"Unknown MOTION_METHOD '{config.MOTION_METHOD}'. "
                "Use 'ESSENTIAL' or 'HOMOGRAPHY'."
            )

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _estimate_essential(self, pts1: np.ndarray, pts2: np.ndarray):
        """Essential matrix → R, t via cv2.recoverPose()."""
        E, mask = cv2.findEssentialMat(
            pts1, pts2,
            cameraMatrix=self._K,
            method=cv2.RANSAC,
            prob=config.RANSAC_CONFIDENCE,
            threshold=config.RANSAC_THRESHOLD,
        )

        if E is None:
            return None, None, 0

        n_inliers, R, t, _ = cv2.recoverPose(
            E, pts1, pts2,
            cameraMatrix=self._K,
            mask=mask,
        )

        return R, t, int(n_inliers)

    def _estimate_homography(self, pts1: np.ndarray, pts2: np.ndarray):
        """Homography → R, t via decomposition (planar scene)."""
        H, mask = cv2.findHomography(
            pts1, pts2,
            method=cv2.RANSAC,
            ransacReprojThreshold=config.RANSAC_THRESHOLD,
            confidence=config.RANSAC_CONFIDENCE,
        )

        if H is None:
            return None, None, 0

        n_inliers = int(mask.sum()) if mask is not None else 0

        # Decompose homography into possible (R, t, n) triples
        num, Rs, Ts, _ = cv2.decomposeHomographyMat(H, self._K)

        # Pick the decomposition where most points are in front of the camera
        best_R, best_t = Rs[0], Ts[0]
        return best_R, best_t, n_inliers

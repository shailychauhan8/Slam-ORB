"""
detector.py — ORB feature detector / descriptor extractor wrapper.

Responsibilities
----------------
* Build and cache an ORB detector from the project config.
* Detect keypoints and compute descriptors on a grayscale frame.
* Provide a helper that draws keypoints onto a colour frame copy.
"""

import cv2
import numpy as np
import config


class ORBDetector:
    """
    Thin wrapper around OpenCV's ORB detector.

    Parameters mirror those in config.py so you can change detection
    behaviour without touching this file.
    """

    def __init__(self) -> None:
        self._orb = cv2.ORB_create(
            nfeatures=config.ORB_N_FEATURES,
            scaleFactor=config.ORB_SCALE_FACTOR,
            nlevels=config.ORB_N_LEVELS,
            edgeThreshold=config.ORB_EDGE_THRESHOLD,
            patchSize=config.ORB_PATCH_SIZE,
        )

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def detect(self, frame_gray: np.ndarray):
        """
        Detect ORB keypoints and compute their descriptors.

        Parameters
        ----------
        frame_gray : np.ndarray
            Single-channel (grayscale) image.

        Returns
        -------
        keypoints : list[cv2.KeyPoint]
        descriptors : np.ndarray | None
            Binary descriptor matrix (rows = keypoints).
            Returns *None* when fewer than 2 keypoints are found.
        """
        if frame_gray is None or frame_gray.ndim != 2:
            raise ValueError("ORBDetector.detect() requires a grayscale image.")

        kp, des = self._orb.detectAndCompute(frame_gray, None)

        if des is None or len(kp) < 2:
            return [], None

        return kp, des

    @staticmethod
    def draw_keypoints(frame_bgr: np.ndarray,
                       keypoints: list,
                       color: tuple = (0, 255, 0)) -> np.ndarray:
        """
        Return a copy of *frame_bgr* with keypoint circles drawn on it.

        Parameters
        ----------
        frame_bgr  : np.ndarray  — colour (BGR) source image
        keypoints  : list        — list of cv2.KeyPoint objects
        color      : tuple       — BGR colour for keypoint circles
        """
        out = frame_bgr.copy()
        cv2.drawKeypoints(
            out, keypoints, out,
            color=color,
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        # Overlay count
        cv2.putText(
            out,
            f"Keypoints: {len(keypoints)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 255), 2, cv2.LINE_AA,
        )
        return out

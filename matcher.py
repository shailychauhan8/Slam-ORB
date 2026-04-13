"""
matcher.py — Feature matching between consecutive SLAM frames.

Supports two backends selected via config.MATCHER:
  • "BF"    — Brute-Force Hamming distance (fast, exact)
  • "FLANN" — FLANN-based approximate nearest-neighbour (faster on large sets)

Both backends apply Lowe's ratio test to filter ambiguous matches.
"""

import cv2
import numpy as np
import config


class FeatureMatcher:
    """
    Matches ORB descriptors between two frames and returns
    only the high-quality correspondences that pass the ratio test.
    """

    def __init__(self) -> None:
        matcher_type = config.MATCHER.upper()

        if matcher_type == "BF":
            # Hamming distance is correct for binary (ORB) descriptors.
            # crossCheck=False so we can run the ratio test ourselves.
            self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        elif matcher_type == "FLANN":
            # FLANN requires LSH index for binary descriptors.
            index_params = {
                "algorithm": 6,   # FLANN_INDEX_LSH
                "table_number": 6,
                "key_size": 12,
                "multi_probe_level": 1,
            }
            search_params = {"checks": 50}
            self._matcher = cv2.FlannBasedMatcher(index_params, search_params)

        else:
            raise ValueError(
                f"Unknown matcher type '{config.MATCHER}'. "
                "Set config.MATCHER to 'BF' or 'FLANN'."
            )

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def match(self, des1: np.ndarray, des2: np.ndarray):
        """
        Match descriptors from frame-1 to frame-2 using kNN + ratio test.

        Parameters
        ----------
        des1, des2 : np.ndarray
            ORB descriptor arrays, dtype uint8.

        Returns
        -------
        good_matches : list[cv2.DMatch]
            Matches that pass Lowe's ratio test.
        """
        if des1 is None or des2 is None:
            return []

        # kNN with k=2 so we can apply the ratio test
        try:
            knn_matches = self._matcher.knnMatch(des1, des2, k=2)
        except cv2.error:
            return []

        good_matches: list[cv2.DMatch] = []
        for match_pair in knn_matches:
            # Guard: kNN may return fewer than 2 neighbours near descriptor space edges
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < config.LOWE_RATIO * n.distance:
                    good_matches.append(m)

        return good_matches

    @staticmethod
    def draw_matches(frame1: np.ndarray,
                     kp1: list,
                     frame2: np.ndarray,
                     kp2: list,
                     matches: list,
                     max_draw: int = None) -> np.ndarray:
        """
        Draw match lines side-by-side and return the composite image.

        Parameters
        ----------
        frame1/frame2 : np.ndarray   — BGR source images
        kp1/kp2       : list         — cv2.KeyPoint lists
        matches       : list         — filtered DMatch list
        max_draw      : int | None   — cap the number of drawn matches
        """
        if max_draw is None:
            max_draw = config.MAX_DRAW_MATCHES

        subset = matches[:max_draw]

        flags = cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        out = cv2.drawMatches(
            frame1, kp1,
            frame2, kp2,
            subset, None,
            matchColor=(0, 255, 0),
            singlePointColor=(200, 200, 200),
            flags=flags,
        )

        cv2.putText(
            out,
            f"Good matches: {len(matches)}  (showing {len(subset)})",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (0, 255, 255), 2, cv2.LINE_AA,
        )
        return out

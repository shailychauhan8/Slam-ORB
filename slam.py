"""
slam.py — Core Visual SLAM pipeline orchestrator.

SLAMPipeline ties together:
  VideoSource → ORBDetector → FeatureMatcher → MotionEstimator → TrajectoryTracker

One call to SLAMPipeline.run() executes the full loop.

Keyboard shortcuts during runtime
-----------------------------------
  q / ESC   — quit
  r         — reset trajectory
  s         — save current trajectory canvas to disk
  p         — pause / resume
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

import config
from video_source     import VideoSource
from detector         import ORBDetector
from matcher          import FeatureMatcher
from motion_estimator import MotionEstimator
from trajectory       import TrajectoryTracker


# ──────────────────────────────────────────────────────────────────────
# Helper
# ──────────────────────────────────────────────────────────────────────

def _resize_for_display(img: np.ndarray, scale: float = 1.0) -> np.ndarray:
    if scale == 1.0:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * scale), int(h * scale)))


def _overlay_text(img: np.ndarray,
                  lines: list[str],
                  origin: tuple = (10, 30),
                  color: tuple = (0, 255, 255),
                  scale: float = 0.6,
                  thickness: int = 2) -> np.ndarray:
    """Overlay multiple lines of text onto an image (in-place)."""
    x, y = origin
    line_h = int(scale * 28)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (x, y + i * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
    return img


# ──────────────────────────────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────────────────────────────

class SLAMPipeline:
    """
    Full monocular Visual SLAM pipeline.

    Parameters
    ----------
    source : int | str | None
        Video source override.  Defaults to config.SOURCE when None.
    """

    _WIN_LIVE     = "ORB-SLAM  |  Live View   [q=quit  r=reset  s=save  p=pause]"
    _WIN_MATCHES  = "ORB-SLAM  |  Feature Matches"
    _WIN_TRAJ     = "ORB-SLAM  |  Camera Trajectory"

    def __init__(self, source=None) -> None:
        self._source    = source
        self._detector  = ORBDetector()
        self._matcher   = FeatureMatcher()
        self._estimator = MotionEstimator()
        self._trajectory = TrajectoryTracker()

        # State from the previous frame
        self._prev_gray: np.ndarray | None = None
        self._prev_kp:   list = []
        self._prev_des:  np.ndarray | None = None
        self._prev_frame: np.ndarray | None = None

        # Runtime stats
        self._frame_count  = 0
        self._total_inliers = 0
        self._fps_buffer: list[float] = []

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def run(self) -> None:
        """
        Main loop — opens the video source and runs the SLAM pipeline
        until the stream ends or the user quits.
        """
        print("[SLAM] Initialising pipeline …")
        print(f"       Source  : {self._source or config.SOURCE}")
        print(f"       Matcher : {config.MATCHER}")
        print(f"       Method  : {config.MOTION_METHOD}")
        print("-" * 52)

        self._create_windows()

        paused = False

        try:
            with VideoSource(self._source) as src:
                while True:
                    t0 = time.perf_counter()

                    # ── keyboard handler ────────────────────────────
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord('q'), 27):   # q or ESC
                        print("[SLAM] User quit.")
                        break
                    elif key == ord('r'):
                        self._reset()
                    elif key == ord('s'):
                        self._save_trajectory()
                    elif key == ord('p'):
                        paused = not paused
                        print(f"[SLAM] {'Paused' if paused else 'Resumed'}.")

                    if paused:
                        continue

                    # ── read frame ──────────────────────────────────
                    ok, frame = src.read()
                    if not ok:
                        print("[SLAM] End of stream.")
                        break

                    self._frame_count += 1

                    # ── grayscale conversion ─────────────────────────
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                    # ── ORB detection ────────────────────────────────
                    kp, des = self._detector.detect(gray)

                    # Build the display frame (with or without keypoints)
                    if config.SHOW_KEYPOINTS and kp:
                        display = self._detector.draw_keypoints(frame, kp)
                    else:
                        display = frame.copy()

                    # ── feature matching + motion estimation ─────────
                    good_matches = []
                    R = t = None
                    n_inliers = 0

                    if (self._prev_des is not None and des is not None
                            and len(kp) >= config.MIN_GOOD_MATCHES):

                        good_matches = self._matcher.match(self._prev_des, des)

                        if len(good_matches) >= config.MIN_GOOD_MATCHES:
                            R, t, n_inliers = self._estimator.estimate(
                                self._prev_kp, kp, good_matches
                            )
                            self._trajectory.update(R, t)
                            self._total_inliers += n_inliers

                    # ── match visualisation ──────────────────────────
                    if config.SHOW_MATCHES and self._prev_frame is not None:
                        match_img = self._matcher.draw_matches(
                            self._prev_frame, self._prev_kp,
                            frame, kp,
                            good_matches,
                            max_draw=config.MAX_DRAW_MATCHES,
                        )
                        cv2.imshow(self._WIN_MATCHES,
                                   _resize_for_display(match_img, config.WINDOW_SCALE * 0.75))

                    # ── trajectory canvas ────────────────────────────
                    traj_canvas = self._trajectory.get_canvas()
                    cv2.imshow(self._WIN_TRAJ, traj_canvas)

                    # ── HUD on live view ─────────────────────────────
                    elapsed = time.perf_counter() - t0
                    self._fps_buffer.append(1.0 / max(elapsed, 1e-6))
                    if len(self._fps_buffer) > 30:
                        self._fps_buffer.pop(0)
                    fps = np.mean(self._fps_buffer)

                    status = "TRACKING" if R is not None else ("INIT" if self._frame_count == 1 else "LOST")
                    status_color = (0, 255, 0) if status == "TRACKING" else (0, 165, 255)

                    _overlay_text(display, [
                        f"Frame  : {self._frame_count}",
                        f"FPS    : {fps:.1f}",
                        f"KP     : {len(kp)}",
                        f"Matches: {len(good_matches)}",
                        f"Inliers: {n_inliers}",
                    ], origin=(10, 30), color=(0, 255, 255))

                    # Status badge
                    badge_w = 130
                    cv2.rectangle(display,
                                  (display.shape[1] - badge_w - 10, 8),
                                  (display.shape[1] - 10, 36),
                                  (30, 30, 30), -1)
                    cv2.putText(display, status,
                                (display.shape[1] - badge_w, 30),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.72, status_color, 2, cv2.LINE_AA)

                    cv2.imshow(self._WIN_LIVE,
                               _resize_for_display(display, config.WINDOW_SCALE))

                    # ── update previous frame state ──────────────────
                    self._prev_gray  = gray
                    self._prev_kp    = kp
                    self._prev_des   = des
                    self._prev_frame = frame.copy()

        except RuntimeError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
        finally:
            cv2.destroyAllWindows()
            self._print_summary()

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _create_windows(self) -> None:
        """Pre-create named windows with sensible flags."""
        for name in (self._WIN_LIVE, self._WIN_TRAJ):
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        if config.SHOW_MATCHES:
            cv2.namedWindow(self._WIN_MATCHES, cv2.WINDOW_NORMAL)

        # Position windows side-by-side
        cv2.moveWindow(self._WIN_LIVE,    10,   30)
        cv2.moveWindow(self._WIN_TRAJ,   700,   30)
        if config.SHOW_MATCHES:
            cv2.moveWindow(self._WIN_MATCHES, 10, 560)

    def _reset(self) -> None:
        print("[SLAM] Trajectory reset.")
        self._trajectory.reset()
        self._prev_gray  = None
        self._prev_kp    = []
        self._prev_des   = None
        self._prev_frame = None
        self._total_inliers = 0

    def _save_trajectory(self) -> None:
        out_path = Path("trajectory_snapshot.png")
        canvas = self._trajectory.get_canvas()
        cv2.imwrite(str(out_path), canvas)
        print(f"[SLAM] Trajectory saved → {out_path.resolve()}")

    def _print_summary(self) -> None:
        print("=" * 52)
        print(" Visual SLAM  —  Session Summary")
        print(f"  Frames processed : {self._frame_count}")
        print(f"  Total inliers    : {self._total_inliers}")
        print(f"  Poses recorded   : {self._trajectory.frame_count}")
        print("=" * 52)

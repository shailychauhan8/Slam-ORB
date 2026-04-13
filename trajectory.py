"""
trajectory.py — Maintains the camera trajectory and renders a live 2-D map.

Design
------
* Keeps a list of 4×4 homogeneous pose matrices (world ← camera).
* On each update, composes the incremental rotation+translation into the
  cumulative world pose.
* Renders a top-down (x–z) bird's-eye view onto a fixed-size canvas so
  the map is always visible regardless of scale.

Coordinate convention (right-handed, Y-up)
  x → right
  y → up
  z → into the scene (forward)
"""

import cv2
import numpy as np
import config


class TrajectoryTracker:
    """
    Accumulates incremental camera poses and renders a 2-D overhead map.
    """

    def __init__(self) -> None:
        self._poses: list[np.ndarray] = []  # list of 4×4 transforms
        self._current_pose: np.ndarray = np.eye(4)  # world ← camera (cumulative)

        # Canvas setup
        self._size   = config.TRAJ_WIN_SIZE
        self._scale  = config.TRAJ_SCALE
        self._canvas = self._make_canvas()
        self._origin = (self._size // 2, self._size // 2)  # canvas center

        # Colour palette for drawn path
        self._path_color  = (0, 220, 120)    # greenish trace
        self._origin_color = (50, 150, 255)  # orange-ish start dot
        self._head_color   = (0, 80, 255)    # red current-position dot

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def update(self, R: np.ndarray, t: np.ndarray) -> None:
        """
        Integrate one incremental pose step (R, t) into the trajectory.

        Parameters
        ----------
        R : (3×3) rotation matrix    — frame k-1 → frame k
        t : (3×1) translation vector — frame k-1 → frame k (unit scale)
        """
        if R is None or t is None:
            return

        # Build 4×4 incremental transform
        delta = np.eye(4)
        delta[:3, :3] = R
        delta[:3,  3] = t.ravel()

        # Compose: new_pose = old_pose @ delta
        self._current_pose = self._current_pose @ delta
        self._poses.append(self._current_pose.copy())

        # Draw the new trail segment
        self._draw_step()

    def reset(self) -> None:
        """Clear the trajectory and reset to the origin."""
        self._poses.clear()
        self._current_pose = np.eye(4)
        self._canvas = self._make_canvas()

    def get_canvas(self) -> np.ndarray:
        """Return the current trajectory canvas (BGR)."""
        out = self._canvas.copy()

        # Draw current camera head
        cx, cz = self._world_to_canvas(self._current_pose)
        cv2.circle(out, (cx, cz), 6, self._head_color, -1)

        # Draw origin
        cv2.circle(out, self._origin, 6, self._origin_color, -1)

        # HUD
        frame_num = len(self._poses)
        tx = self._current_pose[0, 3]
        ty = self._current_pose[1, 3]
        tz = self._current_pose[2, 3]
        cv2.putText(out, f"Frame: {frame_num}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (200, 200, 200), 2, cv2.LINE_AA)
        cv2.putText(out, f"x={tx:+.2f}  y={ty:+.2f}  z={tz:+.2f}",
                    (10, 56), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (180, 180, 180), 1, cv2.LINE_AA)

        # Legend
        cv2.circle(out, (self._size - 30, self._size - 50), 5,
                   self._origin_color, -1)
        cv2.putText(out, "Start",
                    (self._size - 20, self._size - 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.circle(out, (self._size - 30, self._size - 25), 5,
                   self._head_color, -1)
        cv2.putText(out, "Current",
                    (self._size - 20, self._size - 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        return out

    @property
    def frame_count(self) -> int:
        return len(self._poses)

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _make_canvas(self) -> np.ndarray:
        """Create a dark canvas with a subtle grid."""
        canvas = np.full((self._size, self._size, 3), 18, dtype=np.uint8)

        # Grid lines every 100 px
        grid_color = (38, 38, 38)
        step = 100
        for i in range(0, self._size, step):
            cv2.line(canvas, (i, 0), (i, self._size), grid_color, 1)
            cv2.line(canvas, (0, i), (self._size, i), grid_color, 1)

        # Axis cross at origin
        cx, cy = self._size // 2, self._size // 2
        cv2.line(canvas, (cx, 0), (cx, self._size), (55, 55, 55), 1)
        cv2.line(canvas, (0, cy), (self._size, cy), (55, 55, 55), 1)

        # Title
        cv2.putText(canvas, "Camera Trajectory (Top-Down)",
                    (10, self._size - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
        return canvas

    def _world_to_canvas(self, pose: np.ndarray):
        """Convert world-space (x, z) position to canvas pixel coordinates."""
        wx = pose[0, 3]
        wz = pose[2, 3]
        cx = int(self._origin[0] + wx * self._scale)
        cz = int(self._origin[1] + wz * self._scale)
        # Clamp to canvas bounds
        cx = max(1, min(cx, self._size - 2))
        cz = max(1, min(cz, self._size - 2))
        return cx, cz

    def _draw_step(self) -> None:
        """Draw line segment from previous pose to current pose on canvas."""
        if len(self._poses) < 2:
            return
        prev = self._poses[-2]
        curr = self._poses[-1]
        p1 = self._world_to_canvas(prev)
        p2 = self._world_to_canvas(curr)
        cv2.line(self._canvas, p1, p2, self._path_color, 2, cv2.LINE_AA)

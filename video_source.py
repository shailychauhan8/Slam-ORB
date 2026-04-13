"""
video_source.py — Unified video/image-sequence source abstraction.

Wraps cv2.VideoCapture so the rest of the pipeline treats webcam,
video file, and image-sequence inputs identically.

Usage
-----
    src = VideoSource(0)             # webcam index 0
    src = VideoSource("video.mp4")  # video file
    src = VideoSource("frames/%04d.png")  # image sequence

    with src:
        ok, frame = src.read()
"""

import cv2
import numpy as np
import config


class VideoSource:
    """
    Context-managed wrapper around cv2.VideoCapture.

    Optionally resizes every frame to (config.FRAME_WIDTH × config.FRAME_HEIGHT)
    so downstream modules always receive a consistent resolution.
    """

    def __init__(self, source=None) -> None:
        self._source = source if source is not None else config.SOURCE
        self._cap: cv2.VideoCapture | None = None
        self._frame_idx: int = 0

    # ------------------------------------------------------------------ #
    # Context manager                                                      #
    # ------------------------------------------------------------------ #

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.release()

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def open(self) -> None:
        """Open the capture device. Raises RuntimeError on failure."""
        self._cap = cv2.VideoCapture(self._source)

        if not self._cap.isOpened():
            raise RuntimeError(
                f"Cannot open video source '{self._source}'. "
                "Check the device index or file path."
            )

        # Apply target resolution for webcam / live sources
        if isinstance(self._source, int):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

        self._frame_idx = 0

    def read(self):
        """
        Read the next frame.

        Returns
        -------
        ok    : bool
        frame : np.ndarray (BGR) or None
        """
        if self._cap is None or not self._cap.isOpened():
            return False, None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None

        # Resize if needed
        h, w = frame.shape[:2]
        if (w, h) != (config.FRAME_WIDTH, config.FRAME_HEIGHT):
            frame = cv2.resize(
                frame,
                (config.FRAME_WIDTH, config.FRAME_HEIGHT),
                interpolation=cv2.INTER_LINEAR,
            )

        self._frame_idx += 1
        return True, frame

    def release(self) -> None:
        """Release the underlying VideoCapture."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def frame_index(self) -> int:
        return self._frame_idx

    @property
    def fps(self) -> float:
        if self._cap is None:
            return 0.0
        return self._cap.get(cv2.CAP_PROP_FPS) or 30.0

    @property
    def total_frames(self) -> int:
        """Total frame count (0 for live sources)."""
        if self._cap is None:
            return 0
        total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return max(total, 0)

"""Basic video I/O helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True)
class VideoInfo:
    """Metadata of a video file."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_s(self) -> float:
        """Duration in seconds (0 if fps is unknown)."""
        return self.frame_count / self.fps if self.fps > 0 else 0.0


def probe(path: Path) -> VideoInfo:
    """Read width, height, fps and frame count of ``path``.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if OpenCV cannot open the file as a video.
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        return VideoInfo(
            path=path,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()

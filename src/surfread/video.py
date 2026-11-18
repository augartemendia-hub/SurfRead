"""Basic video I/O helpers."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

Frame = npt.NDArray[np.uint8]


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


def iter_frames(path: Path) -> Iterator[Frame]:
    """Yield the BGR frames of ``path`` one at a time (streaming, low memory)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield np.asarray(frame, dtype=np.uint8)
    finally:
        cap.release()


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """Open an mp4 writer for frames of ``size`` = (width, height).

    Prefers H.264 (``avc1``, plays in browsers and QuickTime) and falls back to
    MPEG-4 Part 2 (``mp4v``) if this OpenCV build cannot encode H.264.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter.fourcc(*codec)
        writer = cv2.VideoWriter(str(path), fourcc, float(fps if fps > 0 else 25.0), size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Cannot open video writer for {path}")

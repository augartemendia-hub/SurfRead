"""R4: the learned clip labellers behind ``--maneuver-model``, loaded from ``models/``.

Modes: ``pose`` (model 1), ``video`` (model 2, VideoMAE), ``fusion`` (mean of both,
weight ``fusion.w_pose``) and ``ensemble`` (model 1 overrides the rules only when
confident or when the rules are unsure). ``rules`` loads nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from surfread.config import resolve_repo_path
from surfread.maneuvers.learned import PoseClassifier, Prediction, from_results
from surfread.pose import PoseResult
from surfread.track import MainTrack
from surfread.video import VideoInfo
from surfread.wave import WaveResult

MODES = ("rules", "pose", "video", "fusion", "ensemble")
_TRAIN_HINT = {
    "weights": "scripts/train_maneuver_model.py",
    "video_weights": "scripts/train_video_model.py",
}


@dataclass
class ManeuverModels:
    """The models one ``--maneuver-model`` mode needs."""

    mode: str
    cfg: dict[str, Any]
    pose: PoseClassifier | None = None
    video: Any = None  # VideoClassifier (optional ``video`` extra)
    encoder: Any = None  # VideoEncoder

    @classmethod
    def load(cls, mode: str, cfg: dict[str, Any]) -> ManeuverModels:
        """Load the weights of ``mode``; FileNotFoundError names the training script."""
        if mode not in MODES:
            raise ValueError(f"unknown manoeuvre model mode {mode!r}")
        m = cls(mode, cfg)
        if mode in ("pose", "fusion", "ensemble"):
            m.pose = PoseClassifier.load(_weights(cfg, "weights"))
        if mode in ("video", "fusion"):
            from surfread.maneuvers.video_model import VideoClassifier, VideoEncoder

            m.video = VideoClassifier.load(_weights(cfg, "video_weights"))
            m.encoder = VideoEncoder(cfg)
        return m

    def predict(
        self, info: VideoInfo, main: MainTrack, pose: PoseResult | None, wave: WaveResult
    ) -> Prediction | None:
        """The model's opinion on the clip (None in ``rules`` mode)."""
        p = v = None
        if self.pose is not None:
            p = self.pose.predict(from_results(main, pose, wave, info.fps))
        if self.video is not None and self.encoder is not None:
            from surfread.maneuvers.video_model import clip_frames, fuse

            frames = clip_frames(info.path, main.crop, main.start, self.cfg)
            v = self.video.predict_views(self.encoder.embed_views(frames))
            if p is not None:
                return fuse(p, v, float(self.cfg["fusion"]["w_pose"]))
        return v if v is not None else p


def _weights(cfg: dict[str, Any], key: str) -> Any:
    path = resolve_repo_path(str(cfg[key]))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: train it with {_TRAIN_HINT[key]}")
    return path

"""M2: pose estimation on the tracked surfer and derived body signals.

RTMPose (Halpe26: COCO-17 body + head/neck/hip + 6 foot points) runs on each frame
of the selected ride inside the surfer's box. Running on the full-resolution frame
with the track box is equivalent to running on the stabilised crop, but keeps the
native resolution for small, distant surfers.

Cleaning: keypoints below a confidence threshold (spray, occlusion) are dropped,
short gaps are interpolated, and each keypoint track is lightly smoothed.

Derived signals (image plane, per frame):

- ``torso_angle``: angle of hips→shoulders from vertical, degrees (0 upright, 90 lying).
- ``knee_flex_l`` / ``knee_flex_r`` / ``knee_flex``: 180 - hip-knee-ankle angle
  (0 = straight leg, larger = more bent); ``knee_flex`` is the mean of both.
- ``stance_width``: ankle-to-ankle distance in torso lengths.
- ``hip_height``: vertical hips-above-ankles distance in torso lengths (crouch / CoM drop).
- ``shoulder_hip_rot``: signed angle between the shoulder line and the hip line,
  degrees (2-D proxy for upper-body rotation / shoulder lead).

Stance (regular = left foot forward, goofy = right foot forward) is voted per frame:
the look direction (nose ahead of the ears) gives the direction of travel and the
ankle further along it is the front foot.

All thresholds live in ``config/pose.yaml``.
"""

from __future__ import annotations

import csv
import importlib.util
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import numpy.typing as npt

from surfread.config import resolve_repo_path
from surfread.track import MainTrack, crop_frame, gaussian_smooth, montage
from surfread.video import Frame, VideoInfo, iter_frames, open_writer

FloatArray = npt.NDArray[np.float64]

# Halpe26 keypoint names, in model output order.
KEYPOINTS: tuple[str, ...] = (
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
    "head", "neck", "hip",
    "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe", "l_heel", "r_heel",
)  # fmt: skip
KP = {name: i for i, name in enumerate(KEYPOINTS)}
CORE = ("l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")

LEFT_EDGES = (
    ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("l_hip", "l_knee"),
    ("l_knee", "l_ankle"), ("l_ankle", "l_heel"), ("l_ankle", "l_big_toe"),
    ("l_big_toe", "l_small_toe"),
)  # fmt: skip
RIGHT_EDGES = tuple(("r_" + a[2:], "r_" + b[2:]) for a, b in LEFT_EDGES)
CENTER_EDGES = (
    ("head", "neck"), ("nose", "neck"), ("neck", "l_shoulder"), ("neck", "r_shoulder"),
    ("neck", "hip"), ("hip", "l_hip"), ("hip", "r_hip"), ("l_shoulder", "r_shoulder"),
    ("l_hip", "r_hip"),
)  # fmt: skip

SIGNALS = (
    "torso_angle", "knee_flex_l", "knee_flex_r", "knee_flex",
    "stance_width", "hip_height", "shoulder_hip_rot",
)  # fmt: skip


class PoseBackend(Protocol):
    """Estimates keypoints of one person given the frame and their box."""

    name: str

    def estimate(
        self, frame: Frame, box: tuple[float, float, float, float]
    ) -> tuple[FloatArray, FloatArray]:
        """Return ``(keypoints (26, 2) in frame pixels, confidences (26,))``."""
        ...


class RtmPoseBackend:
    """RTMPose via rtmlib + onnxruntime."""

    name = "rtmpose"

    def __init__(self, cfg: dict[str, Any]) -> None:
        from rtmlib import RTMPose

        c = cfg["rtmpose"]
        w, h = (int(v) for v in c["input_size"])
        # Typed as Any: rtmlib is optional and untyped.
        self.model: Any = RTMPose(
            str(resolve_repo_path(str(c["onnx"]))),
            model_input_size=(w, h),
            backend="onnxruntime",
            device=str(c["device"]),
        )

    def estimate(
        self, frame: Frame, box: tuple[float, float, float, float]
    ) -> tuple[FloatArray, FloatArray]:
        """Run RTMPose on ``box`` (x1, y1, x2, y2)."""
        kps, scores = self.model(frame, [list(box)])
        return np.asarray(kps[0], dtype=np.float64), np.asarray(scores[0], dtype=np.float64)


class SyntheticPoseBackend:
    """Ground-truth pose of the synthetic stick-figure surfer (demo / tests, no ML).

    The keypoints are regenerated from the box: centre, height and position on the
    face, exactly as :mod:`surfread.synthetic` draws the figure.
    """

    name = "synthetic"

    def estimate(
        self, frame: Frame, box: tuple[float, float, float, float]
    ) -> tuple[FloatArray, FloatArray]:
        """Stick-figure keypoints fitted to ``box``."""
        from surfread.synthetic import SURFER_HEIGHT_FRAC, depth_on_face, stick_figure

        x1, y1, x2, y2 = box
        h = frame.shape[0]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        body_h = SURFER_HEIGHT_FRAC * h
        kps = stick_figure(cx, cy, body_h, depth_on_face(cy, h))
        return kps, np.full(len(KEYPOINTS), 0.9)


class RobustPoseBackend:
    """R3: wraps a backend with an enlarged, fixed-resolution crop and rotation retries.

    - The surfer box is enlarged to a square (``box_scale``), cut out and resized to
      ``crop_px`` with cubic interpolation; small surfers (box height below
      ``sharpen_below_px``) get an unsharp mask (light super-resolution).
    - If the upright result is weak (mean core-joint confidence below
      ``rotate_below_conf``), the crop is also tried rotated by each angle in
      ``rotations`` (inverted / sideways bodies) and the most confident result wins.
      Rotations are not mirrors, so left/right keypoint names stay correct.
    """

    def __init__(self, inner: PoseBackend, cfg: dict[str, Any]) -> None:
        self.inner, self.cfg = inner, cfg
        self.name = f"{inner.name}+robust"

    def _run(self, img: Frame, angle: int) -> tuple[FloatArray, FloatArray]:
        """Pose on ``img`` rotated by ``angle`` (multiple of 90°), keypoints in ``img`` px."""
        size = img.shape[0]
        rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
               270: cv2.ROTATE_90_COUNTERCLOCKWISE}  # fmt: skip
        src = img if angle == 0 else np.ascontiguousarray(cv2.rotate(img, rot[angle]), np.uint8)
        kp, sc = self.inner.estimate(src, (0.0, 0.0, float(size), float(size)))
        x, y = kp[:, 0].copy(), kp[:, 1].copy()
        m = size - 1
        if angle == 90:  # rotated (x', y') = (m - y, x)
            x, y = y, m - x
        elif angle == 180:
            x, y = m - x, m - y
        elif angle == 270:  # rotated (x', y') = (y, m - x)
            x, y = m - y, x
        return np.stack([x, y], axis=1), sc

    def estimate(
        self, frame: Frame, box: tuple[float, float, float, float]
    ) -> tuple[FloatArray, FloatArray]:
        """Keypoints in frame pixels from the enlarged crop (best rotation)."""
        c = self.cfg
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1, 2.0) * float(c["box_scale"])
        size = int(c["crop_px"])
        sc_px = size / side
        mat = np.array([[sc_px, 0.0, -sc_px * (cx - side / 2)],
                        [0.0, sc_px, -sc_px * (cy - side / 2)]])  # fmt: skip
        img = np.asarray(cv2.warpAffine(frame, mat, (size, size), flags=cv2.INTER_CUBIC,
                                        borderMode=cv2.BORDER_REPLICATE), np.uint8)  # fmt: skip
        if (y2 - y1) < float(c["sharpen_below_px"]):
            blur = cv2.GaussianBlur(img, (0, 0), float(c["sharpen_sigma"]))
            img = np.asarray(cv2.addWeighted(img, 1.6, blur, -0.6, 0), np.uint8)
        core = [KP[n] for n in CORE]
        best = self._run(img, 0)
        if float(best[1][core].mean()) < float(c["rotate_below_conf"]):
            for ang in c["rotations"]:
                cand = self._run(img, int(ang))
                if float(cand[1][core].mean()) > float(best[1][core].mean()):
                    best = cand
        kp, sc = best
        frame_kp = np.stack([kp[:, 0] / sc_px + cx - side / 2,
                             kp[:, 1] / sc_px + cy - side / 2], axis=1)  # fmt: skip
        return frame_kp, sc


def too_small_for_pose(
    box_heights: npt.ArrayLike, frame_height: int, cfg: dict[str, Any]
) -> str | None:
    """Why the surfer is too small for a body pose (None when it is big enough): median
    box height below ``min_surfer.height_frac`` of the frame or ``min_surfer.height_px``."""
    c = cfg.get("min_surfer")
    h = np.asarray(box_heights, np.float64)
    h = h[np.isfinite(h)]
    if c is None or not h.size or frame_height <= 0:
        return None
    med = float(np.median(h))
    frac = med / frame_height
    if frac < float(c["height_frac"]) or med < float(c["height_px"]):
        return (
            f"el surfista mide {med:.0f} px ({100 * frac:.0f} % del alto de la imagen): "
            "demasiado pequeño para la pose; solo trayectoria sobre la ola"
        )
    return None


def make_pose_backend(cfg: dict[str, Any], name: str | None = None) -> PoseBackend | None:
    """Build the pose backend; ``auto`` returns None (skip pose) if RTMPose is unavailable."""
    choice = name or str(cfg.get("backend", "auto"))
    if choice == "none":
        return None
    if choice == "synthetic":
        return SyntheticPoseBackend()
    onnx = resolve_repo_path(str(cfg["rtmpose"]["onnx"]))
    have_lib = importlib.util.find_spec("rtmlib") is not None
    if choice == "auto":
        if have_lib and onnx.is_file():
            choice = "rtmpose"
        else:
            print(
                "warning: pose skipped (needs `uv sync --extra ml` and the RTMPose model "
                f"at {onnx})",
                file=sys.stderr,
            )
            return None
    if choice == "rtmpose":
        if not have_lib:
            raise RuntimeError("pose backend 'rtmpose' needs rtmlib: run `uv sync --extra ml`")
        if not onnx.is_file():
            raise RuntimeError(f"RTMPose model not found: {onnx}")
        base: PoseBackend = RtmPoseBackend(cfg)
        robust = cfg.get("robust") or {}
        return RobustPoseBackend(base, robust) if robust.get("enabled") else base
    raise ValueError(f"Unknown pose backend: {choice!r}")


# --------------------------------------------------------------------------- cleaning


def _interp_short_gaps(x: FloatArray, max_gap: int) -> FloatArray:
    """Linearly fill NaN runs of length ≤ ``max_gap`` that have data on both sides."""
    y = x.copy()
    ok = ~np.isnan(y)
    if ok.sum() < 2:
        return y
    idx = np.arange(len(y))
    filled = np.interp(idx, idx[ok], y[ok])
    i = 0
    while i < len(y):
        if ok[i]:
            i += 1
            continue
        j = i
        while j < len(y) and not ok[j]:
            j += 1
        if i > 0 and j < len(y) and j - i <= max_gap:
            y[i:j] = filled[i:j]
        i = j
    return y


def _smooth_segments(x: FloatArray, sigma: float) -> FloatArray:
    """Gaussian-smooth each contiguous non-NaN run separately."""
    y = x.copy()
    ok = ~np.isnan(y)
    i = 0
    while i < len(y):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < len(y) and ok[j]:
            j += 1
        y[i:j] = gaussian_smooth(y[i:j], sigma)
        i = j
    return y


def clean_keypoints(
    kps: FloatArray, conf: FloatArray, cfg: dict[str, Any], fps: float = 30.0
) -> FloatArray:
    """Drop low-confidence keypoints, fill short gaps, and smooth. Returns (N, K, 2)."""
    c = cfg["cleaning"]
    out = kps.astype(np.float64, copy=True)
    out[conf < float(c["min_keypoint_conf"])] = np.nan
    gap = max(1, round(float(c["max_interp_gap_s"]) * fps))
    sigma = float(c["smooth_sigma_s"]) * fps
    for k in range(out.shape[1]):
        for d in range(2):
            series = _interp_short_gaps(out[:, k, d], gap)
            out[:, k, d] = _smooth_segments(series, sigma)
    return out


def interpolated_mask(
    conf: FloatArray, cleaned: FloatArray, cfg: dict[str, Any]
) -> npt.NDArray[np.bool_]:
    """(N, K) keypoints that the model missed but cleaning filled in (gap interpolation)."""
    weak = conf < float(cfg["cleaning"]["min_keypoint_conf"])
    return np.asarray(weak & np.isfinite(cleaned[..., 0]))


def valid_frames(kps: FloatArray, cfg: dict[str, Any]) -> npt.NDArray[np.bool_]:
    """Frames where enough core joints are present after cleaning."""
    core = [KP[n] for n in CORE]
    present = ~np.isnan(kps[:, core, 0])
    return np.asarray(present.mean(axis=1) >= float(cfg["cleaning"]["min_core_fraction"]))


# --------------------------------------------------------------------------- signals


def _pt(kps: FloatArray, name: str) -> FloatArray:
    return kps[:, KP[name], :]


def _mid(kps: FloatArray, a: str, b: str) -> FloatArray:
    return (_pt(kps, a) + _pt(kps, b)) / 2.0


def _joint_angle(a: FloatArray, b: FloatArray, c: FloatArray) -> FloatArray:
    """Angle ABC in degrees for arrays of points (N, 2)."""
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return np.asarray(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def compute_signals(kps: FloatArray, min_line: float = 0.2) -> dict[str, FloatArray]:
    """Per-frame body signals from cleaned keypoints (see module docstring).

    ``shoulder_hip_rot`` is NaN when the shoulder or hip line is shorter than
    ``min_line`` torso lengths (side-on view: the line's angle is just noise).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        sh, hp = _mid(kps, "l_shoulder", "r_shoulder"), _mid(kps, "l_hip", "r_hip")
        torso = sh - hp
        torso_len_frame = np.linalg.norm(torso, axis=1)
        finite = torso_len_frame[np.isfinite(torso_len_frame)]
        torso_len = float(np.median(finite)) if finite.size else math.nan
        torso_angle = np.degrees(np.arccos(np.clip(-torso[:, 1] / torso_len_frame, -1.0, 1.0)))

        flex_l = 180.0 - _joint_angle(_pt(kps, "l_hip"), _pt(kps, "l_knee"), _pt(kps, "l_ankle"))
        flex_r = 180.0 - _joint_angle(_pt(kps, "r_hip"), _pt(kps, "r_knee"), _pt(kps, "r_ankle"))
        ankles = _pt(kps, "l_ankle") - _pt(kps, "r_ankle")
        stance_width = np.linalg.norm(ankles, axis=1) / torso_len
        ank_mid = _mid(kps, "l_ankle", "r_ankle")
        hip_height = (ank_mid[:, 1] - hp[:, 1]) / torso_len

        sv = _pt(kps, "l_shoulder") - _pt(kps, "r_shoulder")
        hv = _pt(kps, "l_hip") - _pt(kps, "r_hip")
        rot = np.degrees(np.arctan2(sv[:, 1], sv[:, 0]) - np.arctan2(hv[:, 1], hv[:, 0]))
        rot = (rot + 180.0) % 360.0 - 180.0
        too_short = (np.linalg.norm(sv, axis=1) < min_line * torso_len) | (
            np.linalg.norm(hv, axis=1) < min_line * torso_len
        )
        rot[too_short] = np.nan
    return {
        "torso_angle": torso_angle,
        "knee_flex_l": flex_l,
        "knee_flex_r": flex_r,
        "knee_flex": np.nanmean(np.column_stack([flex_l, flex_r]), axis=1)
        if len(flex_l)
        else flex_l,
        "stance_width": stance_width,
        "hip_height": hip_height,
        "shoulder_hip_rot": rot,
    }


@dataclass(frozen=True)
class Stance:
    """Front-foot estimate for the ride."""

    label: str  # "regular" | "goofy" | "unknown"
    confidence: float  # share of votes for the winning foot
    votes: int


def estimate_stance(kps: FloatArray, valid: npt.NDArray[np.bool_], cfg: dict[str, Any]) -> Stance:
    """Vote regular/goofy from look direction (nose vs ears) and the leading ankle."""
    fc = cfg["front_foot"]
    with np.errstate(invalid="ignore"):
        torso = np.linalg.norm(
            _mid(kps, "l_shoulder", "r_shoulder") - _mid(kps, "l_hip", "r_hip"), axis=1
        )
        ears = np.nanmean(np.stack([_pt(kps, "l_ear")[:, 0], _pt(kps, "r_ear")[:, 0]]), axis=0)
        look = (_pt(kps, "nose")[:, 0] - ears) / torso
        lead = _pt(kps, "l_ankle")[:, 0] - _pt(kps, "r_ankle")[:, 0]
    usable = valid & np.isfinite(look) & np.isfinite(lead)
    usable &= np.abs(look) >= float(fc["min_head_offset"])
    left_front = np.sign(look[usable]) * np.sign(lead[usable]) > 0
    votes = int(usable.sum())
    if votes < int(fc["min_votes"]):
        return Stance("unknown", 0.0, votes)
    share_left = float(left_front.mean())
    if share_left >= 0.5:
        return Stance("regular", share_left, votes)
    return Stance("goofy", 1.0 - share_left, votes)


def lr_permutation() -> list[int]:
    """Keypoint order with every ``l_*`` and ``r_*`` pair swapped."""

    def other(name: str) -> str:
        if name.startswith("l_"):
            return "r_" + name[2:]
        if name.startswith("r_"):
            return "l_" + name[2:]
        return name

    return [KP[other(k)] for k in KEYPOINTS]


def lead_share(
    kps: FloatArray, valid: npt.NDArray[np.bool_], direction: str, cfg: dict[str, Any]
) -> tuple[float, int]:
    """Share of frames where the keypoint called *left* ankle leads in the ride direction.

    ``direction`` is the wave (``right`` = right-hander: from the shore the surfer travels
    image-left). Frames with the feet too close together (turning, crouched) do not vote.
    Returns ``(share, votes)``; NaN share without votes or with an unknown direction.
    """
    if direction not in ("right", "left"):
        return math.nan, 0
    fc = cfg["front_foot"]
    sign = -1.0 if direction == "right" else 1.0
    with np.errstate(invalid="ignore"):
        torso = np.linalg.norm(
            _mid(kps, "l_shoulder", "r_shoulder") - _mid(kps, "l_hip", "r_hip"), axis=1
        )
        dx = (_pt(kps, "l_ankle")[:, 0] - _pt(kps, "r_ankle")[:, 0]) * sign
        ok = valid & np.isfinite(dx) & (np.abs(dx) >= float(fc["min_feet_apart"]) * torso)
    votes = int(ok.sum())
    return (float((dx[ok] > 0).mean()) if votes else math.nan), votes


def apply_known_stance(
    res: PoseResult, stance: str, direction: str, cfg: dict[str, Any]
) -> tuple[PoseResult, bool]:
    """Use the stance the owner gave and undo a left/right mirror of the pose model.

    Seen from the back (frontside, filmed from the shore) the pose model often labels the
    body as if it faced the camera, so *left* and *right* are swapped. With the stance and
    the wave direction known, the front foot must lead: if the keypoint the model calls
    the front ankle trails in at least ``front_foot.mirror_share`` of the voting frames,
    every left/right pair is swapped for the whole ride. Returns the result and whether
    it was mirrored.
    """
    share, votes = lead_share(res.keypoints, res.valid, direction, cfg)
    fc = cfg["front_foot"]
    known = Stance(stance, 1.0, votes)
    if stance not in ("regular", "goofy") or votes < int(fc["min_votes"]) or not np.isfinite(share):
        return replace(res, stance=known), False
    front_leads = share if stance == "regular" else 1.0 - share
    if front_leads >= float(fc["mirror_share"]):
        # Not clearly mirrored; checked only when the front foot clearly leads.
        checked = front_leads > 1.0 - float(fc["mirror_share"])
        return replace(res, stance=known, lr_checked=checked), False
    perm = lr_permutation()
    kps = res.keypoints[:, perm]
    mirrored = replace(
        res,
        raw=res.raw[:, perm],
        conf=res.conf[:, perm],
        keypoints=kps,
        signals=compute_signals(kps, float(cfg["signals"]["rotation_min_line"])),
        stance=known,
        interpolated=None if res.interpolated is None else res.interpolated[:, perm],
        lr_checked=True,
    )
    return mirrored, True


# --------------------------------------------------------------------------- output


def _to_crop(pts: FloatArray, cx: float, cy: float, side: float, size: int) -> FloatArray:
    s = size / side
    return np.column_stack([(pts[:, 0] - (cx - side / 2)) * s, (pts[:, 1] - (cy - side / 2)) * s])


def draw_skeleton(img: Frame, pts: FloatArray, thick: int = 2) -> Frame:
    """Draw Halpe26 skeleton (left side blue, right side orange, centre white)."""
    out = img.copy()
    groups: tuple[tuple[tuple[tuple[str, str], ...], tuple[int, int, int]], ...] = (
        (CENTER_EDGES, (255, 255, 255)),
        (LEFT_EDGES, (255, 140, 0)),
        (RIGHT_EDGES, (0, 140, 255)),
    )
    for edges, color in groups:
        for a, b in edges:
            pa, pb = pts[KP[a]], pts[KP[b]]
            if np.isfinite(pa).all() and np.isfinite(pb).all():
                cv2.line(
                    out, tuple(pa.round().astype(int)), tuple(pb.round().astype(int)), color, thick
                )
    for p in pts:
        if np.isfinite(p).all():
            cv2.circle(out, tuple(p.round().astype(int)), thick + 1, (0, 255, 0), -1)
    return out


def plot_signals(
    path: Path,
    t: FloatArray,
    signals: dict[str, FloatArray],
    valid: npt.NDArray[np.bool_],
    title: str,
) -> None:
    """Plot the body signals over time; invalid (low-confidence) frames are shaded."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels: tuple[tuple[str, tuple[str, ...], str], ...] = (
        ("Torso angle from vertical (°)", ("torso_angle",), "0 = upright"),
        ("Knee flexion (°)", ("knee_flex_l", "knee_flex_r"), "0 = straight"),
        ("Stance width / hip height (torso lengths)", ("stance_width", "hip_height"), ""),
        ("Shoulder vs hip line (°)", ("shoulder_hip_rot",), "rotation proxy"),
    )
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 9), sharex=True)
    for ax, (label, keys, note) in zip(axes, panels, strict=True):
        for key in keys:
            ax.plot(t, signals[key], label=key, linewidth=1.4)
        ax.set_ylabel(label, fontsize=8)
        if len(keys) > 1 or note:
            ax.legend(loc="upper right", fontsize=7, title=note or None, title_fontsize=7)
        ax.grid(alpha=0.3)
        for start, end in _runs(~valid):
            ax.axvspan(t[start], t[min(end, len(t) - 1)], color="grey", alpha=0.2, linewidth=0)
    axes[-1].set_xlabel("time (s)  ·  grey = low-confidence frames")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _runs(mask: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Half-open ``[start, end)`` index runs where ``mask`` is True."""
    runs: list[tuple[int, int]] = []
    i = 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


@dataclass
class PoseResult:
    """M2 outputs for the report and later milestones."""

    backend: str
    frames: npt.NDArray[np.int64]
    raw: FloatArray  # (N, 26, 2) model output in frame pixels
    conf: FloatArray  # (N, 26)
    keypoints: FloatArray  # (N, 26, 2) cleaned, NaN where missing
    valid: npt.NDArray[np.bool_]
    signals: dict[str, FloatArray]
    stance: Stance
    interpolated: npt.NDArray[np.bool_] | None = None  # (N, 26) filled by gap interpolation
    lr_checked: bool = False  # left/right verified against a known stance (--stance)
    pose_csv: Path | None = None
    signals_csv: Path | None = None
    signals_png: Path | None = None
    pose_video: Path | None = None
    overview: Path | None = None
    key_frames: list[Path] = field(default_factory=list)

    @property
    def valid_fraction(self) -> float:
        """Share of ride frames with a usable pose."""
        return float(self.valid.mean()) if len(self.valid) else 0.0

    def summary(self) -> dict[str, float]:
        """Median of each signal over valid frames."""
        out: dict[str, float] = {}
        for k, v in self.signals.items():
            vals = v[self.valid & np.isfinite(v)]
            out[k] = float(np.median(vals)) if vals.size else math.nan
        return out


def _box_for(main: MainTrack, k: int) -> tuple[float, float, float, float]:
    """Raw detection box if present, else the smoothed box."""
    if main.detected[k]:
        x1, y1, x2, y2 = (float(v) for v in main.raw[k])
        return x1, y1, x2, y2
    (cx, cy), (w, h) = main.center[k], main.size[k]
    return float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2)


def _write_pose_csv(path: Path, res: PoseResult) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["frame", "valid", "interp_core"]  # share of core joints interpolated
        for n in KEYPOINTS:
            header += [f"{n}_x", f"{n}_y", f"{n}_conf"]
        w.writerow(header)
        for k, idx in enumerate(res.frames):
            interp = (
                float(res.interpolated[k, [KP[n] for n in CORE]].mean())
                if res.interpolated is not None
                else 0.0
            )
            row: list[str | int] = [int(idx), int(res.valid[k]), f"{interp:.2f}"]
            for j in range(len(KEYPOINTS)):
                x, y = res.keypoints[k, j]
                row += ["" if np.isnan(x) else f"{x:.1f}", "" if np.isnan(y) else f"{y:.1f}",
                        f"{res.conf[k, j]:.3f}"]  # fmt: skip
            w.writerow(row)


def _write_signals_csv(path: Path, res: PoseResult, fps: float) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "valid", *SIGNALS])
        for k, idx in enumerate(res.frames):
            vals = [
                "" if not np.isfinite(res.signals[s][k]) else f"{res.signals[s][k]:.2f}"
                for s in SIGNALS
            ]
            w.writerow([int(idx), f"{idx / fps:.3f}" if fps > 0 else "", int(res.valid[k]), *vals])


def rewrite_pose_csvs(res: PoseResult, fps: float) -> None:
    """Write ``pose.csv`` / ``signals.csv`` again (after :func:`apply_known_stance`)."""
    if res.pose_csv is not None:
        _write_pose_csv(res.pose_csv, res)
    if res.signals_csv is not None:
        _write_signals_csv(res.signals_csv, res, fps)


def run_pose(
    info: VideoInfo,
    out_dir: Path,
    cfg: dict[str, Any],
    main: MainTrack,
    backend: PoseBackend,
    progress: Callable[[int, int], None] | None = None,
) -> PoseResult:
    """Run M2 on the selected ride and write ``pose.csv``, ``signals.csv``, ``pose.mp4``
    and ``debug/signals.png`` / ``debug/pose_*.png``."""
    n = main.end - main.start + 1
    raw = np.full((n, len(KEYPOINTS), 2), np.nan)
    conf = np.zeros((n, len(KEYPOINTS)))
    for idx, frame in enumerate(iter_frames(info.path)):
        if idx < main.start:
            continue
        if idx > main.end:
            break
        k = idx - main.start
        kp, sc = backend.estimate(frame, _box_for(main, k))
        raw[k], conf[k] = kp[: len(KEYPOINTS)], sc[: len(KEYPOINTS)]
        if progress is not None:
            progress(k + 1, n)

    kps = clean_keypoints(raw, conf, cfg, float(info.fps or 30.0))
    valid = valid_frames(kps, cfg)
    signals = compute_signals(kps, float(cfg["signals"]["rotation_min_line"]))
    stance = estimate_stance(kps, valid, cfg)
    res = PoseResult(backend.name, main.frames, raw, conf, kps, valid, signals, stance,
                     interpolated=interpolated_mask(conf, kps, cfg))  # fmt: skip

    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = out_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    res.pose_csv = out_dir / "pose.csv"
    _write_pose_csv(res.pose_csv, res)
    res.signals_csv = out_dir / "signals.csv"
    _write_signals_csv(res.signals_csv, res, info.fps)
    res.signals_png = debug_dir / "signals.png"
    t = main.frames / (info.fps if info.fps > 0 else 1.0)
    title = (
        f"Body signals - stance: {stance.label}"
        + (f" ({100 * stance.confidence:.0f}% of {stance.votes} votes)" if stance.votes else "")
        + f" · valid pose {100 * res.valid_fraction:.0f}%"
    )
    plot_signals(res.signals_png, t.astype(np.float64), signals, valid, title)

    rc = cfg["render"]
    size = int(rc["video_size_px"])
    n_key = int(rc["n_key_frames"])
    key = {int(v) for v in np.linspace(main.start, main.end, n_key).round()} if n_key > 0 else set()
    res.pose_video = out_dir / "pose.mp4"
    writer = open_writer(res.pose_video, info.fps, (size, size))
    tiles: list[Frame] = []
    try:
        for idx, frame in enumerate(iter_frames(info.path)):
            if idx < main.start:
                continue
            if idx > main.end:
                break
            k = idx - main.start
            cx, cy, side = (float(v) for v in main.crop[k])
            img = crop_frame(frame, cx, cy, side, size)
            img = draw_skeleton(img, _to_crop(kps[k], cx, cy, side, size), max(1, size // 200))
            if not valid[k]:
                cv2.putText(img, "low confidence", (8, size - 12), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 0, 255), 2)  # fmt: skip
            cv2.putText(img, f"#{idx}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            writer.write(img)
            if idx in key:
                p = debug_dir / f"pose_{idx:05d}.png"
                cv2.imwrite(str(p), img)
                res.key_frames.append(p)
                tiles.append(img)
    finally:
        writer.release()
    if tiles:
        res.overview = debug_dir / "pose_overview.png"
        cv2.imwrite(str(res.overview), montage(tiles, cols=len(tiles), width=200 * len(tiles)))
    return res

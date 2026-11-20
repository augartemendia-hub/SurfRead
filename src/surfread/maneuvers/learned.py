"""R4: learned manoeuvre classifier on the pose + box + trajectory sequence of a clip.

Model 1 of SPEC_COACH R4 (light and explainable inputs): every frame of the clip is
described by

- the 26 keypoints centred on the hips and divided by the torso length, plus a
  per-keypoint visibility flag (confidence above ``pose_conf``);
- the body signals of M2 (torso angle, knee flexion, hip height, shoulder-hip rotation,
  stance width);
- the surfer box (width/height, size relative to the clip median) and the camera-
  compensated velocity from M3 (box heights per second);
- the wave context of M3 (distance to the lip and whether it is known, foam, face).

The sequence is resampled to ``seq_len`` frames and mirrored so that the surfer always
travels to the right (left- and right-handers look alike). A small temporal
convolutional network (TCN) classifies it into the dataset classes.

Weights live in ``models/`` (git-ignored) and are never published: they were trained on
third-party clips (CLAUDE.md, research exception). Config: ``config/maneuver_model.yaml``.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from surfread.pose import KEYPOINTS, KP, PoseResult
from surfread.track import MainTrack
from surfread.wave import WaveResult

FloatArray = npt.NDArray[np.float64]

SIGNALS = ("torso_angle", "knee_flex", "hip_height", "shoulder_hip_rot", "stance_width")
_SIGNAL_SCALE = (90.0, 90.0, 1.0, 90.0, 1.0)
# Left/right keypoint pairs, swapped when the clip is mirrored.
_PAIRS = [(KP[a], KP[b]) for a, b in (
    ("l_eye", "r_eye"), ("l_ear", "r_ear"), ("l_shoulder", "r_shoulder"),
    ("l_elbow", "r_elbow"), ("l_wrist", "r_wrist"), ("l_hip", "r_hip"), ("l_knee", "r_knee"),
    ("l_ankle", "r_ankle"), ("l_big_toe", "r_big_toe"), ("l_small_toe", "r_small_toe"),
    ("l_heel", "r_heel"),
)]  # fmt: skip


@dataclass
class ClipSignals:
    """Per-frame inputs of the classifier (one row per track frame)."""

    fps: float
    keypoints: FloatArray  # (N, 26, 2) frame pixels, NaN where missing
    conf: FloatArray  # (N, 26)
    signals: FloatArray  # (N, len(SIGNALS)), NaN where unknown
    box: FloatArray  # (N, 2) width, height
    stab: FloatArray  # (N, 2) camera-compensated surfer centre, pixels
    lip: FloatArray  # (N,) distance below the lip, box heights
    foam: FloatArray  # (N,)
    face: FloatArray  # (N,)

    def __len__(self) -> int:
        return len(self.box)


def from_results(
    main: MainTrack, pose: PoseResult | None, wave: WaveResult, fps: float
) -> ClipSignals:
    """Classifier inputs from the in-memory M1-M3 results."""
    n = len(main.frames)
    nan2 = np.full((n, len(KEYPOINTS), 2), np.nan)
    return ClipSignals(
        fps=fps if fps > 0 else 25.0,
        keypoints=pose.keypoints.astype(np.float64) if pose is not None else nan2,
        conf=pose.conf.astype(np.float64) if pose is not None else np.zeros((n, len(KEYPOINTS))),
        signals=np.stack([pose.signals[s] for s in SIGNALS], axis=1).astype(np.float64)
        if pose is not None
        else np.full((n, len(SIGNALS)), np.nan),
        box=main.size.astype(np.float64),
        stab=wave.stab_center.astype(np.float64),
        lip=wave.lip_dist.astype(np.float64),
        foam=wave.foam_near.astype(np.float64),
        face=(wave.face_near if wave.face_near is not None else np.zeros(n)).astype(np.float64),
    )


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _col(rows: list[dict[str, str]], key: str) -> FloatArray:
    return np.array([float(r[key]) if r.get(key) else np.nan for r in rows], dtype=np.float64)


def from_dir(out_dir: Path) -> ClipSignals | None:
    """Classifier inputs from the CSVs a run left in ``out_dir`` (None if incomplete)."""
    paths = [out_dir / f for f in ("track.csv", "pose.csv", "signals.csv", "wave.csv")]
    if not all(p.exists() for p in paths):
        return None
    track, pose, sig, wave = (_read(p) for p in paths)
    n = min(len(track), len(pose), len(sig), len(wave))
    if n < 2:
        return None
    track, pose, sig, wave = track[:n], pose[:n], sig[:n], wave[:n]
    kps = np.stack([np.stack([_col(pose, f"{k}_x"), _col(pose, f"{k}_y")], axis=1)
                    for k in KEYPOINTS], axis=1)  # fmt: skip
    conf = np.stack([_col(pose, f"{k}_conf") for k in KEYPOINTS], axis=1)
    t = _col(wave, "time_s")
    dt = np.nanmedian(np.diff(t)) if n > 2 else math.nan
    return ClipSignals(
        fps=float(1.0 / dt) if np.isfinite(dt) and dt > 0 else 25.0,
        keypoints=kps,
        conf=np.nan_to_num(conf),
        signals=np.stack([_col(sig, s) for s in SIGNALS], axis=1),
        box=np.stack([_col(track, "w"), _col(track, "h")], axis=1),
        stab=np.stack([_col(wave, "stab_x"), _col(wave, "stab_y")], axis=1),
        lip=_col(wave, "lip_dist"),
        foam=_col(wave, "foam_near"),
        face=_col(wave, "face_near"),
    )


def _fill(x: FloatArray) -> FloatArray:
    """Linear interpolation over NaNs (zeros if nothing is known)."""
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros_like(x)
    idx = np.arange(len(x))
    return np.interp(idx, idx[ok], x[ok])


def frame_features(c: ClipSignals, cfg: dict[str, Any], mirror: bool | None = None) -> FloatArray:
    """(N, D) per-frame features. ``mirror`` None = mirror so the surfer travels right."""
    n = len(c)
    h_med = float(np.nanmedian(c.box[:, 1])) if np.isfinite(c.box[:, 1]).any() else 1.0
    h_med = max(h_med, 1e-6)
    sx, sy = _fill(c.stab[:, 0]), _fill(c.stab[:, 1])
    if mirror is None:
        mirror = bool(sx[-1] - sx[0] < 0)
    sign = -1.0 if mirror else 1.0

    kps = c.keypoints.copy()
    conf = c.conf.copy()
    if mirror:
        for a, b in _PAIRS:
            kps[:, [a, b]] = kps[:, [b, a]]
            conf[:, [a, b]] = conf[:, [b, a]]
    hips = (kps[:, KP["l_hip"]] + kps[:, KP["r_hip"]]) / 2
    sh = (kps[:, KP["l_shoulder"]] + kps[:, KP["r_shoulder"]]) / 2
    torso = np.linalg.norm(sh - hips, axis=1)
    t_med = float(np.nanmedian(torso)) if np.isfinite(torso).any() else 0.4 * h_med
    t_med = max(t_med, 1e-6)
    rel = (kps - hips[:, None, :]) / t_med
    rel[..., 0] *= sign
    vis = (conf >= float(cfg["features"]["pose_conf"])) & np.isfinite(rel).all(axis=2)
    rel[~vis] = 0.0
    rel = np.clip(rel, -6.0, 6.0)

    sig = c.signals / np.array(_SIGNAL_SCALE)
    sig[:, SIGNALS.index("shoulder_hip_rot")] *= sign
    sig_ok = np.isfinite(sig)
    sig = np.where(sig_ok, sig, 0.0)

    with np.errstate(invalid="ignore", divide="ignore"):
        aspect = np.log(np.clip(c.box[:, 0] / np.maximum(c.box[:, 1], 1e-6), 0.1, 10.0))
        size = np.log(np.clip(c.box[:, 1] / h_med, 0.1, 10.0))
    vx = np.gradient(sx) * c.fps / h_med * sign
    vy = np.gradient(sy) * c.fps / h_med
    lip_ok = np.isfinite(c.lip)
    lip = np.where(lip_ok, np.clip(c.lip, -3.0, 5.0), 0.0)
    feats = np.concatenate(
        [
            rel.reshape(n, -1),
            vis.astype(np.float64),
            sig,
            sig_ok.all(axis=1, keepdims=True).astype(np.float64),
            np.nan_to_num(aspect)[:, None],
            np.nan_to_num(size)[:, None],
            np.clip(vx, -10, 10)[:, None],
            np.clip(vy, -10, 10)[:, None],
            lip[:, None],
            lip_ok[:, None].astype(np.float64),
            np.nan_to_num(c.foam)[:, None],
            np.nan_to_num(c.face)[:, None],
        ],
        axis=1,
    )
    return np.asarray(feats, dtype=np.float64)


def resample(x: FloatArray, length: int) -> FloatArray:
    """(N, D) → (length, D) by linear interpolation in time."""
    n = len(x)
    if n == 1:
        return np.repeat(x, length, axis=0)
    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, length)
    return np.stack([np.interp(dst, src, x[:, j]) for j in range(x.shape[1])], axis=1)


def clip_tensor(c: ClipSignals, cfg: dict[str, Any], mirror: bool | None = None) -> FloatArray:
    """(seq_len, D) model input of one clip."""
    return resample(frame_features(c, cfg, mirror), int(cfg["features"]["seq_len"]))


# --------------------------------------------------------------------------- model


def build_model(n_in: int, n_classes: int, cfg: dict[str, Any]) -> Any:
    """A small TCN: dilated 1-D convolutions, then average + max pooling over time."""
    import torch
    from torch import nn

    m = cfg["model"]
    hid, k, drop = int(m["hidden"]), int(m["kernel"]), float(m["dropout"])

    class TCN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers: list[nn.Module] = []
            ch = n_in
            for d in m["dilations"]:
                layers += [
                    nn.Conv1d(ch, hid, k, padding=(k - 1) // 2 * int(d), dilation=int(d)),
                    nn.BatchNorm1d(hid),
                    nn.ReLU(),
                    nn.Dropout(drop),
                ]
                ch = hid
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(2 * hid, n_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, D)
            z = self.body(x.transpose(1, 2))
            return self.head(torch.cat([z.mean(dim=2), z.amax(dim=2)], dim=1))  # type: ignore[no-any-return]

    return TCN()


@dataclass
class Prediction:
    """Model output for one clip."""

    label: str  # dataset class
    confidence: float
    probs: dict[str, float]
    source: str = "pose model"  # which model, for the report


class PoseClassifier:
    """Trained model + its feature normalisation, loaded from ``models/``."""

    def __init__(self, model: Any, classes: list[str], mean: FloatArray, std: FloatArray,
                 cfg: dict[str, Any]) -> None:  # fmt: skip
        self.model, self.classes, self.mean, self.std, self.cfg = model, classes, mean, std, cfg

    def predict(self, c: ClipSignals) -> Prediction:
        """Classify one clip."""
        return self.predict_features(frame_features(c, self.cfg))

    def predict_features(self, feats: FloatArray) -> Prediction:
        """Classify per-frame features (N, D) as built by :func:`frame_features`."""
        import torch

        x = (resample(feats, int(self.cfg["features"]["seq_len"])) - self.mean) / self.std
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(x[None], dtype=torch.float32))
            p = torch.softmax(logits, dim=1)[0].numpy()
        k = int(np.argmax(p))
        probs = {c: round(float(v), 3) for c, v in zip(self.classes, p, strict=True)}
        return Prediction(self.classes[k], float(p[k]), probs)

    def save(self, path: Path) -> None:
        import torch

        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state": self.model.state_dict(), "classes": self.classes,
             "mean": self.mean.tolist(), "std": self.std.tolist(), "cfg": self.cfg},
            path,
        )  # fmt: skip

    @classmethod
    def load(cls, path: Path) -> PoseClassifier:
        import torch

        blob = torch.load(path, map_location="cpu", weights_only=False)
        cfg = blob["cfg"]
        mean, std = np.array(blob["mean"]), np.array(blob["std"])
        model = build_model(len(mean), len(blob["classes"]), cfg)
        model.load_state_dict(blob["state"])
        return cls(model, list(blob["classes"]), mean, std, cfg)


def train(
    train_seqs: list[FloatArray],
    train_y: list[int],
    val_seqs: list[FloatArray],
    val_y: list[int],
    classes: list[str],
    cfg: dict[str, Any],
    log: Any = None,
) -> tuple[PoseClassifier, list[dict[str, float]]]:
    """Train on per-frame feature sequences (N_i, D); keep the epoch with the best
    validation balanced accuracy. Augmentation: random time crop + resample, noise."""
    import torch
    from torch import nn

    t = cfg["train"]
    seed = int(t["seed"])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    seq_len = int(cfg["features"]["seq_len"])
    allf = np.concatenate(train_seqs, axis=0)
    mean = allf.mean(axis=0)
    std = allf.std(axis=0) + 1e-6
    val_x = np.stack([(resample(s, seq_len) - mean) / std for s in val_seqs])
    model = build_model(allf.shape[1], len(classes), cfg)
    counts = np.bincount(np.array(train_y), minlength=len(classes)).astype(np.float64)
    weights = torch.tensor(counts.sum() / np.maximum(counts, 1) / len(classes), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(t["label_smoothing"]))
    opt = torch.optim.AdamW(
        model.parameters(), lr=float(t["lr"]), weight_decay=float(t["weight_decay"])
    )
    crop_min, noise = float(t["crop_min"]), float(t["noise"])
    best: tuple[float, dict[str, Any] | None] = (-1.0, None)
    hist: list[dict[str, float]] = []
    y_tr = np.array(train_y)
    for epoch in range(int(t["epochs"])):
        model.train()
        order = rng.permutation(len(train_seqs))
        total = 0.0
        for b in range(0, len(order), int(t["batch"])):
            idx = order[b : b + int(t["batch"])]
            xs = []
            for i in idx:
                s_ = train_seqs[i]
                n = len(s_)
                keep = max(2, round(n * rng.uniform(crop_min, 1.0)))
                a = int(rng.integers(0, n - keep + 1))
                x = (resample(s_[a : a + keep], seq_len) - mean) / std
                xs.append(x + rng.normal(0.0, noise, x.shape))
            xb = torch.tensor(np.stack(xs), dtype=torch.float32)
            yb = torch.tensor(y_tr[idx], dtype=torch.long)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(val_x, dtype=torch.float32)).argmax(dim=1).numpy()
        bal = balanced_accuracy(np.array(val_y), pred, len(classes))
        hist.append({"epoch": epoch + 1, "loss": total / len(order), "val_bal_acc": bal})
        if log is not None:
            log(f"epoch {epoch + 1:3d}  loss {total / len(order):.3f}  val balanced acc {bal:.3f}")
        if bal > best[0]:
            best = (bal, {k: v.clone() for k, v in model.state_dict().items()})
    if best[1] is not None:
        model.load_state_dict(best[1])
    return PoseClassifier(model, classes, mean, std, cfg), hist


def balanced_accuracy(y: npt.NDArray[np.int64], pred: npt.NDArray[np.int64], k: int) -> float:
    """Mean per-class recall (classes absent from ``y`` are skipped)."""
    rec = [float((pred[y == c] == c).mean()) for c in range(k) if (y == c).any()]
    return float(np.mean(rec)) if rec else 0.0


def combine(rule_label: str, pred: Prediction, mode: str, cfg: dict[str, Any]) -> tuple[str, str]:
    """Clip label from the rules and the model (``--maneuver-model``).

    ``pose`` / ``video`` / ``fusion``: the model decides. ``ensemble``: the pose model
    decides when it is confident (``ensemble.min_conf``) or when the rules are unsure
    (``ensemble.rules_unsure``);
    otherwise the rules keep the clear cases. Returns (label, reason)."""
    model_label = str(cfg["label_map"].get(pred.label, pred.label))
    if mode == "rules":
        return rule_label, f"rules kept ({describe(pred)})"
    if mode in ("pose", "video", "fusion"):
        return model_label, describe(pred)
    if mode != "ensemble":
        raise ValueError(f"unknown manoeuvre model mode {mode!r}")
    e = cfg["ensemble"]
    if pred.confidence >= float(e["min_conf"]):
        return model_label, f"{describe(pred)} (confident ≥ {e['min_conf']}: model decides)"
    if rule_label in set(e["rules_unsure"]):
        return model_label, f"{describe(pred)} (rules unsure: {rule_label})"
    return rule_label, f"rules kept: model not confident ({describe(pred)})"


def describe(pred: Prediction) -> str:
    """Reason line for the report."""
    top = sorted(pred.probs.items(), key=lambda kv: -kv[1])[:3]
    return f"{pred.source}: " + ", ".join(f"{k} {v:.2f}" for k, v in top)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

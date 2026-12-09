"""R4: learned manoeuvre classifier on synthetic sequences (no third-party footage)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from surfread.cli import main
from surfread.config import load_config
from surfread.maneuvers.learned import (
    ClipSignals,
    PoseClassifier,
    Prediction,
    balanced_accuracy,
    clip_tensor,
    combine,
    frame_features,
    from_dir,
    resample,
    train,
)
from surfread.pose import KEYPOINTS, KP
from surfread.synthetic import stick_figure


@pytest.fixture()
def mcfg() -> dict[str, Any]:
    cfg = copy.deepcopy(load_config("maneuver_model"))
    cfg["model"].update(hidden=16, dilations=[1, 2])
    cfg["train"].update(epochs=25, batch=8)
    return cfg


def clip(n: int = 40, kind: str = "stand", travel: float = 1.0, seed: int = 0) -> ClipSignals:
    """A surfer that stays upright ('stand') or lies first and then stands ('rise')."""
    rng = np.random.default_rng(seed)
    kps = np.stack([stick_figure(300 + travel * 5 * i, 400, 120, 0.4) for i in range(n)])
    if kind == "rise":  # lying: body rotated flat for the first half
        for i in range(n // 2):
            hip = (kps[i, KP["l_hip"]] + kps[i, KP["r_hip"]]) / 2
            d = kps[i] - hip
            kps[i] = hip + np.stack([d[:, 1], -d[:, 0]], axis=1)
    kps = kps + rng.normal(0, 1.5, kps.shape)
    w = np.where(np.arange(n) < n // 2, 160.0, 60.0) if kind == "rise" else np.full(n, 60.0)
    return ClipSignals(
        fps=30.0, keypoints=kps, conf=np.full((n, len(KEYPOINTS)), 0.9),
        signals=np.full((n, 5), np.nan), box=np.stack([w, np.full(n, 120.0)], axis=1),
        stab=np.stack([300 + travel * 5 * np.arange(n), np.full(n, 400.0)], axis=1),
        lip=np.full(n, np.nan), foam=np.zeros(n), face=np.zeros(n),
    )  # fmt: skip


def test_features_shape_and_mirror(mcfg: dict[str, Any]) -> None:
    right, left = clip(travel=1.0), clip(travel=-1.0)
    fr, fl = frame_features(right, mcfg), frame_features(left, mcfg)
    assert fr.shape == fl.shape and fr.shape[0] == 40 and np.isfinite(fr).all()
    # Travelling left is mirrored to travelling right: the velocity feature is positive.
    v_col = -6  # vx, see frame_features
    assert fr[:, v_col].mean() > 0 and fl[:, v_col].mean() > 0
    assert clip_tensor(right, mcfg).shape == (int(mcfg["features"]["seq_len"]), fr.shape[1])
    assert resample(np.arange(4.0)[:, None], 7)[[0, -1], 0].tolist() == [0.0, 3.0]


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="needs torch (ml extra)")
def test_train_separates_two_classes(mcfg: dict[str, Any], tmp_path: Path) -> None:
    classes = ["rise", "stand"]
    data = [(frame_features(clip(kind=k, seed=s), mcfg), classes.index(k))
            for s in range(12) for k in classes]  # fmt: skip
    tr, va = data[:16], data[16:]
    model, hist = train([x for x, _ in tr], [y for _, y in tr], [x for x, _ in va],
                        [y for _, y in va], classes, mcfg)  # fmt: skip
    assert max(h["val_bal_acc"] for h in hist) >= 0.9
    path = tmp_path / "m.pt"
    model.save(path)
    loaded = PoseClassifier.load(path)
    p = loaded.predict(clip(kind="rise", seed=99))
    assert p.label == "rise" and 0.5 < p.confidence <= 1.0 and set(p.probs) == set(classes)


def test_combine_modes(mcfg: dict[str, Any]) -> None:
    sure = Prediction("roller", 0.9, {"roller": 0.9})
    unsure = Prediction("roller", 0.4, {"roller": 0.4})
    assert combine("cutback", sure, "rules", mcfg)[0] == "cutback"
    assert combine("cutback", unsure, "pose", mcfg)[0] == "re_entry"
    assert combine("cutback", sure, "ensemble", mcfg)[0] == "re_entry"
    assert combine("cutback", unsure, "ensemble", mcfg)[0] == "cutback"  # clear rule kept
    assert combine("other", unsure, "ensemble", mcfg)[0] == "re_entry"  # rules unsure
    assert combine("x", sure, "pose", mcfg)[1].startswith("pose model")
    with pytest.raises(ValueError):
        combine("x", sure, "nope", mcfg)


def test_balanced_accuracy() -> None:
    y = np.array([0, 0, 0, 1])
    assert balanced_accuracy(y, np.array([0, 0, 0, 0]), 2) == pytest.approx(0.5)
    assert balanced_accuracy(y, y, 3) == 1.0


def test_from_dir_matches_a_run(sample_video: Path, tmp_path: Path, mcfg: dict[str, Any]) -> None:
    out = tmp_path / "r"
    assert main(["analyze", str(sample_video), "--out", str(out), "--detector", "blob"]) == 0
    c = from_dir(out)
    assert c is not None and len(c) > 10 and c.fps == pytest.approx(25.0, rel=0.2)
    assert np.isfinite(frame_features(c, mcfg)).all()
    assert from_dir(tmp_path) is None


def test_cli_model_needs_clip_mode_and_weights(sample_video: Path, tmp_path: Path) -> None:
    args = ["analyze", str(sample_video), "--out", str(tmp_path / "x"), "--detector", "blob"]
    assert main([*args, "--maneuver-model", "pose"]) == 2  # ride mode
    cfg = load_config("maneuver_model")
    from surfread.config import resolve_repo_path

    if not resolve_repo_path(str(cfg["weights"])).exists():
        assert main([*args, "--mode", "clip", "--maneuver-model", "pose"]) == 2


# ---------------------------------------------------------------- model 2 (video)


def test_video_frames_and_crop(sample_video: Path, mcfg: dict[str, Any]) -> None:
    from surfread.maneuvers.video_model import clip_frames, sample_indices, square_crop

    assert sample_indices(10, 20, 3).tolist() == [10, 15, 20]
    assert sample_indices(5, 5, 4).tolist() == [5, 5, 5, 5]
    img = np.zeros((40, 60, 3), np.uint8)
    img[:, :30] = 255
    win = square_crop(img, 2.0, 2.0, 20.0, 16)  # window runs off the frame: padded
    assert win.shape == (16, 16, 3)
    mcfg["video"].update(n_frames=4, size=32)
    whole = clip_frames(sample_video, None, 0, mcfg)
    crop = np.tile([100.0, 100.0, 80.0], (10, 1))
    part = clip_frames(sample_video, crop, 3, mcfg)
    assert whole.shape == part.shape == (4, 32, 32, 3) and whole.dtype == np.uint8


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="needs torch (ml extra)")
def test_video_head_trains_saves_and_fuses(mcfg: dict[str, Any], tmp_path: Path) -> None:
    from surfread.maneuvers.video_model import VideoClassifier, fuse, train_head

    rng = np.random.default_rng(0)
    classes = ["a", "b", "c"]

    def emb(k: int) -> np.ndarray:
        centre = np.eye(3)[k].repeat(4) * 3
        return centre + rng.normal(0, 0.5, (2, 12))

    tr = [(emb(k), k) for k in range(3) for _ in range(10)]
    va = [(emb(k), k) for k in range(3) for _ in range(4)]
    mcfg["video_train"].update(epochs=60)
    head, hist = train_head([x for x, _ in tr], [y for _, y in tr], [x for x, _ in va],
                            [y for _, y in va], classes, mcfg)  # fmt: skip
    assert max(h["val_bal_acc"] for h in hist) == 1.0
    head.save(tmp_path / "v.pt")
    p = VideoClassifier.load(tmp_path / "v.pt").predict_views(emb(2))
    assert p.label == "c" and p.source == "video model"
    pose = Prediction("a", 0.9, {"a": 0.9, "b": 0.05, "c": 0.05})
    f = fuse(pose, p, 0.5)
    assert (
        f is not None
        and f.source == "pose+video"
        and sum(f.probs.values()) == pytest.approx(1, abs=0.01)
    )
    assert fuse(None, p, 0.5) is p and fuse(pose, None, 0.5) is pose
    assert combine("x", p, "video", mcfg)[1].startswith("video model")


def test_models_load_modes(mcfg: dict[str, Any], tmp_path: Path) -> None:
    from surfread.maneuvers.models import ManeuverModels

    cfg = {**mcfg, "weights": str(tmp_path / "none.pt"), "video_weights": str(tmp_path / "v.pt")}
    with pytest.raises(FileNotFoundError, match="train_maneuver_model"):
        ManeuverModels.load("pose", cfg)
    with pytest.raises(FileNotFoundError, match="train_video_model"):
        ManeuverModels.load("video", cfg)
    with pytest.raises(ValueError):
        ManeuverModels.load("nope", cfg)
    assert ManeuverModels.load("rules", cfg).predict is not None


def test_default_clip_model_falls_back_to_rules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import surfread.cli as cli

    real = cli.load_config

    def fake(name: str) -> dict[str, Any]:
        cfg = copy.deepcopy(real(name))
        if name == "maneuver_model":
            cfg.update(weights=str(tmp_path / "p.pt"), video_weights=str(tmp_path / "v.pt"))
            assert cfg["default_clip_mode"] == "fusion"
        return cfg

    monkeypatch.setattr(cli, "load_config", fake)
    assert cli.load_maneuver_models(None) is None  # default: warn and use the rules
    assert "using rules" in capsys.readouterr().err
    assert cli.load_maneuver_models("rules") is None
    with pytest.raises(FileNotFoundError):
        cli.load_maneuver_models("fusion")  # explicit choice: an error

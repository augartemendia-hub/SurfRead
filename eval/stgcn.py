"""ST-GCN baseline: a spatio-temporal graph network on the 26 pose keypoints only.

    uv run python eval/stgcn.py [--hf out/eval_hf_ola6] [--own out/propios_clips]

The standard skeleton action recogniser (Yan et al., AAAI 2018), small: 3 blocks
(spatial graph convolution on the Halpe-26 skeleton + temporal convolution, 9 frames),
channels 64-64-128, global pooling, linear classifier. Input per clip: keypoints centred on
the hip and scaled by the torso length (x, y, confidence), resampled to 32 steps. No wave
signals: it sees only the body, which is what a generic skeleton model sees. Trained on the
public train split (class-balanced loss, time-crop and mirror augmentation), epoch chosen on
public val; scored on public test and on the own clips with the baselines and 95 % intervals of
``evaluar_modelos.py``; per-clip predictions in ``<cache>/stgcn_test.csv``. No API calls.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluar_modelos import bootstrap

from surfread.config import load_config, resolve_repo_path
from surfread.eval_hf import NO_TRACK, SplitClip, is_correct, load_eval_config, load_split_clips
from surfread.maneuvers.learned import FloatArray, from_dir, resample
from surfread.pose import KEYPOINTS, KP, LEFT_EDGES, RIGHT_EDGES

CENTRE = (
    ("nose", "l_eye"), ("nose", "r_eye"), ("l_eye", "l_ear"), ("r_eye", "r_ear"),
    ("head", "neck"), ("neck", "l_shoulder"), ("neck", "r_shoulder"), ("neck", "hip"),
    ("hip", "l_hip"), ("hip", "r_hip"), ("nose", "head"),
)  # fmt: skip
SEQ = 32
FLIP = [KP[("r_" + k[2:]) if k.startswith("l_") else ("l_" + k[2:]) if k.startswith("r_") else k]
        for k in KEYPOINTS]  # fmt: skip


def adjacency() -> np.ndarray:
    n = len(KEYPOINTS)
    a = np.eye(n)
    for x, y in (*CENTRE, *LEFT_EDGES, *RIGHT_EDGES):
        a[KP[x], KP[y]] = a[KP[y], KP[x]] = 1.0
    d = np.diag(1.0 / np.sqrt(a.sum(1)))
    return d @ a @ d


def skeleton(it: SplitClip) -> FloatArray | None:
    """(T, 26, 3) normalised keypoints of a clip, or None without a track/pose."""
    if it.result.pred == NO_TRACK:
        return None
    c = from_dir(it.out_dir)
    if c is None:
        return None
    k = c.keypoints.copy()
    ok = c.conf >= 0.3
    k[~ok] = np.nan
    hip = k[:, KP["hip"]]
    neck = k[:, KP["neck"]]
    torso = np.nanmedian(np.linalg.norm(neck - hip, axis=1))
    if not np.isfinite(torso) or torso <= 0:
        return None
    centre = np.nanmedian(hip, axis=0)
    if not np.isfinite(centre).all():
        return None
    k = (k - centre) / torso
    x = np.concatenate([np.nan_to_num(k), c.conf[..., None]], axis=2)
    return resample(x.reshape(len(x), -1), SEQ).reshape(SEQ, len(KEYPOINTS), 3)


def build(n_classes: int) -> Any:
    import torch
    from torch import nn

    adj = torch.tensor(adjacency(), dtype=torch.float32)

    class Block(nn.Module):
        def __init__(self, cin: int, cout: int) -> None:
            super().__init__()
            self.register_buffer("adj", adj)
            self.spatial = nn.Conv2d(cin, cout, 1)
            self.temporal = nn.Sequential(
                nn.BatchNorm2d(cout), nn.ReLU(), nn.Conv2d(cout, cout, (9, 1), padding=(4, 0)),
                nn.BatchNorm2d(cout), nn.Dropout(0.3),
            )  # fmt: skip
            self.res = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

        def forward(self, x: Any) -> Any:  # (B, C, T, V)
            y = torch.einsum("bctv,vw->bctw", self.spatial(x), self.adj)
            return torch.relu(self.temporal(y) + self.res(x))

    return nn.Sequential(
        nn.BatchNorm2d(3), Block(3, 64), Block(64, 64), Block(64, 128),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, n_classes),
    )  # fmt: skip


def to_tensor(xs: list[FloatArray]) -> Any:
    import torch

    return torch.tensor(np.stack(xs).transpose(0, 3, 1, 2), dtype=torch.float32)


def train_stgcn(tr: list[tuple[FloatArray, int]], va: list[tuple[FloatArray, int]],
                k: int) -> Any:  # fmt: skip
    import torch
    from torch import nn

    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    model = build(k)
    ys = np.array([y for _, y in tr])
    w = torch.tensor(len(ys) / np.maximum(np.bincount(ys, minlength=k), 1) / k, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    vx, vy = to_tensor([x for x, _ in va]), np.array([y for _, y in va])
    best, best_state = -1.0, None
    for _epoch in range(60):
        model.train()
        order = rng.permutation(len(tr))
        for b in range(0, len(order), 32):
            batch = []
            for i in order[b : b + 32]:
                x = tr[i][0].copy()
                if rng.random() < 0.5:  # mirror: swap left/right, flip x
                    x = x[:, FLIP]
                    x[..., 0] = -x[..., 0]
                n0 = int(rng.integers(0, 7))
                x = resample(x[n0 : SEQ - int(rng.integers(0, 7))].reshape(-1, 78), SEQ)
                batch.append(x.reshape(SEQ, 26, 3) + rng.normal(0, 0.02, (SEQ, 26, 3)))
            yb = torch.tensor([tr[i][1] for i in order[b : b + 32]])
            opt.zero_grad()
            loss_fn(model(to_tensor(batch)), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(vx).argmax(1).numpy()
        bal = float(np.mean([np.mean(pred[vy == c] == c) for c in np.unique(vy)]))
        if bal > best:
            best, best_state = bal, {k2: v.clone() for k2, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    print(f"best val balanced accuracy {100 * best:.0f} %")
    return model


def score(name: str, items: list[SplitClip], preds: list[str | None], cfg: dict[str, Any],
          classes: list[str], out_csv: Path | None = None) -> None:  # fmt: skip
    if out_csv is not None:
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["clip", "clase", "stgcn"])
            for it, p in zip(items, preds, strict=True):
                wr.writerow([it.result.clip, it.result.clase, p or ""])
    labels = np.array([it.result.clase for it in items])
    present = sorted(set(labels))
    hits = np.array([p is not None and is_correct(it.result.clase, p, cfg)
                     for it, p in zip(items, preds, strict=True)], dtype=float)  # fmt: skip
    bal = np.mean([hits[labels == c].mean() for c in present])
    lo, hi, blo, bhi = bootstrap(hits, labels)
    per = ", ".join(f"{c} {100 * hits[labels == c].mean():.0f}" for c in present)
    print(f"| ST-GCN {name} | {100 * hits.mean():.0f} % | {100 * lo:.0f}-{100 * hi:.0f} | "
          f"{100 * bal:.0f} % | {100 * blo:.0f}-{100 * bhi:.0f} |  ({per})")  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    import torch

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hf", type=Path, default=Path("out/eval_hf_ola6"))
    ap.add_argument("--own", type=Path, default=Path("out/propios_clips"))
    args = ap.parse_args(argv)
    mcfg = load_config("maneuver_model")
    classes = sorted(mcfg["label_map"])
    cfg = load_eval_config()
    cfg["out"] = resolve_repo_path(str(args.hf))
    split = {s: load_split_clips(s, cfg, classes) for s in ("train", "val", "test")}
    sk = {s: [skeleton(it) for it in its] for s, its in split.items()}
    tr = [(x, it.label) for x, it in zip(sk["train"], split["train"], strict=True) if x is not None]
    va = [(x, it.label) for x, it in zip(sk["val"], split["val"], strict=True) if x is not None]
    print(f"train {len(tr)} · val {len(va)} with a skeleton")
    model = train_stgcn(tr, va, len(classes))

    def predict(xs: list[FloatArray | None]) -> list[str | None]:
        out: list[str | None] = []
        for x in xs:
            if x is None:
                out.append(None)
                continue
            with torch.no_grad():
                p = int(model(to_tensor([x])).argmax(1))
            out.append(str(mcfg["label_map"][classes[p]]))
        return out

    score(
        "HF test", split["test"], predict(sk["test"]), cfg, classes, cfg["out"] / "stgcn_test.csv"
    )
    own_cfg = {**cfg, "root": resolve_repo_path("data/propios_clips"),
               "out": resolve_repo_path(str(args.own))}  # fmt: skip
    own = load_split_clips("test", own_cfg, classes)
    score(
        "own",
        own,
        predict([skeleton(it) for it in own]),
        cfg,
        classes,
        own_cfg["out"] / "stgcn_test.csv",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

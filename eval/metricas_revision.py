# ruff: noqa: E501, N803, N806  (report tables; T, P: truth and predictions)
"""Metrics and tests asked for by the reviewers, from the per-clip and per-ride results.

    uv run python eval/metricas_revision.py

A. Clip classification (public test and own clips): accuracy, balanced accuracy and macro-F1 over
   the four classes (a prediction outside them counts as "other"), confusion matrices, and for the
   own clips 95 % intervals by a **video-cluster bootstrap** (resamples that miss a class are
   redrawn, so the per-class recall is always defined; the share redrawn is printed).
B. Paired comparisons: on the public test, the accuracy difference with a 95 % paired bootstrap
   interval and a TOST equivalence test with a margin of +/-5 points declared beforehand; on the own
   clips, balanced-accuracy differences with a paired video-cluster bootstrap (interval and
   two-sided p), which respects that clips of one video are not independent.
C. Temporal detection on the own rides: F1 averaged over tIoU 0.1-0.7, per-class F1 and macro-F1
   at tIoU 0.3, and the class agreement on matched segments (SurfRead vs coach) next to the coach's
   blind self-agreement, both with Wilson intervals. No API calls.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deteccion_temporal import FAMILY, load_annotation, match, rule_segments, tiou
from evaluar_modelos import ride_signals_from_dir

from surfread.config import load_config
from surfread.eval_hf import is_correct, load_eval_config

CLASSES = ["360", "cutback-frontside", "roller", "take-off"]
RNG = np.random.default_rng(0)


def key(clip: str) -> str:
    parts = Path(clip).parts
    i = max(i for i, p in enumerate(parts) if p in ("train", "val", "test"))
    return "/".join(parts[i:])


def to_class(pred: str, cfg: dict) -> str:
    if pred in CLASSES:
        return pred
    for c in CLASSES:
        if is_correct(c, pred, cfg):
            return c
    return "other"


def scores(y: list[str], p: list[str]) -> tuple[float, float, float]:
    y, p = np.array(y), np.array(p)
    acc = float((y == p).mean())
    present = [c for c in CLASSES if (y == c).any()]
    rec = [float((p[y == c] == c).mean()) for c in present]
    f1s = []
    for c in present:
        tp = float(((p == c) & (y == c)).sum())
        prec = tp / max(float((p == c).sum()), 1)
        r = tp / max(float((y == c).sum()), 1)
        f1s.append(2 * prec * r / (prec + r) if prec + r else 0.0)
    return acc, float(np.mean(rec)), float(np.mean(f1s))


def read(
    path: Path, cols: dict[str, str], cfg: dict
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    preds: dict[str, dict[str, str]] = {}
    truth: dict[str, str] = {}
    if not path.exists():
        return preds, truth
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            k = key(r["clip"])
            truth[k] = r["clase"]
            for col, name in cols.items():
                preds.setdefault(name, {})[k] = to_class(r[col], cfg)
    return preds, truth


def cluster_boot(clips: list[str], fn, n: int = 2000) -> tuple[np.ndarray, float]:
    """Video-cluster bootstrap of ``fn(clips) -> value(s)``; redraws resamples missing a class."""
    vids = sorted({Path(c).stem.split("__")[0] for c in clips})
    by = {v: [c for c in clips if Path(c).stem.split("__")[0] == v] for v in vids}
    out, redrawn, tries = [], 0, 0
    while len(out) < n and tries < 20 * n:
        tries += 1
        pick = [c for v in RNG.choice(vids, len(vids)) for c in by[v]]
        val = fn(pick)
        if val is None:
            redrawn += 1
            continue
        out.append(val)
    return np.array(out), redrawn / max(tries, 1)


def video_boot(per: dict[str, list[int]], n: int = 4000) -> tuple[float, float]:
    """95 % interval of a pooled share, resampling whole videos (rides of one video together)."""
    vid = {c: c.rsplit("_", 1)[0] if c.endswith(("_a", "_b")) else c for c in per}
    vids = sorted(set(vid.values()))
    by = {v: [x for c in per if vid[c] == v for x in per[c]] for v in vids}
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n):
        xs = [x for v in rng.choice(vids, len(vids)) for x in by[v]]
        vals.append(np.mean(xs))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> int:
    cfg = load_eval_config()
    hf, own = Path("out/eval_hf_ola6"), Path("out/propios_clips")
    models = {"reglas": "rules", "pose": "pose", "video": "video", "fusion": "fusion"}
    public = {"videomae_2nzi": "VideoMAE (public)", "timesformer_2nzi": "TimeSformer (public)"}
    sets = {
        "public test": [(hf / "modelos_test.csv", models), (hf / "publicos_test_tutorial.csv", public),
                        (hf / "stgcn_test.csv", {"stgcn": "ST-GCN"})],
        "own clips": [(own / "modelos_test.csv", models), (own / "publicos_test_tutorial.csv", public),
                      (own / "publicos_test_recorte_lovo.csv", {"videomae_2nzi": "VideoMAE + crop (LOVO)"}),
                      (own / "modelos_lovo.csv", {"pose": "pose (LOVO)", "fusion": "fusion (LOVO)"}),
                      (own / "stgcn_test.csv", {"stgcn": "ST-GCN"})],
    }  # fmt: skip
    allp: dict[str, dict[str, dict[str, str]]] = {}
    allt: dict[str, dict[str, str]] = {}
    for name, srcs in sets.items():
        P: dict[str, dict[str, str]] = {}
        T: dict[str, str] = {}
        for path, cols in srcs:
            p, t = read(path, cols, cfg)
            P.update(p)
            T.update(t)
        allp[name], allt[name] = P, T
        print(f"\n## A. {name} ({len(T)} clips): accuracy / balanced accuracy / macro-F1")
        print(
            "| method | acc | bal. acc | macro-F1 |"
            + (" bal. acc 95% CI (video bootstrap) | macro-F1 CI |" if name == "own clips" else "")
        )
        print("|---|---|---|---|" + ("---|---|" if name == "own clips" else ""))
        clips = sorted(T)
        maj = max(CLASSES, key=lambda c: sum(T[k] == c for k in clips))
        print(
            f"| always {maj} | "
            + " | ".join(
                f"{100 * v:.0f}" for v in scores([T[k] for k in clips], [maj] * len(clips))
            )
            + " |"
        )
        for m, pr in P.items():
            ks = [k for k in clips if k in pr]
            a, b, f = scores([T[k] for k in ks], [pr[k] for k in ks])
            row = f"| {m} | {100 * a:.0f} | {100 * b:.0f} | {100 * f:.0f} |"
            if name == "own clips":

                def fn(pick, pr=pr, T=T, ks=ks):
                    ys = [T[k] for k in pick if k in pr]
                    if len({*ys}) < len({T[k] for k in ks}):
                        return None
                    s = scores(ys, [pr[k] for k in pick if k in pr])
                    return (s[1], s[2])

                bs, red = cluster_boot(ks, fn)
                lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
                row += f" {100 * lo[0]:.0f}-{100 * hi[0]:.0f} | {100 * lo[1]:.0f}-{100 * hi[1]:.0f} (redrawn {100 * red:.0f} %) |"
            print(row)
        for m in ("rules", "pose", "VideoMAE (public)"):
            if m not in P:
                continue
            ks = [k for k in clips if k in P[m]]
            cm = {
                (a, b): sum(1 for k in ks if T[k] == a and P[m][k] == b)
                for a in CLASSES
                for b in [*CLASSES, "other"]
            }
            print(f"confusion {m} (rows true, cols predicted {[*CLASSES, 'other']}):")
            for a in CLASSES:
                if any(cm[a, b] for b in [*CLASSES, "other"]):
                    print(f"  {a:18s} " + " ".join(f"{cm[a, b]:3d}" for b in [*CLASSES, "other"]))

    print("\n## B. Paired comparisons")
    T, P = allt["public test"], allp["public test"]
    print(
        "Public test: accuracy difference A - B, 95 % paired bootstrap CI, TOST with margin +/-5 points"
    )
    for a, b in (
        ("pose", "VideoMAE (public)"),
        ("fusion", "VideoMAE (public)"),
        ("pose", "TimeSformer (public)"),
        ("fusion", "pose"),
    ):
        ks = [k for k in sorted(T) if k in P[a] and k in P[b]]
        ha = np.array([P[a][k] == T[k] for k in ks], float)
        hb = np.array([P[b][k] == T[k] for k in ks], float)
        d = ha - hb
        bs = np.array([d[RNG.integers(0, len(d), len(d))].mean() for _ in range(4000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        lo90, hi90 = np.percentile(bs, [5, 95])
        eq = "equivalent" if lo90 > -0.05 and hi90 < 0.05 else "not shown equivalent"
        print(
            f"  {a} - {b}: {100 * d.mean():+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}]; 90 % CI [{100 * lo90:+.1f}, {100 * hi90:+.1f}] -> TOST(5): {eq}"
        )
    T, P = allt["own clips"], allp["own clips"]
    print("Own clips: balanced-accuracy difference A - B, paired video-cluster bootstrap")
    for a, b in (
        ("VideoMAE + crop (LOVO)", "VideoMAE (public)"),
        ("pose", "rules"),
        ("fusion (LOVO)", "fusion"),
        ("pose", "ST-GCN"),
    ):
        ks = [k for k in sorted(T) if k in P[a] and k in P[b]]

        def fn(pick, a=a, b=b, ks=ks, T=T, P=P):
            ys = [T[k] for k in pick]
            if len(set(ys)) < len({T[k] for k in ks}):
                return None
            return scores(ys, [P[a][k] for k in pick])[1] - scores(ys, [P[b][k] for k in pick])[1]

        bs, _ = cluster_boot(ks, fn)
        obs = (
            scores([T[k] for k in ks], [P[a][k] for k in ks])[1]
            - scores([T[k] for k in ks], [P[b][k] for k in ks])[1]
        )
        lo, hi = np.percentile(bs, [2.5, 97.5])
        p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
        print(f"  {a} - {b}: {100 * obs:+.0f} pts [{100 * lo:+.0f}, {100 * hi:+.0f}], p = {p:.2f}")
        print(
            f"     (bootstrap: {100 * (bs < 0).mean():.1f} % below 0, {100 * (bs == 0).mean():.1f} % exactly 0, n = {len(bs)})"
        )
        # Paired permutation test by video: under H0 the two methods are exchangeable, so swap
        # A and B for all clips of a randomly chosen set of videos (sign flip per cluster).
        vids = sorted({Path(k).stem.split("__")[0] for k in ks})
        ys = [T[k] for k in ks]
        exact = 2 ** len(vids) <= 1 << 16
        flips = (
            [[(m >> i) & 1 for i in range(len(vids))] for m in range(2 ** len(vids))]
            if exact
            else RNG.integers(0, 2, (20000, len(vids))).tolist()
        )
        ds = []
        for f in flips:
            sw = {v for v, b_ in zip(vids, f, strict=True) if b_}
            pa = [P[b][k] if Path(k).stem.split("__")[0] in sw else P[a][k] for k in ks]
            pb = [P[a][k] if Path(k).stem.split("__")[0] in sw else P[b][k] for k in ks]
            ds.append(scores(ys, pa)[1] - scores(ys, pb)[1])
        p_perm = float(np.mean(np.abs(ds) >= abs(obs) - 1e-12))
        print(
            f"     paired permutation by video ({len(vids)} videos, {'exact' if exact else '20000 draws'}): p = {p_perm:.3f}"
        )

    print("\n## C. Temporal detection on own rides")
    ann = load_annotation(Path("data/labels/anotacion_propios_Axier.csv"))
    rcfg = load_config("rules")
    segs = {}
    for c in sorted(ann):
        sig = ride_signals_from_dir(Path("out/propios") / c)
        if sig is not None:
            segs[c] = rule_segments(sig, rcfg)

    def f1(lv: str, tau: float) -> float:
        t = sum((np.array(match(ann[c], segs[c], tau, lv)) for c in segs), np.zeros(3))
        return 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1)

    taus = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    for lv in ("segment", "family", "exact"):
        print(
            f"  {lv}: F1 averaged over tIoU 0.1-0.7 = {100 * np.mean([f1(lv, t) for t in taus]):.0f} % "
            + "("
            + ", ".join(f"{t}: {100 * f1(lv, t):.0f}" for t in taus)
            + ")"
        )
    fam = lambda x: FAMILY.get(x.replace("closeout_", ""), x.replace("closeout_", ""))  # noqa: E731
    per = {}
    for c in segs:
        for g in ann[c]:
            per.setdefault(fam(g[0]), [0, 0, 0])
        for s in segs[c]:
            per.setdefault(fam(s[0]), [0, 0, 0])
    for cls in per:
        t = np.zeros(3)
        for c in segs:
            gs = [g for g in ann[c] if fam(g[0]) == cls]
            ps = [s for s in segs[c] if fam(s[0]) == cls]
            t += np.array(match(gs, ps, 0.3, "segment"))
        per[cls] = t
    f1c = {k: 2 * v[0] / max(2 * v[0] + v[1] + v[2], 1) for k, v in per.items() if v[0] + v[2] > 0}
    print(
        "  per-class F1 at tIoU 0.3 (coach classes): "
        + ", ".join(
            f"{k} {100 * v:.0f}"
            for k, v in sorted(f1c.items(), key=lambda kv: -per[kv[0]][0] - per[kv[0]][2])
        )
    )
    print(f"  macro-F1 over coach classes: {100 * np.mean(list(f1c.values())):.0f} %")
    k = n = 0
    per_sr: dict[str, list[int]] = {}
    for c in segs:
        gts, prs = ann[c], segs[c]
        cand = sorted(
            ((tiou(g, p), i, j) for i, g in enumerate(gts) for j, p in enumerate(prs)), reverse=True
        )
        ug, up = set(), set()
        for v, i, j in cand:
            if v < 0.3:
                break
            if i in ug or j in up:
                continue
            ug.add(i)
            up.add(j)
            n += 1
            k += fam(gts[i][0]) == fam(prs[j][0])
            per_sr.setdefault(c, []).append(int(fam(gts[i][0]) == fam(prs[j][0])))
    lo, hi = wilson(k, n)
    vlo, vhi = video_boot(per_sr)
    print(
        f"  SurfRead class agreement on matched segments: {k}/{n} = {100 * k / n:.0f} % [Wilson {100 * lo:.0f}-{100 * hi:.0f}; video bootstrap {100 * vlo:.0f}-{100 * vhi:.0f}]"
    )
    rev = json.loads(Path("data/labels/revision_segmentos_Axier.json").read_text(encoding="utf-8"))
    ctrl = [f for f in rev["fragmentos"] if f["fuente"] == "entrenador" and f["respuesta"] == "sí"]
    kc = sum(fam(f["maniobra"]) == fam(f["etiqueta"]) for f in ctrl)
    per_c: dict[str, list[int]] = {}
    for f in ctrl:
        per_c.setdefault(f["clip"], []).append(int(fam(f["maniobra"]) == fam(f["etiqueta"])))
    lo, hi = wilson(kc, len(ctrl))
    vlo, vhi = video_boot(per_c)
    print(
        f"  coach blind self-agreement (class): {kc}/{len(ctrl)} = {100 * kc / len(ctrl):.0f} % [Wilson {100 * lo:.0f}-{100 * hi:.0f}; video bootstrap {100 * vlo:.0f}-{100 * vhi:.0f}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

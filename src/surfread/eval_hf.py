"""R1 evaluation on the Hugging Face surf-manoeuvre clips (internal use only, see CLAUDE.md).

Each clip of ``<root>/<split>/<class>/*.mp4`` is analysed in clip mode (the whole clip is one
manoeuvre, M1→M4). The predicted label is compared with the dataset class through
``config/eval_hf.yaml``:

- strict: prediction == the canonical label of the class (``label_map``);
- broad: prediction in the class's ``accept`` list (e.g. a roller labelled ``top_turn``).

Outputs in ``out/eval_hf/``: ``resultados.csv``, ``confusion.csv`` / ``confusion.png``,
``resumen.md`` (accuracy and pose coverage per class) and ``revisar.html``: one frame per
clip in disagreement, with buttons to mark whether the dataset label is right; the page
downloads ``correcciones.csv`` (to be saved in ``data/external/hf_surf_maneuvers/``).
Nothing here may be published: the clips are third-party footage.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from surfread.config import load_config, resolve_repo_path
from surfread.maneuvers import run_maneuvers
from surfread.pose import PoseBackend, run_pose
from surfread.track import TrackerBackend, run_tracking
from surfread.video import VideoInfo, iter_frames, probe
from surfread.wave import run_wave

NO_TRACK = "sin_surfista"


@dataclass
class ClipResult:
    """What the pipeline said about one clip."""

    split: str
    clase: str  # dataset class (folder name)
    clip: str  # path relative to the dataset root
    pred: str  # SurfRead clip label (or NO_TRACK)
    candidates: list[str] = field(default_factory=list)
    found: list[str] = field(default_factory=list)  # every label the rules found in the clip
    reasons: list[str] = field(default_factory=list)
    pose_cov: float = 0.0  # share of track frames with a valid pose
    track_cov: float = 0.0  # share of the clip's frames with the surfer tracked
    frame: str = ""  # review image, relative to the eval output dir
    seconds: float = 0.0  # processing time


def list_clips(root: Path, splits: list[str]) -> list[tuple[str, str, Path]]:
    """``(split, class, path)`` of every .mp4 under ``root/<split>/<class>/``, sorted."""
    out: list[tuple[str, str, Path]] = []
    for split in splits:
        base = root / split
        if not base.is_dir():
            continue
        for cls in sorted(p for p in base.iterdir() if p.is_dir()):
            out += [(split, cls.name, f) for f in sorted(cls.glob("*.mp4"))]
    return out


def clip_id(split: str, clase: str, path: Path) -> str:
    """Filesystem-safe id of a clip (its output folder name)."""
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in path.stem)
    return f"{split}__{clase}__{safe}"


def is_correct(clase: str, pred: str, cfg: dict[str, Any], strict: bool = False) -> bool:
    """Whether ``pred`` counts as a hit for the dataset class."""
    if strict:
        return bool(pred == cfg["label_map"].get(clase))
    return pred in (cfg["accept"].get(clase) or [])


def is_doubt_hit(r: ClipResult, cfg: dict[str, Any]) -> bool:
    """An ambiguous prediction (``turn`` with candidates) one of whose candidates is right."""
    return any(is_correct(r.clase, c, cfg) for c in r.candidates)


def _review_frame(info: VideoInfo, frame_idx: int, box: tuple[float, float, float, float] | None,
                  path: Path, width: int) -> None:  # fmt: skip
    """Save frame ``frame_idx`` (whole picture, surfer box in yellow) as a small JPEG."""
    for idx, frame in enumerate(iter_frames(info.path)):
        if idx < frame_idx:
            continue
        img = frame.copy()
        if box is not None:
            x0, y0, x1, y1 = (round(v) for v in box)
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 2)
        h = round(img.shape[0] * width / img.shape[1])
        cv2.imwrite(str(path), cv2.resize(img, (width, h)), [cv2.IMWRITE_JPEG_QUALITY, 80])
        return


def analyze_clip(
    split: str,
    clase: str,
    path: Path,
    root: Path,
    out_dir: Path,
    backend: TrackerBackend,
    pose_backend: PoseBackend | None,
    cfgs: dict[str, dict[str, Any]],
    frame_width: int,
    wave_sam: bool = False,
) -> ClipResult:
    """Clip-mode M1→M4 on one clip; writes ``<out_dir>/result.json`` and a review frame.

    ``wave_sam``: wave masks with SAM 2 (R5) instead of colour only."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    info = probe(path)
    res = ClipResult(split, clase, path.relative_to(root).as_posix(), NO_TRACK)
    tracking = run_tracking(info, out_dir, cfgs["tracking"], backend)
    main = tracking.main
    frame_idx, box = info.frame_count // 2, None
    if main is not None:
        res.track_cov = len(main.frames) / max(1, info.frame_count)
        pose = (
            run_pose(info, out_dir, cfgs["pose"], main, pose_backend)
            if pose_backend is not None
            else None
        )
        if pose is not None:
            res.pose_cov = float(np.mean(pose.valid)) if len(pose.valid) else 0.0
        stance = pose.stance.label if pose is not None else None
        sam = None
        if wave_sam:
            from surfread.wave_sam import make_wave_sam

            sam = make_wave_sam(cfgs["wave"], "on")
        wave = run_wave(info, out_dir, cfgs["wave"], main, stance, sam)
        man = run_maneuvers(
            info, out_dir, cfgs["rules"], cfgs["vlm"], main, wave, pose, None, None, clip=True
        )
        item = man.items[0]
        res.pred = item.rule.label
        res.candidates = list(item.rule.candidates)
        res.reasons = list(item.rule.reasons)
        res.found = _found_labels(res.reasons)
        frame_idx = item.rule.peak
        k = int(np.clip(frame_idx - main.start, 0, len(main.frames) - 1))
        (cx, cy), (w, h) = main.center[k], main.size[k]
        box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    img = out_dir / "review.jpg"
    _review_frame(info, frame_idx, box, img, frame_width)
    res.frame = img.relative_to(out_dir.parent.parent).as_posix()
    res.seconds = round(time.perf_counter() - t0, 2)
    (out_dir / "result.json").write_text(
        json.dumps(asdict(res), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return res


def _found_labels(reasons: list[str]) -> list[str]:
    """Labels the rules found, from the clip-mode reason ``[... a, b ...]``."""
    for r in reasons:
        if r.startswith("clip mode") and "[" in r:
            inner = r[r.index("[") + 1 : r.rindex("]")]
            return [x.strip() for x in inner.split(",") if x.strip()]
    return []


def load_result(path: Path) -> ClipResult:
    """A cached ``result.json``."""
    return ClipResult(**json.loads(path.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- metrics


def confusion(results: list[ClipResult]) -> tuple[list[str], list[str], dict[tuple[str, str], int]]:
    """Rows (dataset classes), columns (predicted labels, by frequency) and counts."""
    rows = sorted({r.clase for r in results})
    freq: dict[str, int] = {}
    for r in results:
        freq[r.pred] = freq.get(r.pred, 0) + 1
    cols = sorted(freq, key=lambda c: (-freq[c], c))
    counts: dict[tuple[str, str], int] = {}
    for r in results:
        counts[(r.clase, r.pred)] = counts.get((r.clase, r.pred), 0) + 1
    return rows, cols, counts


def per_class(results: list[ClipResult], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Accuracy (strict / broad / broad + doubts) and coverage per class, plus a total row."""
    out: list[dict[str, Any]] = []
    groups = [*sorted({r.clase for r in results}), "TOTAL"]
    for cls in groups:
        rs = [r for r in results if cls in ("TOTAL", r.clase)]
        n = len(rs)
        if n == 0:
            continue
        strict = sum(is_correct(r.clase, r.pred, cfg, strict=True) for r in rs)
        broad = sum(is_correct(r.clase, r.pred, cfg) for r in rs)
        doubt = sum((not is_correct(r.clase, r.pred, cfg)) and is_doubt_hit(r, cfg) for r in rs)
        tracked = [r for r in rs if r.pred != NO_TRACK]
        out.append({
            "clase": cls,
            "n": n,
            "acierto_estricto": strict / n,
            "acierto_amplio": broad / n,
            "acierto_amplio_con_dudas": (broad + doubt) / n,
            "sin_surfista": (n - len(tracked)) / n,
            "cobertura_pose": float(np.mean([r.pose_cov for r in tracked])) if tracked else 0.0,
            "cobertura_track": float(np.mean([r.track_cov for r in tracked])) if tracked else 0.0,
        })  # fmt: skip
    return out


# --------------------------------------------------------------------------- outputs


def write_results_csv(path: Path, results: list[ClipResult], cfg: dict[str, Any]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["split", "clase", "clip", "pred", "acierto_estricto", "acierto_amplio", "candidatas",
             "encontradas", "cobertura_pose", "cobertura_track", "segundos"]
        )  # fmt: skip
        for r in results:
            w.writerow(
                [r.split, r.clase, r.clip, r.pred,
                 int(is_correct(r.clase, r.pred, cfg, strict=True)),
                 int(is_correct(r.clase, r.pred, cfg)), "|".join(r.candidates), "|".join(r.found),
                 f"{r.pose_cov:.3f}", f"{r.track_cov:.3f}", r.seconds]
            )  # fmt: skip


def write_confusion(out: Path, results: list[ClipResult], cfg: dict[str, Any]) -> list[Path]:
    """``confusion.csv`` and ``confusion.png`` (rows normalised; cells show counts)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    rows, cols, counts = confusion(results)
    csv_path = out / "confusion.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clase \\ pred", *cols])
        for r in rows:
            w.writerow([r, *(counts.get((r, c), 0) for c in cols)])
    m = np.array([[counts.get((r, c), 0) for c in cols] for r in rows], dtype=float)
    norm = m / np.maximum(1.0, m.sum(axis=1, keepdims=True))
    fig, ax = plt.subplots(figsize=(1.0 + 0.85 * len(cols), 1.4 + 0.7 * len(rows)))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            v = int(m[i, j])
            if v == 0:
                continue
            hit = is_correct(r, c, cfg)
            ax.text(j, i, str(v), ha="center", va="center", fontsize=10,
                    color="white" if norm[i, j] > 0.5 else "black",
                    fontweight="bold" if hit else "normal")  # fmt: skip
            if hit:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#2ca02c", lw=2))
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right")
    ax.set_yticks(range(len(rows)), [f"{r} ({int(m[i].sum())})" for i, r in enumerate(rows)])
    ax.set_xlabel("SurfRead (modo clip, reglas)")
    ax.set_ylabel("clase del dataset")
    ax.set_title("Matriz de confusión · verde = cuenta como acierto")
    fig.tight_layout()
    png = out / "confusion.png"
    fig.savefig(png, dpi=120)
    plt.close(fig)
    return [csv_path, png]


def _pct(x: float) -> str:
    return f"{100 * x:.0f} %" if math.isfinite(x) else "-"


def write_summary(path: Path, results: list[ClipResult], cfg: dict[str, Any]) -> None:
    rows = per_class(results, cfg)
    lines = [
        "# Evaluación R1 en el dataset de Hugging Face (SOLO USO INTERNO)",
        "",
        f"Clips: {len(results)} · splits: {', '.join(sorted({r.split for r in results}))} · "
        "modo clip, solo reglas (sin VLM).",
        "",
        "| clase | n | estricto | amplio | amplio + dudas | sin surfista | pose | track |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['clase']} | {r['n']} | {_pct(r['acierto_estricto'])} | "
            f"{_pct(r['acierto_amplio'])} | {_pct(r['acierto_amplio_con_dudas'])} | "
            f"{_pct(r['sin_surfista'])} | {_pct(r['cobertura_pose'])} | "
            f"{_pct(r['cobertura_track'])} |"
        )
    lines += [
        "",
        "- estricto: la etiqueta canónica (`label_map` de config/eval_hf.yaml).",
        "- amplio: cualquiera de `accept` (p. ej. roller → re_entry/top_turn/snap).",
        "- dudas: `turn` con candidatas, una de ellas correcta (iría a la cola de revisión).",
        "- pose: fotogramas del track con pose válida · track: fotogramas del clip con surfista.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_corrections(path: Path) -> dict[str, dict[str, str]]:
    """``correcciones.csv`` (clip → row), empty if it does not exist."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        return {row["clip"]: row for row in csv.DictReader(fh)}


def write_review_html(
    path: Path,
    results: list[ClipResult],
    cfg: dict[str, Any],
    root: Path,
    corrections: dict[str, dict[str, str]],
) -> int:
    """``revisar.html``: one card per clip in disagreement. Returns the number of cards."""
    from surfread.report import _env

    bad = [r for r in results if not is_correct(r.clase, r.pred, cfg)]
    bad = bad[: int(cfg["review"]["max_clips"])]
    classes = sorted(cfg["label_map"])
    rel_root = Path(os.path.relpath(root, path.parent)).as_posix()
    cards = [
        {
            "clip": r.clip,
            "clase": r.clase,
            "pred": r.pred,
            "candidates": r.candidates,
            "found": r.found,
            "reasons": r.reasons[:4],
            "frame": r.frame,
            "src": f"{rel_root}/{r.clip}",
            "pose": _pct(r.pose_cov),
            "track": _pct(r.track_cov),
            "options": [c for c in [*classes, "no_es_maniobra", "otra"] if c != r.clase],
        }
        for r in bad
    ]
    initial = {
        k: {
            "veredicto": v.get("veredicto", ""),
            "clase_correcta": v.get("clase_correcta", ""),
            "clase_dataset": v.get("clase_dataset", ""),
            "pred": v.get("pred_surfread", ""),
        }
        for k, v in corrections.items()
    }
    page = (
        _env()
        .get_template("revisar.html.j2")
        .render(cards=cards, total=len(results), initial=initial, target=str(cfg["corrections"]))
    )
    path.write_text(page, encoding="utf-8")
    return len(bad)


def load_eval_config() -> dict[str, Any]:
    """``config/eval_hf.yaml`` with ``root``/``out``/``corrections`` resolved."""
    cfg = load_config("eval_hf")
    for k in ("root", "out", "corrections"):
        cfg[k] = resolve_repo_path(str(cfg[k]))
    return cfg


@dataclass
class SplitClip:
    """One cached clip of a split, ready for R4 training (corrections applied)."""

    video: Path
    out_dir: Path
    result: ClipResult
    label: int  # index in the class list


def load_split_clips(split: str, cfg: dict[str, Any], classes: list[str]) -> list[SplitClip]:
    """Cached clips of one split; corrections from revisar.html replace the dataset class
    (clips corrected to something outside ``classes`` are left out). Uncached clips are
    skipped and counted on stderr."""
    import sys
    from dataclasses import replace

    corr = load_corrections(cfg["corrections"])
    items: list[SplitClip] = []
    missing = 0
    for s, clase, path in list_clips(cfg["root"], [split]):
        cdir = cfg["out"] / "clips" / clip_id(s, clase, path)
        if not (cdir / "result.json").exists():
            missing += 1
            continue
        r = load_result(cdir / "result.json")
        fix = corr.get(r.clip)
        if fix and fix.get("veredicto") == "etiqueta_mal":
            if fix.get("clase_correcta") not in classes:
                continue
            r = replace(r, clase=fix["clase_correcta"])
        items.append(SplitClip(path, cdir, r, classes.index(r.clase)))
    if missing:
        print(f"{split}: {missing} clips not cached yet", file=sys.stderr)
    return items

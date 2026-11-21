"""R7: camera view of the surfer per frame and per phase (frente / lado / espaldas).

Per frame, from the 2-D pose:

- **width** = mean of the shoulder and hip widths, in torso lengths: a body seen
  side-on is narrow (``side_max``), one seen from the front or the back is wide
  (``front_min``); in between (three-quarter view) the view is left undecided;
- **face** = mean confidence of nose and eyes: high (``front_face``) = facing the
  camera; low (``back_face``) **and** the shoulders mirrored (the surfer's left shoulder
  on the image left, as seen from behind) = seen from behind. A low face alone is often
  just motion blur.

Per phase: the view held by at least ``min_share`` of the frames with a decided view
(and at least ``min_frames`` of them), else ``desconocida``. ``config/coach.yaml``
``vista.medible`` says from which views each trait group can be measured in 2-D; the
others become ``no_evaluable`` ("ángulo de cámara") instead of being measured wrong.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surfread.pose import KP, PoseResult

FRENTE, LADO, ESPALDAS, DESCONOCIDA = "frente", "lado", "espaldas", "desconocida"


def frame_views(pose: PoseResult, cfg: dict[str, Any]) -> npt.NDArray[np.str_]:
    """View of every frame: frente | lado | espaldas | "" (undecided)."""
    c = cfg["vista"]
    k, conf = pose.keypoints, pose.conf

    def pt(name: str) -> npt.NDArray[np.float64]:
        return np.asarray(k[:, KP[name]], dtype=np.float64)

    sh = np.linalg.norm(pt("l_shoulder") - pt("r_shoulder"), axis=1)
    hp = np.linalg.norm(pt("l_hip") - pt("r_hip"), axis=1)
    mid_sh = (pt("l_shoulder") + pt("r_shoulder")) / 2
    mid_hp = (pt("l_hip") + pt("r_hip")) / 2
    torso = np.linalg.norm(mid_sh - mid_hp, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        width = (sh + hp) / 2 / torso
    face = np.mean(conf[:, [KP["nose"], KP["l_eye"], KP["r_eye"]]], axis=1)
    out = np.full(len(width), "", dtype="<U11")
    ok = np.isfinite(width) & pose.valid
    out[ok & (width <= float(c["side_max"]))] = LADO
    wide = ok & (width >= float(c["front_min"]))
    out[wide & (face >= float(c["front_face"]))] = FRENTE
    mirrored = pt("l_shoulder")[:, 0] < pt("r_shoulder")[:, 0]
    out[wide & (face <= float(c["back_face"])) & mirrored] = ESPALDAS
    if pose.lr_checked:
        # Left/right verified with the owner's stance (--stance): the shoulder order alone
        # tells front from back. The model's face confidence stays high from behind too.
        out[wide & mirrored] = ESPALDAS
        out[wide & ~mirrored] = FRENTE
    return out


def phase_view(views: npt.NDArray[np.str_], sl: slice, cfg: dict[str, Any]) -> str:
    """The view held through the frames of ``sl`` (or ``desconocida``)."""
    c = cfg["vista"]
    v = views[sl]
    known = v[v != ""]
    if known.size < int(c["min_frames"]):
        return DESCONOCIDA
    labels, counts = np.unique(known, return_counts=True)
    best = int(np.argmax(counts))
    if counts[best] / known.size < float(c["min_share"]):
        return DESCONOCIDA
    return str(labels[best])


def measurable(group: str, view: str, cfg: dict[str, Any]) -> bool:
    """Whether ``group`` can be judged from ``view`` (unknown views and groups not in the
    table always can)."""
    table: dict[str, list[str]] = dict(cfg["vista"].get("medible") or {})
    if view == DESCONOCIDA or group not in table:
        return True
    return view in table[group]

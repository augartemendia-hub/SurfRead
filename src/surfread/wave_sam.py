"""R5: wave face and whitewater with SAM 2, prompted from the M3 colour heuristic.

The colour heuristic of :mod:`surfread.wave` finds the *confident* part of the face
(saturated green/teal) and of the foam (bright, unsaturated). SAM 2 grows those into
whole regions and follows them through the ride, which fixes what colour alone gets
wrong: grey or shaded faces, foam in shadow, holes.

- **Prompts**: per object (1 = face, 2 = foam), ``points`` positive points at the
  distance-transform peaks of its heuristic mask, ``neg_points`` negative points at the
  peaks of the other one, plus a negative point on the surfer.
- **Checks** (per object, every processed frame): enough area, it still covers most of
  the heuristic mask (``min_cover``), it does not swallow the other heuristic mask
  (``max_conflict``) and, for the face, not the open sea behind the lip (``max_behind``;
  that sea also gets ``behind_points`` negative points), which would put the lip at the
  top of the image. Failing ``lost_frames`` processed frames in a row → re-prompt that
  object from the heuristic. Until it passes again the heuristic mask is used.
- ``stride``: SAM runs on one frame in N; frames in between reuse the last SAM masks.
- ``chunk_frames``: the session restarts (re-prompted) to bound memory on long rides.

Everything runs at ``sam_width_px``; masks are returned at the wave work size.
Thresholds in ``config/wave.yaml`` (``sam``).
"""

from __future__ import annotations

from typing import Any, Protocol

import cv2
import numpy as np
import numpy.typing as npt

from surfread.sam import Prompt

BoolArray = npt.NDArray[np.bool_]
Frame = npt.NDArray[np.uint8]

FACE, FOAM = 1, 2
NAMES = {FACE: "face", FOAM: "foam"}


class MultiSegmenter(Protocol):
    """A streaming video segmenter of several objects (:class:`surfread.sam.Sam2Video`)."""

    def reset(self) -> None: ...

    def step(
        self,
        rgb: Frame,
        prompts: dict[int, Prompt] | None = None,
        masks: dict[int, BoolArray] | None = None,
    ) -> dict[int, BoolArray]: ...


def peaks(mask: BoolArray, n: int, min_dist_frac: float = 0.15) -> list[tuple[float, float]]:
    """Up to ``n`` points deep inside ``mask`` (distance-transform maxima, kept apart by
    ``min_dist_frac`` of the image size)."""
    if n <= 0 or not mask.any():
        return []
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    r = max(1, int(max(mask.shape) * min_dist_frac))
    out: list[tuple[float, float]] = []
    for _ in range(n):
        y, x = np.unravel_index(int(np.argmax(d)), d.shape)
        if d[y, x] < 2:
            break
        out.append((float(x), float(y)))
        cv2.circle(d, (int(x), int(y)), r, 0, -1)
    return out


def behind_lip(face: BoolArray, foam: BoolArray, margin_px: int) -> BoolArray:
    """Open sea behind the wave: above the colour face's top edge (more than
    ``margin_px``) in the columns where that edge is known, minus the foam."""
    has = np.asarray(face.any(axis=0), dtype=bool)
    top = np.asarray(np.argmax(face, axis=0), dtype=np.int64)
    rows = np.arange(face.shape[0])[:, None]
    out = has[None, :] & (rows < (top - margin_px)[None, :])
    return np.asarray(out & ~foam)


def _resize(mask: BoolArray, w: int, h: int) -> BoolArray:
    return np.asarray(
        cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    )


class SamWave:
    """Per-frame face / foam masks from SAM 2, falling back to the heuristic ones."""

    def __init__(self, seg: MultiSegmenter, cfg: dict[str, Any]) -> None:
        self.seg, self.c = seg, cfg["sam"]
        self.started = False
        self.processed = 0
        self.in_chunk = 0
        self.lost = {FACE: 0, FOAM: 0}
        self.held: dict[int, BoolArray] = {}  # last good SAM masks, work size
        self.used = {FACE: 0, FOAM: 0}  # frames where the SAM mask was used
        self.frames = 0
        self.reprompts = 0

    def _prompts(
        self,
        heur: dict[int, BoolArray],
        objs: list[int],
        scale: float,
        surfer: tuple[float, float] | None,
    ) -> dict[int, Prompt]:
        """Prompts (SAM pixels) for ``objs`` from the work-size heuristic masks."""
        min_px = float(self.c["min_area_frac"]) * heur[FACE].size
        out: dict[int, Prompt] = {}
        for o in objs:
            other = FOAM if o == FACE else FACE
            if heur[o].sum() < min_px:
                continue
            pos = peaks(heur[o], int(self.c["points"]))
            neg = peaks(heur[other], int(self.c["neg_points"]))
            if o == FACE:  # keep the sea behind the lip out of the face
                neg += peaks(self._behind(heur), int(self.c["behind_points"]))
            if surfer is not None:
                neg.append(surfer)
            out[o] = Prompt([(x * scale, y * scale) for x, y in pos],
                            [(x * scale, y * scale) for x, y in neg])  # fmt: skip
        return out

    def _good(self, o: int, m: BoolArray, heur: dict[int, BoolArray]) -> bool:
        area = float(m.mean())
        if area < float(self.c["min_area_frac"]):
            return False
        h = heur[o]
        if h.sum() > 0 and float((m & h).sum()) / float(h.sum()) < float(self.c["min_cover"]):
            return False
        other = heur[FOAM if o == FACE else FACE]
        if float((m & other).sum()) / float(m.sum()) > float(self.c["max_conflict"]):
            return False
        if o == FACE:
            behind = float((m & self._behind(heur)).sum()) / float(m.sum())
            return behind <= float(self.c["max_behind"])
        return True

    def _behind(self, heur: dict[int, BoolArray]) -> BoolArray:
        return behind_lip(heur[FACE], heur[FOAM], int(self.c["behind_margin_px"]))

    def segment(
        self,
        frame: Frame,
        face: BoolArray,
        foam: BoolArray,
        k: int,
        surfer: tuple[float, float] | None = None,
    ) -> tuple[BoolArray, BoolArray]:
        """(face, foam) at work size for ride frame ``k`` (heuristic ``face`` / ``foam``
        given at work size; ``surfer`` centre in work pixels)."""
        self.frames += 1
        heur = {FACE: face, FOAM: foam}
        if k % max(1, int(self.c["stride"])) == 0:
            self._run(frame, heur, surfer)
        out = {o: self.held[o] if o in self.held else heur[o] for o in (FACE, FOAM)}
        for o in (FACE, FOAM):
            self.used[o] += o in self.held
        f, w = out[FACE], out[FOAM]
        return np.asarray(f & ~w), w  # foam wins where both claim a pixel

    def _run(
        self, frame: Frame, heur: dict[int, BoolArray], surfer: tuple[float, float] | None
    ) -> None:
        wh, ww = heur[FACE].shape
        sw = int(self.c["sam_width_px"])
        sh = max(1, round(frame.shape[0] * sw / frame.shape[1]))
        rgb = np.asarray(
            cv2.cvtColor(cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2RGB), np.uint8)  # fmt: skip
        scale = sw / ww
        need: list[int] = []
        if not self.started or self.in_chunk >= int(self.c["chunk_frames"]):
            self.seg.reset()
            self.started, self.in_chunk = False, 0
            self.held.clear()
            need = [FACE, FOAM]
        else:
            need = [o for o in (FACE, FOAM) if self.lost[o] >= int(self.c["lost_frames"])]
        prompts = self._prompts(heur, need, scale, surfer) if need else {}
        if not self.started and not prompts:
            return
        if self.started and prompts:
            self.reprompts += len(prompts)
        for o in prompts:
            self.lost[o] = 0
        out = self.seg.step(rgb, prompts or None)
        self.started = True
        self.in_chunk += 1
        self.processed += 1
        for o in (FACE, FOAM):
            m = out.get(o)
            small = _resize(m, ww, wh) if m is not None else None
            if small is not None and self._good(o, small, heur):
                self.held[o] = small
                self.lost[o] = 0
            else:
                self.held.pop(o, None)
                self.lost[o] += 1

    def share_used(self) -> dict[str, float]:
        """Share of ride frames where SAM's mask (not the heuristic's) was used."""
        return {NAMES[o]: self.used[o] / max(1, self.frames) for o in (FACE, FOAM)}


def make_wave_sam(cfg: dict[str, Any], choice: str | None = None) -> SamWave | None:
    """SAM for the wave when ``sam.enabled`` (``choice`` on/off overrides). The default
    degrades to None (heuristic only) without the ``video`` extra; ``on`` raises."""
    on = bool(cfg.get("sam", {}).get("enabled", False)) if choice is None else choice == "on"
    if not on:
        return None
    try:
        from surfread.sam import Sam2Video

        return SamWave(Sam2Video(), cfg)
    except (RuntimeError, OSError):
        if choice == "on":
            raise
        return None

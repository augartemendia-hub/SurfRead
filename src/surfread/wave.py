"""M3: wave reference (whitewater, lip, horizon), camera motion and wave direction.

Everything is deliberately simple and explainable:

- **Whitewater**: bright, unsaturated pixels (foam and spray), cleaned with morphology.
- **Wave face**: the largest green/teal saturated blob. The **lip line** is the top
  edge of that blob, fitted with a robust low-order polynomial across the columns.
- **Horizon** (optional): the first row below a band of texture-free sky. Telephoto
  surf footage often shows no sky, in which case the horizon is ``None``.
- **Camera motion**: corners tracked with Lucas-Kanade between consecutive frames,
  a RANSAC similarity transform (pan + zoom + roll) per frame, accumulated into a
  transform from each frame to the ride's first frame. Features come from the open
  ocean behind the lip (the most "static" part of a seascape); the surfer and the
  whitewater are masked out.
- **Surfer relative to the wave**: stabilised trajectory, distance below the lip
  (in box heights, 0 = at the lip, negative = above it) and how much foam surrounds
  the surfer.
- **Wave direction**: net stabilised travel (image-left = right-hander for a camera
  on the shore), falling back to which side the foam is on. With the stance from M2
  this gives frontside/backside.

All thresholds live in ``config/wave.yaml``.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import numpy.typing as npt

from surfread.track import MainTrack, gaussian_smooth, montage
from surfread.video import Frame, VideoInfo, iter_frames, open_writer

if TYPE_CHECKING:
    from surfread.wave_sam import SamWave

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
Mat3 = npt.NDArray[np.float64]


# --------------------------------------------------------------------------- masks


def _kernel(px: int) -> npt.NDArray[np.uint8]:
    k = max(1, int(px))
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))


def whitewater_mask(hsv: Frame, cfg: dict[str, Any]) -> BoolArray:
    """Foam/spray: bright and unsaturated, after opening (speckle) and closing (holes).

    With ``water_margin`` the brightness threshold is relative: at most ``min_value``,
    and only ``water_margin`` above the median brightness of the water (saturated
    pixels). Foam in shade or under a grey sky is grey, not white.
    """
    c = cfg["whitewater"]
    thr = float(c["min_value"])
    margin = c.get("water_margin")
    if margin is not None:
        water = hsv[..., 1] >= int(c["water_min_saturation"])
        if water.any():
            thr = min(thr, float(np.median(hsv[..., 2][water])) + float(margin))
    m = (hsv[..., 2] >= thr) & (hsv[..., 1] <= int(c["max_saturation"]))
    mu8 = np.asarray(m, dtype=np.uint8)
    opened = cv2.morphologyEx(mu8, cv2.MORPH_OPEN, _kernel(int(c["open_px"])))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _kernel(int(c["close_px"])))
    return np.asarray(closed > 0)


def face_mask(hsv: Frame, cfg: dict[str, Any]) -> BoolArray:
    """Largest green/teal saturated blob = the unbroken wave face (may be all False)."""
    c = cfg["face"]
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (h >= int(c["hue_min"])) & (h <= int(c["hue_max"]))
    m &= (s >= int(c["min_saturation"])) & (v >= int(c["min_value"]))
    mu8 = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, _kernel(int(c["close_px"])))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mu8, connectivity=8)
    if n <= 1:
        return np.zeros(m.shape, dtype=bool)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[best, cv2.CC_STAT_AREA] < float(c["min_area_frac"]) * m.size:
        return np.zeros(m.shape, dtype=bool)
    return np.asarray(labels == best)


def lip_profile(
    face: BoolArray,
    foam: BoolArray | None = None,
    cover_px: int = 3,
    exclude: tuple[int, int] | None = None,
) -> FloatArray:
    """Top row of the face blob in every column (NaN where there is no face).

    Columns where whitewater sits directly on top of the face (within ``cover_px``
    rows) are NaN too: there the face top is the foam boundary, not the lip. So are
    the ``exclude`` columns ``[x0, x1)`` (the surfer hides the face there).
    """
    has = face.any(axis=0)
    top = np.argmax(face, axis=0)
    out = top.astype(np.float64)
    out[~has] = np.nan
    if foam is not None and cover_px > 0:
        for x in np.nonzero(has)[0]:
            y = int(top[x])
            if foam[max(0, y - cover_px) : y, x].any():
                out[x] = np.nan
    if exclude is not None:
        out[max(0, exclude[0]) : max(0, exclude[1])] = np.nan
    return np.asarray(out, dtype=np.float64)


def foam_bands(foam: BoolArray, x0: int, x1: int, cfg: dict[str, Any]) -> list[tuple[int, int]]:
    """Horizontal foam bands in columns ``[x0, x1)``: runs of rows where foam covers at
    least ``bands.min_row_cover`` of the columns (gaps up to ``bands.merge_px`` merged).

    Filmed from the shore, the water or the air, waves are horizontal lines: the wave
    behind, the surfer's wave and the broken wave in front each make their own band.
    """
    c = cfg["bands"]
    if x1 <= x0:
        return []
    rows = foam[:, x0:x1].mean(axis=1) >= float(c["min_row_cover"])
    out: list[tuple[int, int]] = []
    start: int | None = None
    for y, r in enumerate(rows):
        if r and start is None:
            start = y
        elif not r and start is not None:
            out.append((start, y - 1))
            start = None
    if start is not None:
        out.append((start, len(rows) - 1))
    merged: list[tuple[int, int]] = []
    for b in out:
        if merged and b[0] - merged[-1][1] <= int(c["merge_px"]):
            merged[-1] = (merged[-1][0], b[1])
        else:
            merged.append(b)
    return merged


def surfer_band(
    bands: list[tuple[int, int]], box: tuple[float, float, float, float], cfg: dict[str, Any]
) -> tuple[int, int] | None:
    """The surfer's band: the one overlapping the surfer most, else the nearest one above
    the feet (within ``bands.max_above``). Bands thinner than ``bands.min_height`` box
    heights (a line of spray) do not count."""
    c = cfg["bands"]
    _x1, y1, _x2, y2 = box
    bh = max(y2 - y1, 1.0)
    bs = [b for b in bands if b[1] - b[0] + 1 >= float(c["min_height"]) * bh]
    touch = [b for b in bs if b[0] <= y2 and b[1] >= y1]
    if touch:
        return max(touch, key=lambda b: min(b[1], y2) - max(b[0], y1))
    above = [b for b in bs if b[1] < y2 and y2 - b[1] <= float(c["max_above"]) * bh]
    return above[-1] if above else None


def keep_surfer_band(
    foam: BoolArray, box: tuple[float, float, float, float], cfg: dict[str, Any]
) -> tuple[BoolArray, tuple[int, int] | None]:
    """Foam of the surfer's wave only (components touching its band, inside the band
    rows); foam of the waves behind and in front is dropped. Without a band the foam
    is returned as it is."""
    x1, y1, x2, y2 = box
    bh = max(y2 - y1, 1.0)
    w = float(cfg["bands"]["window"]) * bh
    cx = (x1 + x2) / 2
    x0, xe = max(0, int(cx - w)), min(foam.shape[1], int(cx + w))
    band = surfer_band(foam_bands(foam, x0, xe, cfg), box, cfg)
    if band is None:
        return foam, None
    _n, labels = cv2.connectedComponents(foam.astype(np.uint8), connectivity=8)
    ids = np.unique(labels[band[0] : band[1] + 1, x0:xe])
    keep = np.isin(labels, ids[ids > 0])
    keep[: band[0]] = False  # a component reaching up into the wave behind stops here
    return np.asarray(keep), band


def band_lip_profile(foam: BoolArray, band: tuple[int, int]) -> FloatArray:
    """Top row of the surfer's foam band in every column (NaN where it has no foam):
    the crest of a breaking wave."""
    seg = foam[band[0] : band[1] + 1]
    has = seg.any(axis=0)
    out = (np.argmax(seg, axis=0) + band[0]).astype(np.float64)
    out[~has] = np.nan
    return np.asarray(out, dtype=np.float64)


@dataclass(frozen=True)
class Lip:
    """Lip line ``y = polyval(coef, x)`` fitted over columns ``x_lo..x_hi``.

    Outside the fitted range the line is held flat (no polynomial extrapolation).
    """

    coef: FloatArray
    x_lo: float
    x_hi: float

    def __call__(self, x: FloatArray | float) -> FloatArray:
        """Lip row at column(s) ``x``."""
        xs = np.clip(np.asarray(x, dtype=np.float64), self.x_lo, self.x_hi)
        return np.asarray(np.polyval(self.coef, xs), dtype=np.float64)

    def scaled(self, s: float) -> Lip:
        """The same line for an image scaled by ``1/s`` (work pixels → full-res)."""
        deg = len(self.coef) - 1
        # y = p(s x) / s  →  coefficient of x^i is c_i * s^i / s
        powers = np.array([s ** (deg - i) for i in range(deg + 1)])
        return Lip(np.asarray(self.coef * powers / s), self.x_lo / s, self.x_hi / s)


def fit_lip(profile: FloatArray, cfg: dict[str, Any]) -> Lip | None:
    """Robust polynomial fit of the lip profile; None if too few columns."""
    c = cfg["lip"]
    x = np.arange(len(profile), dtype=np.float64)
    ok = np.isfinite(profile)
    if ok.sum() < max(3, float(c["min_columns_frac"]) * len(profile)):
        return None
    xs, ys = x[ok], profile[ok]
    span = (xs.max() - xs.min()) / max(len(profile) - 1, 1)
    # A short visible lip only supports a straight line.
    deg = int(c["poly_degree"]) if span >= float(c["min_span_for_curve"]) else 1
    coef = np.polyfit(xs, ys, deg)
    keep = np.ones(len(xs), dtype=bool)
    for _ in range(3):
        res = ys - np.polyval(coef, xs)
        mad = float(np.median(np.abs(res - np.median(res)))) + 1e-6
        keep = np.abs(res) <= float(c["outlier_mad"]) * 1.4826 * mad
        if keep.sum() < deg + 2:
            keep[:] = True
            break
        coef = np.polyfit(xs[keep], ys[keep], deg)
    return Lip(np.asarray(coef, dtype=np.float64), float(xs[keep].min()), float(xs[keep].max()))


def horizon_row(gray: Frame, cfg: dict[str, Any]) -> int | None:
    """First textured row below a bright, texture-free band at the top (sky).

    Returns None if there is no sky (common with telephoto surf footage).
    """
    c = cfg["horizon"]
    tex = np.abs(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)).mean(axis=1)
    limit = int(float(c["max_row_frac"]) * len(tex))
    min_sky = max(1, int(float(c["min_sky_rows_frac"]) * len(tex)))
    if limit <= min_sky or tex[:min_sky].mean() > float(c["sky_max_texture"]):
        return None
    if float(gray[:min_sky].mean()) < float(c["sky_min_brightness"]):
        return None
    for r in range(min_sky, limit):
        if tex[r] >= float(c["sea_min_texture"]):
            return r
    return None


# --------------------------------------------------------------------------- camera


def _to3(a: npt.NDArray[np.float64]) -> Mat3:
    m = np.eye(3)
    m[:2] = a
    return m


def estimate_motion(
    prev: Frame, cur: Frame, mask: npt.NDArray[np.uint8], cfg: dict[str, Any]
) -> tuple[Mat3, int]:
    """Similarity transform mapping ``prev`` → ``cur`` pixels, and the inlier count.

    Returns the identity with 0 inliers if not enough features could be tracked.
    """
    c = cfg["camera"]
    pts = cv2.goodFeaturesToTrack(
        prev,
        maxCorners=int(c["max_features"]),
        qualityLevel=float(c["feature_quality"]),
        minDistance=float(c["feature_min_dist_px"]),
        mask=mask,
    )
    if pts is None or len(pts) < int(c["min_features"]):
        return np.eye(3), 0
    nxt, status, _err = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None)
    good = status.reshape(-1) == 1
    if good.sum() < int(c["min_features"]):
        return np.eye(3), 0
    a, inliers = cv2.estimateAffinePartial2D(
        pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=float(c["ransac_px"])
    )
    if a is None or inliers is None:
        return np.eye(3), 0
    return _to3(np.asarray(a, dtype=np.float64)), int(inliers.sum())


def _scale_matrix(m: Mat3, s: float) -> Mat3:
    """Express a transform estimated on images scaled by ``s`` in full-res pixels."""
    sm = np.diag([s, s, 1.0])
    return np.asarray(np.linalg.inv(sm) @ m @ sm)


# --------------------------------------------------------------------------- results


@dataclass(frozen=True)
class WaveDirection:
    """Which way the wave breaks (from the surfer's view) and how it was decided."""

    label: str  # "right" | "left" | "unknown"
    source: str  # "motion" | "foam" | "none"
    travel_box_heights: float  # net stabilised horizontal travel (+ = image right)


def frontside_backside(direction: str, stance: str | None) -> str:
    """Frontside = facing the wave: regular on a right, goofy on a left."""
    if direction not in ("right", "left") or stance not in ("regular", "goofy"):
        return "unknown"
    facing = (direction == "right") == (stance == "regular")
    return "frontside" if facing else "backside"


@dataclass
class WaveResult:
    """M3 per-frame wave reference and ride summary."""

    frames: npt.NDArray[np.int64]
    lips: list[Lip | None]  # per frame, full-res pixels
    horizon: list[int | None]  # per frame, full-res row
    camera: FloatArray  # (N, 3, 3) frame → reference (first ride frame) transform
    inliers: npt.NDArray[np.int64]
    stab_center: FloatArray  # (N, 2) surfer centre in reference-frame pixels
    lip_y: FloatArray  # (N,) lip height at the surfer's x (NaN if unknown), smoothed
    lip_dist: FloatArray  # (N,) (feet y - lip y) / box height
    foam_near: FloatArray  # (N,) whitewater share around the surfer
    direction: WaveDirection
    side: str  # frontside | backside | unknown
    wave_csv: Path | None = None
    trajectory_png: Path | None = None
    wave_video: Path | None = None
    overview: Path | None = None
    key_frames: list[Path] = field(default_factory=list)
    face_near: FloatArray | None = None  # (N,) unbroken wave face share around the surfer
    sam_share: dict[str, float] | None = None  # R5: share of frames with SAM face / foam

    @property
    def lip_found(self) -> float:
        """Share of ride frames with a lip estimate."""
        return float(np.mean([lp is not None for lp in self.lips])) if self.lips else 0.0

    @property
    def horizon_found(self) -> float:
        """Share of ride frames with a horizon."""
        return float(np.mean([h is not None for h in self.horizon])) if self.horizon else 0.0

    @property
    def camera_pan_px(self) -> float:
        """Total camera translation over the ride (reference-frame pixels)."""
        if len(self.camera) < 2:
            return 0.0
        t = self.camera[:, :2, 2]
        return float(np.linalg.norm(np.diff(t, axis=0), axis=1).sum())


def decide_direction(
    stab_center: FloatArray,
    box_h: float,
    foam_side: float,
    cfg: dict[str, Any],
    foam_share: float = math.nan,
) -> WaveDirection:
    """Wave direction from net stabilised travel, else from the foam side.

    ``foam_side`` is the mean signed horizontal offset of nearby foam relative to the
    surfer (+ = foam on the image right). The surfer rides away from the foam.
    ``foam_share`` is the share of frames with foam on that same side: when it reaches
    ``direction.foam_overrides_share`` and the net travel says the opposite, the foam
    wins. In a short clip full of manoeuvres (a cutback travels back towards the foam
    for seconds) and with a drifting camera estimate, net travel is the weaker cue.
    """
    finite = stab_center[np.isfinite(stab_center).all(axis=1)]
    travel = 0.0
    if len(finite) >= 2:
        travel = float(finite[-1, 0] - finite[0, 0]) / max(box_h, 1e-6)
    foam_label = (
        ("right" if foam_side > 0 else "left")
        if np.isfinite(foam_side) and foam_side != 0
        else None
    )
    if abs(travel) >= float(cfg["direction"]["min_travel_box_heights"]):
        motion_label = "right" if travel < 0 else "left"
        sure = float(cfg["direction"]["foam_overrides_share"])
        if foam_label not in (None, motion_label) and foam_share >= sure:
            return WaveDirection(foam_label, "foam", travel)
        return WaveDirection(motion_label, "motion", travel)
    if np.isfinite(foam_side) and foam_side != 0:
        # Foam on the image right → surfer travels image-left → right-hander.
        return WaveDirection("right" if foam_side > 0 else "left", "foam", travel)
    return WaveDirection("unknown", "none", travel)


# --------------------------------------------------------------------------- main


def _work_size(info: VideoInfo, cfg: dict[str, Any]) -> tuple[int, int, float]:
    w = min(int(cfg["work_width_px"]), info.width)
    s = w / info.width
    return w, max(1, round(info.height * s)), s


def _box(main: MainTrack, k: int) -> tuple[float, float, float, float]:
    (cx, cy), (w, h) = main.center[k], main.size[k]
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def run_wave(
    info: VideoInfo,
    out_dir: Path,
    cfg: dict[str, Any],
    main: MainTrack,
    stance: str | None = None,
    sam: SamWave | None = None,
) -> WaveResult:
    """Run M3 over the ride and write ``wave.csv``, ``wave.mp4`` and debug images.

    With ``sam`` (R5) the face and foam masks come from SAM 2, prompted from the colour
    heuristic (which stays as the fallback); ``debug/wave_sam.png`` compares both."""
    ww, wh, s = _work_size(info, cfg)
    n = main.end - main.start + 1
    lips: list[Lip | None] = []
    horizon: list[int | None] = []
    camera = np.repeat(np.eye(3)[None], n, axis=0)
    inliers = np.zeros(n, dtype=np.int64)
    foam_near = np.full(n, np.nan)
    face_near = np.full(n, np.nan)
    foam_side = np.full(n, np.nan)
    # Masks kept for rendering, bit-packed (8x smaller) at work size.
    masks: list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]] = []
    prev_gray: Frame | None = None
    sam_keys = {int(v) for v in np.linspace(0, n - 1, 6).round()} if sam is not None else set()
    sam_tiles: list[Frame] = []
    margin = float(cfg["camera"]["surfer_margin"])
    win = float(cfg["surfer"]["foam_window"])

    for idx, frame in enumerate(iter_frames(info.path)):
        if idx < main.start:
            continue
        if idx > main.end:
            break
        k = idx - main.start
        small = cv2.resize(frame, (ww, wh), interpolation=cv2.INTER_AREA)
        hsv = np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), dtype=np.uint8)
        gray = np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
        foam = whitewater_mask(hsv, cfg)
        face = face_mask(hsv, cfg)
        bx1, by1, bx2, by2 = (float(v) * s for v in _box(main, k))
        wbox = (bx1, by1, bx2, by2)
        band: tuple[int, int] | None = None
        use_bands = bool(cfg["bands"]["enabled"])
        if use_bands:
            foam, band = keep_surfer_band(foam, wbox, cfg)
        if sam is not None:
            hf, hw = face, foam
            cx, cy = main.center[k] * s
            face, foam = sam.segment(frame, face, foam, k, (float(cx), float(cy)))
            if use_bands:
                foam, band = keep_surfer_band(foam, wbox, cfg)
            if k in sam_keys:
                sam_tiles.append(
                    _compare_tile(np.asarray(small, np.uint8), hf, hw, face, foam, idx)
                )
        masks.append(
            (np.asarray(np.packbits(foam), np.uint8), np.asarray(np.packbits(face), np.uint8))
        )
        hz = horizon_row(gray, cfg)
        horizon.append(None if hz is None else round(hz / s))

        # Surfer box in work pixels, and the foam around it.
        x1, y1, x2, y2 = (v * s for v in _box(main, k))
        bh = max(y2 - y1, 1.0)
        # Lip from the face top, ignoring columns hidden by the surfer (and their spray).
        gx = margin * (x2 - x1)
        hidden = (int(x1 - gx), math.ceil(x2 + gx))
        lip = fit_lip(lip_profile(face, foam, int(cfg["lip"]["foam_cover_px"]), hidden), cfg)
        if band is not None:
            # The colour face is often the sea behind the wave (same blue): a face lip
            # well above the surfer's foam band belongs to another wave. The crest of
            # the surfer's breaking wave is the top of its band.
            mid_x = (x1 + x2) / 2
            above = (
                lip is not None
                and float(lip(mid_x)) < band[0] - float(cfg["bands"]["max_lip_above"]) * bh
            )
            if lip is None or above:
                lip = fit_lip(band_lip_profile(foam, band), cfg)
        lips.append(None if lip is None else lip.scaled(s))
        wx1, wy1 = max(0, int(x1 - win * bh)), max(0, int(y1 - win * bh))
        wx2, wy2 = min(ww, int(x2 + win * bh)), min(wh, int(y2 + win * bh))
        region = foam[wy1:wy2, wx1:wx2].copy()
        face_region = face[wy1:wy2, wx1:wx2].copy()
        ix1, iy1 = int(x1) - wx1, int(y1) - wy1
        inside = (
            slice(max(0, iy1), max(0, int(y2) - wy1)),
            slice(max(0, ix1), max(0, int(x2) - wx1)),
        )
        region[inside] = False
        face_region[inside] = False
        if region.size:
            foam_near[k] = float(region.mean())
            face_near[k] = float(face_region.mean())
            _ys, xs = np.nonzero(region)
            if xs.size:
                foam_side[k] = float(np.mean(xs + wx1 - (x1 + x2) / 2) / bh)

        # Camera motion from background features (behind the lip, no surfer, no foam).
        mask = np.full((wh, ww), 255, dtype=np.uint8)
        mask[foam] = 0
        gy = margin * bh
        mask[max(0, int(y1 - gy)) : int(y2 + gy), max(0, int(x1 - gx)) : int(x2 + gx)] = 0
        region_mask = mask
        if str(cfg["camera"]["region"]) == "behind_lip" and lip is not None:
            lip_rows = lip(np.arange(ww, dtype=np.float64))
            rows = np.arange(wh)[:, None]
            behind = np.asarray((rows < lip_rows[None, :]) * 255, dtype=np.uint8)
            region_mask = np.asarray(cv2.bitwise_and(mask, behind), dtype=np.uint8)
        if prev_gray is not None:
            m, inl = estimate_motion(prev_gray, gray, region_mask, cfg)
            if inl == 0 and region_mask is not mask:
                # Too little texture behind the lip: use the whole background instead.
                m, inl = estimate_motion(prev_gray, gray, mask, cfg)
            inliers[k] = inl
            # camera[k] maps frame k → reference: T_k = T_{k-1} · M^{-1}
            camera[k] = camera[k - 1] @ np.linalg.inv(_scale_matrix(m, s))
        prev_gray = gray

    # Surfer relative to the wave.
    centers = np.column_stack([main.center, np.ones(n)])
    stab = np.einsum("nij,nj->ni", camera, centers)[:, :2]
    feet_x, feet_y = main.center[:, 0], main.center[:, 1] + main.size[:, 1] / 2
    lip_y = np.array(
        [float(lp(x)) if lp is not None else np.nan for lp, x in zip(lips, feet_x, strict=True)]
    )
    lip_y = _smooth_nan(
        _rolling_nanmedian(lip_y, int(cfg["lip"]["median_frames"])),
        float(cfg["lip"]["smooth_sigma_frames"]),
    )
    lip_dist = (feet_y - lip_y) / np.maximum(main.size[:, 1], 1.0)

    box_h = float(np.median(main.size[:, 1]))
    fs = foam_side[np.isfinite(foam_side)]
    fs_mean = float(fs.mean()) if fs.size else math.nan
    fs_share = float(np.mean(np.sign(fs) == np.sign(fs_mean))) if fs.size else math.nan
    direction = decide_direction(stab, box_h, fs_mean, cfg, fs_share)
    res = WaveResult(
        main.frames, lips, horizon, camera, inliers, stab, lip_y, lip_dist, foam_near,
        direction, frontside_backside(direction.label, stance),
    )  # fmt: skip
    res.face_near = face_near

    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = out_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    if sam is not None:
        res.sam_share = sam.share_used()
        if sam_tiles:
            cv2.imwrite(str(debug_dir / "wave_sam.png"), montage(sam_tiles, cols=2, width=1440))
    res.wave_csv = out_dir / "wave.csv"
    _write_csv(res.wave_csv, res, info.fps)
    res.trajectory_png = debug_dir / "trajectory.png"
    plot_trajectory(res.trajectory_png, res, main, info.fps)
    _render(info, out_dir, cfg, main, res, masks, s)
    return res


def _rolling_nanmedian(x: FloatArray, window: int) -> FloatArray:
    """Centred rolling median ignoring NaNs (removes single-frame lip spikes)."""
    if window <= 1 or len(x) == 0:
        return x.copy()
    half = window // 2
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        seg = x[max(0, i - half) : i + half + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size and np.isfinite(x[i]):
            out[i] = float(np.median(seg))
    return out


def _smooth_nan(x: FloatArray, sigma: float) -> FloatArray:
    """Gaussian-smooth the finite runs of ``x`` (NaNs stay NaN)."""
    y = x.copy()
    ok = np.isfinite(y)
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


def _compare_tile(
    small: Frame, hface: BoolArray, hfoam: BoolArray, face: BoolArray, foam: BoolArray, idx: int
) -> Frame:
    """Heuristic (left) vs final (right) masks: face green, foam magenta."""
    tiles = []
    for name, f, w in (("color", hface, hfoam), ("SAM 2", face, foam)):
        img = small.copy()
        img[f] = (0.5 * img[f] + 0.5 * np.array([60, 200, 60])).astype(np.uint8)
        img[w] = (0.5 * img[w] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
        cv2.putText(img, f"#{idx} {name}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)  # fmt: skip
        tiles.append(img)
    return np.asarray(np.hstack(tiles), dtype=np.uint8)


def _write_csv(path: Path, res: WaveResult, fps: float) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["frame", "time_s", "stab_x", "stab_y", "lip_y", "lip_dist", "foam_near",
             "face_near", "horizon_y", "cam_inliers", "cam_a", "cam_b", "cam_tx", "cam_ty"]
        )  # fmt: skip
        for k, idx in enumerate(res.frames):
            m = res.camera[k]

            def fmt(v: float, nd: int = 2) -> str:
                return f"{v:.{nd}f}" if np.isfinite(v) else ""

            w.writerow(
                [int(idx), f"{idx / fps:.3f}" if fps > 0 else "",
                 fmt(res.stab_center[k, 0]), fmt(res.stab_center[k, 1]), fmt(res.lip_y[k]),
                 fmt(res.lip_dist[k]), fmt(res.foam_near[k], 3),
                 "" if res.face_near is None else fmt(res.face_near[k], 3),
                 "" if res.horizon[k] is None else res.horizon[k], int(res.inliers[k]),
                 fmt(m[0, 0], 4), fmt(m[1, 0], 4), fmt(m[0, 2]), fmt(m[1, 2])]
            )  # fmt: skip


def plot_trajectory(path: Path, res: WaveResult, main: MainTrack, fps: float) -> None:
    """Raw vs camera-compensated surfer path, plus lip distance and foam over time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = res.frames / (fps if fps > 0 else 1.0)
    fig = plt.figure(figsize=(11, 7))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(main.center[:, 0], main.center[:, 1], color="0.6", lw=1, label="image (raw)")
    sc = ax1.scatter(res.stab_center[:, 0], res.stab_center[:, 1], c=t, s=6, cmap="viridis",
                     label="camera-compensated")  # fmt: skip
    ax1.plot(*res.stab_center[0], "go", ms=8, label="start")
    ax1.plot(*res.stab_center[-1], "rs", ms=8, label="end")
    ax1.invert_yaxis()
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_title("Surfer path (pixels of the first ride frame)", fontsize=9)
    ax1.legend(fontsize=7, loc="best")
    fig.colorbar(sc, ax=ax1, label="time (s)", shrink=0.7)

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(t, res.lip_dist, color="tab:red")
    ax2.axhline(0, color="k", lw=0.8, ls="--")
    ax2.invert_yaxis()
    ax2.set_ylabel("below lip (box heights)", fontsize=8)
    ax2.set_title("Distance below the lip (0 = at the lip, up = higher)", fontsize=9)
    ax2.grid(alpha=0.3)
    ax3 = fig.add_subplot(2, 2, 4, sharex=ax2)
    ax3.plot(t, res.foam_near, color="tab:blue")
    ax3.set_ylabel("foam around surfer", fontsize=8)
    ax3.set_xlabel("time (s)")
    ax3.grid(alpha=0.3)
    d = res.direction
    fig.suptitle(
        f"Wave: {d.label} (from {d.source}), {res.side} · lip found {100 * res.lip_found:.0f}% · "
        f"camera pan {res.camera_pan_px:.0f} px",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _render(
    info: VideoInfo,
    out_dir: Path,
    cfg: dict[str, Any],
    main: MainTrack,
    res: WaveResult,
    masks: list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]],
    s: float,
) -> None:
    """Write ``wave.mp4`` and key frames: foam (magenta), face (green tint), lip (red),
    horizon (yellow), surfer box (white), compensated path (cyan)."""
    rc = cfg["render"]
    vw = min(int(rc["video_width_px"]), info.width)
    vs = vw / info.width
    vh = max(1, round(info.height * vs))
    n_key = int(rc["n_key_frames"])
    key = {int(v) for v in np.linspace(main.start, main.end, n_key).round()} if n_key > 0 else set()
    res.wave_video = out_dir / "wave.mp4"
    writer = open_writer(res.wave_video, info.fps, (vw, vh))
    tiles: list[Frame] = []
    debug_dir = out_dir / "debug"
    try:
        for idx, frame in enumerate(iter_frames(info.path)):
            if idx < main.start:
                continue
            if idx > main.end:
                break
            k = idx - main.start
            img: Frame = np.asarray(
                cv2.resize(frame, (vw, vh), interpolation=cv2.INTER_AREA), np.uint8
            )
            ww, wh, _ = _work_size(info, cfg)
            foam = np.unpackbits(masks[k][0], count=ww * wh).reshape(wh, ww).astype(bool)
            face = np.unpackbits(masks[k][1], count=ww * wh).reshape(wh, ww).astype(bool)
            foam_v = (
                cv2.resize(foam.astype(np.uint8), (vw, vh), interpolation=cv2.INTER_NEAREST) > 0
            )
            face_v = (
                cv2.resize(face.astype(np.uint8), (vw, vh), interpolation=cv2.INTER_NEAREST) > 0
            )
            tint = img.copy()
            tint[face_v] = (0.6 * tint[face_v] + 0.4 * np.array([60, 200, 60])).astype(np.uint8)
            tint[foam_v] = (0.5 * tint[foam_v] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
            img = tint
            lip = res.lips[k]
            if lip is not None:
                xs = np.arange(0, info.width, 4, dtype=np.float64)
                pts = np.column_stack([xs * vs, lip(xs) * vs]).round().astype(np.int32)
                cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (0, 0, 255), 2)
            hz = res.horizon[k]
            if hz is not None:
                cv2.line(img, (0, round(hz * vs)), (vw, round(hz * vs)), (0, 255, 255), 1)
            x1, y1, x2, y2 = (v * vs for v in _box(main, k))
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 1)
            # Compensated path drawn in the current frame: reference → frame k.
            inv = np.linalg.inv(res.camera[k])
            past = np.column_stack([res.stab_center[: k + 1], np.ones(k + 1)]) @ inv.T
            pts = (past[:, :2] * vs).round().astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, (255, 255, 0), 1)
            ld = res.lip_dist[k]
            txt = f"#{idx} lip {ld:+.1f}" if np.isfinite(ld) else f"#{idx} lip ?"
            cv2.putText(img, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            writer.write(img)
            if idx in key:
                p = debug_dir / f"wave_{idx:05d}.png"
                cv2.imwrite(str(p), img)
                res.key_frames.append(p)
                tiles.append(img)
    finally:
        writer.release()
    if tiles:
        res.overview = debug_dir / "wave_overview.png"
        cv2.imwrite(str(res.overview), montage(tiles, cols=len(tiles), width=220 * len(tiles)))

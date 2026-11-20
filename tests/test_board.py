"""R2: board geometry, prompts, the streaming tracker (fake segmenter) and board tags."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from surfread.board import (
    BoardResult,
    Prompt,
    board_signals,
    crop_matrix,
    mask_geometry,
    prompt_from_pose,
    run_board,
    to_crop,
    to_frame,
    warp_mask,
)
from surfread.coach.traits import TraitContext, judge_phase
from surfread.config import load_config
from surfread.phases import Phase
from surfread.pose import KEYPOINTS, KP, PoseResult, Stance, compute_signals
from surfread.synthetic import stick_figure
from surfread.track import MainTrack
from surfread.video import probe
from surfread.wave import WaveDirection, WaveResult

N = 30


def test_mask_geometry_of_a_rotated_bar() -> None:
    mask = np.zeros((200, 200), np.uint8)
    box = cv2.boxPoints(((100, 100), (120, 16), 30.0))
    cv2.fillPoly(mask, [box.astype(np.int32)], 1)
    g = mask_geometry(mask.astype(bool))
    assert g is not None
    ang = np.degrees(np.arctan2(g.axis[1], g.axis[0])) % 180
    assert abs(ang - 30) < 3
    assert 105 < g.length < 125 and 10 < g.width < 22
    assert np.allclose(g.center, (100, 100), atol=1.5)
    assert mask_geometry(np.zeros((10, 10), bool)) is None


def test_crop_round_trip_and_mask_warp() -> None:
    a = crop_matrix(300, 200, 100, 512)
    p = np.array([[310.0, 190.0], [250.0, 250.0]])
    assert np.allclose(to_frame(a, to_crop(a, p)), p)
    b = crop_matrix(320, 210, 150, 512)
    mask = np.zeros((512, 512), bool)
    c = to_crop(a, np.array([300.0, 200.0])).astype(int)
    mask[c[1] - 5 : c[1] + 5, c[0] - 5 : c[0] + 5] = True
    moved = warp_mask(mask, a, b)
    ys, xs = np.nonzero(moved)
    assert np.allclose([xs.mean(), ys.mean()], to_crop(b, np.array([300.0, 200.0])), atol=2)


def test_mask_on_the_shins_is_rejected() -> None:
    from surfread.board import _Tracker, leg_mask

    cfg = load_config("board")
    kps = stick_figure(200, 200, 100, 0.5)
    mat = crop_matrix(200, 200, 200, 400)
    legs = leg_mask(kps, mat, 400, cfg)
    assert legs is not None
    t = _Tracker(RedSegmenter(set()), cfg)
    board = np.zeros((400, 400), bool)
    feet_y = int(to_crop(mat, kps[KP["l_ankle"]])[1])
    board[feet_y + 12 : feet_y + 22, 100:300] = True
    assert t.good(board, mat, 40000.0, legs)
    assert not t.good(legs.copy(), mat, 40000.0, legs)


def test_prompt_past_the_feet() -> None:
    cfg = load_config("board")
    kps = stick_figure(200, 200, 100, 0.5)
    mat = crop_matrix(200, 200, 200, 400)  # scale 2
    p = prompt_from_pose(kps, mat, cfg)
    assert p is not None and len(p.pos) == 1 and len(p.neg) == 6
    feet_y = to_crop(mat, kps[KP["l_ankle"]])[1]
    assert p.pos[0][1] > feet_y  # below the ankles
    kps[KP["l_ankle"]] = kps[KP["r_ankle"]] = np.nan
    assert prompt_from_pose(kps, mat, cfg) is None


# --------------------------------------------------------------------------- tracker


class RedSegmenter:
    """Fake SAM: the red pixels, but only once prompted; empty on ``blind`` frames."""

    name = "fake"

    def __init__(self, blind: set[int]) -> None:
        self.blind = blind
        self.calls = 0
        self.prompts = 0
        self.prompted = False

    def reset(self) -> None:
        self.prompted = False

    def step(self, rgb: Any, prompt: Prompt | None = None, mask: Any = None) -> Any:
        self.calls += 1
        if prompt is not None or mask is not None:
            self.prompted = True
            self.prompts += prompt is not None
        red = (rgb[..., 0] > 200) & (rgb[..., 1] < 80)
        if not self.prompted or self.calls in self.blind:
            return np.zeros_like(red)
        return red


def _ride(tmp_path: Path) -> tuple[Path, MainTrack, PoseResult]:
    """A red bar (board) under a stick figure drifting right, 30 frames."""
    path = tmp_path / "board.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (400, 300))
    kps_all, centers = [], []
    for i in range(N):
        img = np.full((300, 400, 3), 120, np.uint8)
        x = 150 + 2 * i
        cv2.rectangle(img, (x - 50, 255), (x + 50, 263), (0, 0, 255), -1)  # BGR red
        w.write(img)
        kps_all.append(stick_figure(x, 200, 100, 0.5))
        centers.append((x, 205))
    w.release()
    n = N
    center = np.array(centers, float)
    size = np.tile([110.0, 120.0], (n, 1))
    crop = np.column_stack([center, np.full(n, 160.0)])
    main = MainTrack(0, [(1, 0, n - 1)], 0, n - 1, np.zeros((n, 4)), np.ones(n), center, size,
                     crop)  # fmt: skip
    kps = np.stack(kps_all)
    conf = np.full((n, len(KEYPOINTS)), 0.9)
    pose = PoseResult("t", np.arange(n), kps.copy(), conf, kps, np.ones(n, bool),
                      compute_signals(kps), Stance("regular", 1.0, n))  # fmt: skip
    return path, main, pose


@pytest.fixture()
def bcfg() -> dict[str, Any]:
    cfg = load_config("board")
    cfg["stride"] = 1
    return cfg


def test_run_board_tracks_and_reprompts(tmp_path: Path, bcfg: dict[str, Any]) -> None:
    video, main, pose = _ride(tmp_path)
    seg = RedSegmenter(blind={10, 11, 12})
    res = run_board(probe(video), tmp_path, bcfg, load_config("wave"), main, pose, seg)
    assert res.reprompts >= 1 and seg.prompts >= 2
    assert not res.measured[10] and res.measured[20]
    assert res.ok[10]  # 3-frame gap filled by interpolation
    assert res.coverage > 0.95
    ang = np.degrees(np.arctan2(res.axis[:, 1], res.axis[:, 0])) % 180
    assert np.nanmax(np.minimum(ang, 180 - ang)) < 5  # horizontal board
    assert np.allclose(res.center[0], (100 + 50, 259), atol=3)
    assert 90 < np.nanmedian(res.length) < 110
    assert (tmp_path / "board.csv").is_file()
    assert (tmp_path / "debug" / "board_overview.png").is_file()


# --------------------------------------------------------------------------- signals


def _wave(n: int) -> WaveResult:
    z = np.zeros(n)
    return WaveResult(np.arange(n), [None] * n, [None] * n, np.repeat(np.eye(3)[None], n, 0),
                      np.zeros(n, np.int64), np.zeros((n, 2)), np.full(n, np.nan), z, z,
                      WaveDirection("right", "motion", 1.0), "frontside")  # fmt: skip


def _board(n: int, axis: tuple[float, float], step: tuple[float, float]) -> BoardResult:
    c = np.array([[200 + step[0] * i, 258 + step[1] * i] for i in range(n)], float)
    a = np.tile(np.array(axis, float) / np.linalg.norm(axis), (n, 1))
    ends = np.stack([c - 50 * a, c + 50 * a], axis=1)
    ok = np.ones(n, bool)
    return BoardResult(np.arange(n), ok, ok, c, a, np.full(n, 100.0), np.full(n, 10.0), ends,
                       np.full(n, 0.5))  # fmt: skip


def _main(n: int) -> MainTrack:
    size = np.tile([110.0, 120.0], (n, 1))
    return MainTrack(0, [(1, 0, n - 1)], 0, n - 1, np.zeros((n, 4)), np.ones(n),
                     np.zeros((n, 2)), size, np.zeros((n, 3)))  # fmt: skip


def test_crossing_angle() -> None:
    cfg = load_config("board")
    along = board_signals(_board(N, (1, 0), (-5, 0)), _wave(N), _main(N), cfg, 30.0)
    across = board_signals(_board(N, (1, 0), (0, -5)), _wave(N), _main(N), cfg, 30.0)
    assert np.nanmedian(along["cruce_deg"]) < 5
    assert np.nanmedian(across["cruce_deg"]) > 85
    assert np.allclose(along["espuma"], 0.5)


# --------------------------------------------------------------------------- tags


def _pose(hip_dx: float = 0.0) -> PoseResult:
    kps = np.stack([stick_figure(200, 200, 100, 1.0) for _ in range(N)])
    kps[:, KP["hip"], 0] += hip_dx
    c = np.full((N, len(KEYPOINTS)), 0.9)
    return PoseResult("t", np.arange(N), kps.copy(), c, kps, np.ones(N, bool),
                      compute_signals(kps), Stance("regular", 1.0, N))  # fmt: skip


def _tags(pose: PoseResult, board: BoardResult | None, fase: str) -> dict[str, str]:
    cfg = load_config("coach")
    sig = board_signals(board, _wave(N), _main(N), load_config("board"), 30.0) if board else None
    ctx = TraitContext(pose, None, 1.0, "regular", -1.0, 30.0, cfg, board=board, board_sig=sig)
    traits = judge_phase(ctx, Phase(1, fase, 0, N - 1, 15, "t"))
    return {t.grupo: t.etiqueta for t in traits}


def test_landing_over_the_board() -> None:
    # Regular footer travelling left: the rear (right) foot is at +x, the nose at -x.
    board = _board(N, (1, 0), (0, 0))  # under the (static) synthetic surfer
    assert _tags(_pose(0.0), board, "recepcion")["tabla_centro"] == "aterriza_centrado"
    assert _tags(_pose(40.0), board, "recepcion")["tabla_centro"] == "aterriza_atras"
    assert "tabla_centro" not in _tags(_pose(0.0), None, "recepcion")


def test_board_crossed_on_exit_and_foam_bounce() -> None:
    crossed = _board(N, (1, 0), (0, -5))
    assert _tags(_pose(), crossed, "finalizacion")["tabla_direccion"] == "tabla_cruzada_final"
    aligned = _board(N, (1, 0), (-5, 0))
    assert "tabla_direccion" not in _tags(_pose(), aligned, "finalizacion")
    assert _tags(_pose(), aligned, "transicion")["tabla_espuma"] == "cutback_con_rebote"

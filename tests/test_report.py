from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from surfread.cli import main
from surfread.maneuvers import ManeuverResult
from surfread.maneuvers.merge import MergedManeuver
from surfread.maneuvers.rules import Maneuver
from surfread.pose import KEYPOINTS, SyntheticPoseBackend, compute_signals, estimate_stance
from surfread.report.gif import current_label, gif_window
from surfread.synthetic import stick_figure
from surfread.track import MainTrack

ROOT = Path(__file__).resolve().parents[1]


def test_stick_figure_pose_changes_with_depth() -> None:
    low = compute_signals(stick_figure(100, 100, 40, depth=1.0)[None])
    high = compute_signals(stick_figure(100, 100, 40, depth=0.0)[None])
    assert low["knee_flex"][0] > high["knee_flex"][0] + 30  # crouched at the bottom
    assert low["hip_height"][0] < high["hip_height"][0]
    assert abs(high["shoulder_hip_rot"][0]) > abs(low["shoulder_hip_rot"][0])  # rotates at the lip


def test_synthetic_pose_backend_is_regular() -> None:
    frame = np.zeros((180, 320, 3), np.uint8)
    kps, conf = SyntheticPoseBackend().estimate(frame, (100.0, 80.0, 120.0, 100.0))
    assert kps.shape == (len(KEYPOINTS), 2) and (conf > 0.5).all()
    stance = estimate_stance(np.repeat(kps[None], 20, axis=0), np.ones(20, bool),
                             {"front_foot": {"min_head_offset": 0.05, "min_votes": 5}})  # fmt: skip
    assert stance.label == "regular"


def _main_track(start: int, end: int) -> MainTrack:
    n = end - start + 1
    z = np.zeros((n, 2))
    return MainTrack(0, [(1, start, end)], start, end, np.zeros((n, 4)), np.ones(n), z, z,
                     np.zeros((n, 3)))  # fmt: skip


def _man(*spans: tuple[str, int, int]) -> ManeuverResult:
    items = [MergedManeuver(Maneuver(lab, "top", a, a, b), None, lab, "needs_review", "")
             for lab, a, b in spans]  # fmt: skip
    return ManeuverResult(0, 1, items, True)


def test_gif_window_prefers_busy_part() -> None:
    main_tr = _main_track(0, 299)  # 10 s at 30 fps
    assert gif_window(_main_track(0, 59), None, 30, 4) == (0, 59)
    a, b = gif_window(main_tr, _man(("snap", 220, 260)), 30, 4)
    assert b - a + 1 == 120 and a <= 220 and b >= 260


def test_current_label() -> None:
    man = _man(("snap", 10, 20))
    assert current_label(man, 15) == ("snap", "needs_review")
    assert current_label(man, 25) is None and current_label(None, 15) is None


def test_full_report_on_synthetic_clip(sample_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "r"
    assert main(["analyze", str(sample_video), "--out", str(out), "--detector", "blob"]) == 0
    gif = Image.open(out / "ride.gif")
    assert gif.n_frames > 10 and gif.size[0] == 360
    html = (out / "index.html").read_text(encoding="utf-8")
    for needle in ("Manoeuvres &amp; tips", "ride.gif", "<h2>Metrics</h2>", "m01_peak.jpg"):
        assert needle in html
    tech = json.loads((out / "technique.json").read_text())
    tips = [t for it in tech["items"] for t in it["tips"]]
    assert tips and all(re.search(r"\d", t["text"]) for t in tips)  # tips quote measurements
    for it in tech["items"]:
        assert 2 <= len(it["tips"]) <= 3
    assert all((out / "maneuvers" / f"m{i:02d}_peak.jpg").is_file()
               for i in range(1, len(tech["items"]) + 1))  # fmt: skip


def _load_build_docs() -> object:
    spec = importlib.util.spec_from_file_location("build_docs", ROOT / "scripts" / "build_docs.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_strip_videos() -> None:
    mod = _load_build_docs()
    html = ('<p><a href="crop.mp4">crop.mp4</a> · <a href="track.csv">track.csv</a></p>'
            '<video src="pose.mp4" controls></video><img src="a.png">')  # fmt: skip
    out = mod.strip_videos(html)  # type: ignore[attr-defined]
    assert "mp4" not in out and "track.csv" in out and "a.png" in out


@pytest.mark.skipif(not (ROOT / "docs" / "sample.gif").is_file(), reason="docs not built")
def test_docs_example_has_no_videos_or_local_paths() -> None:
    docs = ROOT / "docs"
    assert not list(docs.rglob("*.mp4"))
    for f in docs.rglob("*"):
        if f.suffix in (".html", ".json"):
            text = f.read_text(encoding="utf-8")
            assert "/Users/" not in text and "/var/folders" not in text

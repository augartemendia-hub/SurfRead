from __future__ import annotations

from pathlib import Path

import pytest

from surfread.cli import main
from surfread.synthetic import render_frame
from surfread.video import probe


def test_render_frame_is_deterministic() -> None:
    a = render_frame(5, 48, 320, 180)
    b = render_frame(5, 48, 320, 180)
    assert a.shape == (180, 320, 3)
    assert (a == b).all()


def test_probe_sample(sample_video: Path) -> None:
    info = probe(sample_video)
    assert (info.width, info.height) == (320, 180)
    assert info.fps == pytest.approx(24.0)
    assert info.frame_count == 48
    assert info.duration_s == pytest.approx(2.0)


def test_analyze_writes_report(sample_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "report"
    assert main(["analyze", str(sample_video), "--out", str(out), "--detector", "blob"]) == 0
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "SurfRead report" in html
    assert "320 \u00d7 180" in html


def test_analyze_missing_video(tmp_path: Path) -> None:
    assert main(["analyze", str(tmp_path / "nope.mp4"), "--out", str(tmp_path)]) == 2


def test_cli_requires_command() -> None:
    with pytest.raises(SystemExit):
        main([])

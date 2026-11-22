"""Diagnostic panel (scripts/diagnostico.py) on the synthetic clip."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest

from surfread.cli import main as surfread

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "diagnostico.py"


def test_panel_has_every_step(sample_video: Path, tmp_path: Path,
                              monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    run = tmp_path / "r"
    assert surfread(["analyze", str(sample_video), "--out", str(run), "--detector", "blob"]) == 0
    meta = json.loads((run / "diagnostico.json").read_text(encoding="utf-8"))
    assert {"ola", "stance"} <= set(meta)
    marks = tmp_path / "marcas.csv"
    marks.write_text(
        "anotador,clip,maniobra_n,tipo,campo,valor\n"
        f'"A","{sample_video.stem}","1","momento","Punto más bajo","30"\n'
        f'"A","{sample_video.stem}","1","maniobra","tipo","snap"\n',
        encoding="utf-8",
    )
    out = tmp_path / "d.html"
    monkeypatch.setattr(sys, "argv", ["diagnostico.py", "--run", str(sample_video), str(run),
                                      "--marcas", str(marks), "--out", str(out)])  # fmt: skip
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exc.value.code == 0
    page = out.read_text(encoding="utf-8")
    for k in range(1, 9):
        assert f'id="s{k}"' in page
    assert "snap" in page and "data:image/" in page

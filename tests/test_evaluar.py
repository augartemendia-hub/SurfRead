"""eval/evaluar.py: rasterised truth, IoU and a whole run on a synthetic clip."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "evaluar", Path(__file__).resolve().parents[1] / "eval" / "evaluar.py"
)
assert SPEC is not None and SPEC.loader is not None
ev = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ev)


def test_truth_and_iou() -> None:
    polys = [{"clase": "cara", "puntos": [[0, 0], [10, 0], [10, 10], [0, 10]]},
             {"clase": "espuma", "puntos": [[0, 0], [10, 0], [10, 4], [0, 4]]}]  # fmt: skip
    t = ev.truth_masks(polys, 20, 20)
    assert t["espuma"][2, 5] and not t["cara"][2, 5]  # espuma over cara
    assert t["cara"][7, 5] and t["resto"][15, 15]
    assert ev.iou(t["cara"], t["cara"]) == 1.0
    assert np.isnan(ev.iou(np.zeros((3, 3), bool), np.zeros((3, 3), bool)))
    pc = ev.pred_classes(np.ones((4, 4), bool), np.eye(4, dtype=bool))
    assert not (pc["cara"] & pc["espuma"]).any() and not pc["resto"].any()


def test_evaluate_a_clip(sample_video: Path, tmp_path: Path) -> None:
    def half(frame: Any, ctx: dict[str, Any]) -> tuple[Any, Any]:
        h, w = frame.shape[:2]
        cara = np.zeros((h, w), bool)
        cara[h // 2 :] = True
        return cara, np.zeros((h, w), bool)

    import cv2

    h, w = (int(v) for v in (cv2.VideoCapture(str(sample_video)).get(4),
                             cv2.VideoCapture(str(sample_video)).get(3)))  # fmt: skip
    anot = {
        "anotaciones": [
            {
                "clip": "s",
                "frame": 3,
                "poligonos": [
                    {
                        "clase": "cara",
                        "puntos": [[0, h // 2], [w - 1, h // 2], [w - 1, h - 1], [0, h - 1]],
                    }
                ],
            }
        ]
    }
    res = ev.evaluate(anot, {"clips": [{"id": "s", "video": str(sample_video)}]}, half, tmp_path)
    assert res["clips"]["s"]["iou"]["cara"] > 0.95
    assert res["resumen"]["estabilidad"] == 1.0  # the same mask every frame
    assert (tmp_path / "s.mp4").exists() and (tmp_path / "s_00003.jpg").exists()

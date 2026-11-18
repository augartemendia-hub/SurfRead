from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from surfread.cli import main
from surfread.coach.templates import (
    assert_no_numbers,
    phase_entry,
    sequence_analysis,
    user_texts,
    validate,
)
from surfread.coach.traits import NO_EVALUABLE, Trait, TraitsResult
from surfread.config import REPO_ROOT, load_config
from surfread.phases import Phase, Sequence
from surfread.pose import KEYPOINTS, KP
from surfread.report.coach_video import (
    Window,
    draw_elements,
    end_card,
    font,
    freeze_layers,
    part_points,
    wrap,
)
from surfread.synthetic import stick_figure
from surfread.video import probe

EXAMPLE = REPO_ROOT / "docs" / "examples" / "snap_backside_ejemplo.json"


@pytest.fixture()
def cfg() -> dict[str, Any]:
    return load_config("coach")


def test_example_is_valid_and_has_no_numbers() -> None:
    validate(json.loads(EXAMPLE.read_text(encoding="utf-8")))


def test_numbers_are_rejected() -> None:
    bad = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    bad["fases"][0]["explicacion"] = "La cadera baja 12 cm."
    with pytest.raises(ValueError):
        assert_no_numbers(bad)


def _seq() -> Sequence:
    phases = [
        Phase(i + 1, n, i * 10, i * 10 + 9, i * 10 + 5, "t")
        for i, n in enumerate(["compresion", "bottom_turn", "subida_al_labio", "giro", "recepcion"])
    ]
    return Sequence(1, "snap", [1, 2], ["bottom_turn", "snap"], 0, 49, phases)


def test_template_analysis(cfg: dict[str, Any]) -> None:
    traits = TraitsResult(
        {
            (1, 1): [
                Trait("compresion", "cadera_alta_en_compresion", 0.8),
                Trait("brazo_delantero", "brazo_delantero_alto", 0.5),
            ],
            (1, 2): [Trait("peso", "cadera_dentro_de_curva", 0.5)],
            (1, 3): [
                Trait(
                    "brazo_delantero", NO_EVALUABLE, 0.0, "cuerpo invertido: la pose no es fiable"
                )
            ],
            (1, 4): [],
            (1, 5): [
                Trait("recepcion", "recepcion_compacta", 0.9),
                Trait("peso", "peso_fuera_de_curva", 0.1),
            ],  # below min_conf_show: ignored
        }
    )
    a = sequence_analysis(_seq(), traits, "backside", cfg)
    validate(a)
    f = {x["nombre"]: x for x in a["fases"]}
    assert (
        f["compresion"]["titulo"] == "CADERA ALTA" and f["compresion"]["veredicto"] == "mejorable"
    )
    assert len(f["compresion"]["dibujar"]) == 3  # headline's two + the next tag's first
    assert f["subida_al_labio"]["veredicto"] == "no_evaluable"
    assert (
        f["subida_al_labio"]["dibujar"] == []
        and "boca abajo" in f["subida_al_labio"]["explicacion"]
    )
    assert f["giro"]["veredicto"] == "bien"
    assert f["recepcion"]["titulo"] == "RECEPCIÓN COMPACTA"
    assert [x["fotograma_clave"] for x in a["fases"]] == [5, 15, 25, 35, 45]
    r = a["resumen"]
    assert (
        r["clave_para_mejorar"]
        == cfg["templates"]["tags"]["cadera_alta_en_compresion"]["como_mejorar"]
    )
    assert "Recibes el giro con las piernas flexionadas" in r["lo_que_haces_bien"]
    assert a["clip"] == {"maniobra": "snap", "lado": "backside"}


def test_every_template_text_is_number_free(cfg: dict[str, Any]) -> None:
    for tag in cfg["templates"]["tags"]:
        entry = phase_entry(1, "giro", 3, [Trait("g", tag, 0.9)], cfg)
        assert all(not any(c.isdigit() for c in t) for t in user_texts({"fases": [entry]}))


def _kps() -> np.ndarray:
    return stick_figure(200, 300, 200, 0.5)


def test_part_points_follow_the_stance() -> None:
    kps = _kps()
    reg = part_points("brazo_delantero", kps, "regular")
    goofy = part_points("brazo_delantero", kps, "goofy")
    assert reg is not None and goofy is not None
    np.testing.assert_allclose(reg[1], kps[KP["l_wrist"]])
    np.testing.assert_allclose(goofy[1], kps[KP["r_wrist"]])
    kps2 = kps.copy()
    kps2[KP["l_elbow"]] = kps2[KP["l_wrist"]] = np.nan
    assert part_points("brazo_delantero", kps2, "regular") is None


def test_window_and_circle_land_on_the_part() -> None:
    win = Window(100.0, 150.0, 2.0, 400, 600)
    kps = _kps()
    np.testing.assert_allclose(win.to_out(np.array([[110.0, 160.0]])), [[20.0, 20.0]])
    img = np.zeros((600, 400, 3), np.uint8)
    draw_elements(
        img, [{"tipo": "circulo", "parte": "cadera", "color": "rojo"}], kps, "regular", 200, win
    )
    hips = win.to_out((kps[KP["l_hip"]] + kps[KP["r_hip"]]) / 2)
    ys, xs = np.nonzero((img[..., 2] > 200) & (img[..., 1] < 100))  # red pixels (BGR)
    assert xs.size > 50
    assert abs(xs.mean() - hips[0]) < 6 and abs(ys.mean() - hips[1]) < 6


def test_text_layers_draw_accents() -> None:
    assert len(wrap("una frase bastante larga para partir en varias líneas", font(20), 120, 5)) >= 3
    img = np.full((640, 360, 3), 60, np.uint8)
    fase = {
        "titulo": "RECEPCIÓN COMPACTA",
        "veredicto": "bien",
        "explicacion": "Bajas con las piernas flexionadas y absorbes la salida del giro.",
        "como_mejorar": "Mantén la compresión.",
    }
    out = freeze_layers(
        img, "5 · RECEPCIÓN", "SNAP · BACKSIDE", fase, [("Ojo aquí", (180, 300), "amarillo")]
    )
    assert out.shape == img.shape and not np.array_equal(out, img)
    card = end_card(
        img,
        "SNAP · BACKSIDE",
        {"resumen": {"lo_que_haces_bien": ["Bien"], "clave_para_mejorar": "Baja la cadera."}},
    )
    assert card.shape == img.shape


def test_coach_video_on_synthetic_clip(
    sample_video: Path, tmp_path: Path, cfg: dict[str, Any]
) -> None:
    out = tmp_path / "r"
    assert main(["analyze", str(sample_video), "--out", str(out), "--detector", "blob"]) == 0
    coach = json.loads((out / "coach.json").read_text())
    phases = json.loads((out / "phases.json").read_text())
    n_phases = sum(len(s["phases"]) for s in phases["sequences"])
    for item in coach["analisis"]:
        assert item["fuente"] == "plantillas"
        validate(item["analisis"])
    info = probe(sample_video)
    video = probe(out / "coach.mp4")
    fps = info.fps
    rc = cfg["render"]
    ride = phases["sequences"][-1]["end_frame"] - phases["sequences"][0]["start_frame"] + 1
    expected = (
        ride
        + n_phases * round(rc["freeze_s"] * fps)
        + len(coach["analisis"]) * round(rc["end_card_s"] * fps)
    )
    assert abs(video.frame_count - expected) <= ride  # whole ride plays, plus freezes and cards
    assert video.frame_count >= n_phases * round(rc["freeze_s"] * fps)
    assert Image.open(out / "coach.gif").n_frames > n_phases
    pngs = list((out / "debug").glob("coach_*.png"))
    assert len(pngs) == n_phases + len(coach["analisis"])
    assert len(KEYPOINTS) == 26


def test_clean_text_maps_and_drops_emojis() -> None:
    from surfread.report.coach_video import clean_text

    assert clean_text("BIEN ✅") == "BIEN ✓"
    assert clean_text("Fallo ❌ aquí") == "Fallo ✗ aquí"
    assert clean_text("Genial 💪🌊 sigue así 👀") == "Genial sigue así"
    assert clean_text("Recepción → compacta ✓") == "Recepción → compacta ✓"

"""M4 manoeuvre labelling uses rules only unless the VLM is explicitly enabled."""

import pytest

from surfread.cli import build_parser, use_maneuver_vlm
from surfread.config import load_config


def test_default_config_is_off() -> None:
    assert use_maneuver_vlm(load_config("vlm")) is False


@pytest.mark.parametrize(
    ("cfg_value", "choice", "expected"),
    [
        (False, None, False),
        (True, None, True),
        ("on", None, True),
        (False, "on", True),
        (True, "off", False),
    ],
)
def test_choice_overrides_config(cfg_value: object, choice: str | None, expected: bool) -> None:
    assert use_maneuver_vlm({"maneuvers": cfg_value}, choice) is expected


def test_unknown_mode_raises() -> None:
    with pytest.raises(ValueError):
        use_maneuver_vlm({"maneuvers": "maybe"})


def test_cli_flag() -> None:
    args = build_parser().parse_args(["analyze", "x.mp4", "--out", "o", "--maneuver-vlm", "on"])
    assert args.maneuver_vlm == "on"
    args = build_parser().parse_args(["analyze", "x.mp4", "--out", "o"])
    assert args.maneuver_vlm is None

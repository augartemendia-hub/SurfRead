from __future__ import annotations

from pathlib import Path

import pytest

from surfread.synthetic import make_clip


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic clip generated once per test session (videos are never committed)."""
    return make_clip(tmp_path_factory.mktemp("fixtures") / "sample.mp4")


@pytest.fixture(autouse=True)
def _no_vlm_uploads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never send frames to the Anthropic API, whatever is in .env."""
    monkeypatch.setenv("SURFREAD_VLM", "off")

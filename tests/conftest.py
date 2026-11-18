from __future__ import annotations

from pathlib import Path

import pytest

from surfread.synthetic import make_clip


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic clip generated once per test session (videos are never committed)."""
    return make_clip(tmp_path_factory.mktemp("fixtures") / "sample.mp4")

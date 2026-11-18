"""Static HTML report rendering (Jinja2)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from jinja2 import Environment, PackageLoader, select_autoescape

from surfread import __version__
from surfread.video import VideoInfo


def _env() -> Environment:
    return Environment(
        loader=PackageLoader("surfread.report", "templates"),
        autoescape=select_autoescape(["html", "j2"]),
    )


def render_report(info: VideoInfo, out_dir: Path) -> Path:
    """Render ``index.html`` for ``info`` into ``out_dir`` and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    html = (
        _env()
        .get_template("index.html.j2")
        .render(
            info=info,
            version=__version__,
            generated=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        )
    )
    path = out_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return path

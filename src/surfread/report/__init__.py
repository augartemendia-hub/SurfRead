"""Static HTML report rendering (Jinja2)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from jinja2 import Environment, PackageLoader, select_autoescape

from surfread import __version__
from surfread.maneuvers import LABEL_COLORS, ManeuverResult, timeline_dict
from surfread.pose import PoseResult
from surfread.technique import TechniqueResult, technique_dict
from surfread.track import TrackingResult
from surfread.video import VideoInfo
from surfread.wave import WaveResult


def _env() -> Environment:
    return Environment(
        loader=PackageLoader("surfread.report", "templates"),
        autoescape=select_autoescape(["html", "j2"]),
    )


def _rel(path: Path | None, base: Path) -> str | None:
    return None if path is None else path.relative_to(base).as_posix()


def render_report(
    info: VideoInfo,
    out_dir: Path,
    tracking: TrackingResult | None = None,
    pose: PoseResult | None = None,
    wave: WaveResult | None = None,
    maneuvers: ManeuverResult | None = None,
    technique: TechniqueResult | None = None,
    gif: Path | None = None,
    peaks: dict[int, Path] | None = None,
    pose_note: str | None = None,
) -> Path:
    """Render ``index.html`` for ``info`` into ``out_dir`` and return its path.
    ``pose_note``: why the pose was skipped (surfer too small), shown in the report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    html = (
        _env()
        .get_template("index.html.j2")
        .render(
            info=info,
            tracking=tracking,
            pose=pose,
            pose_note=pose_note,
            wave=wave,
            gif=_rel(gif, out_dir),
            peaks={k: _rel(v, out_dir) for k, v in (peaks or {}).items()},
            man=maneuvers,
            timeline=timeline_dict(maneuvers, out_dir) if maneuvers is not None else None,
            label_colors=LABEL_COLORS,
            tech=(
                {it["index"]: it for it in technique_dict(technique)["items"]}
                if technique is not None
                else {}
            ),
            tech_meta=technique_dict(technique) if technique is not None else None,
            wave_links=(
                {
                    "video": _rel(wave.wave_video, out_dir),
                    "trajectory": _rel(wave.trajectory_png, out_dir),
                    "overview": _rel(wave.overview, out_dir),
                    "csv": _rel(wave.wave_csv, out_dir),
                }
                if wave is not None
                else {}
            ),
            pose_summary=pose.summary() if pose is not None else {},
            pose_links=(
                {
                    "video": _rel(pose.pose_video, out_dir),
                    "signals": _rel(pose.signals_png, out_dir),
                    "overview": _rel(pose.overview, out_dir),
                    "pose_csv": _rel(pose.pose_csv, out_dir),
                    "signals_csv": _rel(pose.signals_csv, out_dir),
                }
                if pose is not None
                else {}
            ),
            links=(
                {
                    "crop": _rel(tracking.crop_video, out_dir),
                    "overlay": _rel(tracking.overlay_video, out_dir),
                    "csv": _rel(tracking.track_csv, out_dir),
                    "overview": _rel(tracking.overview, out_dir),
                    "crop_overview": _rel(tracking.crop_overview, out_dir),
                }
                if tracking is not None
                else {}
            ),
            version=__version__,
            generated=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        )
    )
    path = out_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return path

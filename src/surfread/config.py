"""Loading of YAML configuration files from the repository ``config/`` folder."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
"""Repository root (``src/surfread/config.py`` → two levels up from the package)."""


def config_dir() -> Path:
    """Directory holding the YAML configs (``SURFREAD_CONFIG_DIR`` overrides the default)."""
    override = os.environ.get("SURFREAD_CONFIG_DIR")
    return Path(override) if override else REPO_ROOT / "config"


def load_config(name: str, directory: Path | None = None) -> dict[str, Any]:
    """Load ``<directory>/<name>.yaml`` as a dict.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file does not contain a mapping.
    """
    path = (directory or config_dir()) / f"{name}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def resolve_repo_path(path: str | Path) -> Path:
    """Resolve a config path: absolute paths are kept, relative ones are repo-relative."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p

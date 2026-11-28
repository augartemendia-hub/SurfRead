# CLAUDE.md – SurfRead

## Project
SurfRead analyses surf technique from ocean videos: detect/track surfer → pose → wave understanding → manoeuvre recognition → per-manoeuvre tips → HTML report. See SPEC.md for scope and milestones.

## Hard rules
- Work ONLY inside this repository folder. Never read or write anything outside it.
- Never commit videos, model weights, API keys or personal data. Keep them in `data/` and `models/` (both git-ignored). Read secrets from `.env`.
- Only use videos the owner has rights to (own footage, or surfers who signed `docs/consentimiento_grabacion.md`).
  Do not download videos from YouTube or competition broadcasts yourself.
- Open-licence exception: videos under CC0, unambiguous public domain or CC BY (not BY-SA, NC or ND;
  no stock sites whose terms forbid or omit AI training) may be used for training, evaluation and
  publication. Download only with the owner's OK, store them in `data/abiertos/` and record source,
  licence, author (attribution for CC BY) and SHA-1 in `data/abiertos/SOURCES.md`. If in doubt, discard.
- Research exception (third-party footage, e.g. WSL, Hugging Face `2nzi/surf-maneuvers`): ONLY for internal
  evaluation/training, stored in `data/external/` (git-ignored), with its source noted in `data/external/SOURCES.md`.
  Never redistribute it, and never put it (or frames, crops or outputs derived from it) in `docs/`, the README,
  published reports, the dataset release or paper figures. The main dataset and every published figure use own
  or consented footage only.
- One milestone at a time (SPEC.md). A milestone is done only when `make check` passes and the sample report renders.

## Stack
- Python 3.11, managed with `uv`. Package in `src/surfread/`, CLI entry point `surfread`.
- Detection/tracking: `ultralytics` YOLO + ByteTrack. Pose: RTMPose (`rtmlib`) with MediaPipe as fallback.
- Video I/O: `opencv-python`, `ffmpeg`. Data: `numpy`, `pandas`. Report: Jinja2 → static HTML.
- VLM labelling and tips: Anthropic API (`anthropic` SDK), model from `SURFREAD_VLM_MODEL` env var.
- Tests: `pytest`. Lint/format: `ruff`. Types: `mypy --strict` on `src/`.

## Layout
```
src/surfread/
  cli.py          # surfread analyze <video> --out <dir>
  track.py        # detection + tracking + crop
  pose.py         # pose estimation per frame
  wave.py         # whitewater/lip segmentation, camera-motion compensation
  maneuvers/
    rules.py      # geometric rule labeller
    vlm.py        # vision-language labeller
    merge.py      # agreement / review queue
  technique.py    # per-manoeuvre pose metrics + tips
  report/         # Jinja templates, HTML report
tests/            # unit tests + golden tests on tests/fixtures (tiny synthetic clips)
data/  models/    # git-ignored
```

## Working style
- Small, testable modules with type hints and docstrings.
- Prefer deterministic, explainable logic; every rule threshold lives in `config/rules.yaml`, not hard-coded.
- Self-check visually: render key frames with overlays to `out/debug/` and inspect them before declaring a milestone done.
- Keep context small: don't read large binaries; use `/clear` between milestones.
- Commit after each milestone with a clear message.

## Commands
- `make check` → ruff + mypy + pytest
- `surfread analyze tests/fixtures/sample.mp4 --out out/sample` → must produce `out/sample/index.html`

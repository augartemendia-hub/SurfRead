# SurfRead

**AI surf technique analysis from any ocean video.**

Upload a video of a surf session (phone, camera or drone). SurfRead finds the surfer, tracks their body pose, recognises each manoeuvre (take-off, bottom turn, top turn, cutback…) and gives you concrete, per-manoeuvre tips to improve.

> Status: phase A complete – working prototype. Built with [Claude Code](https://claude.com/claude-code).

---

## What it does

```
Ocean video
   │
   ▼
1. Detect & track the surfer        (YOLO + tracker → zoomed crop)
2. Estimate body pose per frame     (RTMPose / MediaPipe)
3. Understand the wave              (whitewater + lip segmentation, camera-motion compensation)
4. Recognise manoeuvres             (geometric rules + vision-language model, cross-checked)
5. Analyse technique                (pose metrics per manoeuvre)
6. Report                           (wave timeline, annotated key frames, 2–3 tips per manoeuvre)
```

## Example output

![Animated SurfRead analysis of the synthetic demo clip](docs/sample.gif)

The GIF shows the lip line (red), the tracked surfer with their pose skeleton, the
camera-compensated path (cyan) and a banner with the manoeuvre being performed.

**Sample report:** [`docs/sample/index.html`](docs/sample/index.html) – a complete
report (summary, manoeuvre timeline, annotated key frames, 2–3 technique tips per
manoeuvre that quote the measured values, metrics table and analysis details).
Download the folder and open `index.html` in a browser.

> The example is generated from the **synthetic** demo clip (`make docs`), a stick-figure
> surfer drawn by `scripts/make_fixture.py`, so the repository contains no real footage
> or personal data. Run SurfRead on your own clip to get the same report for a real ride.

### What the report contains

| Section | From |
|---|---|
| Ride summary + animated GIF | all stages |
| Manoeuvre timeline, labels, review status | geometric rules + VLM, cross-checked (M4) |
| Annotated key moment and key frames per manoeuvre | tracking, pose, lip line (M1–M3) |
| 2–3 tips per manoeuvre with the measured values | pose metrics vs your own trimming baseline (M5) |
| Metrics table | knee bend, hip drop/extension, torso lean, shoulder rotation, stance width |
| Analysis details (collapsible) | tracking, pose, wave, camera motion, debug videos |

## Why it's different

Most surf video-analysis systems live in wave pools, with fixed cameras and identical, repeatable waves. SurfRead targets the **open ocean**: any beach, any wave, a handheld or drone video.

## Self-labelling manoeuvre dataset

There is no reliable public dataset of labelled surf manoeuvres, so SurfRead builds its own:

1. **Geometric rules** label each turn from *where* it happens on the wave (bottom, lip, shoulder, whitewater) and *how* it turns (angle, radius, direction relative to the breaking section).
2. **A vision-language model** labels the same manoeuvre independently from key frames.
3. When both agree, the label is accepted. Disagreements go to a short human review queue.
4. The resulting dataset trains a lightweight classifier on pose + trajectory sequences (phase B).

| Manoeuvre | Where on the wave | Turn / signal |
|---|---|---|
| Take-off | Start of ride | Pose goes from lying (horizontal torso) to standing |
| Bottom turn | Base of the wave | Direction changes from going down to going up the face |
| Top turn / snap | Near the lip | Sharp turn > 90° back down (short radius = snap) |
| Cutback | Shoulder, away from whitewater | Wide ~180° turn back towards the breaking section |
| Floater | On top of lip / whitewater | Horizontal travel over the breaking section |
| Aerial | Above the lip line | Surfer and board leave the water |
| Tube | Inside the curl | Surfer partially occluded by the wave |

## Quick start

```bash
git clone https://github.com/augartemendia-hub/surfread
cd surfread
uv sync --extra ml                       # YOLO + ByteTrack, RTMPose (onnxruntime)
uv run surfread analyze my_wave.mp4 --out report/
open report/index.html
```

The RTMPose model (`rtmpose-m` Halpe26 ONNX from OpenMMLab) goes in
`models/rtmpose/rtmpose-m-halpe26-256x192.onnx`; YOLO weights are fetched into `models/`.

**Optional VLM cross-check and friendlier tips.** Manoeuvre labels are confirmed by Claude
from 3–5 key frames per manoeuvre, and tips are rewritten (keeping every measured value).
Either put `ANTHROPIC_API_KEY=...` in `.env` (see `.env.example`), or run `ant auth login`
and pass `--vlm on`. The model comes from `SURFREAD_VLM_MODEL`. Disagreements between the
rules and the VLM are queued in `data/review_queue.jsonl` for a human label.
`SURFREAD_VLM=off` (or `--vlm off`) never sends any frame.

| Command | What it does |
|---|---|
| `make check` | ruff + mypy + pytest (never calls the VLM) |
| `make sample` | analyse the synthetic clip into `out/sample/` |
| `make docs` | rebuild the README example in `docs/` |

All thresholds live in `config/*.yaml` (tracking, pose, wave, rules, VLM, technique, report).

## Roadmap

- [x] **Phase A** – end-to-end pipeline, rule + VLM manoeuvre labels, HTML report
- [ ] **Phase B** – self-labelled dataset and trained manoeuvre classifier
- [ ] **Phase C** – wave reading: suggest the line you could have taken (drone footage)
- [ ] **Phase D** – competition assistant: estimated score range with explanation

## Data & privacy

Only use videos you own or have permission to use. Videos are processed locally; nothing is uploaded except the key frames sent to the vision-language model for labelling and tips.

## License

Copyright (c) 2026 The SurfRead authors. SurfRead's code is released under the **GNU Affero General Public License v3.0 or later**
(`LICENSE`), because it uses Ultralytics YOLO (AGPL-3.0).

- Not covered: model weights in `models/` and videos in `data/`. The trained manoeuvre and
  wave models are not distributed (they were trained on third-party research footage).
- Third-party models keep their own licences (SAM 2, DINOv2, Depth Anything V2 Small, CLIPSeg:
  Apache-2.0; VideoMAE: CC BY-NC 4.0; RTMPose via rtmlib: Apache-2.0). Details and what each
  allows: `docs/licencias.md`.

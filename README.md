# SurfRead

**AI surf technique analysis from any ocean video.**

Upload a video of a surf session (phone, camera or drone). SurfRead finds the surfer, tracks their body pose, recognises each manoeuvre (take-off, bottom turn, top turn, cutback…) and gives you concrete, per-manoeuvre tips to improve.

> Status: early prototype (phase A). Built with [Claude Code](https://claude.com/claude-code).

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

_Coming soon: GIF of an analysed wave and a sample report._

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
uv sync --extra ml                       # YOLO + ByteTrack (ultralytics); plain `uv sync` for dev only
surfread analyze my_wave.mp4 --out report/
open report/index.html
```

## Roadmap

- [ ] **Phase A** – end-to-end pipeline, rule + VLM manoeuvre labels, HTML report
- [ ] **Phase B** – self-labelled dataset and trained manoeuvre classifier
- [ ] **Phase C** – wave reading: suggest the line you could have taken (drone footage)
- [ ] **Phase D** – competition assistant: estimated score range with explanation

## Data & privacy

Only use videos you own or have permission to use. Videos are processed locally; nothing is uploaded except the key frames sent to the vision-language model for labelling and tips.

## License

MIT

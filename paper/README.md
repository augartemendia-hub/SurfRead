# Paper (Engineering Applications of Artificial Intelligence, Elsevier)

Target (chosen 2026-11-30): *Engineering Applications of Artificial Intelligence* (Elsevier,
JCR Q1, hybrid; publishing without open access is free, and open access is covered by the
CRUE–Elsevier agreement 2025–2028 for eligible hybrid journals: check with the UNAV library).
Alternative with the same template: *Expert Systems with Applications*. Framing: explainable,
wave-aware system plus an honest benchmark; no accuracy claim over learned models (see the
memory "paper scope": paper 2 with new data aims higher).

- `main.tex`: manuscript, `elsarticle` class (CTAN, LPPL; tectonic fetches it), numbered
  references (`elsarticle-num`), highlights and keywords in the front matter.
- `refs.bib`: references, all checked against the publisher / DOI record (2026-11-30).
- `figs/`: figures. Only own, consented or open (CC0 / CC BY) footage. Images of people are not
  committed (git-ignored); keep them local or in Overleaf.
- `[TODO]` in red marks what needs the own dataset or a check.

Build (needs a LaTeX distribution, e.g. `brew install tectonic`):

    cd paper && tectonic main.tex

Or upload the folder to Overleaf (Elsevier article template, or just upload these files).

## Planned figures (own Zarautz / Video_3-4 footage, or open clips with attribution)

1. Qualitative wave detection: 6-8 frames (big, small, aerial, whitewater) with face, foam,
   crest and base drawn.
2. Method comparison on the same frames: colour, CLIPSeg, learned segmenter, SurfRead.
3. One ride end to end: trajectory on the face + manoeuvre timeline with key frames and the
   rule's reason for each label.
4. Failure cases: tiny surfer (trajectory only), diagonal drone wave (Aerial Surfing, CC BY 3.0,
   Daniel Peckham), foam marked on the open face.

## Planned experiment: sensitivity to resolution and frame rate

On the Zarautz clips with a clearly visible surfer: analyse each at 1080p, 720p and 480p and at
30 and 15 fps; measure surfer detection, wave (crest found, line agreement with the 1080p/30 run)
and manoeuvres (same labels and times). First data point (1DA12D54): 4K/60 vs 1080p/30 gave the
same result (detection 97 % vs 98 %, crest 100 %, cutback at 1.5 vs 1.4 s), 8 times faster.
Goal: the minimum recording quality a coach needs.

## Regenerating the figures (images of people, not committed)

    # high-resolution wave render: set render.video_width_px: 1280 in config/wave.yaml, then
    uv run surfread analyze data/propios/<clip>.<ext> --out out/figuras/<clip> --board off --coach-vlm off
    # restore video_width_px: 360 afterwards
    uv run python eval/figuras.py cuadricula MAH00012:4.7:bottom_turn F253D005_a:6.8:top_turn \
        MAH00012:12.0:snap A03CDBD5-0919-4B95-8819-039269C151DC:3.1:snap \
        MAH00012:5.8:roundhouse_cutback F253D005_a:9.4:re-entry 2:1.6:aerial \
        A03CDBD5-0919-4B95-8819-039269C151DC:8.4:aerial 2:0.7:bottom_turn
    uv run python eval/figuras.py recorrido MAH00012 --t aerial=14.0 --t "snap#1=9.4"   # aerial at the lip; first snap once the surfer is back in frame

## Pending at the end (TODOs in main.tex)

1. Author block: department, address, e-mail, co-authors (`\cortext`, `\affiliation`).
2. Own dataset: second annotator (package ready: `data/segundo_anotador/para_el_entrenador.zip`;
   score with `eval/acuerdo_anotadores.py`) and wave IoU on ~100 own frames.
3. Acknowledgment: coach annotators and the surfers who consented to be filmed.

Done 2026-11-30: CVsports 2023–2026 and MMSports checked (no surfing paper; river-surfing pose
paper added), references verified, long URL fixed, journal chosen, resolution experiment
(`eval/resolucion.py`).
    # explainable-AI figure (heat maps on own clips), then stack the three VideoMAE strips:
    uv run python eval/explicar_video.py --root data/propios_clips --cache out/propios_clips

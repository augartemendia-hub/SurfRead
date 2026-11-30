# Paper (IEEE TCSVT draft)

- `main.tex`: manuscript, IEEEtran journal template v1.8b (CTAN, LPPL licence: `IEEEtran.cls`,
  `IEEEtran.bst`). `plantilla_bare_jrnl.tex` is the untouched IEEE example, for reference.
- `refs.bib`: references; entries marked "TODO verify" come from search results.
- `figs/`: figures. Only own, consented or open (CC0 / CC BY) footage. Images of people are not
  committed (git-ignored); keep them local or in Overleaf.
- `[TODO]` in red marks what needs the own dataset or a check.

Build (needs a LaTeX distribution, e.g. `brew install tectonic`):

    cd paper && tectonic main.tex

Or upload the folder to Overleaf (choose the IEEE journal template or just upload these files).

## Planned figures (own Zarautz / Video_3-4 footage, or open clips with attribution)

1. Qualitative wave detection: 6-8 frames (big, small, aerial, whitewater) with face, foam,
   crest and base drawn.
2. Method comparison on the same frames: colour, CLIPSeg, learned segmenter, SurfRead.
3. One ride end to end: trajectory on the face + manoeuvre timeline with key frames and the
   rule's reason for each label.
4. Failure cases: tiny surfer (trajectory only), diagonal drone wave (Aerial Surfing, CC BY 3.0,
   Daniel Peckham), foam marked on the open face.

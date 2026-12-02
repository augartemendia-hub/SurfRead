# Annotations of the own rides (Zarautz)

Annotations made by a surf coach on 22 own, consented rides filmed at Zarautz (Spain), used in
the SurfRead paper. **No images are included**: the footage shows people and is not
redistributed. Clip names are the file stems of the videos (`C0C0FE5F_a` is the first 12 s of its
video, `F253D005_a` / `_b` the two rides of one video). Annotations of third-party footage are
never included.

Licence: CC BY 4.0 (the code of the repository is AGPL-3.0).

| File | Content |
|---|---|
| `anotacion_propios_Axier.csv` | 110 manoeuvres on the whole rides: `clip, n, maniobra, inicio_s, fin_s, resultado, confianza, notas, anotador` (times in seconds from the start of the clip). |
| `anotacion_propios_Axier_revisada.csv` | The same plus 11 manoeuvres the coach accepted in the blind mixed review (`notas`: "añadida tras revisión ciega"). The paper's main results use the original file. |
| `anotacion_spray_Axier.json` | Spray of the 44 top-of-wave turns, judged without the label: per turn, `spray` (sí / no hay spray / no se ve / blank) and per frame (`frame`, `t`) the spray polygons in video pixels. |
| `anotacion_ola_propios_Axier.json` | Polygons of the surfed wave on 107 frames (5 per ride): `clase` cara (unbroken face) or espuma (its foam), points in video pixels. |
| `revision_segmentos_Axier.json` | Blind mixed review: 33 SurfRead segments and 33 of the coach's own manoeuvres, shuffled, with the coach's answer (`respuesta`: sí / no / dudoso) and label (`maniobra`). `fuente` tells which is which. |

Manoeuvre names (`maniobra`): `take_off`, `bottom_turn`, `top_turn`, `snap`, `re_entry`,
`closeout_re_entry`, `cutback`, `roundhouse_cutback`, `carve`, `floater`, `aerial`, `giro`
(plain linking turn), `otra`, `sin_anotar`. The paper's classes group them: take-off, bottom turn,
turn at the top (top turn, snap, re-entry), cutback (cutback, roundhouse, carve), aerial, floater,
linking turn.

To reproduce the paper's tables, copy these files to `data/labels/` and run the scripts in
`eval/` (see `eval/RESULTADOS.md`); the pipeline outputs of the rides (`out/propios/`) have to be
regenerated from the videos.

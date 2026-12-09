# Annotations of the own rides (Zarautz)

Annotations made by two surf coaches (Axier, the first; Fran Previtera, the second) on own,
consented rides filmed at Zarautz (Spain), used in the SurfRead paper. **No images are included**: the footage shows people and is not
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
| `anotacion_propios_Fran.csv` | Second coach, blind to SurfRead and to the first coach, on 12 of the 22 rides: `Ola, N.º, Maniobra, Inicio (s), Fin (s), Spray, Seguridad, Notas`. `Ola` is `ola_NN`; `mapa_olas_propios_Fran.csv` maps it to the video. |
| `anotacion_propios_Fran.json` | The same as saved by the labelling page, plus the second coach's answers on eleven plain-language statements of the rules (`definiciones`). |
| `anotacion_nuevos_Fran.csv` / `.json` | Second coach on the 13 new videos (filmed 1 and 3 Dec 2026, scored with the rules frozen), same columns; `Ola` is `nueva_NN`, mapped by `mapa_olas_nuevos.csv` (`IMG_39xx`: low and intermediate surfers; `SR_0x`: medium-high to high). |
| `anotacion_nuevos_Axier.csv` / `.json` | First coach on the 3 skilled new rides (`nueva_11`–`nueva_13`), blind to SurfRead and to the second coach; same columns. |
| `explicaciones_segmentos.json` | The 42 SurfRead segments shown for judging (stratified by label, seed 0): ride, label, times and the reasons as shown, in Spanish. |
| `juicio_explicaciones_Fran.json` | Second coach's judgement of each segment: `etiqueta` (si / otra + `otra` / ninguna), `razon` (si / en_parte / no: does the reason describe the video?), `ayuda` (si / no: does it help to tell if the label is right?), `nota`. |
| `revision_segmentos_Axier.json` | Blind mixed review: 33 SurfRead segments and 33 of the coach's own manoeuvres, shuffled, with the coach's answer (`respuesta`: sí / no / dudoso) and label (`maniobra`). `fuente` tells which is which. |

Manoeuvre names (`maniobra`): `take_off`, `bottom_turn`, `top_turn`, `snap`, `re_entry`,
`closeout_re_entry`, `cutback`, `roundhouse_cutback`, `carve`, `floater`, `aerial`, `giro`
(plain linking turn), `otra`, `sin_anotar`. The paper's classes group them: take-off, bottom turn,
turn at the top (top turn, snap, re-entry), cutback (cutback, roundhouse, carve), aerial, floater,
linking turn.

To reproduce the paper's tables, copy the first coach's files to `data/labels/`, the second
coach's to the paths the scripts read (`data/segundo_anotador/segundo_anotador.csv` and
`mapa_videos.csv`; `data/nuevos_anotacion/nuevos_fran.csv` and `mapa_videos.csv`;
`data/explicaciones/explicaciones_fran.json`), and run the scripts in `eval/` (see
`eval/RESULTADOS.md`); the pipeline outputs of the rides (`out/propios/`) have to be
regenerated from the videos.

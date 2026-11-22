# Detección de la ola: resultados por etapa

Cada etapa se mide igual (`eval/evaluar.py`, etapa 1) sobre el conjunto de evaluación
(`eval/conjunto.json`). Una técnica que no mejora la métrica se elimina del código.

- **IoU ola**: la ola que surfea (cara + espuma sobre ella): polígonos cara ∪ espuma del
  dueño (70 fotogramas) y banda entre la cresta y la base que dibujó
  (`data/labels/ola_dibujada_Axier.csv`, 37 fotogramas de 4 vídeos); 107 fotogramas en total.
- **IoU espuma**: la espuma de la ola que surfea (polígonos del dueño, `data/labels/anotacion_ola_Axier.json`, 70 fotogramas de 7 clips). La espuma de otras olas es "resto".
- **Estabilidad temporal**: IoU medio entre las máscaras de fotogramas seguidos (1 = no
  parpadea). Ojo: un método que no detecta nada también es "estable".

| Etapa | IoU ola | IoU espuma | Estabilidad temporal | Tiempo / frame | ¿Se queda? |
|---|---|---|---|---|---|
| 0 · Auditoría y limpieza | — | — | — | — | — (sin métrica todavía) |
| 1 · Línea base: color (cara = blob verde/turquesa, espuma = brillante y poco saturada) | 0,36 | 0,36 | 0,90 | 23 ms | sí (referencia) |

## Etapa 0 · Auditoría (2026-11-22)

Cómo se detectaba la ola antes de empezar: color HSV por fotograma (espuma = brillante y
poco saturada; cara = el blob verde/turquesa más grande, tono fijo 78-100), labio = borde
superior de la cara ajustado con una parábola, franjas de espuma para quedarse con la de la
ola del surfista, cámara con Lucas-Kanade + RANSAC "detrás del labio". Sin modelos ni
prompts de texto. Medido contra las crestas dibujadas por el dueño
(`data/labels/ola_dibujada_Axier.csv`, 37 fotogramas de 4 vídeos): con el seguidor del
labio que se quita aquí, 65 % de fotogramas a menos de 0,3 cuerpos; sin base.

### Código eliminado

| Qué | Por qué |
|---|---|
| SAM de ola R5 (`src/surfread/wave_sam.py`, `--wave-sam`, `sam` en `config/wave.yaml`, `sam_overrides` y `rules_for_wave` en reglas, opción de `eval_hf`, `tests/test_wave_sam.py`) | Prompts sacados de las máscaras de color: si el color falla, SAM también. No mejoró la evaluación interna (R5) y estaba apagado. La etapa 4 lo rehace guiado por el surfista. `sam.py` se queda (lo usa la tabla). |
| Seguidor del labio y reglas encadenadas (sin commit: `LipTracker`, cara abierta, confianza en la cara verde, base por percentil, final de vídeo y giro en espuma en las reglas) | Muchas reglas con umbrales duros que interactúan; cada ajuste arreglaba unos fotogramas y rompía otros. Se reintroducirá solo lo que mejore la métrica nueva. |
| Horizonte (`horizon_row`, `horizon` en `WaveResult`, columna `horizon_y`, fila del informe, sección `horizon`) | Solo se usaba para una estadística del informe. La etapa 2 lo rehace y le da uso. |

Se mantiene como línea base: espuma por color (umbral relativo al agua), cara por tono fijo,
franjas de espuma, labio por parábola, cámara actual. La dirección de la ola por el lado de
la espuma (4/4 vídeos correctos según el dueño) se queda: no es detección de la ola.

## Etapa 1 · Conjunto de evaluación y línea base (2026-11-22)

7 clips: 2 propios (Video_3, Video_4), 3 del dataset abierto de uso interno (contraluz,
ola hueca, mucha espuma) y 2 de retransmisión de uso interno (Video_1, Video_2, solo con
líneas). Línea base por clip, IoU ola: Video_3 0,17 · Video_4 0,34 · Video_1 0,57 ·
Video_2 0,60. Estabilidad: 0,89-0,93 salvo el contraluz (0,39, parpadea). En las caras
azul oscuro (vídeos 3 y 4) el color casi no encuentra la cara y toma la espuma de las
olas de detrás y de delante.

Con los polígonos del dueño (70 fotogramas) más las líneas (37), la línea base queda:

| Clip | IoU ola | IoU cara | IoU espuma | Estabilidad |
|---|---|---|---|---|
| Video_3 (propio) | 0,18 | 0,14 | 0,17 | 0,91 |
| Video_4 (propio) | 0,33 | 0,00 | 0,52 | 0,89 |
| contraluz (interno) | 0,00 | 0,00 | 0,00 | 0,39 |
| ola hueca (interno) | 0,51 | 0,34 | 0,47 | 0,90 |
| mucha espuma (interno) | 0,22 | 0,03 | 0,24 | 0,91 |
| Video_1 (interno) | 0,53 | 0,34 | 0,50 | 0,91 |
| Video_2 (interno) | 0,64 | 0,30 | 0,64 | 0,93 |
| **Total** | **0,36** | | **0,36** | **0,90** |

A contraluz no detecta nada (la espuma dorada no pasa los umbrales y la cara no es verde).
En Video_4 la "cara" que encuentra es el mar de detrás: IoU cara 0,00.

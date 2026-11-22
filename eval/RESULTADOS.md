# Detección de la ola: resultados por etapa

Cada etapa se mide igual (`eval/evaluar.py`, etapa 1) sobre el conjunto de evaluación
(`eval/conjunto.json`). Una técnica que no mejora la métrica se elimina del código.

- **IoU ola**: la ola que surfea (cara + espuma sobre ella) frente a la banda entre la
  cresta y la base dibujadas por el dueño (`data/labels/ola_dibujada_Axier.csv`, 37
  fotogramas de 4 vídeos); con la anotación por polígonos, cara ∪ espuma.
- **IoU espuma**: la espuma de la ola que surfea (polígonos, `scripts/anotar_ola.py`), pendiente de anotar. La espuma de otras olas es "resto".
- **Estabilidad temporal**: IoU medio entre las máscaras de fotogramas seguidos (1 = no
  parpadea). Ojo: un método que no detecta nada también es "estable".

| Etapa | IoU ola | IoU espuma | Estabilidad temporal | Tiempo / frame | ¿Se queda? |
|---|---|---|---|---|---|
| 0 · Auditoría y limpieza | — | — | — | — | — (sin métrica todavía) |
| 1 · Línea base: color (cara = blob verde/turquesa, espuma = brillante y poco saturada) | 0,39 | pendiente | 0,90 | 23 ms | sí (referencia) |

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

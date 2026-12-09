# Detección de la ola: resultados por etapa

Cada etapa se mide igual (`eval/evaluar.py`, etapa 1) sobre el conjunto de evaluación
(`eval/conjunto.json`). Una técnica que no mejora la métrica se elimina del código.

- **IoU ola**: la ola que surfea (cara + espuma sobre ella): polígonos cara ∪ espuma del
  dueño (70 fotogramas) y banda entre la cresta y la base que dibujó
  (`data/labels/ola_dibujada_Axier.csv`, 37 fotogramas de 4 vídeos); 107 fotogramas en total.
- **IoU espuma**: la espuma de la ola que surfea (polígonos del dueño, `data/labels/anotacion_ola_Axier.json`, 70 fotogramas de 7 clips). La espuma de otras olas es "resto".
- **Estabilidad temporal**: IoU medio entre las máscaras de fotogramas seguidos (1 = no
  parpadea). Ojo: un método que no detecta nada también es "estable".
- **Saltos** (desde la etapa 5): % de fotogramas donde la ola cambia más de una décima
  (IoU < 0,9) o su espuma más de la mitad (IoU < 0,5) respecto al anterior, y lo que cambia
  ocupa más del 1 % de la imagen (las motas de espuma que parpadean no cuentan).
- **Error líneas** (desde la etapa 5): distancia de la cresta y la base dibujadas por el dueño
  al borde de arriba y de abajo de la ola predicha, en alturas del surfista (máx. 1).

| Etapa | IoU ola | IoU espuma | Estabilidad temporal | Tiempo / frame | ¿Se queda? |
|---|---|---|---|---|---|
| 0 · Auditoría y limpieza | — | — | — | — | — (sin métrica todavía) |
| 1 · Línea base: color (cara = blob verde/turquesa, espuma = brillante y poco saturada) | 0,36 | 0,36 | 0,90 | 23 ms | sí (referencia) |
| 2a · + cielo como negativo (horizonte por frontera cielo/mar, seguido en el tiempo) | 0,38 | 0,40 | 0,90 | 49 ms | **sí** |
| 2b · + estabilización (homografía ORB/RANSAC) y suavizado temporal de las máscaras | 0,37 (α 0,5: no actúa; α 0,35: ola hueca 0,58 → 0,50) | 0,39 | 0,90 (α 0,35: ola hueca 0,89 → 0,74) | 98 ms | **no** (eliminado) |
| 3 · ola = franja alrededor de los pies del surfista (1 cuerpo arriba y abajo) + espuma de su franja (HSV margen 70, sat 50), sin cielo | 0,60 | 0,46 | 0,92 | 49 ms | **sí** |
| 3 · flujo óptico (Farneback) y gradiente vertical | (AUC 0,56 y 0,50: no separan ola de resto) | | | | **no** (no se implementó en el pipeline) |
| 4a · SAM 2 (tiny) con puntos desde la caja del surfista, propagado | 0,36 | 0,20 | 0,89 | 657 ms | **no** (eliminado) |
| 4b · SAM 2 con las máscaras de la etapa 3 como prompt, cara y espuma de SAM | 0,57 | 0,51 | 0,91 | 672 ms | **no** (baja la ola) |
| 4c · ola = franja de la etapa 3, espuma = SAM 2 (prompt: máscaras de la etapa 3) | 0,60 | **0,51** | 0,92 | 662 ms | **sí** (opcional: 13 × más lento) |
| 4d · 4c con la espuma de SAM recortada a la franja | 0,59 | 0,49 | 0,91 | 666 ms | **no** (eliminado) |
| 5 (ref.) · etapa 3 con las métricas nuevas: saltos 2 %, error líneas 0,47 | 0,60 | 0,46 | 0,92 | 51 ms | — |
| 5a · cresta y base seguidas en el clip (bordes + Viterbi, escala del surfista suavizada); saltos 3 %, error líneas 0,32 | **0,65** | **0,49** | 0,91 | 68 ms | **sí** |
| 5b · 5a + memoria de la espuma en el marco del surfista (peso 0,7); saltos 3 % | 0,65 | 0,48 | 0,91 | 68 ms | **no** (eliminado) |
| 5c · 5a dejando la espuma 0,3 / 0,6 cuerpos sobre la cresta; saltos 4 % | 0,64 / 0,62 | 0,47 / 0,45 | 0,92 | 69 ms | **no** |
| 5d · **ola primero**: cresta seguida en filas de la imagen con bordes de todo el ancho; el surfista solo como preferencia; saltos 1 %, error líneas 0,26 | **0,68** | 0,49 | 0,92 | 73 ms | **sí** (sustituye a 5a) |
| 5e · 5d + CLIPSeg ("a wave") solo en clips sin surfista; saltos 2 %, error líneas 0,26 | **0,74** | 0,49 | 0,92 | 73 ms (+≈ 155 ms/fotograma en clips sin surfista) | **sí** |
| 5g · espuma: sin el filtro de la franja de espuma del surfista + espuma de CLIPSeg en clips sin surfista; saltos 2 % | 0,74 | **0,57** | 0,92 | 41 ms | **sí** |
| 5h · espuma: brillo más bajo, cierre mayor, relleno de columnas desde la cresta, solo la parte alta de la franja | — | 0,46-0,51 | | | **no** (solo probado en scripts) |
| 5i · espuma de CLIPSeg también con surfista | — | 0,54 (Video_1 0,65 → 0,50) | | +155 ms | **no** |
| 5j · + SAM 2 para la espuma (prompt: máscaras de la etapa 5, propagado); saltos 2 % | 0,77 | 0,60 (Video_3 0,27) | 0,91 | 524 ms | no (Video_3 se hunde) |
| 5k · 5j recortando la espuma de SAM a la franja / sumándola a la del color | 0,74 / 0,77 | 0,55 / 0,62 | 0,91 / 0,92 | ≈ 540 ms | **no** |
| 5l · 5j + reinicio de SAM cuando su espuma deja de coincidir con la del color (IoU < 0,2); saltos 3 % | 0,76 | **0,64** | 0,92 | 535 ms | **sí, opcional** (13 × más lento) |
| 5f · CLIPSeg como pista de la cresta / de la base / olas de CLIPSeg elegidas por el surfista (IoU de franja por filas) | 0,67 / 0,73 / 0,71 frente a 0,70 | | | +155 ms | **no** |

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

## Etapa 2 · Horizonte y cámara (2026-11-22)

Solo 2 de los 7 clips muestran cielo (ola hueca y mucha espuma, ambos del dataset abierto);
los vídeos propios, los de competición y el contraluz son mar hasta arriba.

- **Horizonte.** Canny + Hough (primera versión) fallaba: no veía el horizonte con bruma y se
  inventaba uno en olas (Video_3, Video_1). Se sustituyó por la frontera cielo/mar: en 8
  franjas, el salto de textura más fuerte bajo una banda lisa, clara y poco saturada; recta
  robusta. Resultado: horizonte en 52/81 y 14/21 fotogramas muestreados de los clips con
  cielo, 0 falsos en los otros 5. Seguido en el tiempo (mediana de 9 detecciones, se
  mantiene 1 s si falta) para que el recorte del cielo no parpadee.
- **2a · cielo como negativo: se queda.** Ola 0,36 → 0,38, espuma 0,36 → 0,40, estabilidad
  igual (0,90). Falsos positivos en el cuarto superior de la imagen (verdad = resto):
  ola hueca 69 % → 16 %, mucha espuma 99 % → 20 %. En el clip de mucha espuma la línea queda
  algo alta (bruma) y el mar lejano, claro y liso, sigue pareciendo espuma: es un problema
  de la espuma por color (etapa 3).
- **2b · estabilización + suavizado: eliminado.** ORB + RANSAC sobre la banda del horizonte o el
  mar lejano solo encuentra homografía en el 28 % de los fotogramas (227/819): ni el mar lejano
  está quieto. El suavizado sin compensar bien la cámara baja la ola (ola hueca 0,58 → 0,50) y
  la estabilidad (0,89 → 0,74). Código quitado (`Stabiliser`, `background_mask`, `smooth`).
- Coste: el horizonte duplica el tiempo (23 → 49 ms por fotograma, bucle en Python sin
  optimizar).

### Código eliminado en la etapa 2

| Qué | Por qué |
|---|---|
| Horizonte por Canny + Hough | Falsos horizontes en olas y fallos con bruma |
| `Stabiliser`, `background_mask`, `smooth` (y su método de evaluación) | No mejoran IoU ni estabilidad; homografía en solo el 28 % de los fotogramas |

## Etapa 3 · Separación clásica (2026-11-22)

Seguimiento del surfista en los 7 clips (`eval/preparar_tracks.py`): encontrado en 6; en el
contraluz el detector no lo ve (ahí se cae a la etapa 2).

- **Espuma.** Rejilla de umbrales HSV y Lab sobre los 70 fotogramas con polígonos: Lab no
  mejora a HSV; el mejor es HSV con margen de brillo 70 sobre el agua, saturación ≤ 50, y solo
  la franja del surfista: IoU espuma 0,40 → 0,45.
- **Señales por píxel** (AUC ola frente a resto en los fotogramas anotados): flujo óptico
  relativo a la mediana 0,56, coherencia del flujo 0,48, gradiente vertical 0,50, brillo 0,52,
  saturación 0,37, distancia al surfista 0,69, **altura respecto a los pies 0,91**. Con la cámara
  siguiendo al surfista todo el mar se mueve: el flujo no distingue la ola. Lo que la distingue
  es la geometría (la idea del dueño: las olas son franjas horizontales y el surfista va dentro
  de la suya).
- **Método.** Ola = filas desde 1 cuerpo por encima de los pies hasta 1 por debajo, en todo el
  ancho, más la espuma de la franja del surfista hasta 1,5 cuerpos por encima; nunca el cielo.
  Parámetros elegidos en rejilla; dejando cada clip fuera la IoU apenas cambia (0,66 → 0,65 en los
  90 fotogramas con surfista), así que no es sobreajuste.
- **Resultado** (todos los clips): ola 0,38 → **0,60**, espuma 0,40 → 0,46, estabilidad 0,92.
  Cara en los vídeos propios: 0,14 → 0,60 (Video_3) y 0,00 → 0,53 (Video_4). Contraluz: 0 (sin surfista).
- **Se queda:** `surfed_wave` en `surfread.wavecam`, sección `franja` y `espuma` de `config/wavecam.yaml`.

## Etapa 4 · SAM 2 guiado por el surfista (2026-11-22)

SAM 2.1 tiny (`transformers`, predictor de vídeo en streaming), dos objetos: cara de la ola
surfeada y su espuma. Se reinicia desde prompts nuevos cuando la IoU de la ola con el
fotograma anterior baja de 0,5, cuando la máscara casi desaparece o cada 150 fotogramas.
Sin surfista (contraluz) no hay prompt y se cae a la etapa 2.

- **4a · SAM solo (puntos desde la caja):** cara delante y debajo de la tabla, labio encima,
  negativos en el surfista, el cielo y el mar lejano. Ola 0,36: SAM se queda con trozos
  (la cara oscura de Video_3: 0,11) o con todo el mar. **Eliminado.**
- **4b · SAM + prompts de la etapa 3:** con las máscaras de la franja como prompt, SAM afina la
  espuma (0,46 → 0,51) pero encoge la cara (0,60 → 0,43 en Video_3): ola 0,60 → 0,57. No se queda.
- **4c · franja + espuma de SAM: se queda.** La ola sigue siendo la franja de la etapa 3 y la
  espuma la da SAM. Ola 0,60 (igual), espuma 0,46 → 0,51, estabilidad 0,92 (igual). Por clip,
  espuma: Video_4 0,58 → 0,68, mucha espuma 0,57 → 0,67, ola hueca 0,56 → 0,68, Video_1
  0,51 → 0,57, Video_2 0,64 → 0,70; **empeora en Video_3** (0,38 → 0,26): SAM extiende la
  espuma a la ola rota de detrás (el problema de mezclar olas que señaló el dueño).
- **4d · recortar la espuma de SAM a la franja:** arregla Video_3 a medias (0,26 → 0,34) pero baja
  el resto: espuma 0,49. **Eliminado.**
- Coste: 13 × más lento que la etapa 3 (≈ 0,66 s por fotograma en CPU, Mac). Por eso es una
  opción, no el camino por defecto: la etapa 3 sigue siendo la base rápida.

### Código eliminado en la etapa 4

| Qué | Por qué |
|---|---|
| Prompts de puntos desde la caja (`box_prompts`, `side`, `face_up`, `below`, `lip_up`, `far_sea` en `config/wavecam.yaml`, método `sam_caja`) | Ola 0,36 frente a 0,60 de la etapa 3 |
| Cara de SAM (método `sam_etapa3`) | Encoge la cara: ola 0,60 → 0,57 |
| Recorte de la espuma de SAM a la franja | Espuma 0,51 → 0,49 |

Arreglo de paso: `Sam2Video.step(masks=...)` mete ahora todas las máscaras en una sola
llamada (por separado, el modelo rechazaba el segundo objeto).

## Etapa 5 · Descriptores geométricos y continuidad (2026-11-22)

El dueño vio que la zona segmentada crece o encoge de golpe entre fotogramas. Medido en
Video_4: la caja del surfista no salta, pero su altura va de 165 a 393 px (se agacha y se
estira) y la franja de la etapa 3 escala con ella; la espuma parpadea (motas) y SAM salta en
cada reinicio (fotogramas 150, 300, 339).

- **La ola no está a una distancia fija de los pies.** En las anotaciones del dueño la
  cresta y la base varían ≈ 45 % dentro de un clip, con cualquier escala (caja, mediana 1 s,
  4 s, clip): el surfista sube y baja por la pared. Cresta y base se correlacionan
  (-0,47): altura de ola ≈ 2,0 cuerpos (CV 0,27).
- **Descriptores**: cresta y base, en alturas del surfista desde los pies; escala = mediana
  de la altura del surfista en 1 s.
- **Cresta**: perfil de bordes horizontales a 2 cuerpos a cada lado del surfista (sin él);
  en todo el clip, el camino de bordes fuertes cerca de 1,05 cuerpos que menos se mueve entre
  fotogramas (Viterbi). Error cresta 0,39 → 0,24 cuerpos; la espuma o la mezcla como perfil
  no mejoran a los bordes.
- **Base**: los bordes no la encuentran (0,39 → 0,45); se usa 0,5 · (2,0 − cresta) + 0,5 · 0,75.
  Error base 0,40 → 0,35. Dejando cada clip fuera se eligen los mismos parámetros.
- **Resultado**: ola 0,60 → **0,65** (Video_3 0,61 → 0,74, Video_4 0,63 → 0,77), espuma
  0,46 → **0,49**, error líneas 0,47 → **0,32**. Saltos: vídeos propios 4 % → 2 % y 3 % → 2 %;
  competición 1 % → 4 % y 2 % → 5 % (la espuma cortada en la cresta cambia al moverse la
  cresta); total 2 % → 3 %. Se queda por la ola y las líneas.
- **Se queda**: `surfread.wavelines` (`row_profile`, `smooth_scale`, `track_crest`,
  `wave_lines`, `lines_wave`), sección `lineas` de `config/wavecam.yaml`. Es offline (mira
  todo el clip), como el resto del análisis de vídeos grabados.

### Código eliminado en la etapa 5

| Qué | Por qué |
|---|---|
| Memoria de la espuma en el marco del surfista (`FoamMemory`, `foam_memory`) | Mismos saltos (3 %), espuma 0,49 → 0,48 |
| Espuma por encima de la cresta (`foam_above` > 0) | Peor en todo; queda en 0 |

## Etapa 5 (2) · Ola primero y estado del arte (2026-11-28)

Pregunta del dueño: ¿detectar la ola antes que el surfista? Se probó.

**Estado del arte** (búsqueda 2026-11-28). No hay un modelo ni un conjunto de datos público
para segmentar la ola surfeada en vídeo de móvil o dron:

- Monitorización costera con cámaras fijas (Argus, timestacks): seguimiento de crestas con
  autoencoder + registro de fotogramas ([Kim et al. 2020](https://www.mdpi.com/2073-4433/11/3/304)),
  espuma con DeepLabv3+ ([Remote Sensing 2024](https://doi.org/10.3390/rs16244616)), tipo de
  rotura ([Scientific Data 2025](https://www.nature.com/articles/s41597-025-06005-5)). Suponen
  cámara fija: no aplican a cámara que sigue al surfista.
- Webcams de playa que detectan olas y surfistas por separado y luego emparejan cada surfista
  con su ola ([Mendelman, Technion](https://yair.net.technion.ac.il/files/2024/09/2023-Analysis-of-Waves-and-Human-Interaction-Using-Beach-Webcams.pdf)):
  la idea de "ola primero"; cámara fija, sin pesos públicos localizados.
- Modelos de agua / espuma para satélite y avión (Doodleverse/CoastSeg SegFormer, clase
  whitewater): otro dominio (imagen cenital), no probados.
- Segmentación por texto, abierta y local: CLIPSeg, Grounded SAM 2. **CLIPSeg se probó**
  (sin entrenar): AUC ola frente a resto 0,87, espuma 0,95, contraluz 0,94; pero en Video_3
  0,60: marca también las olas de detrás.

**Ola primero (clásico).** La cresta se sigue en filas de la imagen con el perfil de bordes de
todo el ancho, sin necesitar al surfista; el surfista solo empuja hacia su ola. Mejor que
seguirla relativa a los pies: IoU de la franja por filas 0,64 → 0,70, error de cresta 0,21 →
0,07 de la imagen; sobre todo en competición (0,62 → 0,77 y 0,58 → 0,78) porque el detector
pierde al surfista en muchos fotogramas y la ola se sigue igual. Evaluación completa: ola
0,65 → 0,68, saltos 3 % → 1 %, error líneas 0,32 → 0,26.

**CLIPSeg solo donde hace falta.** Sin surfista en todo el clip (contraluz) los bordes no saben
qué ola es; la banda que CLIPSeg llama "a wave" sí (IoU por filas 0,10 → 0,85; evaluación
completa 0,10 → 0,80). Con surfista, CLIPSeg empeora: como pista de la cresta 0,70 → 0,67, sus
olas elegidas por el surfista 0,71 (Video_4 0,82 → 0,60); la base mejora poco (0,73) y es
sensible a los parámetros: no se queda. Total: ola **0,74**, espuma 0,49, estabilidad 0,92.
En el contraluz hay 16 % de saltos: la ola sube rápido por la imagen y la banda va a tirones.

### Código eliminado en la etapa 5 (2)

| Qué | Por qué |
|---|---|
| Cresta relativa a los pies con perfil de bordes junto al surfista (`track_crest` en cuerpos, `row_profile` local, `side`, `grid_*`, `outside_cost`, `foam_above`) | Ola primero es mejor en todo |
| CLIPSeg para la cresta, la base u olas elegidas por el surfista (solo probado en scripts) | No mejora con surfista; +155 ms por fotograma |

## Etapa 5 (3) · Espuma de la ola (2026-11-28)

Antes: espuma 0,49, precisión 0,76, recall 0,58: lo que marca es espuma, pero se deja mucha.
El dueño dibuja el labio que rompe, pegado a la cresta, como zona continua; el color coge
manchas brillantes sueltas, a veces el spray de la tabla más abajo, y no ve la espuma dorada a
contraluz (0,00).

- **Color clásico, agotado.** Rejilla sobre los 70 polígonos: brillo 40-70 sobre el agua,
  saturación 50-80, cierre 0-9 px, solo la parte alta de la franja, relleno de columnas desde la
  cresta: nada pasa de 0,51 (el cierre y la saturación no cambian nada: `whitewater_mask` ya
  cierra y la espuma brillante ya es poco saturada).
- **Filtro de la franja del surfista fuera.** Con la franja de la ola por filas ya no hace falta:
  0,49 → 0,51.
- **CLIPSeg** ("white foam of a breaking wave", umbral 0,6): AUC 0,95, pero como máscara baja la
  espuma donde el color funciona (Video_1 0,65 → 0,50, Video_4 0,68 → 0,63); a contraluz
  0,00 → 0,44. Se usa solo en clips sin surfista, donde CLIPSeg ya corre para la ola: sin coste.
- **Resultado:** espuma **0,49 → 0,57** (contraluz 0,00 → 0,44, ola hueca 0,52 → 0,60; vídeos
  propios igual: 0,50 y 0,67). Ola 0,74, estabilidad 0,92.
- Siguiente paso posible para la espuma con surfista: aprender de los polígonos (etapa 6) o
  SAM 2 sobre la franja nueva (etapa 4: +0,05 de espuma, 13 × más lento).

### Código eliminado en la etapa 5 (3)

| Qué | Por qué |
|---|---|
| `keep_surfer_band` en `lines_wave` (y el parámetro `box`) | Las filas de la ola ya eligen la espuma; sin él 0,49 → 0,51 |

## Etapa 5 (4) · SAM 2 para la espuma, sobre la franja nueva (2026-11-28)

SAM 2 (tiny, el mismo de la etapa 4) ya no depende de la caja del surfista: se inicia con las
máscaras de la etapa 5, que existen en todos los fotogramas, y se queda solo su espuma.

- **Sin más:** espuma 0,57 → 0,60, ola 0,74 → 0,77, pero Video_3 0,50 → 0,27: SAM pierde el
  objeto espuma al propagar y acaba siguiendo la tabla o una franja suelta de la pared; solo se
  reiniciaba al perder la ola entera.
- **Recortar a la franja** no lo arregla (Video_3 sigue en 0,27; total 0,55). **Sumar** la espuma
  de SAM a la del color: 0,62.
- **Reinicio por deriva de la espuma:** cuando la espuma de SAM coincide menos de 0,2 (IoU) con
  la espuma del color de ese fotograma, se vuelve a iniciar. Espuma **0,64** (Video_3 0,55,
  Video_4 0,75, Video_1 0,68, Video_2 0,68, ola hueca 0,67, mucha espuma 0,68, contraluz 0,46),
  ola 0,76, estabilidad 0,92, saltos 3 %.
- **Se queda como opción**, no por defecto: ≈ 0,53 s por fotograma en CPU frente a 41 ms.
  Sustituye al SAM de la etapa 4 (que se apoyaba en la franja de la etapa 3).

### Código eliminado en la etapa 5 (4)

| Qué | Por qué |
|---|---|
| SAM sobre la franja de la etapa 3 (`metodo_sam_espuma`) y el parámetro `box` de `SurferGuidedSam.step` | La franja nueva es mejor y no necesita al surfista |
| Recorte de la espuma de SAM a la franja; unión con la espuma del color | 0,55 y 0,62 frente a 0,64 |

## Conexión a `surfread analyze` (2026-11-28)

`run_wave` (M3) usa ahora la etapa 5: cresta y base seguidas en la ola (`wavelines`, ola
primero), cielo fuera (`wavecam`), espuma entre cresta y base; el labio (`lip_y`, `lip_dist`)
es la cresta y `wave.csv` gana la columna `base_y`. `--wave-sam` activa SAM 2 para la espuma.
`face_near` sigue saliendo de la cara verde por color (las reglas de maniobras se ajustaron con
ella) y la dirección sigue saliendo de toda la espuma. Video_4: mismas direcciones y puntos de
giro que antes; la última maniobra pasa de floater a top_turn (sin anotar).

### Código eliminado

| Qué | Por qué |
|---|---|
| Labio por color (`lip_profile`, `band_lip_profile`, `fit_lip`, claves `lip.*` de ajuste y `bands.max_lip_above`) | Sustituido por la cresta de la etapa 5 |

## Surfista a contraluz (2026-11-28)

El detector (YOLO) sí veía al surfista a contraluz (111 de 116 fotogramas, puntuación
0,6-0,8); lo descartaba la selección: exige que el anillo alrededor de la caja sea agua azul /
verde o espuma blanca (≥ 0,4) para dejar fuera a la gente de la playa, y a contraluz el mar es
dorado o gris (0,18). Arreglo: si ningún candidato pasa, compiten los que tengan al menos 0,1
(`selection.fallback_min_water`; la arena da 0). Surfista encontrado en los 7 clips (contraluz
0 → 116 fotogramas); los otros 6 clips, sin cambios.

Con surfista, el contraluz iría por las líneas clásicas y empeoraría (ola 0,80 → 0,55, espuma
0,44 → 0,00): bordes y color no sirven a contraluz aunque haya surfista. CLIPSeg se usa ahora
cuando no hay surfista **o** el agua alrededor del surfista es < 0,4 (`clipseg.max_surfer_water`),
en la evaluación y en `surfread analyze` (`MainTrack.water`). Total: ola 0,74, espuma 0,57,
estabilidad 0,92 (igual que antes, ahora con el surfista detectado). `surfread analyze` sobre el
contraluz ya no se para ("no surfer track found"): surfista bien en los 6 fotogramas clave; la
franja de la ola va a tirones cuando la ola sube rápido (19 % de saltos en ese clip).

### Saltos a contraluz

Lo que saltaba era la banda de CLIPSeg (18 de 115 transiciones; la espuma, 4). Mediana de la
banda en 1,5 s en vez de 0,5 s y probabilidad de espuma promediada con las ejecuciones vecinas
(`lineas.band_window_s`, `clipseg.foam_window`): saltos 19 % → **3 %**, estabilidad 0,85 → 0,90,
ola 0,80 → 0,81, espuma 0,44 → 0,43. Ejecutar CLIPSeg en todos los fotogramas no aporta (mismo
resultado, el doble de tiempo); Viterbi sobre la banda tampoco (8-16 saltos). Total: ola 0,74,
espuma 0,57, estabilidad 0,92, saltos 1 %.

## Clip no usado: val/cutback-frontside 25 (2026-11-28, revisado a ojo, sin anotar)

`surfread analyze` sobre un clip de la carpeta `val` (nunca usada): surfista bien (192 de 200
fotogramas, caja correcta en los 6 fotogramas clave).

- **Dirección: mal → arreglada.** La espuma decía "left" (94 %), pero la ola rompe a la derecha
  de la imagen y el surfista avanza hacia la izquierda (la carpeta dice frontside). Dos sesgos:
  la ventana se cortaba en el borde de la imagen (el surfista está pegado a la derecha) y
  contaba la espuma rota de delante. Ahora el lado de la espuma se mide solo entre cresta y
  base y con la misma anchura a cada lado (`direction.foam_window`: 2 cuerpos): el clip ya no
  tiene un lado claro (49 %) y decide el desplazamiento → right, frontside. Vídeos del dueño
  sin cambios y con más margen: Video_1 64 → 72 %, Video_2 88 → 86 %, Video_3 63 → 82 %,
  Video_4 73 → 81 %.
- **Cresta en olas grandes: sin resolver.** Mientras la ola mide 4-5 cuerpos (fotogramas
  0-40) la cresta queda a media pared: los bordes más fuertes son la textura de la espuma rota
  de abajo y el labio es un cambio de brillo grande pero suave. Probado y descartado (empeoran
  los 7 clips anotados): dejar subir más la cresta (0,70 → 0,70, mucha espuma 0,71 → 0,62),
  derivada del brillo medio por fila (0,67), mezcla (0,68), bordes sin el interior de la espuma
  (Video_4 0,82 → 0,71). Hace falta anotar olas grandes para ajustarlo con medida.

## Etapa 5 (5) · Olas grandes y parciales: estado del arte y profundidad (2026-11-28)

Búsqueda: no hay métodos publicados para la ola surfeada con cámara en movimiento (los de
cámara costera fija suponen la cámara quieta). Probados a ojo en fotogramas difíciles de la
carpeta `val`: Depth Anything V2 Small (profundidad monocular, Apache-2.0), DINOv2-small
agrupado (demasiado grueso y ruidoso: descartado) y CLIPSeg. La profundidad separa la pared
de la ola (cerca) del mar de detrás (lejos): su borde cae en el labio incluso en olas grandes,
donde los bordes de la imagen los dominan las texturas de la espuma de abajo.

- **Pista de profundidad para la cresta** (`surfread.wavedepth`): por fila, cuánto se acerca la
  escena al bajar; se suma a los bordes en el Viterbi (bordes 3,0 → 1,5, profundidad 2,0). IoU
  de la franja por filas 0,747 → 0,773 (más peso de profundidad baja los vídeos del dueño).
  Evaluación completa: ola **0,74 → 0,77** (ola hueca 0,67 → 0,87, Video_1 0,72 → 0,74,
  Video_4 0,79 → 0,78), espuma 0,57 → 0,58, estabilidad 0,92, saltos 1 %, 41 → 59 ms por
  fotograma (≈ 40 ms por ejecución en la GPU del Mac, uno de cada dos fotogramas).
- **Clip no usado val/cutback-frontside 25** (a ojo): la cresta, antes a media pared en los
  fotogramas 0-40 (ola de 4-5 cuerpos), cae ahora en el labio.
- **Conjunto 2** (`eval/conjunto2.json`, 8 clips de `val`: olas grandes, pequeñas, parciales,
  atardecer) con su página de anotación (`out/anotar_ola2`): pendiente de anotar.

## Conjunto 2 revisado a ojo (2026-11-28, sin anotar)

Bien: cutback 25 (ola grande), take-off 1228, take-off 540 (tubo), roller 690 (atardecer),
360 484 (aéreo), cutback 349. Aceptable: 360 849 (plano cerrado en espuma). Mal: **360 294**.

- **Surfista**: YOLO 11n lo veía en 16 de 83 fotogramas. YOLO 11s lo ve en 80 (y cutback 349:
  35 → 103), pero parte o pierde a otros (Video_4 398 → 337, contraluz 116 → 57, tubo 50 → 38).
  Se usa como segundo intento: si el surfista elegido sale en menos del 60 % del clip, se
  repite con 11s y gana la selección más larga (`yolo.fallback_weights`, `fallback_below`).
  Los 15 clips quedan con el mejor de los dos.
- **Cresta al pie de la imagen**: sin surfista, la espuma justo delante de la cámara tiene los
  bordes más fuertes y la profundidad más cercana. Una cresta por debajo del 80 % del alto se
  penaliza (`lineas.crest_max_frac`, `low_crest_cost`; en las anotaciones nunca baja de 0,79).
- Evaluación completa de los 7 clips: idéntica (ola 0,77, espuma 0,58, estabilidad 0,92,
  saltos 1 %). 360 294 a ojo: surfista en 11 de 12 fotogramas revisados, base al pie de la pared.
- Pendiente: la cresta es horizontal y esa ola sube hacia la izquierda (se pierde un trozo de
  pared a la izquierda en los primeros fotogramas).

### Cresta inclinada: probada y eliminada

Cresta como recta con inclinación: bordes y profundidad en 6 franjas verticales, Viterbi sobre
(altura, inclinación) con suavidad en ambas y preferencia por lo horizontal. En 360 294 la
inclinación libre sale al revés (la espuma de la derecha tira de ella). En los 7 clips anotados
ninguna variante mejora a la cresta horizontal y todas bajan los vídeos del dueño:

| Variante | Ola | Espuma | Error líneas | Video_4 |
|---|---|---|---|---|
| horizontal (se queda) | 0,77 | 0,58 | 0,26 | 0,78 |
| 6 franjas, inclinación frenada | 0,77 | 0,59 | 0,28 | 0,73 |
| 6 franjas, preferencia horizontal 0,5 | 0,77 | 0,59 | 0,27 | 0,74 |
| 6 franjas, inclinación libre | 0,76 | 0,58 | 0,31 | 0,71 |

Código eliminado (sin commit): `strips`, `max_slope`, `n_slopes`, `level_cost`, `slope_smooth`,
perfiles por franjas y líneas con inclinación.

## Conjunto 3 revisado a ojo (2026-11-28, sin anotar)

8 clips más de `val` (`eval/conjunto3.json`): bien 7 (360 662 con cielo, 360 976 ola pequeña
lejana, 360 994 plano cerrado, cutback 1176, roller 1281, roller 776 luz cálida, take-off 163
piscina de olas). **Mal: 360 139** (aéreo alto): la cresta sube con el surfista en el aire (la
preferencia "1 cuerpo sobre los pies" no vale en un aéreo) y la continuidad la arrastra a los
fotogramas de antes y de después; la pared tiene casi el mismo azul que el mar de detrás, así
que ni bordes ni profundidad la ven (lo más marcado es el pie de la ola, donde empieza la
espuma). Probado sin éxito:

- Detectar el aéreo por la subida de los pies: la cámara sigue al surfista (subida ≤ 0,31
  cuerpos en la imagen); compensando la cámara con correlación de fase tampoco (≤ 0,26).
- CLIPSeg ("a wave") como pista del borde superior de la ola: arregla los clips de una sola
  ola (contraluz 0,58 → 0,81, mucha espuma 0,72 → 0,90; IoU de franja 0,773 → 0,778) pero
  baja los vídeos del dueño (Video_3 0,76 → 0,64, Video_4 0,81 → 0,77): no se queda.

## Aéreos anotados (2026-11-28)

El dueño anotó 4 aéreos de `val` (`eval/conjunto_aereos.json`, `data/labels/anotacion_aereos_Axier.json`,
32 fotogramas). Método actual: ola **0,61**, espuma 0,29, estabilidad 0,86 (360 139 0,25 ·
360 294 0,64 · 360 484 0,80 · 360 976 0,76).

- Tope a la preferencia del surfista ("cresta 1 cuerpo sobre los pies"), para que la imagen
  pueda ganarle en el aire: tope 3 no cambia nada; 1,5 y 0,8 bajan 360 139 a 0,00 (los bordes
  van al pie de la ola) y 0,8 baja los vídeos del dueño (Video_3 0,74 → 0,58). Eliminado.

## Etapa 6 · Autoetiquetado y segmentador aprendido (2026-11-28)

- **Autoetiquetas** (`eval/autoetiquetar.py`): método actual sobre 384 clips de `train` (hasta
  100 por maniobra; test / val / vídeos propios no se tocan), 4 fotogramas por clip: 1.536
  fotogramas. Confianza = surfista detectado + acuerdo entre la franja de la ola (bordes y
  profundidad) y la banda de CLIPSeg, dos pistas independientes. Validado en los 102
  fotogramas anotados: acuerdo ≥ 0,6 → IoU ola 0,81 y ningún fotograma < 0,5 (sin filtro
  0,74 y 8 %). Quedan 659 autoetiquetas.
- **Segmentador** (`surfread.waveseg`, `eval/entrenar_segmentador.py`): DINOv2-small congelado
  (Apache-2.0) + cabeza convolucional pequeña, con un mapa de la caja del surfista como canal
  extra (qué ola es la surfeada). Entrenado en segundos en la GPU del Mac.
- **Solo** (por fotograma): aéreos ola 0,61 → **0,81** (360 139 0,25 → 0,74), espuma 0,29 → 0,52;
  pero 7 clips 0,77 → 0,74 (Video_3 0,74 → 0,60, Video_4 0,78 → 0,64) y saltos 6-13 %.
- **Combinado con las líneas** (se queda): la base se mezcla al 50 % con la última fila de ola
  del segmentador bajo la cresta (`lineas.seg_base_mix`). 7 clips: ola 0,77 → **0,79**, espuma
  0,58 → **0,60** (Video_3 0,74 → 0,79, Video_4 0,78 → 0,77), estabilidad 0,92, saltos 2 %;
  aéreos 0,61 → **0,69**. Mezcla al 75 / 100 %: aéreos 0,73 / 0,76 pero Video_4 0,75 / 0,72.
- **Probado y eliminado**: el segmentador como pista de la cresta (peso 2 / 4): baja Video_3
  a 0,55-0,62.
- Pendiente: el segmentador aprende de etiquetas en franja horizontal (las del método); con
  anotaciones humanas o etiquetas mejores podría aprender la forma real de la ola.

### SAM 2 para mejorar las autoetiquetas (probado, no se usa)

En los 102 fotogramas anotados (7 clips + 4 aéreos), máscaras del método actual frente a SAM 2
sobre un solo fotograma. Con la máscara como prompt, SAM la devuelve tal cual (el predictor de
vídeo usa la máscara del fotograma de prompt sin cambiarla). Con puntos (6 dentro de cara, 6
dentro de espuma, 6 fuera): ola 0,76 → **0,58** (SAM parte la pared en trozos: para él la cara
no es un objeto), espuma 0,50 → 0,53. Un solo objeto "ola": 0,55. No se regeneran las
autoetiquetas con SAM.

## Aguas abajo: fases frente a las marcas del entrenador (2026-11-28)

`eval/aguas_abajo.py`: pipeline completo (`surfread analyze --stance regular`) sobre Video_3 y
Video_4 con la ola antigua (labio por color, commit anterior a 92bf535) y con la actual; para
cada momento que marcó el dueño (`data/labels/anotacion_Axier.csv`, 13 marcas) la distancia al
fotograma clave más cercano de las fases.

| | Ola antigua | Ola actual |
|---|---|---|
| Error medio a la clave (mediana) | 0,30 s (0,20) | **0,18 s (0,13)** |
| Marcas a ≤ 0,25 s de una clave | 54 % | **69 %** |
| Error medio a la frontera de fase más cercana | **0,18 s** | 0,31 s |
| Maniobras en Video_4 (dueño: cutback 55-208, snap 243-383) | 5 trozos (cutback, bottom, otra, bottom, otra) | **2: cutback 0-224, reentry 225-397** |
| Video_3 (dueño: cutback 152-286; "se mezclan tres maniobras") | 5 trozos | cutback 114-330 + otra + bottom turn |

Muestra pequeña (2 vídeos, 13 marcas). Las fronteras empeoran porque las maniobras salen en
piezas más largas.

## Comparación de métodos (2026-11-28; tabla para el artículo, solo números)

Mismos datos y métricas: 7 clips (polígonos + líneas) y 4 aéreos (polígonos). `clipseg` = modelo
fundacional sin entrenar, por fotograma, sin surfista ("a wave" + "white foam of a breaking
wave"). SAM 3 no se incluye (Meta rechazó el acceso; no se vuelve a pedir). Tiempo en el Mac
(CPU + GPU Apple), incluye pasadas previas.

| Método | 7 clips: ola | espuma | estab. | saltos | error líneas | Aéreos: ola | espuma | ms/fot. |
|---|---|---|---|---|---|---|---|---|
| Color (etapa 1) | 0,36 | 0,36 | 0,90 | 20 % | 0,69 | 0,37 | 0,35 | 12 |
| Franja fija alrededor del surfista (etapa 3) | 0,64 | 0,46 | 0,93 | 2 % | 0,47 | 0,48 | 0,24 | 28 |
| CLIPSeg sin entrenar | 0,55 | 0,47 | 0,84 | 22 % | 0,58 | 0,66 | 0,45 | 200 |
| Segmentador aprendido (autoetiquetas), por fotograma | 0,74 | 0,54 | 0,91 | 6 % | 0,50 | **0,81** | **0,52** | 77 |
| **Líneas (etapa 5, actual)** | **0,79** | **0,60** | **0,92** | **2 %** | **0,27** | 0,69 | 0,30 | 135 |

Por clip, las líneas ganan en los vídeos del dueño (Video_3 0,79, Video_4 0,77 frente a ≤ 0,64 del
resto); CLIPSeg y el segmentador ganan en clips de una sola ola con cielo (ola hueca 0,89-0,91)
y en los aéreos; CLIPSeg falla con varias olas en el plano (Video_3 0,12).

## Fotogramas vacíos, cortes de plano y olas en diagonal (2026-11-29)

Revisando el vídeo abierto Aerial Surfing (CC BY 3.0, recopilación de dron):

- **Fotogramas sin contenido** (negro, fundidos, rótulos): ≥ 90 % de píxeles oscuros → sin ola
  (`vacio`).
- **Cortes de plano**: la cresta se sigue por separado en cada plano (distancia de histograma,
  como el seguimiento). Con el umbral del seguimiento (0,25) un wipeout de Video_2 se tomaba por
  corte (0,31; Video_2 0,81 → 0,77); con un umbral propio de 0,5 (cortes reales ≈ 0,7) Video_2
  vuelve a 0,81 y Video_1 sube 0,76 → 0,78.
- **Ola en diagonal** (el dron mira a lo largo de la ola, segundos 37-43): enderezar la imagen no
  sirve (ni la orientación de bordes ni la de la profundidad detectan el giro: no es la cámara,
  es la perspectiva). El segmentador aprendido sí sigue la diagonal: recta ajustada al borde
  superior de su mancha de ola más grande; si su mediana en 0,5 s pasa de 12° (clips anotados:
  nunca más de 10°; dron 13-21°) se usa su forma en lugar de la franja (`inclinada`). Funciona en
  37-39 y 41 s; no en 40 s ni en 42-43 s (casi vertical).
- Los 11 clips anotados quedan igual o mejor: 7 clips ola 0,79, espuma 0,60, estabilidad 0,92,
  saltos 2 %; aéreos 0,69.
- Pendiente: en 34-36 s la ola está casi recta pero la franja cae por debajo de ella.
- **Decisión por plano** (2026-11-29): fotograma a fotograma el ángulo parpadea; ahora un plano
  con ≥ 20 % de fotogramas inclinados que sumen ≥ 1 s usa el segmentador entero (Aerial Surfing
  26,6-45,8 s, un único vuelo del dron: 34-36, 40 y 42-43 s ya siguen la ola). Ángulo = eje
  largo de la mancha de ola más grande (≥ 8 % del fotograma, alargada ≥ 1,5; vale también para
  una ola casi vertical). En ese modo se quita la cara de los píxeles de espuma por color (la
  espuma rota de delante no es la pared) y se conserva solo la mancha más grande. Clips
  anotados: idénticos (nunca hay fotogramas inclinados). El clip sintético de los tests
  activaba el modo con dos ángulos sueltos: de ahí el mínimo de 1 s y de tamaño de mancha.

## Surfista diminuto (dron): detección por trozos (2026-11-29, probado, no se integra)

Aerial Surfing (CC BY 3.0), 1 de cada 10 fotogramas con contenido (129): fotogramas con alguna
persona detectada, YOLO a 1280 px.

| Detector | Imagen entera | Trozos 2×2 (20 % solape) | Trozos 3×2 |
|---|---|---|---|
| YOLO 11n | 69 (42 ms) | 80 (96 ms) | 80 (201 ms) |
| YOLO 11s | 72 (63 ms) | 83 (217 ms) | 80 (464 ms) |

Trozear gana poco (+8-11 fotogramas, 2-5 × más lento). El límite real no es la detección: el
seguimiento detecta personas en 424 de 1.535 fotogramas con 15 identidades, pero el pipeline
elige un único surfista (una ola) por vídeo, y este vídeo es una recopilación de varios planos
y olas (elegido: fotogramas 992-1177). El surfista mide ≈ 2-6 % del alto: la pose no sirve;
solo trayectoria sobre la ola.

## Maniobras con la ola nueva (2026-11-29; dataset HF, SOLO USO INTERNO, solo números)

Los 1.062 clips (train, val y test) se volvieron a analizar con la ola de la etapa 5
(`out/eval_hf_ola5`). Acierto amplio en test (211 clips):

| | reglas | pose | vídeo | fusión |
|---|---|---|---|---|
| ola anterior | 19 % | 86 % | 82 % | 91 % |
| ola nueva | 34 % | **89 %** | 82 % | **92 %** |
| ola nueva + giro arriba ≥ 50° | **40 %** | | | |

Reglas por clase (test, ola nueva + 50°): 360 0 %, cutback 68 %, roller 42 %, take-off 38 %.
Seguimiento: el surfista aparece en el 90 % de los fotogramas (antes 85 %).

**Por qué fallaban los rollers.** En 413 de los 519 rollers hay un giro arriba, pero 167 se
quedaban en "turn" porque la regla pedía 90° de cambio de dirección y la trayectoria
compensada mide unos 65° (la cámara de las retransmisiones panea y aplana la trayectoria).
Ajustado en train+val (90° → 75° → 60° → 50° → 40°: 29 → 32 → 37 → 39 → 42 %, los cutbacks sin
cambios); se deja **50°** porque el dataset no tiene clips sin giro arriba que penalicen bajar
más. Los pies llegan de mediana a 0,34 cuerpos bajo la cresta: el re-entry (≥ 0,3 por encima)
casi nunca salta, por eso el acierto estricto sigue bajo.

Los modelos de pose y vídeo se reentrenaron con la caché nueva y pasan a ser los de por
defecto (los anteriores, en `models/ola_vieja/`).

### Señal del 360 con la pose (probada, no discrimina)

En train+val, clips con dos o más cruces de hombros y caderas: 360 87 %, cutback 86 %, roller
59 %. Dos o más estrechamientos de hombros (de perfil): 360 87 %, cutback 82 %. A la distancia
de las retransmisiones la pose en 2D no capta hacia dónde mira el cuerpo y cambia izquierda por
derecha. No se integra.

### Señal del 360 con la tabla (probada, no discrimina)

SAM 2 sobre 36 clips de val (12 de 360, 12 de cutback, 12 de roller). Giro del eje de la tabla
en la imagen, sumado solo en fotogramas con una máscara alargada (largo ≥ 2,5 × ancho) y
huecos ≤ 3 fotogramas. La tabla se ve así el 45 % de los fotogramas en los 360, el 51 % en los
cutbacks y el 22 % en los rollers. Rango de giro acumulado (mediana): 360 90°, cutback 72°,
roller 20°; ningún clip llega a 270°. La tabla queda tapada o de punta justo en el giro, y el
eje en la imagen no capta la vuelta en profundidad. No se integra: el 360 lo reconocen los
modelos (pose 89 %, fusión 92 %), y las reglas no lo etiquetan.

### Señal del 360 con flujo óptico en el recorte del surfista (probada, no discrimina)

Flujo denso (Farneback, recorte a 128 px) y ajuste de un movimiento de semejanza por par de
fotogramas sobre los píxeles que se mueven en el disco central; la rotación en el plano se suma
y se toma el mayor giro neto en 1,5 s. Train+val, 844 clips, 30 s en total. Giro neto (mediana):
360 43°, roller 43°, cutback 54°, take-off 17°. AUC del 360 frente al roller 0,51 y frente al
cutback 0,39: no separa. El flujo lo dominan el agua y el espray, y una vuelta rápida no se
sigue fotograma a fotograma (nadie pasa de ~60°).

Lo único que sí separa el 360 del cutback es la trayectoria: tiempo máximo yendo hacia atrás,
mediana 0 s en 360 y roller frente a 0,9 s en cutback (lo que ya usa la regla del cutback). Entre
360 y roller ninguna de las cinco señales probadas (cruces y anchura de hombros, tabla, flujo,
trayectoria) separa. Conclusión: el 360 lo nombra el modelo aprendido; las reglas no.

## Seguimiento: unir trozos del surfista (2026-11-30)

En los 22 clips propios de Zarautz el surfista se seguía solo en parte de la ola: el 23 % de
las maniobras anotadas (anotación de Claude, no experta) quedaba fuera del tramo seguido.
Causas: (1) el margen para unir trozos era de 15 fotogramas (0,6 s a 25 fps, 0,25 s a 60 fps)
y en un aéreo el surfista desaparece ~0,8 s; tras él reaparece de pie (altura ×1,64, límite
1,6); (2) una persona pasando delante de la cámara contaba como corte de plano y la cadena
no lo cruza.

Cambios (`config/tracking.yaml`): hueco máximo en segundos (`max_gap_s` 1,0), distancia del
hueco con tope (`gap_dist_cap` 2,0: con 5 cuerpos/s se unía a otro surfista lejano en
MAH00010), tamaño más tolerante tras un hueco (`gap_max_size_ratio` 2,0) y un salto de color
no es corte si la imagen vuelve (distancia < 0,35) en 1,5 s (`revert_s`, `revert_dist`).

| | Antes | Ahora |
|---|---|---|
| Zarautz: maniobras encontradas (71) | 44 % | **52 %** |
| Zarautz: familia correcta | 14 % | 14 % |
| HF: clips con otro seguimiento | — | 149 de 1.062 (147 más largos) |
| HF test: reglas (amplio) | 40,0 % | **42,4 %** (roller 42 → 47 %) |
| HF val: reglas | 44,5 % | **46,4 %** |
| HF test: pose | 89 % | **91 %** |
| HF test: fusión | 92 % | 92 % |

Modelos reentrenados con la caché nueva (`out/eval_hf_ola6`) pasan a ser los de por defecto.
En Zarautz el problema que queda es el nombre: la mayoría de giros salen como "turn" (13 "a
media pared", 6 "en el labio pero la trayectoria gira solo 16-45°"). Pendiente de la
anotación del entrenador: en surf libre muchos giros no son maniobras (tipo "giro").

## Spray para separar snap de top turn (2026-11-30, prototipo, no integrado)

Criterio del entrenador: el top turn es un giro amplio sobre el canto con las quillas
agarradas; en el snap la cola derrapa y suelta las quillas: **sin spray no hay snap**.

Medida probada: píxeles blancos (S < 60, V > 185) en una ventana alrededor de la caja del
surfista y **por encima de la cresta**, en unidades de caja²; por giro, el pico en su ventana
menos la mediana del segundo anterior. A ojo mide bien el abanico (A03CDBD5, 2,9-3,3 s).

Con la anotación no experta de Claude (Zarautz): subida mediana aéreo 1,54 · snap 0,41 ·
re-entry 0,37 · top turn 0,14 · bottom turn 0,03; snap frente a top turn AUC 0,59. Pero
varios "top turn" anotados tienen spray claro (A03CDBD5 8,4-8,8 s): según el criterio son
snaps, así que la etiqueta, no la medida, explica parte del solape. Contaminación: el labio
que rompe por encima de la línea de cresta también cuenta. Pendiente: umbral con la
anotación del entrenador antes de integrarlo en las reglas.

## Anotación del entrenador en Zarautz (2026-11-30)

El dueño (entrenador) anotó 21 clips con `scripts/anotar_maniobras.py` (a ciegas): 112
maniobras (`data/labels/anotacion_propios_Axier.csv`): bottom turn 45, snap 26, top turn 11,
giro 9, aéreo 7 (varios "aéreo 360"), re-entry 6, otras 8. Descarta C7B95FCB (varias olas) y
C0C0FE5F desde 12 s (otros surfistas y cambios de plano).

- **SurfRead frente al entrenador** (`eval/comparar_propios.py`): maniobra encontrada 55 %,
  nombre exacto 12 %, familia 16 %. SurfRead segmenta pocos giros (MAH00023: 14 anotados,
  4 trozos).
- **Claude frente al entrenador** (16 clips comunes, 83 maniobras): Claude marca algo en el
  87 %, mismo nombre 37 %, misma familia 52 %; se salta muchos bottom turns. La anotación de
  Claude no sirve de referencia; la del entrenador sí.
- **Causa principal: la altura en cuerpos.** Las paredes miden ~2,3 cuerpos (mediana); entre
  el bottom turn y el giro de arriba el surfista sube ~0,5-0,7 cuerpos, menos que el mínimo del
  zig-zag (0,8), y el bottom turn exige 1,2 cuerpos bajo la cresta. En **fracción de la pared**
  (0 cresta, 1 base, con `base_y`): bottom turn mediana 0,54 (p25 0,43), giros arriba 0,18
  (p75 0,24); separación AUC **0,99** frente a 0,88 en cuerpos.
- **Spray con las etiquetas del entrenador**: en los vídeos verticales de plano abierto la
  medida (en unidades de caja) se dispara con surfistas diminutos; solo orilla: snap frente a
  top turn AUC 0,69 con 20 snaps y 5 top turns (pocos para fijar umbral), snap frente a
  bottom turn 0,85. No se integra.

## Reglas en fracción de la pared (2026-11-30)

Altura en la pared = distancia bajo la cresta / altura de la pared (0 cresta, 1 base; la
pared = `base_y - lip_y`, en cajas). El zig-zag y los límites de giro usan esa fracción
(`segmentation.face`: oscilación mínima 0,2, núcleo 0,1, banda arriba 0,4) cuando se conoce
la pared en ≥ 50 % de los fotogramas; si no, cuerpos como antes. Bottom turn: ≥ 0,4 de la
pared **o** ≥ 1,2 cuerpos bajo la cresta; giro arriba: ≤ 0,3 de la pared **o** ≤ 0,8 cuerpos
(cualquiera de las dos: en olas pequeñas manda la fracción, en retransmisiones la base es
menos fiable y mandan los cuerpos). Re-entry, aéreo y floater siguen en cuerpos (por encima
del labio). El entrenador señala que casi toda maniobra arriba empieza con un bottom turn:
el zig-zag ya alterna abajo → arriba.

Reproducido desde las cachés (mismas señales, reglas nuevas):

| | Cuerpos | Fracción (solo) | Fracción o cuerpos |
|---|---|---|---|
| Zarautz, entrenador (110 maniobras): encontradas | 55 % | 75 % | **76 %** |
| Zarautz, entrenador: familia | 20 % | 40 % | **41 %** |
| HF test (211) | 42,4 % | 41,9 % | **47,1 %** (roller 47 → 57 %) |
| HF val (110) | **46,4 %** | 41,8 % | 44,5 % (cutback 80 → 72 %) |

Probado: oscilación 0,15 / 0,25 (familia 44 / 35 %); se deja 0,2 sin ajustar más a la
anotación. Efecto colateral: en el clip sintético el giro de arriba es más corto y pasa de
re-entry a snap; el rasgo "recepcion_compacta" de los consejos desaparece (test relajado).

## Giros arriba y aéreos con la fracción de la pared (2026-11-30)

Diagnóstico con la anotación del entrenador: de sus giros arriba mal clasificados, 16 no se
segmentan (subida pequeña) y 11 salen "turn" porque la trayectoria gira < 50°. Sus aéreos
quedan todos por encima de la cresta (-0,04 a -0,28 de la pared; snaps y top turns ≥ 0,04),
pero la regla pedía 1 cuerpo por encima y además los vetaba por "no hay pared alrededor" (en
el aire alrededor hay cielo y spray). Snap frente a top turn: la trayectoria no los separa
(tasa de giro mediana 220 frente a 310 °/s, núcleo 0,68 frente a 0,73 s).

Cambios: (1) por la vía de la fracción, el giro arriba no exige ángulo de trayectoria
(`top_turn.angle_with_face: false`: el zig-zag ya vio subir y bajar); (2) aéreo si los pies
pasan la cresta ≥ 0,03 de la pared (`aerial.max_face_pos: -0.03`; probado -0,1: peor), sin el
veto de la pared alrededor.

| | Fracción (antes) | + sin ángulo | + aéreo por fracción |
|---|---|---|---|
| Zarautz, entrenador: familia | 41 % | 49 % | **54 %** (aéreo 0 → 71 %) |
| Zarautz: snap / top turn | 38 / 36 % | 62 / 55 % | 62 / 55 % |
| Zarautz: "giro" | 22 % | 11 % | 11 % |
| HF val | 44,5 % | 50,9 % | **55,5 %** (360 0 → 26 %) |
| HF test | 47,1 % | 52,4 % | **56,7 %** (360 0 → 31 %) |

En el clip sintético el giro de arriba (un tercio de pared sobre la cresta) pasa a aéreo; los
tests del clip aceptan aéreo. Sigue sin resolver: snap frente a top turn.

## Cinemática de los giros (2026-11-30)

Trayectoria compensada (σ = 3 fotogramas), escala con la altura del surfista (1,6 m
supuestos): velocidad, aceleración centrípeta |ẋÿ − ẏẍ| / v, radio v²/a y velocidad de salida
/ entrada (0,4 s antes y después). Anotación del entrenador, Zarautz, medianas:

| Maniobra | n | v entrada | v salida | salida/entrada | pico (g) | radio mín. |
|---|---|---|---|---|---|---|
| bottom turn | 41 | 3,9 m/s | 4,9 | **1,21** | 0,6 | 4,1 m |
| top turn | 11 | 6,3 | 4,5 | 0,68 | 0,8 | 1,6 m |
| snap | 23 | 4,8 | 1,6 | **0,39** | 0,6 | 0,8 m |
| re-entry | 5 | 6,2 | 3,5 | 0,49 | 0,7 | 0,5 m |
| aéreo | 7 | 6,4 | 2,3 | 0,38 | **1,1** | 0,9 m |

Coherente con el entrenamiento: el bottom turn gana velocidad, el snap frena (la cola
derrapa). Snap frente a top turn, solo orilla (20 / 5): pérdida de velocidad AUC 0,60; radio y
aceleración no separan. Planar, picos aplanados por el suavizado (giros reales 1-3 g), escala
según lo agachado que vaya el surfista. En el artículo: sección "Turn kinematics", tabla IV.

## Referencias, intervalos y modelos en Zarautz (2026-11-30)

`eval/evaluar_modelos.py`: reglas (reetiquetadas con la configuración actual), pose, vídeo y
fusión sobre un conjunto, con acierto amplio, acierto medio por clase (media de recalls), IC
95 % por bootstrap de clips, "siempre la clase más frecuente" y azar.

**HF test (211; 360 36, cutback 47, roller 104, take-off 24)**, antes de la regla de la parada:

| | acierto (IC 95 %) | medio por clase (IC 95 %) |
|---|---|---|
| azar | 25 % | 25 % |
| siempre roller | 49 % | 25 % |
| reglas | 56 % (50-63) | 50 % (42-57) |
| pose | 91 % (87-95) | 91 % (87-95) |
| vídeo | 82 % (77-87) | 85 % (80-89) |
| fusión | 92 % (89-96) | 93 % (90-97) |

**Zarautz: 55 clips recortados (±0,5 s) alrededor de las maniobras del entrenador**
(`data/propios_clips`, clases: roller = snap/top turn/re-entry 44, 360 = aéreo 7, cutback 2,
take-off 2):

| | acierto (IC 95 %) | medio por clase (IC 95 %) |
|---|---|---|
| azar | 25 % | 25 % |
| siempre roller | 80 % | 25 % |
| reglas | 51 % (38-64) | 58 % (33-84) |
| pose | 75 % (62-85) | 65 % (49-91) |
| vídeo | 38 % (25-51) | 69 % (44-83) |
| fusión | 64 % (51-76) | 62 % (45-87) |

**Los modelos aprendidos no generalizan a las olas propias**: la pose cae de 91 a 75 % (por
debajo de "siempre roller"), la fusión de 92 a 64 %, el vídeo de 82 a 38 % (llama "360" o
"take-off" a 24 de 44 rollers). Entrenados con retransmisiones de profesionales; aquí surf
libre, olas pequeñas, surfista más pequeño en el plano. Las clases pequeñas (2 clips) hacen
los intervalos por clase muy anchos.

## Snap por parada; re-entry por ir y volver (2026-11-30)

Criterio del entrenador: el snap se queda unos fotogramas casi parado mientras saca el spray;
el top turn es un arco continuo; el re-entry vuelve hacia donde venía y gira otra vez hacia
donde iba. Medido en sus giros (velocidad compensada, parada = < 35 % de la velocidad de
entrada): parada ≥ 0,2 s en 80 % de snaps frente a 20 % de top turns (orilla; AUC 0,70, la
mejor señal snap/top probada). Regla: `top_turn.snap_min_stall_s: 0.2`.

| | Antes | Snap por parada |
|---|---|---|
| Zarautz, nombre exacto | 34 % | **45 %** (snap 2 → 13 de 26; top turn 4 → 5 de 11) |
| Zarautz, familia | 54 % | 55 % |
| HF val | 55,5 % | **59,1 %** |
| HF test | 56,7 % | **60,5 %** |

Re-entry (ir y volver): en la ventana anotada separa (inversiones en 71 % de re-entries frente a
18 % de top turns, AUC 0,77, n = 7), pero en el giro segmentado no: los re-entries muestran
0,03-0,24 s hacia atrás y varios snaps 0,4-0,8 s. Implementada y **desactivada**
(`re_entry.min_back_s: .inf`) hasta tener más re-entries anotados.

## Modelos entrenados también con Zarautz (2026-11-30, dejando fuera un vídeo)

`eval/entrenar_con_propios.py`: para cada uno de los 21 vídeos de origen, pose y cabeza de
vídeo entrenadas con HF train + los clips propios de los otros vídeos (×5), época elegida en HF
val, predicción de los clips del vídeo dejado fuera. 55 clips (roller 44, 360 7, cutback 2,
take-off 2).

| | Sin Zarautz | Con Zarautz (LOVO) | medio por clase (LOVO, IC 95 %) |
|---|---|---|---|
| siempre roller | 80 % | 80 % | 25 % |
| reglas | 51 % | 51 % | 58 % (32-83) |
| pose | 75 % | 73 % (62-84) | 65 % (48-90) |
| vídeo | 38 % | **65 %** (53-78) | 59 % (41-85) |
| fusión | 64 % | **73 %** (62-84) | 62 % (43-87) |

El vídeo mejora mucho en rollers (25 → 66 %) y la fusión llega al 73 %, pero nada supera
"siempre roller" (80 %) y el acierto medio por clase no sube (los cutbacks y take-offs propios
son 2 cada uno; la pose no aprende nada de 44 clips propios frente a 741 públicos). Hacen falta
más clips propios anotados, sobre todo de clases distintas de roller, para que el
entrenamiento con datos propios sirva.

## Comparación con métodos conocidos (2026-11-30)

- **Modelos públicos del autor del dataset** (`eval/baselines_publicos.py`):
  `2nzi/videomae-surf-analytics` y `2nzi/timesformer-surf-analytics` (CC BY-NC 4.0, ajustados de
  extremo a extremo; su ficha: VideoMAE 85,3 % en un test de 211 clips, el tamaño del nuestro).
  Descargados solo config, preprocesador y safetensors, versión fijada. 16 / 8 fotogramas
  repartidos por todo el clip.
- **ST-GCN** (`eval/stgcn.py`): red de grafo espacio-temporal sobre los 26 puntos (sin ola),
  entrenada por nosotros con HF train, época elegida en HF val (87 % equilibrado).

| | HF test acierto | medio por clase | Zarautz acierto | medio por clase |
|---|---|---|---|---|
| siempre roller | 49 % | 25 % | 80 % | 25 % |
| VideoMAE público | 77 % (72-83) | 80 % | 42 % (29-55) | 67 % |
| TimeSformer público | 78 % (73-83) | 82 % | 53 % (40-65) | 70 % |
| ST-GCN (solo esqueleto) | 82 % (77-87) | 84 % | 56 % (44-69) | 74 % |
| reglas SurfRead (actuales) | 60 % (54-67) | 52 % | 51 % | 58 % |
| pose SurfRead (esqueleto + ola) | 91 % | 91 % | 75 % | 65 % |
| fusión SurfRead | **92 %** | **93 %** | 64 % | 62 % |

En el test público, la pose con la ola supera en 9 puntos al ST-GCN que ve el mismo esqueleto
sin ola, y los modelos públicos quedan en 77-78 % (85 % en su ficha: nuestro muestreo de
fotogramas no es necesariamente el suyo). En Zarautz todos caen; ninguno supera "siempre
roller" en acierto; en acierto medio por clase los intervalos son muy anchos (dos clases con 2
clips) y no hay un ganador claro.

## Take-off con las caderas bajas (2026-11-30)

El entrenador señaló que SurfRead llamaba bottom turn al inicio de MAH00012 (tumbado, manos en
la tabla, se levanta). Causa: el recuadro tumbado solo era 1,4-1,5 veces más ancho que alto
(regla: ≥ 1,6) y la pose de un surfista tumbado es inestable (tronco 3-87°), con huecos; un
tronco "vertical" suelto en un hueco cerraba el take-off a los 0,6 s. Señal clara: caderas
sobre los pies -0,3..0,2 troncos tumbado, 1,0-1,6 de pie. Regla: tumbado = recuadro ≥ 1,25 y
caderas ≤ 0,3 (huecos de ≤ 4 fotogramas rellenados); de pie por el tronco solo con las caderas
vistas arriba, si no, solo por el recuadro alto. MAH00012: take-off 0,1-1,7 s (entrenador
1,3-2,3); los dos take-offs anotados de Zarautz, bien. HF test take-off 38 → 42 % (+1 clip),
total 60,5 → 61 %; val igual.

## Fade oculto (2026-11-30)

El entrenador no usa "fade" (no lo marca en ningún vídeo). Se deja de mostrar (`fade.report: false`)
pero sigue evitando que el primer tramo hacia atrás tras el take-off se lea como cutback. MAH00012:
take-off y luego bottom turn. Métricas sin cambio.

## Revisión científica del artículo (2026-11-30)

Revisión como revisor externo y cambios hechos:

- **Ablación de la ola en el modelo de pose** (`eval/ablacion_ola.py`, 3 semillas): test público
  pose+movimiento+ola 91 ± 1 %, sin ola 90 ± 1 %, solo pose 88 ± 1 %; Zarautz 71 / 68 / 64 %
  (medio por clase 64 / 79 / 70 %). **La ola apenas aporta al modelo aprendido**: la ventaja sobre
  el ST-GCN viene de sus rasgos y arquitectura. La ola aporta en las reglas (19 → 60 %) y en la
  explicación. El artículo deja de afirmar que "la ola es el contexto que falta" para el modelo.
- **Modelos públicos reproducidos** (`eval/baselines_publicos.py --muestreo tutorial`: ventana
  centrada de 4n fotogramas submuestreada a n, 224² sin recorte): test público VideoMAE 90 %
  (medio 88 %), TimeSformer 91 % (91 %), por encima de su ficha (85,3 %). Con muestreo uniforme y
  recorte central: 77-78 %. Zarautz: 45 % / 62 % (medio 68 % / 73 %). En el test público nuestros
  modelos empatan con ellos (90-92 %).
- **Intervalos por vídeo** en Zarautz (`evaluar_modelos.bootstrap(groups=...)`): más anchos, p. ej.
  pose 75 % (60-86), fusión 64 % (47-80).
- **Reglas ajustadas dejando un vídeo fuera** (`eval/reglas_lovo.py`, 4 umbrales, 81
  combinaciones): vídeos fuera 53 % exacto, 63 % familia, frente a 45 % / 55 % con los valores
  fijados: los valores del artículo no son optimistas.
- Texto: resumen, contribuciones, protocolo y métricas definidas, tabla de criterios de las
  maniobras, ética y disponibilidad, discusión y conclusión reescritas; referencias SSD, proyecto
  UFRN y Flowstate.

## IA explicable (XAI) y recorte guiado por SurfRead (2026-11-30)

**Modelo de pose: importancia por permutación** (`eval/importancia_pose.py`, 10 permutaciones):
caída de acierto al mezclar cada grupo entre clips. Test público (91 %): articulaciones -52 pts,
visibilidad -1, señales del cuerpo +1, recuadro 0, movimiento 0, ola -1. Zarautz (75 %):
articulaciones -13, el resto 0 a ±2.

**Modelo de pose: SHAP exacto por grupos** (`eval/shap_pose.py`, 6 grupos, 64 coaliciones por
clip, ausente = media de train): parte de |φ| en test público: articulaciones 66 % (grupo
principal en el 90 % de los clips), visibilidad 6, señales 6, recuadro 5, movimiento 8, ola 8 %.
Zarautz: articulaciones 43 % (principal en 64 %), recuadro 18 % (18 %), ola 12 % (13 %),
visibilidad 10, señales 10, movimiento 7 %. Acuerdo de orden SHAP-permutación en el público:
Spearman 0,60. Con surfistas pequeños el modelo se apoya menos en la pose y más en el recuadro y
la ola.

**Recorte en el surfista para los modelos de vídeo públicos** (`baselines_publicos.py --recorte
--si-menor`): cuadrado de 6× la caja del surfista (seguidor de SurfRead), solo si el surfista
mide < 15 % del alto (mediana: público 23 %, Zarautz 10 %).

| | Público entero | Público recorte adapt. | Zarautz entero | Zarautz recorte adapt. |
|---|---|---|---|---|
| VideoMAE público | 90 % (88) | 89 % (86) | 45 % (68) | **60 % (88)** |
| TimeSformer público | 91 % (91) | 89 % (90) | 62 % (73) | 42 % (67) |

(acierto, entre paréntesis acierto medio por clase). Recorte siempre (6×): público VideoMAE 82 %,
TimeSformer 81 %. VideoMAE + recorte adaptativo: el mejor acierto medio por clase en Zarautz;
TimeSformer empeora (sus 8 fotogramas y su atención dividida parecen necesitar contexto).

**Mapas de calor de los modelos de vídeo públicos** (`eval/explicar_video.py`; SmoothGrad en CPU:
78 s → 4 s por clip frente a la GPU MPS). Lift = parte del calor en la caja del surfista (×1,5)
/ parte de la imagen; mediana (acertados / fallados):

| | Público (60) | Zarautz (55) |
|---|---|---|
| VideoMAE SmoothGrad | 2,80 (2,78 / 3,71) | 4,37 (4,91 / 4,22) |
| VideoMAE oclusión | 2,34 (2,09 / 4,66) | 1,43 (**2,37 / 0,10**) |
| VideoMAE atención | 1,28 | 1,33 |
| TimeSformer SmoothGrad | 2,68 | 3,36 |
| TimeSformer oclusión | 3,86 | 1,82 |

Todos miran al surfista más que el azar. Los gradientes lo hacen también cuando fallan; la
oclusión (causal) separa: en Zarautz los aciertos de VideoMAE dependen del surfista y los fallos no.
En Zarautz dependen menos del surfista que en el público (oclusión 1,4 frente a 2,3; 1,8 frente a
3,9). Acuerdo entre métodos, clip a clip: Spearman 0,04-0,86. Límite: el lift usa la caja del
seguidor; en algún clip está en otra persona. En el artículo: sección "What do the models look
at?", tablas VII y VIII, figura 4.

## Revisión Q1 (2026-11-30): métricas y pruebas que pediría un revisor

### A · Detección temporal estándar en las olas completas (`eval/deteccion_temporal.py`)

La medida anterior ("encontrada" si cualquier segmento se solapa ±0,3 s) es blanda. Ahora, como en
detección temporal de acciones: emparejamiento uno a uno (mayor tIoU primero), acierto si tIoU ≥ τ;
segmentos sobrantes = falsos positivos, maniobras sin pareja = falsos negativos. Las reglas no dan
puntuación de confianza, así que en lugar de mAP se da precisión / recall / F1 (con puntuación
constante, AP = P × R). IC 95 % remuestreando vídeos. 21 vídeos, 110 maniobras del entrenador,
93 segmentos de SurfRead.

| | nivel | tIoU 0,1 P / R / F1 | tIoU 0,3 | tIoU 0,5 |
|---|---|---|---|---|
| Reglas | segmento | 78 / 66 / **72** [57-83] | 72 / 61 / **66** [51-78] | 55 / 46 / **50** [36-62] |
| Reglas | familia | 62 / 53 / **57** [41-70] | 59 / 50 / **54** [39-67] | 43 / 36 / **39** [26-50] |
| Reglas | exacta | 54 / 45 / **49** [34-62] | 51 / 43 / **46** [32-58] | 37 / 31 / **33** [22-43] |
| Mismos segmentos, todo «bottom_turn» | familia/exacta | 37 / 31 / 33 | 31 / 26 / 29 | 20 / 17 / 19 |
| Reglas, umbrales dejando un vídeo fuera | segmento | 77 / 72 / 74 | 69 / 65 / 67 | 51 / 48 / 50 |
| | familia | 63 / 59 / 61 | 59 / 55 / **57** [43-68] | 45 / 42 / 43 |
| | exacta | 54 / 51 / 53 | 50 / 47 / **49** [37-59] | 37 / 35 / 36 |

Lectura: el momento de la maniobra se encuentra bien (F1 66 % a tIoU 0,3); la etiqueta añade
información real (familia 54 % frente a 29 % de la referencia ciega); a tIoU 0,5 todo baja porque
los segmentos de SurfRead y los del entrenador tienen fronteras distintas (los del entrenador son
cortos). Ajustar dejando un vídeo fuera no empeora: los números no son optimistas.

### C · El recorte guiado, elegido de forma honesta (`eval/recorte_lovo.py`)

R × la caja ∈ {3, 6, 9}, aplicado si el surfista mide < S del alto, S ∈ {0,1; 0,15; 0,25; 1}, o sin
recorte: 13 configuraciones. Para cada vídeo propio se elige con los otros 20.

| | sin recorte | R6 S0,15 (elegido mirando todo) | mejor en todo (optimista) | **dejando un vídeo fuera** |
|---|---|---|---|---|
| VideoMAE | 45 % (68) | 60 % (88) | 62 % (85), R9 S0,15 | **49 % (81)** |
| TimeSformer | 62 % (73) | 42 % (67) | 62 % (73), sin recorte | **62 % (73)** |

El recorte ayuda a VideoMAE también de forma honesta (equilibrado 68 → 81 %), pero menos de lo que
decía el artículo (88 %). Se elige casi siempre S 0,15 (R9 ×16, R6 ×4). A TimeSformer no le ayuda.

### B · Pruebas emparejadas de McNemar (`eval/mcnemar.py`)

McNemar exacto sobre los clips donde solo acierta uno de los dos métodos; Holm sobre las
comparaciones planeadas de cada conjunto. (ST-GCN reentrenado para guardar predicciones por clip:
mismos números, 82 % / 56 %.) * = p de Holm < 0,05.

| Público (211) | acierto A / B | solo A / solo B | p (Holm) |
|---|---|---|---|
| fusión vs pose | 92 / 91 % | 6 / 3 | 1 |
| pose vs vídeo (nuestro) | 91 / 82 % | 25 / 7 | **0,013 *** |
| pose vs VideoMAE público | 91 / 90 % | 20 / 17 | 1 |
| fusión vs VideoMAE público | 92 / 90 % | 20 / 14 | 1 |
| pose vs ST-GCN | 91 / 82 % | 25 / 7 | **0,013 *** |
| pose vs reglas | 91 / 60 % | 71 / 6 | **< 10⁻¹³ *** |
| VideoMAE vs TimeSformer públicos | 90 / 91 % | 11 / 15 | 1 |

| Zarautz (55) | acierto A / B | solo A / solo B | p (Holm) |
|---|---|---|---|
| reglas vs pose | 51 / 75 % | 3 / 16 | **0,031 *** |
| reglas vs VideoMAE público | 51 / 45 % | 11 / 8 | 1 |
| VideoMAE + recorte (dejando un vídeo fuera) vs sin recorte | 49 / 45 % | 6 / 4 | 1 |
| fusión LOVO vs fusión | 73 / 64 % | 6 / 1 | 0,63 |
| vídeo LOVO vs vídeo | 65 / 38 % | 18 / 3 | **0,012 *** |
| pose vs ST-GCN | 75 / 56 % | 15 / 5 | 0,25 |

Lectura: en el público, nuestros modelos aprendidos empatan con los públicos (no se puede decir
que sean mejores) y superan a ST-GCN; en Zarautz casi nada es significativo con 55 clips, salvo
pose > reglas en acierto y la mejora del vídeo al entrenar con los otros vídeos propios. La
mejora del recorte es de acierto medio por clase (clases pequeñas), no de acierto. Los clips de un
mismo vídeo no son independientes: en Zarautz los p son algo optimistas.

### E · Referencia estándar para la ola: SegFormer con las mismas autoetiquetas (`eval/entrenar_segformer.py`)

SegFormer-B0 (`nvidia/mit-b0`, licencia NVIDIA no comercial: solo comparación) ajustado entero,
mismas 659 autoetiquetas, clases, pérdida y clips de validación que nuestro segmentador; 40 épocas
en la GPU del Mac (~1 min/época). Variantes: solo RGB y RGB + mapa de la caja del surfista (4.º canal).
Métodos `segformer` y `segformer_caja` de `eval/evaluar.py`.

| Método | 7 clips: ola | espuma | estab. | saltos | error líneas | Aéreos: ola | espuma |
|---|---|---|---|---|---|---|---|
| SegFormer-B0 RGB | 0,72 | 0,44 | 0,90 | 11 % | 0,42 | 0,77 | 0,40 |
| SegFormer-B0 RGB + caja | 0,73 | 0,46 | 0,90 | 10 % | 0,42 | 0,76 | 0,41 |
| Segmentador DINOv2 + caja (nuestro) | 0,74 | 0,54 | 0,91 | 6 % | 0,50 | **0,81** | **0,52** |
| **Líneas + segmentador (SurfRead)** | **0,79** | **0,60** | **0,92** | **2 %** | **0,27** | 0,69 | 0,30 |

Un segmentador estándar moderno con los mismos datos no llega a nuestro segmentador ni, sobre todo,
al método completo: lo que más aporta es el seguimiento de cresta y base (error de líneas 0,27
frente a 0,42). Tiempos medidos con la GPU compartida (otro proceso entrenando).

### D · Prueba de cordura de los mapas de calor (`eval/cordura_xai.py`)

Prueba de aleatorización de parámetros (Adebayo et al., NeurIPS 2018) en 20 clips propios y 20
públicos (muestra; todos los clips eran ~7 h). Para la misma entrada y clase: mapa del modelo
entrenado frente al de la cabeza reiniciada ("head") y al de la red entera aleatoria ("all").
ρ = Spearman entre mapas (28 × 28 por fotograma); lift sobre el surfista.

| | | Propios ρ head / all | lift entr. / head / all | Público ρ head / all | lift entr. / head / all |
|---|---|---|---|---|---|
| VideoMAE | SmoothGrad | 0,93 / 0,48 | 5,1 / 4,0 / 1,0 | 0,96 / 0,21 | 2,9 / 2,4 / 1,0 |
| | Oclusión | **0,03** / −0,11 | 1,6 / **1,0** / 0,6 | **0,31** / 0,05 | 1,9 / **1,0** / 0,4 |
| | Atención | 1,00 / −0,05 | 1,5 / 1,5 / 1,0 | 1,00 / 0,00 | 1,4 / 1,4 / 1,0 |
| TimeSformer | SmoothGrad | 0,65 / 0,22 | 3,1 / 3,3 / 1,1 | 0,70 / 0,13 | 3,3 / 3,0 / 1,0 |
| | Oclusión | 0,51 / 0,14 | 2,2 / 2,0 / 0,9 | **0,17** / 0,17 | 3,7 / 1,8 / 0,8 |

La oclusión pasa (cambia con la cabeza aleatoria; el lift cae a 1). SmoothGrad casi no cambia con
la cabeza aleatoria: refleja bordes de la red, no la clase (por eso "miraba al surfista" también
al fallar). La atención no depende de la cabeza (1,00 por construcción). En el artículo solo la
oclusión se lee como evidencia de la decisión.

## Resolución y fps (`eval/resolucion.py`, 2026-12-01)

Seis olas propias a 1080p (51 maniobras del entrenador), recodificadas con OpenCV a 720p y 480p
(lado corto) y a la mitad de fps (12,5-15). Pipeline completo en cada una (2 procesos en paralelo;
el tiempo incluye la competencia entre ellos).

| Entrada | Surfista encontrado | Cambio cresta / base (fracción del alto) | F1 tIoU 0,3 segmento / familia / exacta | s por s de vídeo |
|---|---|---|---|---|
| Original | 82 % | — | 68 / 56 / 49 | 23 |
| 720p | 80 % | 0,000 / 0,002 | 71 / 61 / 54 | 20 |
| 480p | 79 % | 0,000 / 0,004 | 66 / 59 / 51 | 20 |
| Mitad de fps | 69 % | 0,021 / 0,008 | 38 / 28 / 25 | 10 |

La resolución apenas importa (la ola se calcula a un ancho de trabajo fijo: cresta idéntica). Los
fps sí: varios parámetros del seguidor y de las reglas están en fotogramas (`smooth_sigma_frames`,
`fill_gap_frames`, `velocity_frames`, `min_track_frames`, `center_sigma_frames`…), así que a la
mitad de fps duran el doble. Pendiente: pasarlos a segundos y repetir. Recomendación de grabación:
720p y 25-30 fps.

## Detector de spray (`surfread.spray`, `eval/spray_detector.py`, `eval/spray_reglas.py`, 2026-12-01)

El spray es gris y semitransparente (saturación 20-70, brillo ~176), por encima de la cresta y
a la altura del cuerpo: el umbral de blanco (`whitewater_mask`) no lo separa de la espuma
(AUC 0,45 por fotograma; `eval/spray_proto.py`). Detector: recorte cuadrado de 3 alturas de caja
alrededor del surfista, rasgos de parche DINOv2-small congelados, regresión logística por parche
entrenada con los polígonos del entrenador. Dejando un vídeo fuera (14 vídeos, 190 fotogramas):

| | Resultado |
|---|---|
| Parche (spray / no) | AUC 0,90 |
| Fotograma (¿hay spray?) | AUC 0,87; acierto 84 % (mayoritaria 60 %) |
| Giro: tiempo con spray, snap vs top turn | mediana 0,80 s vs 0,16 s; AUC 0,77; 75 % (66 %) |

En las reglas (21 olas, F1 exacta a tIoU 0,3, umbral de spray elegido dejando un vídeo fuera):

| Regla del snap | F1 exacta |
|---|---|
| parada (actual) | 48 |
| spray | 46 |
| parada o spray | 47 |
| parada y spray | 48 |

No mejora: la parada ya acierta 18 de los 22 pares snap / top turn emparejados. Se queda la
parada (`top_turn.snap_rule: stall`); el detector y las variantes quedan en el código.

## Ajustes en segundos (2026-12-01)

Seguimiento, pose, cresta, reglas y coach en segundos (referencia 30 fps). Reprocesadas las 22
olas propias (copia anterior en `out/propios_frames`): F1 tIoU 0,3 65 / 55 / 48 (antes 66 / 54 /
46); test público, reglas 61 % (53 % equilibrado). Resolución (6 olas): original 73 / 62 / 56,
720p 71 / 62 / 56, 480p 68 / 59 / 52, **mitad de fps 65 / 55 / 48** (con ajustes en fotogramas
38 / 28 / 25), surfista encontrado 76 % (antes 69 %). Los tiempos de esta tanda no valen (el Mac
se suspendió). La tabla de cinemática no se ha recalculado.

## ¿Dónde se pierden las maniobras? (`eval/errores_deteccion.py`, 2026-12-01)

Con tIoU 0,3 y cualquier etiqueta, de las 44 maniobras del entrenador sin pareja: 29 sin ningún
segmento de SurfRead (27 al principio o al final de la ola), 8 fundidas con otro giro, 7 con
fronteras distintas. De las 29, la mitad con el surfista sin seguir:

- **C0C0FE5F**: dos olas en el vídeo; el entrenador anotó la primera y SurfRead analiza la
  segunda (5 maniobras).
- **Uniones del seguidor**: el mismo surfista partido en dos tramos con huecos de 0,1-1,1 s y
  distancias de 0,9-1,3 (límite 0,6-1,08; otras personas ≥ 3). `stitching.max_gap_dist`
  0,6 → 1,0 y `max_gap_s` 1,0 → 1,2: 4 olas unidas (comprobado a ojo: misma persona), F253D005_a
  +0,5 s; en el test público cambia la pista principal de 5 de 211 clips (no reprocesado).
  **F1 tIoU 0,3: 65 / 55 / 48 → 69 / 57 / 49**; sin segmento 29 → 25.
- **1EE4AAA4** (7 maniobras): surfista diminuto lejos; la banda de ola medida es toda la
  espuma (pared 4-7 cuerpos), así que sus subidas son una fracción pequeña.

**Oscilación y tamaño de ola** (pregunta del entrenador): en 81 giros del entrenador la subida /
bajada en cuerpos no depende del tamaño de la pared (0,67 en paredes de 2 cuerpos, 0,78 en
3; Spearman 0,05), así que en fracción de pared baja en las olas grandes (0,33 → 0,21;
Spearman −0,49). Un mínimo alternativo en cuerpos (`segmentation.face.min_swing_body`)
encuentra más maniobras (0,3 cuerpos: 70 → 80) pero añade más segmentos sin maniobra del
entrenador (24 → 39): F1 70-71 frente a 69, 67 eligiéndolo dejando un vídeo fuera. Queda
desactivado (`null`).

Spray en las reglas, recalculado: parada 49, spray 48, parada o spray 48, ambas 49.

## Revisión ciega mezclada (`scripts/revisar_segmentos.py`, `eval/revision.py`, 2026-12-01)

66 fragmentos al azar, sin fuente ni etiqueta: 33 segmentos de SurfRead sin pareja (con el
mínimo de oscilación de 0,3 cuerpos) y 33 maniobras del propio entrenador como control
(`data/labels/revision_segmentos_Axier.json`).

- **Controles (coherencia del entrenador consigo mismo):** 32 de 33 confirmados como maniobra
  (1 dudoso), pero **misma etiqueta solo en el 66 %** y misma familia en el 75 %. Los bottom turns
  se mantienen (10 de 10); cambian los giros de arriba y las raras: top turn → snap 2, snap →
  top turn 1, roundhouse → snap / re-entry, aéreo → 360 / floater, giro → bottom turn / re-entry,
  floater → snap. Es el techo humano frente al 49 % exacto / 57 % familia de SurfRead.
- **Segmentos extra de SurfRead:** 11 de 33 aceptados (33 %): 6 bottom turns, 3 "turn" (bottom
  turns para el entrenador), 1 take-off, 1 top turn (una caída al intentar un aéreo). 21
  rechazados: 7 de 8 top turns, varios marcados por el entrenador como **bombeo** (no es maniobra).
- **Anotación revisada** (`anotacion_propios_Axier_revisada.csv`, +11 "añadidas tras revisión
  ciega"), F1 tIoU 0,3 cualquiera / familia / exacta:

| Reglas | Original | Revisada |
|---|---|---|
| configuradas | 69 / 57 / 49 | 73 / 59 / 51 |
| mínimo 0,3 cuerpos | 70 / 56 / 48 | 76 / 58 / 50 |

El mínimo en cuerpos encuentra mejor el momento con la anotación revisada (+3), pero no la
etiqueta. Los falsos positivos que quedan son sobre todo bombeos tomados por giros.

## C0C0FE5F recortado, caídas y bombeo fuera, reglas nuevas probadas (2026-12-01)

- **C0C0FE5F → C0C0FE5F_a (0-12 s)**: nota del entrenador "a partir del segundo 12 entran otros
  surfistas y cambio de planos"; SurfRead analizaba la segunda ola. Original en
  `data/propios/originales/`; anotaciones, spray, FICHA y mapa del segundo anotador renombrados.
  Aun así solo 1 de sus 5 maniobras: grabado desde el agua, la "cresta" medida es el horizonte.
- **Caídas, bombeo y fade no se cuentan como segmentos** (`deteccion_temporal.NOT_MANOEUVRES`): el
  entrenador no los marca como maniobra.
- **F1 tIoU 0,3: 72 / 60 / 52** (precisión 81 %, recall 65 %); dejando un vídeo fuera 72 / 62 / 55.
  Revisada: 76 / 61 / 54.
- **Confusión** (71 encontradas): nombre exacto 50; misma familia 8 (snap ↔ top turn 4, re-entry →
  snap / top turn 3, roundhouse → cutback 1); otra familia 13 (giro → top turn / snap 3, aéreo → otra
  3, bottom → turn 3, snap → cutback 2…). Giro 0/9 y re-entry 0/7 (regla del re-entry apagada).
- **Reglas nuevas, umbral elegido dejando un vídeo fuera, ninguna sube el F1** (quedan en `null`):
  bombeo = giro de arriba > 1,0-1,4 s sin parada (quita 2-3 falsos, pierde 1-2 reales); giro de
  enlace = cambio de dirección < 20-50° sin parada (los giros del entrenador: 15° frente a 73-80°;
  con todos los datos 72 / 62 / 54, dejando un vídeo fuera 72 / 60 / 52).
- **Spray recalculado** con C0C0 renombrado (16 vídeos): parche AUC 0,90, fotograma 78 % (60 %),
  giro snap vs top turn AUC 0,69 (71 % vs 69 %): más débil que antes. En las reglas: parada 52,
  spray 46-47, parada o spray 48-51, ambas 48-49.

## Clases como resultado principal (2026-12-01)

El entrenador no distingue carving de cutback ni snap de re-entry (en la terminología estándar
lo que describía como "re-entry" es un cutback) y no quiere reetiquetar. Decisión: el artículo
da como resultado principal las **clases** (take-off, bottom turn, giro arriba = top turn / snap /
re-entry, cutback = cutback / roundhouse / carve, aéreo = aéreo / 360, floater, giro de enlace);
el nombre fino es secundario. Justificación: el entrenador mantiene la clase en el 75 % y el nombre
exacto en el 66 % al revisar a ciegas. Resultado principal en olas propias: **F1 de clase 60 %**
(tIoU 0,3), techo humano ~75 %. `scripts/reetiquetar.py` y `eval/taxonomia.py` quedan sin usar.

## La ola en fotogramas propios (`eval/conjunto_propios.json`, 2026-12-02)

107 fotogramas de las 22 olas propias (5 por ola), polígonos del entrenador
(`data/labels/anotacion_ola_propios_Axier.json`). Seguimiento de `out/propios`.

| Método | Ola | Espuma | Estab. | Saltos |
|---|---|---|---|---|
| Color | 0,23 | 0,25 | 0,91 | 24 % |
| Franja fija en el surfista | 0,51 | **0,45** | 0,87 | 6 % |
| CLIPSeg | 0,31 | 0,30 | 0,71 | 24 % |
| SegFormer RGB / + caja | 0,40 / 0,40 | 0,34 | 0,81-0,83 | 28-35 % |
| Segmentador DINOv2 + caja | 0,43 | 0,38 | 0,75 | 39 % |
| SurfRead (líneas, `min_body_frac` 0,10) | 0,53 | 0,41 | 0,85 | 9 % |
| **SurfRead (`min_body_frac` 0,03)** | **0,57** | 0,44 | 0,85 | 10 % |

Todo baja frente a los 7 clips de desarrollo (0,79). Bien desde la orilla con zoom (MAH00012 0,83,
MAH00004 0,78, A03CDBD5 0,69); mal en verticales lejanos de 1920 px con surfista de 50-70 px: la
unidad de cuerpo mínima (10 % de la altura = 192 px) ponía la base 3-4 cuerpos bajo los pies (toda
la espuma). `lineas.min_body_frac` 0,10 → 0,03: propios 0,53 → 0,57 (1DA12D54 0,31 → 0,50,
1EE4AAA4 0,29 → 0,46, C0C0FE5F_a 0,27 → 0,51, 11CF553C 0,17 → 0,24; ninguno peor); 7 clips
0,79 / 0,60 y aéreos 0,69 idénticos con 0,10, 0,03 y 0. Elegido 0,03 (igual media que 0, deja
algo de margen para el dron). Las olas propias se reprocesan con el valor nuevo.

## Olas propias reprocesadas con la ola corregida, y por tipo de grabación (2026-12-02)

`min_body_frac` 0,03, las 22 olas reprocesadas. F1 tIoU 0,3 cualquiera / clase / exacta:
**72 / 56 / 49** (P 76 %, R 69 %; antes 72 / 60 / 52 con P 81 %, R 65 %). Se encuentran más maniobras
en los vídeos lejanos (sin segmento 24 → 16) pero con peor clase: el F1 de clase baja 4 puntos.
Dejando un vídeo fuera 71 / 57 / 50. Revisada 75 / 58 / 51. Spray: parada 49, spray 44-45, parada o
spray 46-48, ambas 46-47.

**Por tipo de grabación** (`eval/por_grabacion.py`; grupos de FICHA.csv fijados antes de medir):

| Grabación | Olas | Maniobras | Cualquiera P / R / F1 | Clase P / R / F1 |
|---|---|---|---|---|
| Orilla, zoom, ≥ 720p | 10 | 59 | 84 / 81 / **83** | 68 / 66 / **67** |
| Orilla, zoom, 480p | 6 | 23 | 63 / 52 / 57 | 53 / 43 / 48 |
| Vertical lejano / desde el agua | 5 | 28 | 67 / 57 / 62 | 42 / 36 / 38 |

Con un vídeo bien grabado el F1 de clase (67 %) se acerca al techo del entrenador (75 %). La tabla
de resolución (`eval/resolucion.py`) no se ha rehecho con la ola corregida.

## Métricas pedidas por los revisores (`eval/metricas_revision.py`, 2026-12-02)

- Clips propios con exactitud balanceada y macro-F1, IC por bootstrap de vídeos (se re-sortean los
  remuestreos sin alguna clase, ~20 %): reglas 58 % / **60 %** (mejor macro-F1), pose 65 / 54,
  VideoMAE 68 / 50, VideoMAE + recorte (LOVO) **81** / 46, ST-GCN 74 / 50.
- Diferencias pareadas: público pose − VideoMAE +1,4 pts [−4,3; +7,1], fusión − VideoMAE +2,8
  [−2,8; +8,1]: no significativas y **equivalencia ±5 no demostrada** (TOST); sí demostrada pose ≈
  TimeSformer y fusión ≈ pose. Propios (bootstrap por vídeo, exactitud balanceada): recorte +13 [−2;
  +28] p = 0,27; pose − reglas +7 [−10; +25]; LOVO ±0. **Nada significativo** en clips propios.
- Detección temporal media sobre tIoU 0,1-0,7: 59 / 45 / 39 %. F1 por clase (0,3): bottom 63, arriba 62,
  aéreo 67, take-off 50, cutback 33, giro 0, floater 0 (macro 39 %).
- **Comparación homogénea con el entrenador** (acuerdo de clase sobre segmentos emparejados):
  SurfRead 58/76 = **76 %** [66-84] frente a entrenador consigo mismo 24/32 = **75 %** [58-87].

## Baselines aprendidos en las olas propias (`eval/baselines_aprendidos.py`, dejando un vídeo fuera)

1. Etiquetador interpretable sobre los mismos segmentos y rasgos que las reglas (76 segmentos con
   maniobra del entrenador): árbol de profundidad 3 **80 %**, logística L1 79 %, reglas 76 % de
   acuerdo de clase. El árbol aprende la misma lógica (arriba/abajo por el punto de giro, aéreo por
   altura sobre la cresta).
2. Detector temporal aprendido (boosting por fotograma con contexto ±0,5 s, suavizado a segmentos):
   F1 tIoU 0,3 **63 % / 53 %** (cualquiera / clase) frente a reglas 72 % / 56 %.

## SegFormer con el mismo seguimiento de líneas (`segmentador.backend: segformer_caja`, 2026-12-02)

| | 7 clips: ola / espuma / estab. / saltos / líneas | Aéreos | Propios ola / espuma |
|---|---|---|---|
| SegFormer-B0 (RGB+caja) + líneas | 0,78 / 0,59 / 0,92 / 3 % / 0,26 | 0,67 | 0,52 / 0,41 |
| SurfRead (DINOv2 + líneas) | 0,79 / 0,60 / 0,92 / 2 % / 0,27 | 0,69 | **0,57** / 0,44 |

Lo que aporta es sobre todo el seguimiento de cresta y base (los revisores tenían razón). En
propios, nuestro segmentador con líneas es mejor: +0,047 IoU por ola (bootstrap pareado sobre 22
olas, IC 0,011-0,086, p = 0,008; mejor en 14, peor en 5).

Casi-duplicados train/test del dataset público (`eval/duplicados_hf.py`, dHash ≤ 6/64 bits en 2 de
3 fotogramas): 7 de 211 clips de test (3 %) en train, 0 en val. Las fichas de los modelos públicos
no dicen con qué partición se entrenaron.

## Segundo entrenador (2026-12-03, `scripts/pagina_segundo_anotador.py`, `eval/acuerdo_anotadores.py`)

12 olas (86 maniobras del primer entrenador), a ciegas en la página local. "otra" se excluye en
los dos anotadores (el segundo marcó bombeos y 360 no terminados como "otra").

| F1 a tIoU 0,3 (IC 95 % por vídeos) | Cualquiera | Clase | Exacta |
|---|---|---|---|
| Entrenador 2 vs 1 | 89 [83-93] | 74 [66-82] | 63 [52-74] |
| SurfRead vs entrenador 1 | 72 [57-83] | 56 [38-71] | 48 [32-61] |
| SurfRead vs entrenador 2 | 66 [52-77] | 51 [32-66] | 43 [25-59] |

Kappa de Cohen en 80 pares: clase 0,76, exacta 0,61. Diferencia de clase humano − SurfRead
(frente al entrenador 1): 19 puntos [9-32]. En las maniobras que ambos encuentran, la clase
coincide en el 78 % (SurfRead-entrenador 1) frente al 84 % (entre entrenadores): la diferencia está
sobre todo en encontrar y delimitar las maniobras. El segundo entrenador no usó nunca "top turn"
(8 de los 10 top turns del primero los llamó snap). Definiciones en palabras: de acuerdo con 7 de
11; matiza cutback, roundhouse, la agrupación en familias y el bombeo.

## Ronda 2 de revisores (2026-12-03)

- Tests por vídeo en clips propios: permutación pareada por vídeo (20 000 inversiones de los 21
  vídeos), Holm sobre 4: recorte VideoMAE +13 [−2, +28] p = 0,50; pose − reglas +7 p = 0,044
  (Holm 0,18); ninguno significativo. El p = 0,27 anterior (bootstrap) era coherente con su IC
  (distribución discreta y asimétrica: 10,9 % de remuestras < 0), pero no es un test bajo H0.
- Ola en propios agrupando por vídeo (21): SurfRead − SegFormer+líneas +0,049 [0,011, 0,090],
  permutación exacta p = 0,026; SurfRead − banda fija +0,062 [0,024, 0,098], p = 0,006.
- Clips de desarrollo de la ola: 2 propios antiguos, 2 de competición, 3 del test público; aéreos:
  4 de val público. Ninguno con casi-duplicado en train (dHash).
- Error de la ola donde la leen las reglas (`eval/error_ola_reglas.py`, 87 fotogramas anotados):
  cresta 0,14 cuerpos, base 0,60 cuerpos; |Δp| mediana 0,21 (sesgo −0,17); misma zona de regla
  en el 54 % [42-66]; zonas opuestas 15 %. La base es la principal fuente de error.
- Fidelidad por deletion (`eval/xai_fidelidad.py`): oclusión y SmoothGrad por debajo del azar en los dos modelos (VideoMAE propios −0,10 y −0,09; público −0,20 a −0,23). SmoothGrad pasa aunque falló la aleatorización: con rejilla 4×4 basta con poner primero las celdas del surfista; la prueba de aleatorización es la estricta.

## Vídeos nuevos con las reglas congeladas (`eval/nuevos_videos.py`)

13 olas nuevas de Zarautz (surfistas anónimos con consentimiento): 10 del 3/12/2026, nivel bajo-medio
(IMG_39xx, 1080p 30 fps) y 3 del 1/12/2026, nivel medio-alto/alto (SR_0x, grabaciones de pantalla
60 fps). SurfRead se pasó con el código del tag `reglas-congeladas-2026-12-02` (solo cambian
comentarios de tipos) antes de que existiera ninguna etiqueta; Fran las etiquetó a ciegas (41 maniobras
sin contar "otra"). F1 a tIoU 0.3, IC 95 % remuestreando vídeos:

| Grupo | Vídeos | Coach | SurfRead | Cualquiera | Clase | Exacta |
|---|---|---|---|---|---|---|
| Todos | 13 | 41 | 32 | 55 % [31–73] | 41 % [18–62] | 41 % [18–62] |
| Bajo-medio | 10 | 26 | 17 | 37 % [16–59] | 28 % [13–45] | 28 % [13–45] |
| Medio-alto/alto | 3 | 15 | 15 | 80 % [50–92] | 60 % [0–92] | 60 % [0–92] |

- Nivel alto: como en desarrollo (56 %); errores: dos snaps y un top turn leídos como cutback.
- Nivel bajo-medio: SurfRead encuentra 8 de 26 maniobras (de esas, clase bien en 6); 1 de 7 take-offs.
  Giros lentos y pequeños: no llegan a los puntos de giro. Fran marcó 14 de 26 con seguridad baja
  (0 de 15 en nivel alto).

## Juicio de las explicaciones por el segundo entrenador (`scripts/pagina_explicaciones.py --resumen`)

Fran, 42 segmentos de las 22 olas propias (muestra estratificada por etiqueta, semilla 0; no es una
estimación de precisión).

- Etiqueta correcta 25/42 (60 %); otra maniobra 10 (ninguna de la misma clase); ninguna maniobra 7.
- Con etiqueta correcta: la razón describe el vídeo 22/25 (en parte 3); ayuda 25/25.
- Con etiqueta incorrecta: la razón no describe el vídeo 11/17, en parte 6/17; ayuda a ver el error 5/17.
- Por etiqueta (bien/total): snap 8/8, top_turn 5/8, bottom_turn 4/8, cutback 3/5, aerial 2/4,
  take_off 2/2, turn 1/6, carve 0/1.

## Ronda 3 de revisores (2026-12-09)

- p-valores en clips propios: no estaban intercambiados; venían de dos métodos distintos (IC por
  bootstrap de vídeos, p por permutación). La permutación por signo es grumosa con exactitud
  balanceada (2 clases de 2 clips: un vídeo mueve 12,5 puntos). Ahora p del mismo bootstrap:
  recorte +13 [−2, +28] p = 0,27; pose − reglas +7 [−11, +25] p = 0,38; LOVO 0 [−9, +6] p = 0,93;
  pose − ST-GCN −9 [−29, +9] p = 0,40.
- Test congelado: titular = F1 global 41 % [18–62] frente a 51 % [32–65] de SurfRead contra el
  segundo entrenador en los 12 rides de desarrollo (66 / 51 / 43). Por nivel: exploratorio (nivel
  confundido con dispositivo).
- `eval/ablacion_ola_reglas.py` (reglas finales sin cambiar): público 61 % / bal 53 % con la ola
  SurfRead, 25 % / 25 % con la ola de color, 20 % / 27 % con la banda fija (sin posición);
  mayoría 49 %. Rides propios: clase 56 % con la ola, 2 % con la banda fija.
- `eval/oraculo_parcial.py`: corrigiendo la base por ride (mediana del error en sus frames
  anotados, +0,44 alturas de cuerpo) la clase queda en 57 % (+1 [−6, +9]); corrigiendo cresta y
  base, 47 % (−9 [−17, 0]). Una corrección constante por ride no ayuda.
- Intervalos por vídeo: κ clase 0,76 [0,64–0,86], exacta 0,61 [0,50–0,72]; acuerdo de clase en
  segmentos emparejados 76 % [62–87], autoacuerdo 75 % [54–88]; deletion propio occlusion −0,10
  [−0,14, −0,05], SmoothGrad −0,09 [−0,14, −0,04].
- Primer entrenador (Axier) en las 3 olas nuevas de nivel alto, a ciegas: 15 maniobras. Entre
  entrenadores F1 100 / 93 / 93 (14 de 15 parejas con la misma clase); SurfRead 87 / 60 / 60 contra
  Axier y 80 / 60 / 60 contra Fran.

## Petición del editor (2026-12-09)

- `eval/ablacion_ola_reglas.py`, variante solo trayectoria (cresta y base = punto más alto y más
  bajo de la trayectoria compensada en ±2 s): público 47 % / bal 38 % (con ola 61 / 53; 36 clips
  solo bien con ola, 7 solo sin ella, McNemar exacto p < 1e-5). Rides propios: clase 45 % frente a
  56 % (−11 [−30, +6] por vídeo, p = 0,22).
- `eval/lift_por_video.py`: lift con el vídeo como unidad en clips propios (Tabla 8 actualizada);
  VideoMAE oclusión 1,42 [0,00–2,27], acierto / error 2,62 / 0,00.
- Tabla nueva del test congelado (tab:frozen) y tabla de tests en clips propios con p crudo y Holm
  (tab:owntests). SurfRead contra Axier en las 3 olas de nivel alto: clase 60 % [50–67].

## Ronda 5 (editor, minor; 2026-12-09)

- p del recorte en clips propios: 0,27 es el p crudo del bootstrap (10,9 % < 0 y 2,5 % = 0;
  ×2); Holm = 1. La distribución es grumosa y asimétrica: una aproximación normal al mismo IC
  daría ≈ 0,08. Explicado en el texto y en la tabla.
- Regresión del lift (`eval/xai_controles.py --summary`) con bootstrap por vídeo en clips propios
  y por clip en público: VideoMAE ×0,59 [0,25–1,12]; TimeSformer ×0,66.
- Tabla de procedencia de los 25 parámetros de etiquetado (historial de git): 13 de la definición,
  6 de las marcas del entrenador, 1 de train/val público, 5 ajustados en desarrollo; 3 con LOVO.

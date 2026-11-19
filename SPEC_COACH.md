# SPEC – SurfRead Coach (análisis estilo videoanálisis por fases)

Objetivo: que la salida de SurfRead se parezca a un videoanálisis de técnica de surf de redes:
cada maniobra dividida en **fases numeradas**, el vídeo **congelado en el fotograma clave** de cada fase con
**anotaciones dibujadas in situ** (círculos en la parte del cuerpo, flechas de rotación, línea de gravedad,
titular corto con ✅/❌) y una **pantalla final de consejos**. Las explicaciones son **cualitativas**: nunca
muestran grados, porcentajes ni umbrales al usuario.

Se construye **encima de la Fase A** (M0–M6 ya hechos). El modo actual de consejos con números se mantiene
como `--coach off` / modo métricas.

## Reglas para todos los hitos
- Igual que CLAUDE.md: solo dentro de esta carpeta, un hito cada vez, `make check` en verde, auto-revisión
  visual en `out/debug/`, commit por hito.
- Los umbrales internos viven en `config/coach.yaml`; **nunca** aparecen en textos para el usuario.
- `make check` **no** llama nunca al VLM: el analista se prueba con un cliente simulado (mock).
- Idioma de salida: español (configurable en `config/coach.yaml`).
- Los clips de referencia (profesionales) solo pueden ser vídeos propios o con permiso. No se descargan
  vídeos de YouTube ni de retransmisiones. Van en `data/references/` (git-ignored).

## Archivos de partida (ya creados)
- `config/prompts/analista_system.md` – prompt de sistema del analista (estilo, vocabulario, fases, qué dibujar).
- `config/schemas/analisis.schema.json` – esquema JSON de la salida del analista.
- `docs/examples/snap_backside_ejemplo.json` – ejemplo válido de salida (sirve como golden/mock).
- `config/knowledge/criterios.yaml` – base de conocimiento: etiquetas detectables (con señales de pose y
  referencia a umbrales de `config/coach.yaml`), rasgos críticos por maniobra y fase, fuentes con nivel de
  evidencia, criterios de jueces, ejercicios y guía de lenguaje. **C2 implementa sus `etiquetas`; C3 envía al
  analista solo las fichas de la maniobra analizada; el informe cita `fuentes` en un apartado "por qué".**
  Un test debe comprobar que toda etiqueta/fuente referenciada existe. Los criterios marcados `pendiente`
  no se usan como respaldo hasta revisar la fuente.

## C1 – Fases dentro de cada maniobra
- Nuevo módulo `src/surfread/phases.py`: para cada maniobra de `ManeuverResult`, divide el segmento en fases
  según la tabla de `config/coach.yaml`:
  - bottom_turn: bombeo → compresión → arco en la base → orientación hacia el labio
  - snap / top_turn: compresión → bottom_turn → subida_al_labio → giro → recepción
  - cutback / carving: salida_del_bottom → rotación → finalización → transición
  - aéreo: aproximación → despegue → vuelo → recepción
- Señales: altura de cadera respecto al trimming (mínimo = compresión), dirección de la trayectoria
  compensada (bajando/subiendo la pared), distancia al labio (`wave.py`), rotación hombros–cadera
  (máximo = giro), extensión de piernas, salto/caída brusca de altura (recepción).
- **Secuencias (ajuste acordado):** M4 etiqueta giros sueltos y la subida al labio de un snap cae entre dos
  segmentos. Un bottom turn seguido (≤ `grouping.max_gap_s`) de snap/top_turn/cutback/aéreo se une a esa
  maniobra como su fase `bottom_turn` y se analiza una sola vez. Cada ventana se amplía `pre_s`/`post_s`
  sin solaparse con las vecinas.
- **Equivalencias M4 → esquema** en `coach.yaml` (`label_map`): `top_turn` → `reentry`, `aerial` → `aereo`,
  `tube` → `tubo`; `floater`, `take_off` y `turn` → `otra` (una fase genérica).
- El giro se busca solo cerca del labio (`giro_lip_band`): una inclinación fuerte a media pared es del bottom turn.
- Cada fase guarda: nombre, frame inicio/fin y **fotograma clave** (el extremo de la señal que la define);
  si falta la señal, reparto uniforme marcado `fallback`. `bombeo` es opcional (se omite si no hay bombeos).
- Salida `phases.json`. Debug: tira de fotogramas clave con el nombre de la fase en `out/debug/phases_*.png`.
- Tests sobre el clip sintético: el orden de fases es correcto y los fotogramas clave caen dentro del segmento.

## C2 – Rasgos cualitativos por fase
- `src/surfread/coach/traits.py`: convierte las medidas de cada fase en **etiquetas cualitativas** (sin números),
  comparando con el trimming del propio surfista y, si hay, con la referencia (C5). Primer conjunto:
  - `cadera_alta_en_compresion`, `buena_compresion`
  - `piernas_rectas_en_recepcion` (falta triple flexión), `recepcion_compacta`
  - `contrarrotacion` (hombros y cadera/tabla giran en sentidos opuestos), `rotacion_conjunta`
  - `brazo_delantero_alto` / `brazo_delantero_eje`, `brazo_trasero_atras`
  - `peso_fuera_de_curva` / `cadera_dentro_de_curva` (proyección del punto medio de cadera respecto a los pies
    en el plano de imagen, como aproximación al centro de masas)
  - `mirada_tarde` (la cabeza rota después que los hombros: orden de la cadena cinética)
  - `bombeo_largo` (varios bombeos antes del bottom turn), `giro_cortado` (giro que termina antes de tiempo)
- Cada etiqueta lleva una confianza (0–1) según la cobertura de pose. Si la pose no es fiable → `no_evaluable`.
- Implementado: confianza = cobertura de los keypoints que usa cada grupo × claridad (distancia al umbral)
  × techo por rasgo (más bajo en aproximaciones 2-D: mirada, peso, rotación). Umbral de confianza por
  keypoint con excepción para tobillos (RTMPose los puntúa bajo aunque estén bien). Brazos: la confianza
  se escala por la coherencia del pie delantero (cambios izquierda/derecha). `giro_cortado` se mide entre
  los fotogramas clave de la fase anterior y la siguiente. Valores intermedios → sin etiqueta.
- Umbrales en `config/coach.yaml`. Tests unitarios con poses sintéticas.

## C3 – Analista (VLM) por fases
- `src/surfread/coach/analyst.py`: para cada maniobra envía a Claude:
  - el prompt de sistema `config/prompts/analista_system.md`,
  - el fotograma clave de cada fase (recorte del surfista con esqueleto, JPEG) con su número de frame,
  - las etiquetas de C2 (con confianza), maniobra y lado,
  - opcional: el fotograma de la misma fase del clip de referencia (C5).
- Respuesta validada con `jsonschema` contra `config/schemas/analisis.schema.json`. Si no valida: un reintento;
  si vuelve a fallar → **modo plantillas**: texto en español generado a partir de las etiquetas con frases de
  `config/coach.yaml` (sin números).
- Comprobación de coherencia: si una fase dice "bien" pero hay una etiqueta de fallo con confianza alta (o al
  revés), se marca para revisión en `data/review_queue.jsonl`.
  La cola necesita un campo `tipo` (`maniobra` / `coach`): hoy `update_review_queue` reemplaza todas las
  entradas del vídeo y se pisarían.
- Rechazar un `fotograma_clave` que no esté entre los enviados, y cualquier dígito en los textos al usuario
  (reintento → plantillas). Caché de respuestas por hash de la entrada para no pagar dos veces al reprocesar.
- Salida `coach.json` (lista de análisis, uno por maniobra). `make check` usa un mock que devuelve el ejemplo.
- Implementado (`coach/analyst.py`): se envía un recorte por fase con su fotograma, la lista exacta de fases a
  devolver y las etiquetas de C2 con confianza (nunca sus medidas). Se valida esquema completo, ausencia de
  dígitos y que las fases coincidan; el esquema enviado a la API se simplifica (sin `maxLength`, `minimum`...)
  y el completo se aplica en local. Un reintento con la lista de problemas; después, plantillas.
- Caché en `data/cache/coach/` por hash de la petición; `coach.json` guarda fuente por maniobra y uso de tokens.
- El render limpia emojis (✅→✓, ❌→✗, el resto se quita): DejaVu no tiene emojis en color.
- Medido en el clip real con Opus 5.5: 2 llamadas, ~12k tokens de entrada y ~5k de salida (~0,15 $).

## C4 – Render anotado estilo videoanálisis
- `src/surfread/report/coach_video.py` → `coach.mp4` (y versión corta GIF):
  - reproduce la ola; en el fotograma clave de cada fase **congela** `freeze_s` segundos (config);
  - dibuja los elementos de `dibujar` anclados a los keypoints de esa fase:
    `circulo` (keypoint o grupo de keypoints), `flecha_rotacion` (arco con punta, sentido según el JSON),
    `linea_gravedad` (vertical desde el centro aproximado de masas hasta la tabla, con los pies marcados),
    `esqueleto`, `resaltar_tabla` (contorno/raíl a partir de la caja del surfista y los pies), `texto`;
  - colores: verde = bien, rojo = mejorable/error, amarillo = indicación;
  - cartela superior "1 · COMPRESIÓN" y titular grande "BRAZO ALTO ❌" + explicación en 1–2 líneas abajo;
  - pantalla final: lo que haces bien + **clave para mejorar** + ejercicio.
- Texto con **Pillow** (cv2.putText no pinta tildes, ñ ni emojis); fuente incluida con licencia libre en
  `assets/fonts/`.
- Formato vertical 9:16 opcional (`--format vertical`) para compartir; por defecto, el del vídeo.
- Debug: un PNG por fase congelada en `out/debug/coach_*.png`. Revisar visualmente que los círculos caen
  sobre la parte del cuerpo correcta.
- Implementado con **modo plantillas** (`coach/templates.py`, textos en `coach.yaml`): el análisis cumple el
  esquema, se valida con `jsonschema` y se comprueba que no hay dígitos. `coach.json` guarda la fuente.
- Los congelados hacen **zoom sobre el surfista** (`freeze_zoom`): a resolución completa los dibujos no se ven.
- Fuente DejaVu Sans copiada del paquete de matplotlib a `assets/fonts/` con su licencia; ✓/✗ son glifos de
  DejaVu dentro de un círculo de color (sin fuente de emojis).
- Las fases `no_evaluable` no dibujan nada y explican el motivo real (pies tapados, cuerpo boca abajo...).
- Protecciones de C2 añadidas tras revisar el render: cuerpo invertido y muñecas confundidas → `no_evaluable`.

## C5 – Comparación con referencia (opcional)
- `data/references/<maniobra>/<id>/`: vídeo + `phases.json` (marcado a mano o con C1) + metadatos (nombre, lado).
- `surfread reference add <video> --maneuver snap --side backside` para registrar una referencia.
- Emparejar por maniobra y lado; alinear **por fases**, no por tiempo.
- En `coach.mp4`, modo pantalla partida: referencia arriba, usuario abajo, ambos congelados en la misma fase.
- C2 añade comparaciones relativas ("más alta que en la referencia").

## C6 – Integración, informe y README
- CLI: `--coach on|off` (por defecto `on` si hay VLM o plantillas), `--language es|en`, `--format`.
- Informe HTML: nueva sección por maniobra con las fases (fotograma anotado + titular + explicación) y el
  resumen final; el modo métricas queda en un desplegable "Detalles técnicos".
- `make docs` regenera el ejemplo con el clip sintético. README: GIF nuevo y explicación del modo Coach.
- Actualizar CLAUDE.md (layout) y el roadmap.

## Orden acordado
C1 → C2 → C4 (con modo plantillas, sin VLM) → C3 → C6 → C5.

## Fuera de alcance por ahora
- Entrenar un modelo propio de fases (Phase B: cuando haya dataset etiquetado).
- Puntuación tipo jueces (Phase D).

## M4b – Maniobras solo con reglas (sin VLM por defecto)
- Ya hecho: opción `maneuvers: off` en `config/vlm.yaml` y `--maneuver-vlm on|off` en la CLI (por defecto
  off). Con off, M4 no envía fotogramas a Claude; el analista Coach y los consejos siguen con `enabled`.
  Tests en `tests/test_maneuver_vlm_option.py`.
- Pendiente: implementar en `maneuvers/rules.py` las maniobras `nueva` de `config/knowledge/maniobras.yaml`
  (fade, bombeo, re_entry, closeout_re_entry, roundhouse_cutback, carve, layback como atributo, caída), con
  la `prioridad` indicada y umbrales nuevos en `config/rules.yaml`.
- Los tramos ambiguos se etiquetan `turn` con candidatas y van a `data/review_queue.jsonl` (sin VLM).
- Añadir colores en `LABEL_COLORS` y textos en el informe para las etiquetas nuevas.
- Tests con trayectorias sintéticas para cada maniobra nueva y para cada par de `distinguir_de`.
- Fase B (después): entrenar un clasificador con las etiquetas revisadas y, si encaja su licencia,
  el dataset de Hugging Face `2nzi/surf-maneuvers`.

## C3b – Coach sin VLM (tabla de consejos)
- Ya hecho: `config/knowledge/consejos.yaml` (maniobra → fase → etiqueta → qué has hecho / qué habría
  que hacer / consejo / ejercicio, con variantes, `por_lado` y herencia `hereda`), leído por
  `src/surfread/coach/consejos.py` desde el modo plantillas. El analista VLM queda en off por defecto
  (`analyst.use_vlm: off` en `config/coach.yaml`, CLI `--coach-vlm on|off`). Tests en `tests/test_consejos.py`.
- La clave para mejorar del resumen es el fallo de la fase más temprana (`resumen.prioridad_fases`).
- Pendiente: ampliar la tabla cuando C2 detecte etiquetas nuevas de `criterios.yaml` (tobillo delantero,
  pierna trasera estampada, tabla cruzada, bottom corto, llega tarde al labio…) y las maniobras de M4b.

## Fase R – Robustez "nivel entrenador" (R1–R9)

Objetivo: que SurfRead analice cualquier clip corto como lo haría un entrenador (p. ej. los clips de
`data/external/hf_surf_maneuvers/`): sin necesitar la ola entera, con surfistas pequeños, invertidos o
tapados por la espuma, mirando también la tabla y la ola. Orden de implementación: R1 → R3 → R2 → R4 → R5 →
R6 → R7 → R9, con R8 en paralelo desde el principio (sus anotaciones alimentan R4 y R9).

Reglas comunes: las de CLAUDE.md (incluida la excepción de investigación: los vídeos de Hugging Face solo se
usan internamente, nunca en docs/README/figuras/dataset publicado). Modelos externos: comprobar licencia
antes de añadirlos y anotarla en `models/README.md`. Todo nuevo umbral en `config/*.yaml`. Cada hito con
tests y PNG de depuración en `out/debug/`.

### R1 – Modo clip y norma de maniobra
- CLI `surfread analyze <clip> --mode clip [--maneuver <etiqueta>]`: el clip entero es UNA maniobra; M4 solo
  decide el tipo (o se fuerza con `--maneuver`), C1 reparte las fases dentro del clip sin buscar take-off ni
  agrupar segmentos.
- C2 deja de depender del "trimming" del propio surfista cuando no existe: medidas normalizadas por la
  longitud del tronco y comparadas con una **norma por maniobra y fase** (`config/norms.yaml`), calculada a
  partir de olas de referencia propias (y de C5 cuando exista). En modo ola completa se mantiene la
  comparación con el trimming y se añade la norma como segunda opinión.
- `scripts/eval_hf_dataset.py`: recorre `data/external/hf_surf_maneuvers/` en modo clip, traduce etiquetas
  (`take-off→take_off`, `cutback-frontside→cutback`, `roller→re_entry`, `360→aerial`; hasta que exista
  `re_entry`, cuentan como acierto `top_turn`/`snap`), y genera `out/eval_hf/`: matriz de confusión,
  acierto por clase, cobertura de pose por clase y `revisar.html` con un fotograma por clip en desacuerdo
  para revisión manual (botones correcto/etiqueta mal → `data/external/hf_surf_maneuvers/correcciones.csv`).

### R2 – Tabla con SAM 2
- `src/surfread/board.py`: segmentación de la tabla con **SAM 2** (variante pequeña, `sam2.1_hiera_small` o
  `tiny`, en MPS/CPU). Prompt automático: punto(s) entre y bajo los tobillos + caja del surfista; propagación
  en vídeo con el predictor de vídeo de SAM 2; re-prompt si la máscara se pierde (área o IoU fuera de rango).
- Señales derivadas: eje principal de la tabla (orientación), punta/cola (cola = extremo más cercano al pie
  trasero), ángulo tabla–trayectoria (`tabla_cruzada_final`), tabla fuera del agua (aéreos), centro de la tabla
  vs proyección del centro de masas (`aterriza_centrado` / `aterriza_atras`), ángulo de ataque al labio.
- Nuevas etiquetas en C2 y textos en `consejos.yaml` (tabla cruzada, aterrizaje centrado/atrás, cutback vs
  roundhouse con contacto tabla–espuma).
- Validación: 100–200 fotogramas con máscara de tabla revisada a mano (IoU medio y fallos típicos).

### R3 – Pose robusta
- Recorte del surfista ampliado a resolución fija antes de RTMPose (superresolución opcional si el
  surfista mide menos de N píxeles); probar RTMPose-l / ViTPose sobre el recorte y quedarse con el mejor en
  `out/eval_hf/`.
- Suavizado temporal (filtro tipo One-Euro o Savitzky–Golay) y **relleno de huecos cortos** interpolando
  entre fotogramas fiables; marcar los puntos interpolados para que C2 baje su confianza.
- Prueba de levantamiento a 3D (p. ej. MotionBERT) para rotaciones y cuerpo invertido; usar solo si mejora la
  cobertura medida.
- Inferencia de resultado cuando la fase no se ve: si antes y después el surfista está de pie y controlado,
  la recepción se marca como "completada" aunque no sea evaluable en detalle.

### R4 – Clasificador de maniobras propio (entrenado con los vídeos de Hugging Face)
- Datos: `data/external/hf_surf_maneuvers/` con las correcciones de R1 aplicadas; división por fuente/vídeo
  de origen cuando se pueda (evitar clips casi iguales en train y test). Más adelante, olas propias.
- Dos modelos y comparación:
  1. **Secuencia de pose + tabla + trayectoria** (ligero y explicable): GRU/TCN pequeño sobre las señales de
     M2/M3/R2 normalizadas. Funciona en Mac sin GPU.
  2. **Vídeo (apariencia)**: fine-tuning de VideoMAE-base (16 fotogramas, 224 px) como referencia, igual que
     el modelo del autor del dataset (≈ 92 % en 4 clases), para comparar.
  Combinación final: el modelo decide en tramos dudosos; las reglas de M4 se mantienen para explicar y para
  los casos claros. Opción `--maneuver-model rules|pose|video|ensemble` (por defecto `rules` hasta que el
  modelo supere a las reglas en `out/eval_hf/`).
- Pesos en `models/` (git-ignored). Al estar entrenados con vídeos de terceros, **no se publican** los pesos;
  se publica el código de entrenamiento.
- Métricas: acierto global y por clase, matriz de confusión, comparación reglas vs pose vs vídeo vs ensemble.

### R5 – Ola con SAM 2
- Segmentación de **pared, labio y espuma** con SAM 2: prompts automáticos desde la actual heurística de
  `wave.py` (puntos de espuma por brillo, puntos de pared por color) y propagación en vídeo.
- Si SAM con prompts no basta en planos cerrados: usar las máscaras de SAM revisadas como etiquetas para
  entrenar un segmentador semántico pequeño (pared/labio/espuma/cielo) que no necesite prompts.
- `wave.py` usa estas máscaras cuando existen; se mantiene la heurística como alternativa.

### R6 – Resultado y potencia
- Detección de **maniobra completada vs caída** (`caida` de `maniobras.yaml`): fin brusco de la pose de pie,
  separación surfista–tabla (R2), desaparición en espuma sin reaparecer controlado.
- **Velocidad** normalizada por tamaño corporal y **agua levantada** (área de espuma nueva alrededor de la
  tabla durante el giro, con R2 y R5) como indicadores cualitativos de potencia. Etiquetas `giro_con_potencia`
  / `giro_sin_agua` y textos en `consejos.yaml`.
- El resumen del Coach empieza por el resultado ("maniobra completada" / "caída en la recepción") antes de
  los detalles.

### R7 – Ángulo de vista
- Estimar si el surfista se ve de frente, de lado o de espaldas (anchura relativa de hombros y caderas,
  visibilidad de cara/orejas) por fase.
- Tabla en `config/coach.yaml`: qué grupos de rasgos son medibles desde cada vista; los no medibles pasan a
  `no_evaluable` con motivo "ángulo de cámara" en vez de medirse mal.

### R8 – Comparación con entrenadores (en paralelo)
- 30–50 clips (propios y, solo para uso interno, de Hugging Face) analizados por 1–2 entrenadores con la
  plantilla del esquema `analisis.schema.json` (maniobra, fases, fallos, consejo), sin ver la salida de SurfRead.
- `scripts/eval_coaches.py`: acuerdo en maniobra, fases (distancia en fotogramas), fallos (precisión/recall
  por etiqueta) y valoración a ciegas de los consejos (plantillas vs `--coach-vlm on`).
- Es la métrica principal del proyecto y del artículo.

### R9 – Sistema híbrido: rasgos con reglas + rasgos aprendidos
Principio de toda la Fase R: **percepción aprendida** (YOLO, RTMPose, SAM 2, clasificador R4) + **razonamiento
basado en conocimiento** (criterios.yaml, consejos.yaml) + **aprendizaje supervisado de los umbrales y
rasgos** a partir de anotaciones de entrenadores. Las reglas nunca desaparecen: son la base explicable y el
punto de partida cuando no hay datos.

- **Anotación** (`scripts/annotate_traits.py`, página HTML local): para cada fotograma clave de fase, el
  entrenador marca sí/no/no se ve en las etiquetas de esa fase (`config/coach.yaml` traits.phase_groups).
  Salida: `data/labels/traits.csv` (clip, secuencia, fase, fotograma, etiqueta, valor, anotador). Reutiliza
  los clips y anotaciones de R8.
- **Características**: las mismas medidas internas que ya calcula C2 (`Trait.medidas`) más las de R2/R3/R5/R7
  (tabla, pose suavizada, ola, vista), normalizadas por tamaño corporal.
- **Modelos por etiqueta**, de menos a más complejo, todos explicables:
  1. umbral aprendido (curva ROC sobre la medida que ya usa la regla) → actualiza `config/coach.yaml`;
  2. regresión logística o árbol pequeño sobre varias medidas;
  3. random forest / gradient boosting si hay datos suficientes, con importancia de características.
  Validación cruzada por clip (nunca fotogramas del mismo clip en train y test).
- **Combinación**: opción `--traits rules|learned|hybrid` (`config/coach.yaml` traits.mode, por defecto
  `rules` hasta que `learned` o `hybrid` superen a las reglas en R8). En `hybrid`: si regla y modelo
  coinciden → confianza alta; si discrepan → gana el modelo solo con probabilidad alta, si no la fase queda
  marcada para revisión en `data/review_queue.jsonl` (y alimenta nuevas anotaciones).
- **Explicabilidad**: cada etiqueta guarda qué medidas la decidieron (`Trait.medidas` + importancia), para
  que el consejo siga siendo trazable hasta su criterio y su fuente.
- **Métricas**: precisión/recall/F1 por etiqueta para rules vs learned vs hybrid; acuerdo con entrenadores
  (kappa de Cohen) frente al acuerdo entre entrenadores.
- Pesos/modelos de rasgos en `models/traits/`; los entrenados solo con material propio o consentido se pueden
  publicar.

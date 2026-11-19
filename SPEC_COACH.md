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

# Licencias: qué se puede publicar

Revisado el 2026-11-29 con los metadatos de los paquetes instalados, las fichas de Hugging Face
y los ficheros LICENSE de cada proyecto. No es asesoramiento legal: ante una publicación
comercial, que lo confirme alguien de la universidad o un abogado.

## Resumen

| Para… | ¿Se puede? | Condición |
|---|---|---|
| Publicar el **artículo** (ola, surfista, maniobra) | **Sí** | Citar los modelos usados; figuras solo con vídeos propios o abiertos (CC0 / CC BY). |
| Publicar el **código** | **Sí**: licencia **AGPL-3.0-or-later** desde el 2026-11-29 (`LICENSE`) | Lo exige Ultralytics (YOLO). Antes ponía MIT. |
| Publicar los **pesos entrenados** | **No, por ahora** | Los tres (pose, vídeo, segmentador de ola) se entrenaron con clips de `data/external/` (procedencia desconocida); el de vídeo además hereda la licencia no comercial de VideoMAE. Hay que reentrenarlos con vídeos propios. |
| Publicar un **dataset** | Solo con vídeos propios o consentidos | Nada del dataset de Hugging Face `2nzi/surf-maneuvers` (procedencia desconocida). |
| **Uso comercial** (app, venta) | **No tal cual** | Hay que quitar VideoMAE, resolver YOLO (sustituirlo o comprar la licencia de Ultralytics), confirmar la pose y reentrenar los tres modelos con vídeos propios. |

## Componentes

| Componente | Para qué | Licencia | Riesgo |
|---|---|---|---|
| Ultralytics YOLO 11 (n, s) | detectar y seguir al surfista | **AGPL-3.0** | El código que lo usa debe publicarse como AGPL; el uso comercial cerrado exige la licencia Enterprise. |
| RTMPose-m Halpe26 (rtmlib, ONNX) | pose | rtmlib y mmpose: Apache-2.0 | Entrenado con "Body8": varios datasets de pose, algunos solo para investigación. Para uso académico, sin problema; para uso comercial, confirmarlo. |
| VideoMAE base (Kinetics) | modelo de vídeo de maniobras | **CC BY-NC 4.0** | **No comercial.** Nuestra cabeza entrenada encima también lo es. Para el artículo, sin problema. |
| SAM 2.1 tiny | tabla; espuma opcional | Apache-2.0 | Ninguno. |
| SAM 3 (todavía sin acceso) | probar la ola por texto | SAM License (Meta) | Permite el uso comercial y la redistribución con la misma licencia; **obliga a citarlo** si sale en el artículo; prohíbe usos militares. Se ha pedido acceso y sigue denegado. |
| DINOv2 small | base del segmentador de ola | Apache-2.0 | Ninguno. |
| Depth Anything V2 Small | profundidad para la cresta | Apache-2.0 | Ninguno (los modelos Base y Large son no comerciales: no usarlos). |
| CLIPSeg rd64 | ola sin surfista visible | Apache-2.0 | Ninguno. |
| PyTorch, transformers, OpenCV, numpy, onnxruntime, Jinja2, jsonschema | infraestructura | BSD / Apache-2.0 / MIT | Ninguno. |
| matplotlib | gráficas | licencia PSF de matplotlib (permisiva) | Ninguno. |
| API de Anthropic | consejos (fuera del artículo) | condiciones del servicio | No forma parte del pipeline de detección. |

## Datos

| Datos | Uso permitido |
|---|---|
| Vídeos propios y de surfistas con `docs/consentimiento_grabacion.md` firmado | Todo: entrenar, evaluar, publicar figuras y dataset. |
| `data/abiertos/` (Aerial Surfing CC BY 3.0, Surf ouakam CC0) | Todo, citando al autor del vídeo CC BY (`data/abiertos/SOURCES.md`). |
| `data/external/` (dataset HF `2nzi/surf-maneuvers`, WSL) | Solo evaluación interna. **Las cifras de maniobras del artículo no pueden salir solo de aquí**: hace falta un conjunto propio. |

## Acciones antes de publicar

1. **Código:** hecho, AGPL-3.0-or-later. Para volver a una licencia permisiva habría que
   sustituir YOLO por un detector Apache (RT-DETR de `transformers`, YOLOX) y medir si pierde.
2. **Artículo:** sección de agradecimientos o citas con SAM 2 (y SAM 3 si se usa), DINOv2,
   Depth Anything V2, CLIPSeg, VideoMAE, RTMPose y YOLO.
3. **Pesos:** no publicarlos hasta reentrenarlos con vídeos propios o consentidos (hoy salen
   de `data/external/`); el modelo de vídeo, además, solo como CC BY-NC.
4. **Uso comercial futuro:** quitar VideoMAE (la fusión baja de 92 % a 89 %, el modelo de pose
   solo), resolver YOLO y confirmar la licencia de los datos de entrenamiento de RTMPose
   (o pasar a MediaPipe, Apache-2.0, que ya es la alternativa prevista).

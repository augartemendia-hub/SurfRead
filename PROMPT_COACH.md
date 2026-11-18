# Cómo seguir con SurfRead Coach en Claude Code

1. Abre la Terminal en la carpeta y arranca Claude Code:
   ```bash
   cd ~/Desktop/Claude/SurfRead
   claude
   ```

2. Primer mensaje (revisión del plan, sin tocar código):

```
Lee CLAUDE.md, SPEC.md y SPEC_COACH.md, y los archivos de partida:
config/prompts/analista_system.md, config/schemas/analisis.schema.json y
docs/examples/snap_backside_ejemplo.json.
Revisa el código actual (cli.py, maneuvers/, technique.py, pose.py, wave.py, report/)
y dime, sin escribir código todavía:
- si los hitos C1–C6 encajan con la arquitectura actual o propones cambiarlos,
- qué señales de pose/ola ya existen para detectar las fases de C1 y cuáles faltan,
- riesgos (keypoints poco fiables en el agua, texto con tildes en el vídeo, coste del VLM).
Trabaja solo dentro de esta carpeta.
```

3. Para cada hito, escribe `/clear` y pega (cambiando el número):

```
Lee CLAUDE.md y SPEC_COACH.md. Implementa el hito C<N> tal como está descrito.
- Umbrales en config/coach.yaml; ningún número en los textos para el usuario.
- make check no puede llamar al VLM (usa el mock con docs/examples/snap_backside_ejemplo.json).
- Comprueba tú mismo el resultado con las imágenes de out/debug/ y con `make check`;
  después prueba con data/videoplayback.mp4 y revisa los PNG de out/debug/.
Cuando esté terminado, haz commit "C<N>: <título>" y resume en 3 líneas qué has hecho,
qué no funciona bien todavía y cuál es el siguiente hito.
```

4. Orden recomendado: C1 → C2 → C3 → C4 (aquí ya tienes un vídeo como el que buscas) → C6 → C5.

Consejos:
- Un hito por sesión; `/clear` entre hitos para no llenar el contexto.
- Si una fase sale mal en un vídeo real, guarda el fotograma en `out/debug/` y pásaselo a Claude Code
  para que ajuste las señales de C1 antes de seguir.
- Si cambias el estilo de las explicaciones, toca solo `config/prompts/analista_system.md`.

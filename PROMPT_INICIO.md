# Cómo arrancar SurfRead con Claude Code

1. Abre la Terminal y entra en la carpeta:
   ```bash
   cd ~/Desktop/Claude/SurfRead
   claude
   ```
2. Pega este prompt para el primer hito (M0):

```
Lee CLAUDE.md, SPEC.md y README.md. Vamos a construir SurfRead hito a hito.
Empieza por M0 (Skeleton) exactamente como está en SPEC.md:
- crea el proyecto con uv, la CLI `surfread analyze`, Makefile con `make check`,
  ruff + mypy + pytest, .gitignore, .env.example, LICENSE MIT,
  el script scripts/make_fixture.py que genere un vídeo sintético pequeño,
  y el workflow de GitHub Actions que ejecute `make check`.
- Trabaja solo dentro de esta carpeta.
- Cuando `make check` pase, haz commit con el mensaje "M0: project skeleton"
  y dime en 3 líneas qué has hecho y cuál es el siguiente hito.
```

3. Para los siguientes hitos, escribe `/clear` y pega:

```
Lee CLAUDE.md y SPEC.md. Implementa el hito M<N> tal como está descrito.
Comprueba tú mismo el resultado con las imágenes de out/debug/ y `make check`.
Cuando esté terminado, haz commit "M<N>: <título>" y resume en 3 líneas.
```

4. Para publicarlo en GitHub (cuando M0 esté hecho):
   - En github.com, pulsa **New repository** → nombre `surfread` → **Public** → sin README (ya lo tienes).
   - En la Terminal:
     ```bash
     git remote add origin https://github.com/augartemendia-hub/surfread.git
     git branch -M main
     git push -u origin main
     ```

Consejos para el plan Pro:
- Un hito por sesión; usa `/clear` entre hitos.
- Para M6 (README y GIF) puedes cambiar a Sonnet con `/model` y ahorrar cupo.
- La clave de la API de Anthropic para el etiquetado con visión va en `.env` (nunca en Git).

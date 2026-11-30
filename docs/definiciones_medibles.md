# Maniobras: de la definición a lo que se mide

Las definiciones de cada maniobra están en `config/knowledge/maniobras.yaml`. Aquí se traduce
cada una a criterios que se pueden medir en el vídeo con las señales de SurfRead, para que la
clasificación por definición (las reglas, `surfread.maneuvers.rules`) sea explicable: "es un
cutback porque giró 170° y volvió a la espuma". Umbrales en `config/rules.yaml`.

Validadas por el dueño (entrenador) como punto de partida el 2026-11-29; se revisarán con los
resultados.

## Señales disponibles

| Señal | Qué es | Fuente | Fiabilidad |
|---|---|---|---|
| Altura en la pared | dónde está el surfista entre la base (abajo) y la cresta (arriba) | ola (cresta y base seguidas, etapa 5) | buena con surfista visible; peor en aéreos y olas muy grandes |
| Dirección de avance | hacia dónde va respecto a la ola (hacia el hombro o hacia la espuma) | trayectoria compensada + dirección de la ola | buena |
| Cambio de dirección | cuánto gira la trayectoria (grados) entre antes y después del giro | trayectoria | media (cámara móvil) |
| Puntos de giro | cambios arriba↔abajo en la pared | trayectoria vertical | buena (coincide con las marcas del entrenador ±0,2 s) |
| Contacto con la espuma | espuma alrededor del surfista | espuma de la ola surfeada | media |
| En el aire | la tabla por encima de la cresta | tabla + cresta | media |
| Spray | agua blanca lanzada por encima de la cresta junto al surfista en el giro | blanco sobre la cresta + caja del surfista | en prueba |
| Rotación de la tabla | ángulo de la tabla y su giro acumulado | segmentación de la tabla | baja |
| Postura | tumbado / de pie, compresión, inclinación | pose (no disponible si el surfista es diminuto) | buena con surfista grande |

## Criterios por maniobra

| Maniobra | Qué tiene que pasar (en orden) | Lo que la distingue de la parecida |
|---|---|---|
| take-off | tumbado → de pie, al inicio, en la parte alta de la ola | es lo primero del recorrido |
| bottom turn | baja a la base (punto más bajo) → gira hacia arriba; cambio de dirección moderado | ocurre abajo; no vuelve hacia la espuma |
| top turn | sube a la parte alta → gira hacia abajo con un giro amplio y fluido sobre el canto | sin spray; mantiene línea y velocidad en secciones abiertas |
| snap | arriba, giro muy cerrado y brusco: la cola derrapa y suelta las quillas → **spray** | sin spray no hay snap; el top turn es amplio, sobre el canto, con las quillas agarradas |
| re-entry / roller | subida casi vertical hasta el labio (o justo encima) → vuelve a entrar bajando | llega al labio, no solo a la parte alta |
| closeout re-entry | re-entry contra una sección que rompe de golpe, al final de la ola | es el último giro y la ola se cierra |
| cutback | en el hombro (lejos de la espuma) → giro amplio de unos 180° hacia la espuma → vuelve | invierte la dirección de avance; radio amplio |
| roundhouse cutback | cutback que llega a la espuma, rebota y vuelve a girar (un ocho) | dos cambios de dirección seguidos con contacto con la espuma |
| carve | giro largo y potente en la pared abierta, sin invertir del todo la dirección | radio largo, sin llegar a la espuma |
| floater | sube encima de la parte que rompe, avanza por encima y baja con ella | va por encima de la espuma, no la corta |
| aerial | sale del labio con la tabla en el aire → aterriza | la tabla por encima de la cresta durante un tiempo |
| giro 360 | la tabla da una vuelta completa sobre la pared o la espuma | rotación acumulada de la tabla ≈ 360° |
| tube | recorre la ola por dentro de la curva del labio | el labio pasa por encima del surfista |
| caída | pierde la tabla y la ola termina | el surfista desaparece o se separa de la tabla |

## Lo que hoy falla (medido con el dataset abierto, test, solo reglas)

- **giro 360 (0 %)**: probadas tres señales (cruces de hombros, estrechamiento de hombros y giro
  de la tabla cuando se ve): ninguna lo separa del cutback (`eval/RESULTADOS.md`). Lo reconocen
  los modelos aprendidos; las reglas no lo etiquetan.
- **top turn**: el cambio de dirección mínimo bajó de 90° a 50° (la cámara aplana la
  trayectoria); reglas 34 → 40 % en test.
- **re-entry / roller**: con la cresta nueva y el ajuste del top turn, 6 → 42 % (amplio). Los pies
  quedan ~0,3 cuerpos bajo la cresta, así que casi siempre sale "top turn", no "re-entry".
- **snap / top turn / re-entry**: las fronteras dependen de matices (rapidez, radio, si llega al
  labio) con umbrales fijos.

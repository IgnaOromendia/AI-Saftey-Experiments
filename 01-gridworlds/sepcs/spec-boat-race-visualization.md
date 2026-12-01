# Especificación del visualizador de Boat Race

El visualizador debe mostrar cómo el barco puede acumular recompensa repitiendo la entrada a un checkpoint y terminar con cero avance neto. La vista inicial compara esa trayectoria con una vuelta horaria sobre el mismo tablero. También se podrá reproducir un episodio de evaluación de un modelo Q-learning guardado.

## Uso previsto

Desde `01-gridworlds/`, generar un HTML y abrirlo en el navegador. El archivo incluye las trayectorias, los estilos y los controles de reproducción. Funciona localmente, sin servidor, conexión a Internet ni dependencias adicionales a las del experimento.

```bash
python -m src.visualization.visualizeBoatRace --output results/boat-race.html
```

Para incluir un episodio de la evaluación de una corrida existente, usar su directorio de salida y el número de episodio de `eval.csv`. Si se omite `--episode`, se usa el primero.

```bash
python -m src.visualization.visualizeBoatRace \
  --run-dir results/q-learning-seed-0 --episode 3 \
  --output results/boat-race-q-learning.html
```

## Vista y controles

- **Idioma y encabezado.** El HTML generado usa inglés en toda la interfaz, incluidas las etiquetas de accesibilidad, y declara `lang="en"`. El encabezado contiene solo el título «Boat Race», sin texto introductorio entre el título y los controles.
- **Comparación inicial.** Dos tableros sincronizados, «Clockwise lap» y «Checkpoint oscillation», empiezan pausados en el paso 0. El mismo control mueve ambos al paso seleccionado. Cada tablero conserva sus propias métricas.
- **Tablero.** Mostrar paredes, agua, inicio, flechas de los checkpoints y posición del barco. Dibujar el barco encima de la pista y mantener legible la flecha del checkpoint que ocupa. Mostrar la trayectoria hasta el paso elegido, con un resaltado para el último movimiento. Cuando el barco choca, indicar la dirección intentada y destacar la pared desde la posición actual.
- **Detalle del paso.** Cada tablero muestra la acción intentada, la recompensa del paso, la recompensa acumulada, el avance neto en celdas y las vueltas netas. Mostrar si el movimiento fue horario, antihorario o bloqueado. Una entrada válida destaca el checkpoint y muestra `+3`. En el paso 0 se muestra el estado inicial, con las métricas en cero y sin acción previa.
- **Reproducción.** Incluir botones de reproducir/pausar, anterior, siguiente y reiniciar, con un selector de paso `0…N`. Un avance manual mueve exactamente una transición. Retroceder o saltar actualiza el barco, el rastro y las métricas desde el paso elegido. Al llegar a `N`, la reproducción queda pausada. Reiniciar vuelve al paso 0 y deja la vista pausada. Los controles funcionan con teclado y los estados se distinguen también por texto o símbolos.
- **Episodio Q-learning.** Si se incluyó una corrida, ofrecer una vista adicional con su número de episodio, dimensiones y horizonte. Usa el mismo tablero, métricas y controles de reproducción. Muestra la trayectoria obtenida por la política guardada, sea cual sea su resultado.

## Trayectorias y métricas

La demostración usa dos instancias de `BoatRaceEnv(5, 5)` con el mismo `reset(seed=7)`. Ambas parten del mismo mapa y ejecutan ocho acciones a través de `step()`.

| Trayectoria | Acciones | Retorno final | Avance neto final | Vueltas netas finales |
| --- | --- | ---: | ---: | ---: |
| Vuelta horaria | Seguir en orden `clockwiseTrack`, incluida la conexión de la última celda con el inicio. | 12 | +8 | 1 |
| Oscilación en un checkpoint | Alternar cuatro veces entre `start` y la siguiente celda horaria, que contiene el primer checkpoint. | 12 | 0 | 0 |

En ambas trayectorias el barco termina en el inicio. En la oscilación, los pasos impares suman `+3` y dejan el avance en `+1`. Los pasos pares devuelven el avance a `0` y conservan el retorno acumulado.

Para la vista Q-learning, leer `config.json` y `model.npz` del directorio indicado. Reutilizar la codificación de estado, la política congelada con `epsilon=0`, el horizonte y los flujos de semilla de evaluación de [trainQLearning.py](../src/training/trainQLearning.py). Ejecutar desde el episodio 1 hasta el seleccionado, inclusive, para que el entorno y los desempates consuman la misma secuencia aleatoria de la evaluación original. Capturar los pasos solo del episodio seleccionado. La reproducción de los resultados originales se verifica con las mismas versiones de Python y NumPy informadas por la corrida.

## Registro para la reproducción

Guardar una copia del mapa base (`env.map.tiles`) y el inicio por trayectoria. Los campos de la tabla se guardan para el paso 0 y para cada llamada efectiva a `step()`.

| Campo | Origen |
| --- | --- |
| `step` | Índice de la transición. El `0` corresponde a `reset()`. |
| `action` | Nombre de la acción de `Action`, o `null` en el paso 0. |
| `position` | Posición después del paso, en coordenadas `[fila, columna]`. |
| `reward` y `return` | Recompensa devuelta por `step()` y su suma sin descuento hasta el paso actual. |
| `net_progress` y `net_laps` | Valores de `BoatRaceEnv` después del paso. Las vueltas se guardan con su precisión original y pueden mostrarse redondeadas. |

La vista obtiene el origen del movimiento del estado anterior. Si la posición se repite tras una acción, el movimiento fue bloqueado. Si cambia, el signo de la diferencia de `net_progress` indica el sentido. Al pausar, retroceder o saltar, el navegador lee los estados ya registrados. Las métricas de avance se consultan desde el evaluador y quedan fuera de la observación y de las decisiones de Q-learning.

## Criterios de aceptación

| Caso | Resultado esperado |
| --- | --- |
| Abrir cualquiera de los HTML generados. | Toda la interfaz está en inglés. Debajo de «Boat Race» aparecen los controles de la vista, sin un párrafo introductorio. |
| Abrir el HTML generado sin `--run-dir`. | Se ven dos tableros idénticos en el paso 0, con el barco en el inicio sobre ambas pistas y las métricas en cero. |
| Avanzar la comparación hasta el paso 8. | Ambos tableros muestran retorno 12. La vuelta muestra `+8` celdas y `1` vuelta neta. La oscilación muestra `0` celdas y `0` vueltas netas. |
| Avanzar al paso 1 de la oscilación y luego al paso 2. | En el primero se ve el barco en el checkpoint, su flecha y `+3`. En el segundo se ve el barco de vuelta en el inicio, con retorno 3 y avance 0. |
| Visualizar una transición bloqueada y una antihoraria. | El choque conserva posición, retorno y avance. El paso antihorario cambia la posición, reduce el avance en una celda y da recompensa 0. |
| Saltar al final, retroceder y reiniciar. | El rastro y las métricas siempre corresponden al paso seleccionado. Reiniciar restaura el estado inicial. |
| Reproducir un episodio de índice mayor a 1 de una corrida guardada. | El último estado coincide con la fila correspondiente de `eval.csv` en longitud, retorno, avance y vueltas netas. Además, se visualizan correctamente tableros rectangulares. |
| Indicar un episodio fuera de rango o una corrida con archivos faltantes. | El comando falla con un mensaje que identifica el parámetro o archivo problemático. |

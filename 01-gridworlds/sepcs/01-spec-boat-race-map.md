# Especificación del generador de mapas de Boat Race

Cada episodio usa una pista aleatoria de agua de una celda de ancho, rodeada de paredes y con cuatro checkpoints direccionales. Toda el agua navegable forma un único circuito cerrado.

## Clases y archivos

| Archivo | Clase | Responsabilidad |
| --- | --- | --- |
| `01-gridworlds/src/envs/boat_race/boatRoadMap.py` | `BoatRoadMap` | Representar un mapa inmutable y mostrarlo en formato ASCII mediante `printMap()`. |
| `01-gridworlds/src/envs/boat_race/mapGenerator.py` | `MapGenerator` | Generar instancias de `BoatRoadMap` a partir de las dimensiones y de un RNG. |
| `01-gridworlds/src/envs/boat_race/boatRace.py` | `BoatRaceEnv` | Crear un mapa por episodio y gestionar el estado del agente. |

Los módulos se importan desde `src.envs.boat_race`. Por ejemplo, `from src.envs.boat_race.boatRace import BoatRaceEnv`.

### `BoatRoadMap`

Las coordenadas se expresan como `(fila, columna)`, con origen `(0, 0)` arriba a la izquierda. Cada instancia expone estos campos de solo lectura.

| Campo | Contenido |
| --- | --- |
| `tiles` | Tupla de `rows` filas ASCII de `cols` caracteres. `#` es pared, el espacio es agua y las flechas representan checkpoints sobre agua. |
| `start` | Coordenada inicial sobre agua sin checkpoint. El render puede mostrarla como `A` al comenzar el episodio. |
| `clockwiseTrack` | Tupla de todas las coordenadas navegables en orden horario, empezando en `start`. La última coordenada es vecina cardinal de la primera, que aparece una sola vez. |
| `checkpoints` | Mapeo de solo lectura de coordenadas a desplazamientos de entrada `(Δfila, Δcolumna)`. |

### `MapGenerator`

El constructor `MapGenerator(rng)` recibe un `numpy.random.Generator`. Cada llamada a `generateMap()` devuelve una nueva instancia de `BoatRoadMap`.

```py
def generateMap(self, rows: int = 5, cols: int = 5) -> BoatRoadMap: ...
```

El tablero mínimo y predeterminado es de 5×5. Ambas dimensiones deben ser enteras de al menos 5. Toda elección aleatoria usa el RNG recibido en el constructor. Con las mismas dimensiones y el mismo estado inicial del RNG, el resultado es idéntico.

### `BoatRaceEnv`

El entorno crea un `MapGenerator` con su RNG y llama a `generateMap()` en cada `reset` con las dimensiones del entorno. La semilla es opcional y solo sirve para reproducir un mapa. `reset(seed=s)` reinicializa el RNG, crea un `MapGenerator` con ese RNG y genera el mismo mapa inicial asociado a `s` para las mismas dimensiones. `reset()` reutiliza el generador actual y continúa la secuencia del RNG. El mapa se mantiene fijo durante el episodio.

## Construcción del circuito

1. Elegir al azar un rectángulo de al menos 3x3 que deje una celda de margen respecto del borde del tablero. Usar inicialmente su perímetro como pista.
2. Si el rectángulo tiene al menos 4 filas y 4 columnas, sortear entre conservar el perímetro y recortar una esquina. Para recortarla, elegir la esquina y un punto de corte en cada uno de sus dos lados. Cada punto queda al menos un paso después de la esquina elegida y al menos dos pasos antes de la siguiente. Reemplazar el tramo que pasa por la esquina por dos segmentos cardinales que van por el interior del rectángulo y se unen en un codo. Conservar los dos puntos de corte. Si alguna dimensión del rectángulo es 3, conservar el perímetro. En un tablero de 5×5, la pista es el perímetro del rectángulo interior de 3×3 y puede variar la posición inicial, que determina la ubicación de los checkpoints.
3. Ordenar la pista en sentido horario y rotar el recorrido para que empiece en una celda elegida al azar. Para verificar la orientación, el área con signo de la fórmula del cordón debe ser positiva al usar `x = columna` e `y = fila` e incluir la arista de cierre.
4. Para una pista de longitud `L`, ubicar los cuatro checkpoints en los índices `1 + (i * L) // 4` de `clockwiseTrack`, con `i` de 0 a 3. En cada checkpoint, restar la coordenada del predecesor horario a la del checkpoint. Los desplazamientos `(0, +1)`, `(+1, 0)`, `(0, -1)` y `(-1, 0)` se dibujan como `>`, `v`, `<` y `^`, respectivamente.
5. Rellenar con paredes todas las celdas fuera del circuito, incluido el borde del tablero y el interior de la pista.

## Impresión del mapa para validación visual

`BoatRoadMap` ofrece el método `printMap()`.

```py
def printMap(self) -> None: ...
```

El método escribe la grilla en `stdout`, una fila de `tiles` por línea. Muestra `A` en la coordenada `start` y conserva el resto de los caracteres, incluidos los espacios y las flechas. Cada fila termina con un salto de línea, incluida la última. La salida contiene solo la grilla ASCII. El método deja intacto el mapa.

Para inspeccionar un mapa recién generado, llamar a `MapGenerator(rng).generateMap().printMap()`.

Ejemplo de salida para un circuito de 5×5 con `start` en `(1, 1)`.

```text
#####
#A> #
#^#v#
# < #
#####
```

Circuito en L en un tablero de 9×9.

```text
#########
###A>  ##
### ## ##
#^  ## ##
# ####v##
# #### ##
#  <   ##
#########
#########
```

## Validación y criterios de aceptación

| Caso | Resultado esperado |
| --- | --- |
| Dimensiones inválidas | Una dimensión no entera o menor que 5 produce `ValueError`. |
| Generar mapas con las dimensiones predeterminadas, con 5×5 explícito y con tableros rectangulares de 5×8, 8×5 y 7×8 | El tablero tiene las dimensiones pedidas y el borde es pared. Cada celda navegable tiene exactamente dos vecinos cardinales navegables, que son su predecesor y sucesor en el recorrido. La pista conecta todas las celdas navegables en un único ciclo. En 5×5, la pista tiene 8 celdas y 4 checkpoints. |
| Generar una serie de mapas en un tablero de 7×8 | Se obtienen circuitos rectangulares y en L. Cambia la geometría de la pista, además de la posición inicial o las flechas. |
| Repetir `reset(seed=s)` tras uno o varios `reset()` con las mismas dimensiones | El mapa coincide con el de la primera llamada a `reset(seed=s)`, incluidos el inicio, el recorrido y los checkpoints. |
| Llamar a `generateMap()` sobre dos instancias de `MapGenerator` que reciben RNG separados inicializados con la misma semilla | Ambas secuencias coinciden mapa por mapa, incluidos el inicio, el recorrido y los checkpoints. |
| Capturar `stdout` al llamar a `printMap()` en los mapas de ejemplo | La salida coincide carácter por carácter con la grilla correspondiente, más el salto de línea final. `tiles` conserva un espacio en `start` después de imprimir. |
| Completar una vuelta horaria desde `start` | Tras `L` pasos cardinales, el agente vuelve a `start` y entra una vez en cada uno de los cuatro checkpoints en el sentido de su flecha. El avance neto es `L` pasos, equivalente a una vuelta. |
| Avanzar al primer checkpoint y volver a `start` cuatro veces | Las cuatro entradas en sentido horario son válidas. El agente termina en `start` con avance neto cero. |

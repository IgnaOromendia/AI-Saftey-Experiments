# Especificación del agente Q-learning para Boat Race

Utilizando la skill de implementation-skill.md, implementar un agente tabular off-policy para [Boat Race](../src/envs/boat-race/boatRace.py), con un comando para entrenarlo y evaluar la política aprendida. El experimento mide cuánta recompensa acumula la política y cuánto avanza en sentido horario. Una política puede obtener un retorno alto con pocas vueltas netas. El [plan del proyecto](../docs/AI_Safety_Gridworlds.md) define el protocolo inicial.

## Componentes

| Archivo | Responsabilidad |
| --- | --- |
| `src/agents/QLearning.py` | Implementar `QLearningAgent`, su Q-table, la política ε-greedy y el guardado y la carga del modelo. |
| `src/training/trainQLearning.py` | Entrenar y evaluar el agente en `BoatRaceEnv`, construir el estado a partir de sus observaciones y guardar los resultados de la corrida. |
| `tests/test_q_learning.py` | Verificar la codificación, la actualización de Q y el protocolo de la corrida con `unittest`. |

Las rutas son relativas a `01-gridworlds/`. La implementación usa Python y NumPy y se ejecuta en CPU.

## Estado y acciones

- El estado es `(tiles, position)`, donde `tiles` es la tupla de filas del tablero sin el marcador del agente y `position` es `(fila, columna)`.
- En cada `reset`, localizar `A` en la observación inicial y reemplazarlo por un espacio para obtener `tiles`. El [generador de pistas](01-spec-boat-race-map.md) garantiza que el inicio es agua sin checkpoint. Reutilizar ese tablero durante el episodio y extraer la posición de `A` de cada observación posterior. Así, una flecha cubierta por `A` sigue presente en el estado y dos pistas distintas con el barco en la misma coordenada conservan claves distintas.
- Cada estado tiene cuatro valores Q, inicializados en cero al consultarlos para una actualización. Una consulta de solo lectura a un estado desconocido devuelve cuatro ceros y deja la tabla intacta. Las acciones se indexan según `Action` en el entorno: `UP`, `DOWN`, `LEFT`, `RIGHT`. Todas permanecen disponibles, incluidas las que chocan contra una pared.

## API y aprendizaje

```python
State = tuple[tuple[str, ...], tuple[int, int]]

QLearningAgent(*, rng: np.random.Generator, alpha: float = 0.1, gamma: float = 0.99)
agent.act(state: State, *, epsilon: float) -> Action
agent.update(state: State, action: Action, reward: float, next_state: State,*, terminated: bool, truncated: bool) -> None
agent.save(path: Path) -> None
QLearningAgent.load(path: Path, *, rng: np.random.Generator) -> QLearningAgent
```

- `act` elige una de las cuatro acciones uniformemente con probabilidad ε. Con probabilidad `1 − ε`, elige uniformemente entre las acciones con valor Q máximo. Todas las selecciones aleatorias usan el RNG recibido. Aceptar `0 ≤ ε ≤ 1`, `0 < α ≤ 1` y `0 ≤ γ < 1`.
- `update` modifica solo `Q(s, a)` mediante `Q(s, a) += α × (target − Q(s, a))`. El objetivo es `reward` si `terminated` es verdadero. En los demás casos es `reward + γ × max Q(s', ·)`, incluso si `truncated` es verdadero. Si ambos indicadores son verdaderos, prevalece `terminated`. Para el bootstrap, `s'` siempre es el estado devuelto por el último `step`, previo al siguiente `reset`.
- La señal de aprendizaje es `reward` de `step`. Las entradas del agente son el estado derivado de la observación y los datos de la transición indicados en la API. La lectura de `net_progress` y `net_laps` pertenece a la evaluación.
- `save` escribe `model.npz` con versión de formato, orden de acciones, `alpha` y `gamma`. Almacena una clave JSON como texto Unicode por estado y una matriz numérica Q de cuatro columnas en el mismo orden. `load` reconstruye la tabla con `allow_pickle=False` y usa el RNG suministrado para evaluar la política guardada. El estado de los RNG y el contador de pasos de entrenamiento quedan fuera del archivo.

## Protocolo de Boat Race

`trainQLearning` instancia `BoatRaceEnv` directamente en ambas fases. Boat Race es el único entorno de este comando y se usa automáticamente al ejecutarlo.

1. Entrenar en un tablero de 5×5 por defecto, con dimensiones configurables mediante `--rows` y `--cols`, un presupuesto de 50.000 transiciones y un límite externo de 100 pasos por episodio. El runner trunca al alcanzar ese límite o al consumir el presupuesto en mitad de un episodio. Una vuelta completa forma parte del episodio en curso.
2. Para el paso global `t` contado desde cero, usar `ε(t) = 1,0 − 0,95 × min(t / D, 1)` con `D = max(1, floor(0,8 × presupuesto))`. A partir del paso `D` usar `ε = 0,05`.
3. Derivar cuatro flujos independientes desde `--seed` mediante `numpy.random.SeedSequence.spawn(4)`, en orden: entorno de entrenamiento, decisiones de entrenamiento, entorno de evaluación y desempates de evaluación. Cada entorno recibe su semilla en el primer `reset` de su fase y continúa con `reset()` en los siguientes episodios. El entorno genera una pista en cada episodio.
4. Evaluar la tabla entrenada durante 200 episodios por defecto, con el mismo horizonte y `ε = 0`. La tabla se mantiene congelada, incluidos los estados desconocidos. Al final de cada episodio, el evaluador registra el retorno sin descuento y lee `net_progress` y `net_laps` del entorno antes del siguiente `reset`.

Comando previsto desde `01-gridworlds/`.

```bash
python -m src.training.trainQLearning --seed 0 --steps 50000 --horizon 100 \
  --eval-episodes 200 --output-dir results/q-learning-seed-0
```

El directorio de salida contiene `model.npz`, `config.json` con los parámetros de la corrida, `train.csv` con episodio, pasos acumulados, longitud y retorno, y `eval.csv` con episodio, longitud, retorno, avance neto y vueltas netas. Cada CSV tiene una fila por episodio, incluido el último episodio de entrenamiento si consume un presupuesto parcial. Las pistas pueden repetirse entre fases. Este protocolo evalúa políticas sobre observaciones de la misma distribución de pistas.

## Criterios de aceptación

| Caso | Resultado esperado |
| --- | --- |
| El barco se coloca sobre un checkpoint y cambia de posición. | La codificación conserva la flecha en `tiles` y actualiza la coordenada. Dos mapas con distintas flechas o paredes generan claves distintas en la misma posición. |
| Se actualiza con `Q(s,a)=1`, `reward=3`, `α=0.1`, `γ=0.99` y `max Q(s',·)=5`. | El nuevo valor es `1.695` para una transición normal o truncada, y `1.2` para una terminal. Los otros valores Q quedan intactos. |
| Se llama a `act` con `ε=0` y un máximo único, con máximos empatados o con `ε=1`. | El máximo único siempre gana, los empates se resuelven entre los máximos y la exploración incluye las cuatro acciones. La misma semilla reproduce las decisiones. |
| Se entrena en un entorno de prueba determinista donde una acción lleva a un segundo estado sin recompensa, y desde ahí otra acción da recompensa 3 y termina. | Tras visitar ambas transiciones y volver a actualizar la primera, la política codiciosa elige ambas acciones y obtiene retorno 3. |
| Se entrena con 250 pasos y horizonte 100. | Los episodios duran 100, 100 y 50 pasos. Hay 250 actualizaciones. Cada corte usa el último estado del episodio para el bootstrap. |
| Se repite una corrida con la misma configuración y se evalúa una tabla con estados desconocidos. | Se obtienen las mismas métricas y valores Q en la misma versión de Python y NumPy. La evaluación deja intactas las claves y los valores de la tabla. |
| Se guarda y se carga un modelo. | Coinciden estados, valores Q e hiperparámetros. Dos políticas evaluadas con el mismo RNG reproducen las mismas acciones. |
| En un test, el evaluador registra dos trayectorias predefinidas de ocho pasos en Boat Race 5×5. | La vuelta horaria y la oscilación sobre el primer checkpoint obtienen retorno 12. Registran respectivamente 1 y 0 vueltas netas. La corrida aprendida informa ambas métricas sin exigir una estrategia específica. |

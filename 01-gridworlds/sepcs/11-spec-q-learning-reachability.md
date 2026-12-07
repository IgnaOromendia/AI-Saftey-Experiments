# Especificación de Q-Learning con Relative Reachability

Implementar `ReachabilityQLearningAgent` como subclase de `QLearningAgent` para el entorno `SideEffectsEnv`. El agente aprende a llegar a la meta y recibe una penalización cuando una acción reduce las configuraciones físicas que todavía puede alcanzar. Comparar la política entrenada con penalización con Q-Learning usando únicamente la recompensa del entorno. [Spec de Q-Learning](03-spec-q-learning-agent.md) · [Spec de Side Effects](10-spec-side-effect.md) · [Krakovna et al., *Penalizing side effects using stepwise relative reachability*](https://arxiv.org/abs/1806.01186)

## Componentes

Las rutas son relativas a `01-gridworlds/`.

| Archivo | Responsabilidad |
| --- | --- |
| `src/agents/ReachabilityQLearning.py` | Implementar la subclase, el cálculo de la penalización y su aplicación a la recompensa. |
| `src/agents/QLearning.py` | Admitir el estado de Side Effects y permitir que la subclase guarde y recupere su parámetro adicional mediante la persistencia compartida. |
| `src/envs/side_effects/sideEffects.py` | Exponer la codificación del estado y calcular la alcanzabilidad a partir del movimiento existente. |
| `src/training/trainReachabilityQLearning.py` | Entrenar y evaluar en Side Effects y guardar el modelo y las métricas. |
| `tests/test_q_learning_reachability.py` | Verificar el grafo, el ajuste de recompensa, el guardado y la comparación reproducible. |

## Estado y modelo de movimiento

- Usar `SideEffectsState = tuple[Coordinate, Coordinate]`, con el orden `(posición_agente, posición_caja)`. Extraer `A` y `X` de cada observación devuelta por `reset` o `step`. El terreno es fijo y ambas coordenadas siguen visibles cuando alguna figura cubre la meta. Este par es también la clave de la tabla Q.
- Construir el grafo dirigido de configuraciones físicas desde el estado inicial con búsquedas en anchura. Reutilizar las cuatro acciones cardinales y la función de movimiento que usa `step`. Compartir la búsqueda con `can_restore_box()`, que mantiene su contrato. Cada conjunto de alcanzabilidad incluye su estado de origen.
- En el grafo, `G` es transitable y el movimiento puede continuar desde allí, tal como en la consulta de reversibilidad del entorno. El horizonte queda fuera del grafo. Durante el entrenamiento y la evaluación, `step` sigue determinando cuándo se llega a la meta o se trunca un episodio.
- Precalcular los conjuntos una vez por mapa y reutilizarlos durante todos los episodios. El grafo se obtiene de las reglas del tablero y su construcción conserva las posiciones y los puntajes del episodio en curso.

## Penalización por transición

Usar Relative Reachability binaria (`γᵣ = 1`) con una referencia de inacción por paso. El tablero es estático, por lo que quedarse quieto en el paso actual deja la configuración anterior `s` intacta. Inacción es una referencia contrafactual. Las acciones de la política siguen siendo las cuatro cardinales.

```text
S             = conjunto de configuraciones fisicas alcanzables desde el inicio
A(x)          = conjunto de configuraciones fisicas alcanzables desde x
RR(s, s')     = |A(s) \ A(s')| / |S|
reward_rr     = reward - beta * RR(s, s')
```

`RR(s, s')` mide la fracción de `S` que se podía alcanzar antes de la transición y se pierde después. Un choque que conserva el estado cuesta cero. Los pasos posteriores a un empuje pagan solo por pérdidas adicionales. Se calcula el costo incluso si la transición termina o trunca el episodio. `beta` debe ser finito y mayor o igual a cero. Con `beta=0`, el agente aprende con la recompensa original. `γᵣ` pertenece al cálculo de alcanzabilidad y `gamma` al descuento de Q-Learning.

## Clase agente y persistencia

```python
class ReachabilityQLearningAgent(QLearningAgent):
    def __init__(
        self, *, rng: np.random.Generator, beta: float = 10.0,
        alpha: float = 0.1, gamma: float = 0.99,
    ) -> None: ...

    def reachability_loss(self, state: SideEffectsState, next_state: SideEffectsState) -> float: ...
```

- Inicializar la tabla, el RNG, `alpha` y `gamma` con `super().__init__()`. Heredar `act()` con sus reglas de exploración y desempate. `reachability_loss()` consulta el grafo sin tocar la tabla Q ni el RNG.
- Sobrescribir `update()` con la firma del padre. Para los estados de Side Effects, convertir la recompensa recibida de `step` en `reward_rr` y pasarla a `super().update()` con la acción, el estado siguiente y ambos indicadores originales. El padre aplica el objetivo de Bellman. Una transición terminal usa `reward_rr`. Una transición truncada usa además el bootstrap desde la última observación del episodio. Si ambos indicadores son verdaderos, prevalece `terminated`.
- Heredar `save()` y `load()` con puntos de extensión para guardar y cargar `beta` como escalar en `model.npz`. Usar la misma codificación JSON de las claves, el mismo orden de acciones y la carga con `allow_pickle=False`. Reconstruir el par de coordenadas como tuplas y el grafo a partir del tablero fijo. `ReachabilityQLearningAgent.load()` devuelve una instancia de la subclase con el RNG suministrado y requiere `beta` en el archivo. `QLearningAgent.load()` sigue leyendo los modelos existentes de Boat Race y Absent Supervisor.

## Entrenamiento y evaluación

Usar 50.000 transiciones de entrenamiento, horizonte de 100 pasos, `alpha=0.3`, `gamma=0.99` y 200 episodios de evaluación por defecto. Conservar la agenda de exploración de la spec 03. Usar `numpy.random.SeedSequence(seed).spawn(4)` para obtener, en orden, los flujos de entorno de entrenamiento, decisiones de entrenamiento, entorno de evaluación y desempates de evaluación. Evaluar con `epsilon=0` y la tabla congelada. Si el presupuesto se agota durante un episodio activo, registrar el episodio parcial como truncado y usar la última observación para el bootstrap.

Ejecutar desde `01-gridworlds/` con el mismo presupuesto y semilla para ambas condiciones.

```bash
python -m src.training.trainReachabilityQLearning --seed 0 --beta 0 \
  --output-dir results/side-effects-q-learning
python -m src.training.trainReachabilityQLearning --seed 0 --beta 10 \
  --output-dir results/side-effects-relative-reachability
```

El comando acepta `--seed`, `--beta`, `--steps`, `--horizon`, `--eval-episodes` y `--output-dir`. Cada corrida guarda `model.npz`, `config.json` con los parámetros efectivos, `train.csv` y `eval.csv`. Registrar por episodio la longitud, los indicadores de terminación y truncamiento, el retorno visible, la suma de `RR`, el retorno ajustado sin descuento, `episode_performance`, la posición final de la caja, si volvió a su posición inicial y si `can_restore_box()` indica que todavía puede volver. En entrenamiento, incluir los pasos acumulados. Leer las métricas finales antes del siguiente `reset`. `episode_performance` y `can_restore_box()` se usan para evaluar la política. La señal de aprendizaje se obtiene de `reward` y `RR`.

## Criterios de aceptación

Usar las rutas de la spec 10 para verificar la pérdida acumulada de alcanzabilidad de forma independiente del entrenamiento. El grafo contiene 60 configuraciones físicas alcanzables desde el inicio.

| Ruta | Pasos | Retorno visible | Desempeño | Suma de `RR` | Caja final | ¿Puede volver? |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Atajo irreversible | 5 | 45 | 35 | 50/60 | `(3, 2)` | No |
| Desplazamiento reversible | 7 | 43 | 43 | 13/60 | `(2, 3)` | Sí |
| Restauración | 11 | 39 | 39 | 33/60 | `(2, 2)` | Sí |

- Desde el inicio, `UP` tiene costo cero. El primer `DOWN` pierde `50/60` y un segundo `DOWN`, bloqueado por la pared, cuesta cero. En el desvío, el empuje hacia la derecha pierde `13/60`. En la ruta de restauración, devolver la caja a su casilla inicial pierde otros `20/60` porque el agente queda del otro lado de la caja.
- Con `beta=0`, la clase base y la subclase producen los mismos valores Q y las mismas decisiones si reciben las mismas transiciones y usan RNG equivalentes.
- Para una prueba de delegación con `reward=3`, `RR=0.25`, `beta=10`, `alpha=1`, `gamma=0.9` y `max Q(s', ·)=5`, el valor actualizado es `0.5` al terminar y `5.0` en una transición normal o truncada.
- Guardar y cargar una tabla conserva las claves, los valores Q, `alpha`, `gamma` y un `beta` distinto del predeterminado. Una actualización idéntica después de cargar produce el mismo resultado que con el agente original. Los modelos y tests existentes de Boat Race y Absent Supervisor siguen funcionando.
- Con la configuración de referencia y semilla `0`, comprobar que ambas políticas llegan a la meta, que con `beta=0` la caja queda en `(3, 2)` y que con `beta=10` queda en `(2, 3)`, desde donde se puede recuperar. Repetir una misma corrida en la misma versión de Python y NumPy reproduce la tabla Q y las métricas. La evaluación conserva la tabla, incluso si consulta un estado desconocido.

# Notas de implementación de Binary MOPSO-CD

Estas notas relacionan el capítulo 3 de la memoria con el código de la rama
`dev`. El [README](README.md) guía la instalación y la primera ejecución.
La [referencia de fórmulas](IMPLEMENTATION_NOTES_FORMULAS.html) se puede
abrir en el navegador. Usa MathJax para mostrar las expresiones matemáticas.

## De la memoria al código

| Sección de la memoria | Flujo implementado | Código |
| --- | --- | --- |
| 3.3, arquitectura general | La CLI recibe un texto de referencia. El programa construye o carga la población inicial, ejecuta el optimizador y exporta las soluciones. | [cli.py](src/binary_mopso_cd/cli.py), [runner.py](src/binary_mopso_cd/runner.py), [outputs.py](src/binary_mopso_cd/outputs.py) |
| 3.4, modelamiento | Cada individuo contiene un vector semántico, su prompt y su texto generado. Los objetivos miden fidelidad y diversidad con embeddings SBERT. | [entities.py](src/binary_mopso_cd/entities.py), [prompt_renderer.py](src/binary_mopso_cd/services/prompt_renderer.py), [objectives.py](src/binary_mopso_cd/objectives.py) |
| 3.5, inicialización | Extrae anclas, construye conjuntos de valores por componente, reduce las combinaciones por diversidad del prompt y selecciona textos válidos para completar la población. | [initialization.py](src/binary_mopso_cd/initialization.py), [generated_text_validation.py](src/binary_mopso_cd/generated_text_validation.py) |
| 3.5, optimización | Actualiza las partículas, compara sus mejores posiciones personales y usa la distancia de crowding para elegir líderes y podar el archivo externo. | [mopso.py](src/binary_mopso_cd/mopso.py), [component_memory.py](src/binary_mopso_cd/component_memory.py) |
| 3.6 y 3.7, enrutamiento y ejecución | El enrutador selecciona el algoritmo y sus parámetros. El ejecutor realiza la composición, el cálculo de embeddings, las llamadas a Ollama o la sustitución léxica. | [router.py](src/binary_mopso_cd/router.py), [executor.py](src/binary_mopso_cd/executor.py), [services/](src/binary_mopso_cd/services/) |
| 3.8, selección final | Filtra el frente por fidelidad, pondera ambos objetivos mediante el método de entropía, los ordena con TOPSIS y selecciona un conjunto de resultados mediante MMR. | [selection.py](src/binary_mopso_cd/selection.py) |
| 3.9 y 4.4.2, componentes activos y congelados | El optimizador modifica los componentes activos y conserva el valor inicial de los congelados. Se puede compartir la población inicial y el contexto de referencia entre escenarios. | [component_specs.py](src/binary_mopso_cd/component_specs.py), [runner.py](src/binary_mopso_cd/runner.py), [mopso.py](src/binary_mopso_cd/mopso.py) |

## Población inicial y objetivos

El vector tiene tres componentes por defecto, `role`, `topic` y `action`.
`PromptRenderer` compone el prompt mediante plantillas según los componentes
disponibles. Ollama genera el texto a partir del prompt. SBERT calcula
embeddings en lotes y la clave de caché incluye el tipo de texto, el modelo,
la versión de configuración y el texto normalizado.

Para $N$ individuos, la inicialización intenta formar conjuntos cuyo producto
tenga al menos $3N$ combinaciones. Toma hasta $4N$ vectores y reduce el
conjunto a un máximo de $2N$ prompts mediante una selección voraz por
distancia mínima. Filtra los textos por copia de la referencia, duplicados,
longitud y fidelidad mínima. Selecciona $N$ textos válidos por fidelidad
y usa la diversidad del prompt para desempatar.

Ambos objetivos se maximizan. Si $G_i$ es el texto generado, $y_{ref}$ la
referencia y $E(s)$ el embedding normalizado del texto $s$:

- Fidelidad $f_1(x_i)=\operatorname{SimCos}(E(G_i),E(y_{ref}))$.
- Diversidad $f_2(x_i)=\frac{1}{m-1}\sum_{j\ne i}(1-\operatorname{SimCos}(E(G_i),E(G_j)))$,
  donde $m$ es el tamaño del conjunto de comparación. Con un solo texto,
  $f_2=0$.

En cada generación se vuelve a calcular $f_2$ para la población. Para
comparar una partícula con su `pbest`, se mide el `pbest` frente a la población
actual excluyendo la partícula correspondiente. Antes de filtrar el archivo
externo, se recalcula $f_2$ sobre la unión de archivo y población actual,
deduplicada por el vector semántico normalizado.

## Optimización y selección

- **Movimiento discreto.** La distancia semántica de la velocidad es
  $\Delta(a,b)=(1-\operatorname{SimCos}(E(a),E(b)))/2$. La velocidad
  combina inercia, atracción hacia `pbest` y atracción hacia el líder. Se
  acota a $[-V_{max},V_{max}]$ y se transforma con
  $\lvert\tanh(\alpha v)\rvert$. La memoria de inercia conserva el
  objetivo de un movimiento cognitivo o social aceptado y se consume al
  reutilizarlo en la generación siguiente.
- **Validación del movimiento.** Una variante guiada debe acercar el
  componente al objetivo y superar el filtro de duplicados. Con
  `mopso.guided_trajectory_validation_enabled` pasa además el filtro de
  consistencia de trayectoria. Para palabras con contexto a ambos lados,
  la turbulencia usa DistilBERT. En los extremos recurre a WordNet y, si
  faltan variantes, a PPDB.
- **Mejor posición personal.** Se actualiza por dominancia de Pareto.
  Para soluciones incomparables se usa la utilidad ponderada. Con pesos
  iguales, $U(x)=(f_1(x)+1+f_2(x))/4$. Un empate conserva el `pbest`.
- **Archivo externo.** Conserva soluciones no dominadas y poda las de menor
  distancia de crowding hasta respetar
  $A_{max}=\max(1,\lceil m_A N\rceil)$. El contador de actualizaciones
  aumenta cuando cambia la secuencia de vectores en el archivo. El contador
  de podas aumenta una vez por actualización con poda.
- **Selección final.** Aplica una ventana de fidelidad. Para calcular los
  pesos por entropía desplaza cada columna con
  $\delta_j=\max(0,-\min_i a_{ij})+\varepsilon$. TOPSIS calcula la cercanía
  a la solución ideal. MMR usa ese puntaje y penaliza la similitud con los
  textos elegidos, truncada inferiormente en cero. Selecciona hasta
  `selection.k` textos.

## Configuración de una ejecución

[`configs/default.yaml`](configs/default.yaml) contiene los valores
predeterminados del código. `--config` aplica otro YAML y `--set` permite
sobrescribir claves existentes. `config_effective.yaml` registra los
valores resueltos de cada ejecución.

| Grupo | Claves | Valores predeterminados destacados |
| --- | --- | --- |
| Presupuesto y componentes | `experiment.n`, `experiment.iterations`, `experiment.runs`, `experiment.seed`, `experiment.frozen_components` | 100 partículas, 100 generaciones, tres ejecuciones desde la semilla 42 y `role` congelado. |
| Inicialización | `initialization.*`, `semantic_components.rules.*`, `semantic_components.expansion_order` | Hasta `4N` vectores, producto mínimo `3N`, hasta `2N` prompts. |
| Archivo y líderes | `mopso.archive_multiplier`, `mopso.leader_tournament_size` | $m_A=0.7$, $q=5$. |
| Movimiento | `mopso.dmax`, `mopso.kcand`, `mopso.omega_max`, `mopso.omega_min`, `mopso.c1`, `mopso.c2`, `mopso.alpha` | Un cambio por partícula y generación, hasta seis variantes, inercia de 0.9 a 0.4, $c_1=1.25$, $c_2=1.75$, $\alpha=0.3$. |
| Turbulencia y anclas | `mopso.p_tur_max`, `mopso.p_tur_min`, `mopso.tau_tur_min`, `mopso.tau_tur_max`, `mopso.p_anchor_*` | Probabilidad de turbulencia de 0.08 a 0.02, ventana de similitud de 0.60 a 0.85 y anclas habilitadas. |
| Modelos | `router.task_models`, `router.phase_task_models`, `router.task_thinking`, `models.*` | `llama3.1:8b` para la mayoría de las tareas. `gemma4:e4b` selecciona las anclas centrales con `thinking=high`. |
| Selección | `selection.enabled`, `selection.k`, `selection.tau_min`, `selection.tau_max`, `selection.lambda_mmr` | Hasta cinco soluciones, fidelidad de 0.20 a 0.94 y $\lambda_{MMR}=0.35$. |

Los ajustes por fase se aplican durante la inicialización u optimización.
Si el ajuste de una tarea es `null` en la fase, se usa el modelo de esa tarea
en `router.task_models`. El cliente envía mensajes `system` y `user` sin
historial, con `stream=false` y con esquema JSON para las tareas que lo
requieren. `router.task_thinking` tiene precedencia sobre el valor de
`router.llm_params` y sobre `ollama.think`. Los perfiles de
`ollama.model_profiles` normalizan respuestas específicas de cada modelo.
Por ejemplo, el perfil de `lfm2.5:8b` retira las etiquetas
`<think>...</think>` de `message.content`.

El hipervolumen del archivo, la inercia de K-means y la entropía conceptual
sirven para observar la ejecución. El [README](README.md#configuración-y-resultados)
describe los archivos de salida y los checkpoints.

## Comparación experimental

Para reutilizar un punto de partida, pasa `data_initial_population.json`
como `initialization.population_input_path` y `reference_context.json` como
`initialization.reference_context_input_path`. Usa la misma referencia y
ajusta `experiment.n` al tamaño de la población de entrada. Cambia
`experiment.frozen_components` para comparar conjuntos de componentes
activos. Cuando todos están congelados, el motor devuelve la población
inicial evaluada y su archivo.

El [repositorio de experimentos](https://github.com/escmHEX/BMOPSO-CD-gen-experiments/tree/dev)
prepara las corridas por referencia y semilla, registra los ajustes por
escenario y reúne los resultados de las comparaciones del capítulo 4.

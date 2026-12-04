# Uso del motor BMOPSO-CD

El motor recibe un texto de referencia y genera mensajes en inglés con dos objetivos. La fidelidad
mide cuánto se parece cada mensaje a la referencia. La diversidad mide cuánto se diferencia de los
demás mensajes evaluados. Completa la [instalación y prueba breve](README.md) antes de seguir.

## Ejecutar con una referencia

Desde la raíz del clon y con los modelos y PPDB del paso 4 instalados, ejecuta una corrida con
el presupuesto que quieras. Este ejemplo usa 2 individuos, 1 generación y 1 repetición.

```bash
python -m binary_mopso_cd \
  --reference-text "Evacuation orders remain in effect for Zone A until further notice." \
  --set experiment.n=2 \
  --set experiment.iterations=1 \
  --set experiment.runs=1
```

En Windows PowerShell usa el Python del entorno.

```powershell
.\.venv\Scripts\python.exe -m binary_mopso_cd `
  --reference-text "Evacuation orders remain in effect for Zone A until further notice." `
  --set experiment.n=2 `
  --set experiment.iterations=1 `
  --set experiment.runs=1
```

Cambia el texto entre comillas para ensayar otra referencia. Revisa `ollama list` si modificas
los modelos configurados. Con los valores predeterminados, el motor usa Llama 3.1 para generar
textos y Gemma para seleccionar las frases centrales de la referencia.

## Ajustar una corrida

El motor lee [`configs/default.yaml`](configs/default.yaml). Puedes superponer un YAML con
`--config` y ajustar claves puntuales con `--set ruta=valor`. El comando acepta varios `--set`.
La consola imprime la ruta de cada corrida al terminar.

| Si quieres | Qué ajustar |
| --- | --- |
| Cambiar cuántos individuos se evalúan y cuántas veces se actualiza la población | `experiment.n` y `experiment.iterations`. |
| Repetir con otras semillas | `experiment.runs` y `experiment.seed`. Las repeticiones avanzan desde la semilla inicial. |
| Conservar el rol, el tópico o la acción sin cambios | `experiment.frozen_components`. La configuración predeterminada conserva `role`. |
| Comparar variantes desde la misma población inicial | Reutiliza `data_initial_population.json` y `reference_context.json` con `initialization.population_input_path` e `initialization.reference_context_input_path`. Mantén la referencia y el tamaño de población. |
| Cambiar el tamaño de la selección final | `selection.enabled` y `selection.k`. |
| Guardar resultados en otra carpeta | `runtime.outdir_base`. Por defecto quedan en `exec/`. |

## Leer los resultados

Abre la carpeta que imprime el motor. Si solo quieres ver los mensajes que quedaron en el frente
de Pareto, empieza por `pareto_front.json`. Cada solución destacada en ese frente conserva un
equilibrio de fidelidad y diversidad que las demás no mejoran a la vez.

| Archivo | Qué encontrarás |
| --- | --- |
| `reference.txt`, `config_effective.yaml` | El texto de entrada y los ajustes que se usaron, incluida la semilla. |
| `reference_context.json`, `data_initial_population.json` | Las frases clave extraídas y el conjunto de prompts y mensajes con que empezó la optimización. |
| `population_evaluated.json`, `pareto_front.json` | La población final y el frente de Pareto, respectivamente. |
| `pareto_ranked.json`, `final_selection_hybrid.json` | El orden y el subconjunto final tras aplicar el filtro de fidelidad, TOPSIS y la selección por diversidad con MMR, si está habilitada. |
| `evolucion_metricas.csv`, `archive_history.jsonl`, `monitor_metrics.csv` | Las métricas por generación, los cambios del archivo de soluciones y las métricas del monitor si está activo. |
| `runtime.log`, `runtime.txt`, `llm_calls.jsonl`, `cost_metrics.json` | El progreso, el tiempo y las llamadas a Ollama, incluidos los tokens cuando están disponibles. |

`data_inicial_evaluada.json` es el nombre equivalente de la población inicial en el formato
experimental. Si quieres comparar dos escenarios desde el mismo punto de partida, reutiliza
`data_initial_population.json` con `initialization.population_input_path` y `reference_context.json`
con `initialization.reference_context_input_path`. Usa el mismo texto de referencia y el mismo
valor de `experiment.n`.

## Guardar y reanudar una corrida

Para guardar avances, inicia la corrida con `--set checkpoint.enabled=true` y fija
`checkpoint.interval` al número de generaciones entre guardados. El estado queda en
`checkpoints/generation_*.json` dentro de la carpeta de la corrida.

Para reanudar, vuelve a ejecutar el motor con el texto de `reference.txt`, el archivo
`config_effective.yaml` en `--config` y la ruta del último checkpoint en
`--set runtime.resume_from=RUTA_DEL_CHECKPOINT`. Ajusta `experiment.runs=1` para reanudar una sola
corrida y conserva la carpeta anterior junto a sus archivos. La consola indicará que cargó el
checkpoint y continuará desde la siguiente generación hasta el total configurado.

Para comparar este motor con los otros métodos de la memoria, sigue la guía del
[comparador de propuestas del portal](https://github.com/escmHEX/BMOPSO-CD-gen-experiments/blob/dev/LLM/README.md#comparación-final-de-la-memoria).

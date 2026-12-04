# Binary MOPSO-CD

Motor en Python para generar mensajes sintéticos en inglés a partir de un texto de referencia. Es la
implementación del método propuesto en la memoria. Cada partícula representa un prompt mediante
`role`, `topic` y `action`. El motor construye la población inicial, genera textos con Ollama y
optimiza la fidelidad al texto de referencia (`f1`) y la diversidad entre textos (`f2`) con
embeddings SBERT. Entrega un frente de Pareto y, si se habilita, una selección final con el método
de entropía, TOPSIS y MMR.

Este repositorio permite ejecutar el motor para una referencia. El
[repositorio de experimentos](https://github.com/escmHEX/BMOPSO-CD-gen-experiments/tree/dev) prepara
y ejecuta lotes, organiza las comparaciones con los otros métodos y consolida los resultados. Para
recorrer el código siguiendo el capítulo 3, consulta las
[notas de implementación](IMPLEMENTATION_NOTES.md).

## Requisitos

- **Python 3.13 de 64 bits.** La memoria registra Python 3.13.13 en Ubuntu 24.04 LTS.
  La ejecución breve de esta guía se comprobó en Windows 11 y Ubuntu 24.04 LTS bajo WSL 2. Ollama
  ofrece [instalador de Windows](https://docs.ollama.com/windows),
  [instalación en Linux](https://docs.ollama.com/linux) e
  [instalador de macOS](https://docs.ollama.com/macos). La ejecución completa del motor en macOS
  queda por verificar.
- **Ollama.** Para una instalación nueva en Windows, usa
  [Ollama 0.40.21](https://github.com/ollama/ollama/releases/tag/v0.40.21),
  versión comprobada con los dos modelos predeterminados. La memoria registra
  Ollama 0.30.10 en Ubuntu. El paquete Python `ollama` es el cliente del
  servicio, que escucha por defecto en `http://127.0.0.1:11434`. Una GPU
  compatible reduce los tiempos de generación.
- **Acceso a Internet durante la preparación.** `.[models]` instala Sentence Transformers,
  Transformers, PyTorch, spaCy, NLTK y pymoo, además de las dependencias base de
  [`pyproject.toml`](pyproject.toml). El pipeline inglés de spaCy y los corpus de NLTK se instalan
  por separado. SBERT y DistilBERT descargan sus pesos públicos desde Hugging Face al cargar por
  primera vez y luego reutilizan la caché.

## 1. Clonar e instalar dependencias de Python

En Windows, abre una terminal en una carpeta de trabajo con ruta corta, por ejemplo `C:\src`, antes
de clonar. Algunas dependencias de Python crean rutas largas dentro de `.venv`.

```text
git clone --branch dev https://github.com/escmHEX/BMOPSO-CD.git
cd BMOPSO-CD
```

En Linux, ejecuta estos comandos desde la raíz del repositorio.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[models]'
python -m spacy download en_core_web_sm
python -m nltk.downloader wordnet omw-1.4
```

En PowerShell, ejecuta estos comandos desde la misma raíz.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[models]'
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm
.\.venv\Scripts\python.exe -m nltk.downloader wordnet omw-1.4
```

`en_core_web_sm` aporta análisis lingüístico a la turbulencia WordNet/PPDB y al monitor de entidades.
WordNet propone sustituciones léxicas y PPDB amplía esa búsqueda cuando faltan candidatos. El modelo
[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
calcula los embeddings. DistilBERT, configurado como
[`distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased), aporta la
otra estrategia de turbulencia por relleno de máscaras.

## 2. Iniciar Ollama y descargar los modelos

En Windows, ejecuta el instalador oficial y abre Ollama desde Inicio. En Linux, inicia el servicio
que configura el instalador (`sudo systemctl start ollama`) o ejecuta `ollama serve` en otra terminal
si lo instalaste como binario. Comprueba la conexión y descarga Llama.

```text
ollama --version
ollama list
ollama pull llama3.1:8b
```

La primera llamada a un modelo puede tardar mientras Ollama carga sus pesos.
La configuración espera hasta 600 segundos por solicitud.

La prueba breve usa solo `llama3.1:8b` (unos 4.9 GB). El paso 4 indica cuándo
descargar también `gemma4:e4b` para la configuración predeterminada.

Si Ollama se ejecuta en otra dirección, ajusta `ollama.host` con `--set` o en el YAML que se indica
con `--config`. Consulta `router.task_models` y `router.phase_task_models` para identificar los
modelos necesarios para una configuración distinta. Cambiar `ollama.default_model` afecta a las
tareas que heredan ese valor. Para reemplazar Gemma en la selección de anclas, ajusta
`router.task_models.central_anchor_selection` y un valor de
`router.task_thinking.central_anchor_selection` compatible con el modelo elegido.

## 3. Verificar con una ejecución breve

En Linux, activa el entorno virtual y ejecuta este comando desde la raíz del repositorio.

```bash
python -m binary_mopso_cd \
  --reference-text "Evacuation orders remain in effect for Zone A until further notice." \
  --config configs/test.yaml \
  --set experiment.n=2 \
  --set experiment.iterations=1 \
  --set runtime.eager_load_models=false \
  --set router.task_models.central_anchor_selection=llama3.1:8b \
  --set router.task_thinking.central_anchor_selection=false
```

En PowerShell, usa el ejecutable del entorno virtual.

```powershell
.\.venv\Scripts\python.exe -m binary_mopso_cd `
  --reference-text "Evacuation orders remain in effect for Zone A until further notice." `
  --config configs/test.yaml `
  --set experiment.n=2 `
  --set experiment.iterations=1 `
  --set runtime.eager_load_models=false `
  --set router.task_models.central_anchor_selection=llama3.1:8b `
  --set router.task_thinking.central_anchor_selection=false
```

La prueba genera una población de dos individuos y ejecuta una iteración con el servicio real de
Ollama y SBERT. `configs/test.yaml` crea el índice desde la muestra PPDB incluida en el repositorio,
así que este paso no requiere descargar datos de Kaggle. Al terminar, la consola imprime un
directorio bajo `exec_test/` con `population_evaluated.json`, `pareto_front.json`,
`evolucion_metricas.csv` y `llm_calls.jsonl`. La selección final puede quedar vacía si ningún
candidato del frente pasa los umbrales de fidelidad. Esta prueba comprueba la instalación y las
etapas del motor con un presupuesto reducido.

## 4. Preparar PPDB y ejecutar con la configuración predeterminada

La configuración predeterminada usa `gemma4:e4b` para seleccionar las anclas
centrales. Descarga el modelo con `ollama pull gemma4:e4b`. Su tamaño depende
de la plataforma (6.6 GB en la variante comprobada para Windows).

PPDB 2.0 es una base de paráfrasis en inglés. La memoria usa la distribución **S-all**. Obtén
`ppdb-2.0-s-all` desde la
[copia de S-all en Kaggle](https://www.kaggle.com/datasets/cudawarrior/ppdb-2-0-s-all) y deja el
archivo extraído en `data/ppdb/ppdb-2.0-s-all`. La publicación de referencia es
[Pavlick et al., PPDB 2.0](https://aclanthology.org/P15-2070/).

En una instalación limpia de Ubuntu 24.04 bajo WSL, la descarga directa de Kaggle devolvió
`HTTP 404` y funcionó al usar `curl --http1.1 -4`. Si te ocurre, ejecuta estos comandos desde la
raíz del clon con el entorno virtual activo. La descarga directa usa el ZIP público de Kaggle.

```bash
mkdir -p data/ppdb
curl --http1.1 -4 -fsSL --retry 3 --output "$HOME/ppdb.zip" \
  https://www.kaggle.com/api/v1/datasets/download/cudawarrior/ppdb-2-0-s-all
python -m zipfile -e "$HOME/ppdb.zip" data/ppdb
```

Si usas la CLI de Kaggle, instala el paquete `kaggle` en el entorno virtual y
autentícate antes de descargar. Puedes ejecutar `kaggle auth login` o generar
un token en [los ajustes de tu cuenta Kaggle](https://www.kaggle.com/settings/api)
y guardarlo en `~/.kaggle/access_token` (`%USERPROFILE%\.kaggle\access_token` en Windows). El
[manual oficial de Kaggle](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication)
también describe `KAGGLE_API_TOKEN` y el formato anterior `kaggle.json`. Si
eliges el token, omite el comando de inicio de sesión.

En Linux, con el entorno virtual activo, ejecuta desde la raíz del clon.

```bash
python -m pip install kaggle
kaggle auth login
kaggle datasets download -d cudawarrior/ppdb-2-0-s-all -p data/ppdb --unzip
```

En PowerShell, ejecuta desde la misma raíz.

```powershell
.\.venv\Scripts\python.exe -m pip install kaggle
.\.venv\Scripts\kaggle.exe auth login
.\.venv\Scripts\kaggle.exe datasets download -d cudawarrior/ppdb-2-0-s-all -p data/ppdb --unzip
```

El token solo se usa durante la descarga de Kaggle. El motor lee el archivo
local. Reserva espacio para el ZIP (unos 585 MB), el archivo extraído
(unos 4 GB) y el índice (unos 333 MB). Si tienes `ppdb-2.0-s-all.gz`,
puedes conservar ese formato y pasar
`--set models.ppdb.source_path=data/ppdb/ppdb-2.0-s-all.gz`.

La primera ejecución crea `var/binary_mopso_cd/ppdb_index.sqlite` dentro del entorno virtual. Para
compartir un índice entre entornos, ajusta `models.ppdb.index_path` a una ruta escribible. El motor
reutiliza un índice existente. Si cambias la distribución de PPDB, configura un nombre de índice
nuevo para que se construya con el archivo correcto. Las rutas relativas de PPDB se resuelven desde
el repositorio.

Con ambos modelos de Ollama y PPDB preparados, ejecuta el motor desde la raíz del clon.

```bash
python -m binary_mopso_cd --reference-text "Evacuation orders remain in effect for Zone A until further notice."
```

En PowerShell, usa `.\.venv\Scripts\python.exe` en lugar de `python`. El comando usa
[`configs/default.yaml`](configs/default.yaml). Sus valores actuales incluyen 100 individuos, 100
iteraciones y tres semillas consecutivas por referencia. Congela `role`, optimiza `topic` y `action`
e intenta seleccionar hasta cinco soluciones finales. Para repetir los escenarios del capítulo 4,
sigue el
[flujo de lotes y comparaciones](https://github.com/escmHEX/BMOPSO-CD-gen-experiments/tree/dev) y
revisa el presupuesto de cada escenario.

## Configuración y resultados

La CLI se ejecuta desde la raíz porque lee `configs/default.yaml` en el directorio actual. `--config`
superpone un archivo YAML. Cada `--set ruta=valor` posterior sobrescribe una clave existente y
analiza el valor como YAML.

| Clave | Uso |
| --- | --- |
| `experiment.n`, `experiment.iterations`, `experiment.runs`, `experiment.seed` | Fijan el presupuesto y la primera semilla. |
| `experiment.frozen_components` | Lista de componentes que conservan su valor de la población inicial. |
| `initialization.population_input_path`, `initialization.reference_context_input_path` | Reutilizan `data_initial_population.json` y `reference_context.json` para comparar escenarios con el mismo punto de partida. |
| `selection.enabled`, `selection.k` | Controlan la selección final y su tamaño máximo. |
| `runtime.outdir_base` | Define el directorio padre de las ejecuciones, `exec/` por defecto. |
| `checkpoint.enabled`, `checkpoint.interval`, `runtime.resume_from` | Guardan el estado de optimización y permiten reanudar con `generation_*.json`. Usa la misma referencia y conserva la configuración correspondiente. |

Cada ejecución tiene su propio directorio de salida.

| Archivo | Contenido |
| --- | --- |
| `reference.txt`, `config_effective.yaml` | Texto de entrada y parámetros resueltos, incluida la semilla de la ejecución. |
| `reference_context.json`, `data_initial_population.json` | Anclas semánticas y población inicial con sus componentes, prompts, textos y objetivos. `data_inicial_evaluada.json` conserva el nombre equivalente del formato experimental. |
| `population_evaluated.json`, `pareto_front.json` | Población final y soluciones no dominadas del archivo externo. |
| `pareto_ranked.json`, `final_selection_hybrid.json` | Orden según TOPSIS tras el filtro de fidelidad y selección diversificada mediante MMR, si está habilitada. |
| `evolucion_metricas.csv`, `archive_history.jsonl` | Evolución por generación y cambios del archivo externo. |
| `monitor_metrics.csv` | Métricas observacionales, como inercia de K-means y entropía de entidades, con el monitor habilitado. |
| `runtime.log`, `runtime.txt`, `llm_calls.jsonl`, `cost_metrics.json` | Progreso, tiempo y llamadas a Ollama con sus recuentos de tokens cuando están disponibles. |

### Si una ejecución se interrumpe

| Mensaje o síntoma | Comprobación |
| --- | --- |
| `Configuration file not found: configs/default.yaml` | Abre la terminal en la raíz del clon. |
| Fallo de conexión a Ollama o `model ... not found` | Ejecuta `ollama list`, inicia el servicio si hace falta y descarga la etiqueta exacta solicitada. |
| Error `Gemma4Assistant requires ctx_other` en Windows | Actualiza a Ollama 0.40.21 y vuelve a iniciar el servicio. |
| spaCy no encuentra `en_core_web_sm` o NLTK no encuentra WordNet | Ejecuta las descargas del paso 1 con el mismo Python que ejecuta el motor. |
| No se encuentra PPDB o el índice SQLite | Revisa `models.ppdb.source_path` y `models.ppdb.index_path`. Para una prueba corta, usa el paso 3 con la muestra incluida. |
| El generador no obtiene suficientes textos válidos | Revisa `runtime.log` y `llm_calls.jsonl`. El motor valida los componentes y textos antes de formar la población inicial. Las respuestas del LLM pueden variar entre ejecuciones. |

## Pruebas del repositorio

Instala `.[models,dev]` en el mismo entorno virtual y ejecuta `python -m pytest` desde la raíz. Parte
de la suite usa Ollama con `llama3.1:8b`, el modelo SBERT, spaCy y la muestra local de PPDB. En
PowerShell usa `.\.venv\Scripts\python.exe -m pytest`.

Las [notas del entorno experimental](seccion_4_1_2_software_librerias.md) registran las versiones de
la memoria. Los modelos, la base de paráfrasis y las salidas se conservan localmente fuera de Git.

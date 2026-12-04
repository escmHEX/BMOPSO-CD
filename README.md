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
ejecutar tus propias corridas y leer sus resultados, consulta la [guía de uso del motor](USO.md).
Las [notas de implementación](IMPLEMENTATION_NOTES.md) relacionan el código con el capítulo 3.

## Requisitos

- **Python 3.13 de 64 bits** en Windows 11 o Ubuntu 24.04 LTS. También puedes usar Ubuntu bajo WSL 2.
- **Git** para clonar el repositorio y `curl` en Ubuntu para las descargas por terminal.
- **Ollama.** En Windows usa [Ollama 0.40.21](https://github.com/ollama/ollama/releases/tag/v0.40.21).
  En Ubuntu usa el [instalador para Linux](https://docs.ollama.com/linux#install).
  Para la [instalación manual](https://docs.ollama.com/linux#manual-install), instala `zstd` y usa
  `sudo tar --zstd -xf - -C /usr` para extraer el paquete que entrega `curl`.
  El servicio escucha por defecto en `http://127.0.0.1:11434`. Una GPU compatible con Ollama
  reduce los tiempos de generación.
- **Acceso a Internet durante la preparación.** `.[models]` instala Sentence Transformers,
  Transformers, PyTorch, spaCy, NLTK y pymoo, además de las dependencias base de
  [`pyproject.toml`](pyproject.toml). El pipeline inglés de spaCy y los corpus de NLTK se instalan
  por separado. SBERT y DistilBERT descargan sus pesos públicos desde Hugging Face al cargar por
  primera vez y luego reutilizan la caché.

## 1. Clonar e instalar dependencias de Python

En Windows, abre PowerShell en una carpeta con ruta física corta, como `C:\src`, antes de clonar.
Python y sus instaladores pueden resolver la ruta original de una unidad creada con `subst`.

```text
git clone --branch dev https://github.com/escmHEX/BMOPSO-CD.git
cd BMOPSO-CD
```

En Ubuntu, ejecuta estos comandos en Bash desde la raíz del repositorio.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[models]'
python -m spacy download en_core_web_sm
python -m nltk.downloader wordnet omw-1.4
```

En Windows, ejecuta estos comandos en PowerShell desde la raíz del repositorio.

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

En Windows, instala Ollama y ábrelo desde Inicio. Si usas el ZIP `ollama-windows-amd64.zip` de la
misma versión, extrae su contenido en una carpeta, añádela al `PATH` de la sesión y ejecuta
`ollama serve` en otra terminal que tenga la misma ruta. En Ubuntu, inicia el servicio con
`sudo systemctl start ollama` o ejecuta `ollama serve` en otra terminal si lo instalaste como binario.
Comprueba la conexión y descarga Llama.

```text
ollama --version
ollama list
ollama pull llama3.1:8b
```

La prueba breve usa `llama3.1:8b` (unos 4.9 GB). Ollama puede tardar en cargarlo la primera vez.

Si en Windows el servicio se queda en `discovering available GPUs`, cierra Ollama y prueba a
iniciarlo en PowerShell con Vulkan desactivado para esa sesión.

```powershell
$env:OLLAMA_VULKAN = '0'
ollama serve
```

Si Ollama escucha en otra dirección, ajusta `ollama.host` en la
[configuración de la corrida](USO.md#ajustar-una-corrida).

## 3. Verificar con una ejecución breve

Desde la raíz del repositorio, ejecuta el ejemplo para tu sistema.

**Ubuntu.** Activa el entorno virtual en Bash.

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

**Windows.** Ejecuta el comando en PowerShell.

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

El comando ejecuta una iteración con dos individuos y usa la muestra de PPDB de `configs/test.yaml`.
Al terminar, abre la carpeta que indica la consola bajo `exec_test/`. Busca la población evaluada
(`population_evaluated.json`) y el frente de Pareto (`pareto_front.json`). La
[guía de uso](USO.md#leer-los-resultados) describe los archivos restantes.

## 4. Preparar PPDB y ejecutar con la configuración predeterminada

Descarga `gemma4:e4b` con `ollama pull gemma4:e4b`. La configuración predeterminada usa este
modelo para seleccionar las frases centrales de la referencia. Reserva unos 6.6 GB en Windows.

PPDB 2.0 es una base de paráfrasis en inglés. La memoria usa la distribución **S-all**. Obtén
`ppdb-2.0-s-all` desde la
[copia de S-all en Kaggle](https://www.kaggle.com/datasets/cudawarrior/ppdb-2-0-s-all) y deja el
archivo extraído en `data/ppdb/ppdb-2.0-s-all`. La publicación de referencia es
[Pavlick et al., PPDB 2.0](https://aclanthology.org/P15-2070/).

La descarga directa de Kaggle puede devolver `HTTP 404` en WSL. Para descargar y extraer el ZIP,
ejecuta estos comandos en Bash desde la raíz del clon con el entorno virtual activo.

```bash
mkdir -p data/ppdb
curl --http1.1 -4 -fsSL --retry 3 --output "$HOME/ppdb.zip" \
  https://www.kaggle.com/api/v1/datasets/download/cudawarrior/ppdb-2-0-s-all
python -m zipfile -e "$HOME/ppdb.zip" data/ppdb
```

En Windows, puedes descargar el mismo ZIP público y extraerlo sin token. Ejecuta estos comandos
en PowerShell desde la raíz del repositorio.

```powershell
$ppdbZip = Join-Path $env:TEMP 'ppdb.zip'
curl.exe --http1.1 -4 -fsSL --retry 3 --output $ppdbZip `
  https://www.kaggle.com/api/v1/datasets/download/cudawarrior/ppdb-2-0-s-all
if ($LASTEXITCODE -ne 0) { throw 'No se pudo descargar PPDB.' }
New-Item -ItemType Directory -Force -Path .\data\ppdb | Out-Null
tar.exe -xf $ppdbZip -C .\data\ppdb
```

Como alternativa, descarga PPDB con la CLI de Kaggle. Si ya generaste un token en
[los ajustes de tu cuenta Kaggle](https://www.kaggle.com/settings/api), guárdalo en
`~/.kaggle/access_token` en Ubuntu o `%USERPROFILE%\.kaggle\access_token` en Windows
y omite el paso `auth login`.

Desde la raíz del repositorio, instala la CLI y descarga el archivo.

**Ubuntu.** Usa Bash con el entorno virtual activo.

```bash
python -m pip install kaggle
kaggle auth login
kaggle datasets download -d cudawarrior/ppdb-2-0-s-all -p data/ppdb --unzip
```

**Windows.** Ejecuta estos comandos en PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install kaggle
.\.venv\Scripts\kaggle.exe auth login
.\.venv\Scripts\kaggle.exe datasets download -d cudawarrior/ppdb-2-0-s-all -p data/ppdb --unzip
```

Reserva espacio para el ZIP (unos 585 MB), el archivo extraído (unos 4 GB) y el índice (unos 333 MB).
Si tienes `ppdb-2.0-s-all.gz`, indica su ruta con
`--set models.ppdb.source_path=data/ppdb/ppdb-2.0-s-all.gz`.

La primera ejecución crea `var/binary_mopso_cd/ppdb_index.sqlite` dentro del entorno virtual. Para
compartir un índice entre entornos, ajusta `models.ppdb.index_path` a una ruta escribible. El motor
reutiliza un índice existente. Si cambias la distribución de PPDB, configura un nombre de índice
nuevo para que se construya con el archivo correcto. Las rutas relativas de PPDB se resuelven desde
el repositorio.

Con ambos modelos de Ollama y PPDB preparados, ejecuta el motor desde la raíz del repositorio.

```bash
python -m binary_mopso_cd --reference-text "Evacuation orders remain in effect for Zone A until further notice."
```

En Windows, ejecuta el comando en PowerShell con `.\.venv\Scripts\python.exe` en lugar de `python`.
La configuración predeterminada ejecuta tres repeticiones con 100 individuos y 100 iteraciones
cada una. Para una corrida más corta, sigue el
[ejemplo de la guía de uso](USO.md#ejecutar-con-una-referencia).

## Uso del motor

La [guía de uso](USO.md) explica cómo ejecutar con otro texto de referencia, ajustar el presupuesto,
encontrar los resultados y reanudar desde un checkpoint.

## Si una ejecución se interrumpe

| Mensaje o síntoma | Comprobación |
| --- | --- |
| `Configuration file not found: configs/default.yaml` | Abre la terminal en la raíz del clon. |
| Fallo de conexión a Ollama o `model ... not found` | Ejecuta `ollama list`, inicia el servicio si hace falta y descarga la etiqueta exacta solicitada. |
| Error `Gemma4Assistant requires ctx_other` en Windows | Actualiza a Ollama 0.40.21 y vuelve a iniciar el servicio. |
| spaCy no encuentra `en_core_web_sm` o NLTK no encuentra WordNet | Ejecuta las descargas del paso 1 con el mismo Python que ejecuta el motor. |
| No se encuentra PPDB o el índice SQLite | Revisa `models.ppdb.source_path` y `models.ppdb.index_path`. Para una prueba corta, usa el paso 3 con la muestra incluida. |
| El generador no obtiene suficientes textos válidos | Revisa `runtime.log` y `llm_calls.jsonl`. El motor valida los componentes y textos antes de formar la población inicial. Las respuestas del LLM pueden variar entre ejecuciones. |

## Pruebas del repositorio

Instala `.[models,dev]` en el mismo entorno virtual. Desde la raíz del repositorio, ejecuta
`python -m pytest` en Bash o `.\.venv\Scripts\python.exe -m pytest` en PowerShell. La suite usa
Ollama con `llama3.1:8b`, SBERT, spaCy y la muestra local de PPDB.

Las [notas del entorno experimental](seccion_4_1_2_software_librerias.md) registran las versiones de
la memoria. Los modelos, la base de paráfrasis y las salidas se conservan localmente fuera de Git.

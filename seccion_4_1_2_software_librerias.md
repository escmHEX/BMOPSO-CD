# 4.1.2. Software y Librerías

Estas son las versiones del entorno experimental descrito en la sección
4.1.2 de la memoria. Para preparar una instalación nueva y verificarla,
sigue los pasos del [README](README.md#requisitos).

Sistema operativo: Ubuntu 24.04 LTS (64 bits).

Lenguaje de Programación: Python 3.13.13.

Servicio de modelos: Ollama 0.30.10.

Modelos de lenguaje: Llama 3.1 8B (`llama3.1:8b`) y Gemma 4B
(`gemma4:e4b`). La configuración admite otros modelos por tarea.

Librerías Principales:

- Generación y orquestación: cliente Python `ollama` 0.6.2 para la
  comunicación con el servicio y `asyncio` para la ejecución concurrente.
- Configuración y Ejecución: PyYAML 6.0.3 para la gestión de configuraciones,
  junto con librerías estándar de Python para serialización, línea de comandos,
  manejo de rutas y persistencia de resultados.
- Representación Semántica y Cálculo Numérico: Sentence-Transformers 5.5.1
  con all-MiniLM-L6-v2 para embeddings semánticos, y NumPy 2.4.6 para
  operaciones vectoriales y cálculo de métricas internas.
- Procesamiento de Lenguaje Natural: Transformers 5.9.0 y Torch 2.12.0 para
  modelos auxiliares basados en Transformers. spaCy 3.8.14 con
  `en_core_web_sm` 3.8.0 aporta análisis lingüístico y NLTK 3.9.4
  proporciona acceso a WordNet.
- Recursos Léxicos y Almacenamiento Local: PPDB 2.0 S-all como recurso de
  paráfrasis, indexado mediante SQLite para búsquedas locales eficientes.
  El [README](README.md#4-preparar-ppdb-y-ejecutar-con-la-configuración-predeterminada)
  indica cómo descargar el fichero y preparar el índice.
- Métricas y Resultados: Pandas 3.0.3 para la exportación de resultados
  tabulares y scikit-learn 1.8.0 para métricas auxiliares basadas en clustering.

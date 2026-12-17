# Agente Inteligente de Predicción y Análisis de Demanda Eléctrica Peninsular

Sistema agéntico local (Ollama) que combina **aprendizaje automático**, **RAG** y un **agente con herramientas** para analizar la demanda eléctrica de la España peninsular (`2021–2024`): predicción horaria, detección de picos críticos y consulta de normativa sobre periodos tarifarios.

Trabajo de fin de curso. Cuenta para *Modelos de Inteligencia Artificial* (LLM, agente, RAG) y *Sistemas de Aprendizaje Automático* (ML clásico y su medición).

## Qué hace

| Componente | Qué resuelve | Dónde está |
|---|---|---|
| **Regresión** | Predice la demanda horaria del día siguiente (h24) con lineal, polinómica, árbol, MLP y dos ensembles, frente a baselines | `src/ml/regresion.py`, `src/ml/baselines.py` |
| **Clasificación** | Hora pico crítica (binaria, desbalanceada, umbral elegido en validación) y nivel de demanda (multiclase) | `src/ml/clasificacion.py` |
| **RAG** | Peajes, periodos, récords, SRAD y definiciones del sistema; Qdrant + nomic-embed-text, chunking fijo 1000/100 (elegido midiendo 6 configuraciones) | `src/rag/`, `data/corpus/` |
| **Agente** | Bucle ReAct con 4 herramientas, few-shot y un validador en código (formato, cifras y afirmaciones sin respaldo) | `src/agent/` |
| **Evaluación** | Batería del agente (37 casos, 7 bloques), conjunto ciego (10 preguntas nuevas), batería del RAG (27), prompting, temperature/seed y 24 tests | `eval/`, `tests/` |

El ML forma parte del flujo del agente: el agente invoca los modelos entrenados como herramientas, no como un paso aparte.

## Documentación entregable

| Documento | Ubicación |
|---|---|
| Informe del proyecto (PDF) | `docs/Alcantarilla_Peran_Jaime_FinEvalIA.pdf` (fuente en `docs/INFORME_PROYECTO.md`) |
| Documento de decisiones | `docs/DECISIONES.md` (y `docs/DECISIONES.pdf`) |
| Documento de medición | `docs/MEDICION.md` (y `docs/MEDICION.pdf`) |
| Capturas de los escenarios y de los experimentos | `docs/capturas/` (guía en `docs/capturas/LEEME.md`) |
| Presentación con las diapositivas | `presentacion_proyecto.pdf` |

## Requisitos

- Python 3.10 o superior
- [Ollama](https://ollama.com) instalado y en ejecución
- Token personal de ESIOS (Red Eléctrica de España)
- Conexión a internet solo para la descarga inicial de datos y de los modelos

## Montaje con Docker (todo el sistema en contenedores)

El sistema completo se levanta con `docker compose`. Son tres servicios:

| Servicio | Imagen | Qué hace |
|---|---|---|
| `ollama` | `ollama/ollama` | LLM `gemma3:4b` y embeddings `nomic-embed-text` (sin puertos publicados: no choca con un Ollama local) |
| `qdrant` | `qdrant/qdrant` | Base vectorial del RAG, con panel en http://localhost:6333/dashboard |
| `agente` | `Dockerfile` (Python 3.13) | El agente, el ML y los scripts de evaluación; versiones fijadas en `requirements-docker.txt` |

Requisito: Docker Desktop abierto. Desde la raíz del repositorio:

```bash
docker compose up -d ollama qdrant                          # 1. arranca Ollama y Qdrant
docker compose run --rm ollama-modelos                      # 2. descarga gemma3:4b y nomic-embed-text (solo la primera vez)
docker compose run --rm agente python -m src.rag.indexar    # 3. indexa el corpus en Qdrant (solo la primera vez)
docker compose run --rm agente                              # 4. agente interactivo ("salir" para terminar)
```

Otros comandos dentro del contenedor:

```bash
docker compose run --rm agente pytest tests/                       # 24 tests
docker compose run --rm agente python -m eval.run_bateria --ids CLF_01 RAG_01 --sufijo docker
docker compose run --rm agente python -m src.ml.clasificacion      # reentrenar (p. ej. tras cambiar PERCENTIL_PICO)
docker compose down                                                # parar (los modelos y el índice se conservan en volúmenes)
```

**Cambios en vivo con Docker:** la carpeta del proyecto está montada en el contenedor (`/app`), así que basta con
editar `src/config.py` en el equipo, salir del agente y volver a lanzarlo con `docker compose run --rm agente`.
Lo que haya que relanzar (reindexar, reentrenar) se lanza igual, con `docker compose run --rm agente python -m …`.

Los modelos de ML entrenados (`models/h24/`) no están en git (se regeneran con `src/ml/`): si se clona el repositorio
desde cero, primero hay que entrenarlos con `docker compose run --rm agente python -m src.ml.regresion` y
`… src.ml.clasificacion`. Sin Docker, el mismo código funciona en local (pasos siguientes): si no existen las
variables `QDRANT_URL` y `OLLAMA_HOST`, usa Qdrant en `qdrant_db/` y Ollama en `localhost:11434`.

## Montaje desde cero

### 1. Clonar e instalar

```bash
git clone https://github.com/Peran25/demanda-electrica-agente.git
cd demanda-electrica-agente
python -m venv .venv
```

Activar el entorno: `source .venv/bin/activate` (Linux/macOS) o `.venv\Scripts\Activate.ps1` (Windows PowerShell). Después:

```bash
pip install -r requirements.txt
```

### 2. Configurar las claves

1. Pide un token de ESIOS escribiendo a `consultasios@ree.es`.
2. Copia la plantilla y rellénala:

```bash
cp .env.example .env        # Windows: Copy-Item .env.example .env
```

```dotenv
ESIOS_TOKEN=tu_token_aqui
```

El archivo `.env` está en `.gitignore`. **No lo subas nunca.**

### 3. Descargar los modelos de Ollama

```bash
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

### 4. Regenerar los datos

Los datos crudos (`data/raw/`) **no están en el repositorio**, porque proceden de la API de Red Eléctrica y se regeneran con el script de descarga. Los datos ya procesados sí están en `data/processed/`, así que puedes saltar al paso 6 si solo quieres probar el agente.

```bash
python -m src.data.descarga --fuente esios --indicador 1293
python -m src.data.descarga --fuente openmeteo
python -m src.data.descarga --fuente festivos
```

El script guarda cada tramo mensual en `data/raw/` y **no repite peticiones** de lo ya descargado, respetando las condiciones de uso de la API de REE. Los metadatos de la descarga (fecha y parámetros) quedan en `data/raw/metadata_descarga.json`.

### 5. Limpieza y variables

```bash
python -m src.data.limpieza
python -m src.data.features
```

Genera `data/processed/demanda_limpia.csv` y `data/processed/dataset_features.csv`.

### 6. Entrenar los modelos

```bash
python -m src.ml.baselines
python -m src.ml.regresion        # 6 regresores; elige por RMSE en validación (2023)
python -m src.ml.clasificacion    # binaria (5 modelos) + multiclase (4 modelos)
# Opcional: los mismos con --horizonte h1 para comparar con la predicción a 1 hora
```

Guarda **todos** los modelos en `models/<horizonte>/` (`.joblib`, no versionados), marca el elegido en
`*__ELEGIDO.txt`, deja las métricas en `eval/resultados/*_<horizonte>.json` y las figuras en `docs/figuras/`.

### 7. Indexar el corpus del RAG (una sola vez)

```bash
python -m src.rag.indexar
```

Divide los 6 documentos de `data/corpus/` en ventanas de 1000 caracteres con 100 de solapamiento (22 fragmentos; la estrategia se elige con `CHUNK_STRATEGY`), calcula los embeddings con `nomic-embed-text` (con los prefijos `search_document:`/`search_query:`) y los guarda en una base Qdrant local (`qdrant_db/`, no versionada). Hay que reindexar solo si cambian el corpus, `CHUNK_STRATEGY`, `CHUNK_SIZE` o `CHUNK_OVERLAP`.

### 8. Lanzar el agente

```bash
python -m src.agent.agente
```

### 9. Reproducir la evaluación

```bash
python -m eval.run_rag                       # recuperación del RAG: 6 configuraciones de chunking + ablación
python -m eval.run_bateria                   # batería del agente: acierto por bloque y causa de cada fallo
python -m eval.run_bateria --bateria eval/baterias/bateria_nuevas.json --sufijo ciego  # conjunto ciego
python -m eval.run_prompting                 # base / base + CoT / few-shot sobre las 37 preguntas
python -m eval.run_experimento_params --n 5  # temperature y seed con 5 repeticiones
pytest tests/                                # 24 tests (no necesitan Ollama)
python docs/informe/generar_pdf.py --todos   # regenera los PDF del informe, DECISIONES y MEDICION (Chrome o Edge)
bash docs/informe/generar_pdf.sh             # alternativa con pandoc + wkhtmltopdf
```

Cada script deja un `.json` y un `.md` con tablas en `eval/resultados/`. Todas las semillas y parámetros se definen en `src/config.py`.

### Cambios en vivo (defensa)

`src/config.py` tiene al principio una tabla con cada parámetro y lo que hay que relanzar al cambiarlo. Ejemplos:

| Te piden… | Cambia | Relanza |
|---|---|---|
| Usar otro modelo de ML en el agente | `MODELO_REGRESION = "HistGradientBoosting"` (o `"Lineal"`, `"MLP"`…) | nada |
| Predecir a 1 hora | `HORIZONTE = "h1"` | nada si ya entrenaste h1 |
| Pico = percentil 90 | `PERCENTIL_PICO = 0.90` | `python -m src.ml.clasificacion` |
| Fragmentos más pequeños | `CHUNK_SIZE = 300` | `python -m src.rag.indexar` |
| Volver al chunking por secciones | `CHUNK_STRATEGY = "secciones"`, `CHUNK_SIZE = 600`, `CHUNK_OVERLAP = 80` | `python -m src.rag.indexar` |
| Quitar el few-shot | `PROMPT_VARIANTE = "base"` | nada |
| Más creatividad | `TEMPERATURE = 0.8` | nada |
| Añadir un documento al RAG | dejar un `.md` en `data/corpus/` | `python -m src.rag.indexar` |

## Estructura del repositorio

```text
demanda-electrica-agente/
├── data/
│   ├── corpus/                  # Documentación normativa del RAG + LICENCIAS.md
│   ├── processed/               # Datasets limpios y matriz de variables (2021-2024)
│   └── raw/                     # Descargas brutas (se regeneran; no versionado)
├── docs/
│   ├── DECISIONES.md            # Justificación técnica de cada decisión
│   ├── MEDICION.md              # Datos, métricas, escenarios y experimentos
│   ├── INFORME_PROYECTO.md      # Informe (fuente del PDF)
│   ├── Alcantarilla_Peran_Jaime_FinEvalIA.pdf
│   ├── informe/                 # Estilo y script que genera el PDF
│   ├── figuras/                 # Gráficas generadas por src/ml/
│   └── capturas/                # Capturas de los escenarios evaluados
├── eval/
│   ├── baterias/                # bateria_preguntas.json (agente) y bateria_rag.json
│   ├── resultados/              # Métricas ML (h1/h24), informes .md de cada script, version_anterior/
│   ├── metricas_ml.py           # MSE, RMSE, MAE, MAPE, R², matriz de confusión, P/R/F1 (binaria y multiclase)
│   ├── run_bateria.py           # Batería del agente con causa de cada fallo
│   ├── run_rag.py               # Recuperación del RAG (hit@k, MRR) por configuración
│   ├── run_prompting.py         # base / CoT / few-shot
│   └── run_experimento_params.py # temperature y seed con repeticiones
├── models/                      # Modelos entrenados (.joblib; se regeneran)
├── src/
│   ├── agent/                   # Bucle ReAct, prompts, validador JSON y 4 herramientas
│   ├── data/                    # Descarga, limpieza/alineación temporal y variables
│   ├── ml/                      # Protocolo común, baselines, regresión, clasificación y figuras
│   ├── rag/                     # Chunking, indexación y búsqueda en Qdrant
│   └── config.py                # Rutas, semillas, hiperparámetros y configuración de Ollama
├── tests/
│   └── test_pipeline_y_agente.py
├── .env.example                 # Plantilla de claves (sin valores)
└── requirements.txt
```

## Datos y fuentes

| Fuente | Uso | Acceso |
|---|---|---|
| ESIOS (Red Eléctrica de España), indicador 1293 | Demanda real (variable objetivo) | API con token personal |
| Open-Meteo | Temperatura horaria de Madrid, Barcelona, Valencia y Sevilla | Sin clave |
| Nager.Date | Festivos nacionales | Sin clave |
| CNMC y Red Eléctrica (`data/corpus/`) | Corpus del RAG | Ver `data/corpus/LICENCIAS.md` |

Datos de Red Eléctrica de España (ESIOS), usados con atribución a la fuente. El año 2020 se excluye por el patrón anómalo de consumo durante la pandemia.

## Limitaciones conocidas

- **Temperatura real frente a previsión.** El entrenamiento usa temperatura observada del propio día. En un uso real solo existiría la previsión, así que el error en producción sería algo mayor que el medido.
- **Validación cronológica.** La división entre entrenamiento y prueba respeta el orden temporal, nunca se mezcla al azar.
- **Errores más altos esperados** en festivos, puentes, cambios de hora y olas de calor o frío extremas.

Los resultados, los fallos documentados y su causa están en `docs/MEDICION.md`.


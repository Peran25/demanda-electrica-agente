"""Configuración central: todo lo que se pueda cambiar en vivo está aquí.

Cambios típicos en la defensa y qué hay que relanzar después:

| Cambio                                   | Variable                    | Relanzar                                   |
|------------------------------------------|-----------------------------|--------------------------------------------|
| Modelo LLM / temperature / seed          | LLM_MODEL, TEMPERATURE, ... | nada (se lee en cada consulta)             |
| Con o sin few-shot en el system prompt   | PROMPT_VARIANTE             | nada                                       |
| Estrategia / tamaño / solapamiento       | CHUNK_STRATEGY, CHUNK_SIZE, CHUNK_OVERLAP | python -m src.rag.indexar                  |
| Nº de fragmentos recuperados             | TOP_K                       | nada                                       |
| Horizonte de predicción (h1 / h24)       | HORIZONTE                   | python -m src.ml.regresion / clasificacion |
| Modelo de ML que usa el agente           | MODELO_*                    | nada (si ya se entrenaron todos)           |
| Definición de "hora pico crítica"        | PERCENTIL_PICO              | python -m src.ml.clasificacion             |
"""
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

# Rutas
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
CORPUS_DIR = ROOT / "data" / "corpus"
MODELS_DIR = ROOT / "models"
QDRANT_PATH = ROOT / "qdrant_db"
FIGURAS_DIR = ROOT / "docs" / "figuras"
RESULTADOS_DIR = ROOT / "eval" / "resultados"

# Claves (se leen de .env)
ESIOS_TOKEN = os.getenv("ESIOS_TOKEN")

# Servicios. En Docker los fija docker-compose.yml; sin ellos se usa todo en local:
#   QDRANT_URL  (p. ej. http://qdrant:6333) -> servidor Qdrant; vacío -> base local en qdrant_db/
#   OLLAMA_HOST (p. ej. http://ollama:11434) lo lee directamente la librería ollama; vacío -> localhost:11434
QDRANT_URL = os.getenv("QDRANT_URL") or None

# Reproducibilidad (semilla de todo lo que es ML clásico)
SEED = 42

# Datos (se excluye 2020 por la pandemia)
FECHA_INICIO = "2021-01-01"
FECHA_FIN = "2024-12-31"
CIUDADES = {  # lat, lon (Open-Meteo)
    "Madrid": (40.42, -3.70),
    "Barcelona": (41.39, 2.17),
    "Valencia": (39.47, -0.38),
    "Sevilla": (37.39, -5.99),
}

# --------------------------------------------------------------------------
# ML
# --------------------------------------------------------------------------
# Partición cronológica: ajuste 2021-2022, validación 2023 (elegir modelo),
# test 2024 (solo se mira una vez, para el informe).
ANIO_VALIDACION = 2023
ANIO_TEST = 2024

# Horizonte de predicción:
#   "h24" -> previsión del día siguiente: solo se usa información de hace >= 24 h
#   "h1"  -> previsión a 1 hora: se permite la demanda de la hora anterior
HORIZONTE = "h24"
FEATURES_SOLO_H1 = ["demanda_lag_1h", "demanda_media_24h", "demanda_std_24h", "demanda_media_168h"]
FEATURES_SOLO_H24 = ["demanda_media_24h_d1", "demanda_std_24h_d1", "demanda_media_168h_d1"]

PERCENTIL_PICO = 0.95  # define "hora pico crítica" (calculado SOLO con train)

# Multiclase "nivel de demanda": cortes por percentiles de train
CORTES_NIVEL = (0.25, 0.75, 0.95)
NOMBRES_NIVEL = ("bajo", "medio", "alto", "critico")

# Modelo que usa el agente en cada herramienta: "auto" = el mejor en validación
# o un nombre concreto (p. ej. "Lineal", "Arbol", "MLP", "LogisticRegression").
MODELO_REGRESION = "auto"
MODELO_CLASIFICACION = "auto"
MODELO_MULTICLASE = "auto"

# --------------------------------------------------------------------------
# RAG
# --------------------------------------------------------------------------
EMBEDDING_MODEL = "nomic-embed-text"
COLECCION = "normativa_electrica"
# Estrategia elegida por medición (eval/run_rag.py, ver DECISIONES §7):
# fijo 1000/100 -> hit@1 0,792 y MRR 0,826 frente a 0,583 y 0,694 de secciones 600/80.
CHUNK_STRATEGY = "fijo"  # "fijo" o "secciones"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
TOP_K = 3
# nomic-embed-text está entrenado con prefijos de tarea; mejoran la recuperación
PREFIJO_DOCUMENTO = "search_document: "
PREFIJO_CONSULTA = "search_query: "

# --------------------------------------------------------------------------
# LLM (Ollama)
# --------------------------------------------------------------------------
LLM_MODEL = "gemma3:4b"
TEMPERATURE = 0.0
# Ventana de contexto: con 4.096 (valor por defecto de Ollama) una pregunta compuesta con 3 fragmentos
# del RAG llega a ~3.200 tokens y se arriesga a que Ollama recorte el contexto sin avisar.
LLM_NUM_CTX = 8192
LLM_SEED = 42
PROMPT_VARIANTE = "few_shot"  # "few_shot" | "base"
MAX_PASOS_AGENTE = 6

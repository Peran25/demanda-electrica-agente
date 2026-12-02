"""Consulta semántica sobre la colección Qdrant local.

Uso (desde la raíz del proyecto):
    python -m src.rag.buscar "periodos horarios punta llano valle"
"""
import sys

import ollama
from qdrant_client import QdrantClient

from src.config import COLECCION, EMBEDDING_MODEL, PREFIJO_CONSULTA, QDRANT_PATH, TOP_K


def buscar_en(cliente: QdrantClient, consulta: str, top_k: int = TOP_K, coleccion: str = COLECCION) -> list[dict]:
    vector = ollama.embed(model=EMBEDDING_MODEL, input=PREFIJO_CONSULTA + consulta)["embeddings"][0]
    puntos = cliente.query_points(collection_name=coleccion, query=vector, limit=top_k).points
    return [
        {
            "score": round(float(p.score), 4),
            "fuente": (p.payload or {}).get("fuente", "desconocida"),
            "chunk_idx": (p.payload or {}).get("chunk_idx", -1),
            "texto": (p.payload or {}).get("texto", ""),
        }
        for p in puntos
    ]


def buscar_normativa(consulta: str, top_k: int = TOP_K) -> list[dict]:
    """Devuelve los top_k fragmentos más relevantes de la base vectorial persistente."""
    if not QDRANT_PATH.exists():
        raise FileNotFoundError(f"No existe la base Qdrant en {QDRANT_PATH}. Ejecuta: python -m src.rag.indexar")
    cliente = QdrantClient(path=str(QDRANT_PATH))
    try:
        return buscar_en(cliente, consulta, top_k)
    finally:
        cliente.close()


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "periodos horarios tarifa eléctrica"
    for hit in buscar_normativa(query):
        print(f"[{hit['score']}] {hit['fuente']} (chunk {hit['chunk_idx']}):\n{hit['texto']}\n---")

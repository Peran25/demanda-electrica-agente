"""Conexión a Qdrant: servidor (Docker) si hay QDRANT_URL, o base local en qdrant_db/ si no la hay."""
from qdrant_client import QdrantClient

from src.config import QDRANT_PATH, QDRANT_URL


def abrir_qdrant(crear: bool = False) -> QdrantClient:
    """Abre Qdrant. En modo local, crear=True crea la carpeta; si no existe y crear=False, da un error claro."""
    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL)
    if not QDRANT_PATH.exists():
        if not crear:
            raise FileNotFoundError(f"No existe la base Qdrant en {QDRANT_PATH}. Ejecuta: python -m src.rag.indexar")
        QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(QDRANT_PATH))


def donde() -> str:
    return QDRANT_URL or str(QDRANT_PATH)

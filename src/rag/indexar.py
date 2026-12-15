"""Indexación vectorial de data/corpus/ en Qdrant local usando embeddings de Ollama.

Uso (desde la raíz del proyecto):
    python -m src.rag.indexar
"""
import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNK_STRATEGY, COLECCION, EMBEDDING_MODEL, PREFIJO_DOCUMENTO, QDRANT_PATH
from src.rag.chunking import cargar_y_trocear_corpus, estadisticas


def embeber(textos: list[str], prefijo: str = "", modelo: str = EMBEDDING_MODEL) -> list[list[float]]:
    """Embeddings locales con Ollama (en lotes)."""
    vectores = []
    for i in range(0, len(textos), 16):
        lote = [prefijo + t for t in textos[i:i + 16]]
        vectores.extend(ollama.embed(model=modelo, input=lote)["embeddings"])
    return vectores


def construir_indice(cliente: QdrantClient, chunks: list[dict], coleccion: str = COLECCION) -> int:
    vectores = embeber([c["texto"] for c in chunks], PREFIJO_DOCUMENTO)
    if cliente.collection_exists(coleccion):
        cliente.delete_collection(coleccion)  # recrear evita duplicados al reindexar
    cliente.create_collection(
        collection_name=coleccion,
        vectors_config=VectorParams(size=len(vectores[0]), distance=Distance.COSINE),
    )
    cliente.upsert(
        collection_name=coleccion,
        points=[
            PointStruct(id=c["id_global"], vector=v,
                        payload={"fuente": c["fuente"], "chunk_idx": c["chunk_idx"], "texto": c["texto"]})
            for c, v in zip(chunks, vectores)
        ],
    )
    return len(vectores[0])


def indexar_corpus() -> int:
    chunks = cargar_y_trocear_corpus()
    if not chunks:
        raise SystemExit("No hay archivos .md o .txt en data/corpus/ (LICENCIAS.md se excluye).")
    print(f"Chunking: {estadisticas(chunks)} (estrategia={CHUNK_STRATEGY}, size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    print(f"Generando embeddings ({EMBEDDING_MODEL}) para {len(chunks)} fragmentos...")
    QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    cliente = QdrantClient(path=str(QDRANT_PATH))
    try:
        dim = construir_indice(cliente, chunks)
    finally:
        cliente.close()
    print(f"Indexados {len(chunks)} chunks (dim={dim}) en '{COLECCION}' ({QDRANT_PATH}).")
    return len(chunks)


if __name__ == "__main__":
    indexar_corpus()

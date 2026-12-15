"""Carga y troceado (chunking) de los documentos de data/corpus/.

Dos estrategias, para poder compararlas (eval/run_rag.py):

- "secciones": corta por encabezados markdown (#, ##) y solo subdivide
  una sección si supera CHUNK_SIZE, por párrafos y con solapamiento. Cada fragmento
  lleva delante "Documento > Sección" para que no pierda el contexto al recuperarse.
- "fijo": ventana de CHUNK_SIZE caracteres con CHUNK_OVERLAP de solapamiento,
  intentando cortar en párrafo o punto. Es la estrategia base de clase.

La que se usa la fija config.CHUNK_STRATEGY (hoy "fijo", 1000/100, elegida por hit@1 y MRR).

Uso (desde la raíz del proyecto):
    python -m src.rag.chunking                    # estadísticas con la config actual
    python -m src.rag.chunking --comparar         # tabla de estrategias y tamaños
"""
import argparse
import re
from pathlib import Path

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNK_STRATEGY, CORPUS_DIR

ARCHIVOS_EXCLUIDOS = {"LICENCIAS.md", ".gitkeep"}
EXTENSIONES_VALIDAS = {".md", ".txt"}
ESTRATEGIA_POR_DEFECTO = CHUNK_STRATEGY


def _limpiar_texto(texto: str) -> str:
    texto = texto.replace("\r\n", "\n")
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def trocear_texto(texto: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Ventana de ~chunk_size caracteres con solapamiento, cortando en párrafo o punto si puede."""
    texto = _limpiar_texto(texto)
    if not texto:
        return []
    if len(texto) <= chunk_size:
        return [texto]

    chunks, inicio, n = [], 0, len(texto)
    while inicio < n:
        fin = min(inicio + chunk_size, n)
        if fin < n:
            corte_parrafo = texto.rfind("\n\n", inicio + chunk_size // 2, fin)
            corte_punto = texto.rfind(". ", inicio + chunk_size // 2, fin)
            if corte_parrafo != -1:
                fin = corte_parrafo + 2
            elif corte_punto != -1:
                fin = corte_punto + 2
        fragmento = texto[inicio:fin].strip()
        if fragmento:
            chunks.append(fragmento)
        if fin >= n:
            break
        inicio = max(fin - overlap, inicio + 1)
    return chunks


def _secciones(texto: str) -> list[tuple[str, str]]:
    """Divide un markdown en (ruta_de_encabezados, cuerpo)."""
    titulo_doc, actual, cuerpo, salida = "", "", [], []
    for linea in _limpiar_texto(texto).split("\n"):
        m = re.match(r"^(#{1,3})\s+(.*)", linea)
        if m:
            if cuerpo and "".join(cuerpo).strip():
                salida.append((actual, "\n".join(cuerpo).strip()))
            cuerpo = []
            nivel, nombre = len(m.group(1)), m.group(2).strip()
            if nivel == 1:
                titulo_doc, actual = nombre, nombre
            else:
                actual = f"{titulo_doc} > {nombre}" if titulo_doc else nombre
        else:
            cuerpo.append(linea)
    if cuerpo and "".join(cuerpo).strip():
        salida.append((actual, "\n".join(cuerpo).strip()))
    return salida


def trocear_por_secciones(texto: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    for ruta, cuerpo in _secciones(texto):
        cabecera = f"[{ruta}]\n" if ruta else ""
        for parte in trocear_texto(cuerpo, chunk_size, overlap):
            chunks.append(cabecera + parte)
    return chunks


def cargar_y_trocear_corpus(
    corpus_dir: Path = CORPUS_DIR,
    estrategia: str = ESTRATEGIA_POR_DEFECTO,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Recorre data/corpus/ y devuelve una lista de chunks con metadatos."""
    trocear = trocear_por_secciones if estrategia == "secciones" else trocear_texto
    documentos = []
    for ruta in sorted(corpus_dir.rglob("*")):
        if not ruta.is_file() or ruta.name in ARCHIVOS_EXCLUIDOS or ruta.suffix.lower() not in EXTENSIONES_VALIDAS:
            continue
        for idx, frag in enumerate(trocear(ruta.read_text(encoding="utf-8"), chunk_size, overlap)):
            documentos.append({
                "id_global": len(documentos),
                "fuente": ruta.relative_to(corpus_dir).as_posix(),
                "chunk_idx": idx,
                "texto": frag,
            })
    return documentos


def estadisticas(chunks: list[dict]) -> dict:
    largos = [len(c["texto"]) for c in chunks]
    return {
        "n_chunks": len(chunks),
        "n_documentos": len({c["fuente"] for c in chunks}),
        "longitud_media": round(sum(largos) / len(largos), 1) if largos else 0,
        "longitud_min": min(largos, default=0),
        "longitud_max": max(largos, default=0),
    }


CONFIGURACIONES_COMPARADAS = [
    ("fijo", 300, 50), ("fijo", 600, 80), ("fijo", 1000, 100),
    ("secciones", 300, 50), ("secciones", 600, 80), ("secciones", 1000, 100),
]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparar", action="store_true")
    args = ap.parse_args()
    if args.comparar:
        print(f"{'estrategia':<10} {'size':>5} {'overlap':>7} {'chunks':>6} {'media':>6} {'max':>5}")
        for est, size, ov in CONFIGURACIONES_COMPARADAS:
            s = estadisticas(cargar_y_trocear_corpus(estrategia=est, chunk_size=size, overlap=ov))
            print(f"{est:<10} {size:>5} {ov:>7} {s['n_chunks']:>6} {s['longitud_media']:>6} {s['longitud_max']:>5}")
    else:
        chunks = cargar_y_trocear_corpus()
        print(estadisticas(chunks))
        if chunks:
            print("\nEjemplo chunk 0:\n", chunks[0]["texto"])

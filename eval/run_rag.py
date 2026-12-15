"""Evaluación de la RECUPERACIÓN del RAG, separada del agente.

Para cada configuración de chunking construye un índice Qdrant en memoria (no toca
qdrant_db/) y lanza la batería eval/baterias/bateria_rag.json. Métricas:

- hit@1 / hit@k: el fragmento esperado (fuente + texto) aparece en la 1.ª / k primeras posiciones.
- MRR: media de 1/posición del primer acierto (1 = siempre primero).
- Score máximo en preguntas fuera de dominio frente a preguntas del dominio
  (sirve para fijar un umbral de "no tengo información").

Uso (desde la raíz del proyecto; requiere Ollama con nomic-embed-text):
    python -m eval.run_rag                 # todas las configuraciones
    python -m eval.run_rag --solo-actual   # solo la de config.py
"""
import argparse
import json
import statistics
import time

from qdrant_client import QdrantClient

import src.config as cfg
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNK_STRATEGY, ROOT, TOP_K
from src.rag.buscar import buscar_en
from src.rag.chunking import CONFIGURACIONES_COMPARADAS, cargar_y_trocear_corpus, estadisticas
from src.rag.indexar import construir_indice

RUTA_BATERIA = ROOT / "eval" / "baterias" / "bateria_rag.json"
RUTA_SALIDA = ROOT / "eval" / "resultados" / "rag_recuperacion.json"
RUTA_MD = ROOT / "eval" / "resultados" / "rag_recuperacion.md"
K = max(TOP_K, 3)


def _posicion_acierto(hits: list[dict], caso: dict) -> int | None:
    for i, h in enumerate(hits, start=1):
        if h["fuente"] == caso["fuente_esperada"] and caso["texto_esperado"].lower() in h["texto"].lower():
            return i
    return None


def evaluar_configuracion(estrategia: str, size: int, overlap: int, casos: list[dict], con_prefijo=True) -> dict:
    prefijos = (cfg.PREFIJO_DOCUMENTO, cfg.PREFIJO_CONSULTA)
    if not con_prefijo:  # ablación: sin los prefijos de tarea de nomic
        cfg.PREFIJO_DOCUMENTO = cfg.PREFIJO_CONSULTA = ""
        import src.rag.buscar as b
        import src.rag.indexar as ix
        ix.PREFIJO_DOCUMENTO = b.PREFIJO_CONSULTA = ""
    try:
        chunks = cargar_y_trocear_corpus(estrategia=estrategia, chunk_size=size, overlap=overlap)
        cliente = QdrantClient(":memory:")
        t0 = time.perf_counter()
        construir_indice(cliente, chunks, "eval")
        detalle = []
        for c in casos:
            hits = buscar_en(cliente, c["consulta"], top_k=K, coleccion="eval")
            pos = _posicion_acierto(hits, c) if c["fuente_esperada"] else None
            detalle.append({
                "id": c["id"], "bloque": c["bloque"], "posicion": pos,
                "score_max": hits[0]["score"] if hits else 0.0,
                "top1_fuente": hits[0]["fuente"] if hits else None,
            })
        seg = round(time.perf_counter() - t0, 1)
    finally:
        if not con_prefijo:
            import src.rag.buscar as b
            import src.rag.indexar as ix
            cfg.PREFIJO_DOCUMENTO, cfg.PREFIJO_CONSULTA = prefijos
            ix.PREFIJO_DOCUMENTO, b.PREFIJO_CONSULTA = prefijos

    dominio = [d for d in detalle if d["bloque"] != "fuera_de_dominio"]
    fuera = [d for d in detalle if d["bloque"] == "fuera_de_dominio"]
    por_bloque = {}
    for bloque in sorted({d["bloque"] for d in dominio}):
        g = [d for d in dominio if d["bloque"] == bloque]
        por_bloque[bloque] = {"n": len(g), "hit@1": round(sum(d["posicion"] == 1 for d in g) / len(g), 3),
                              f"hit@{K}": round(sum(d["posicion"] is not None for d in g) / len(g), 3)}
    return {
        "estrategia": estrategia, "chunk_size": size, "overlap": overlap, "prefijos_nomic": con_prefijo,
        "chunking": estadisticas(chunks),
        "hit@1": round(sum(d["posicion"] == 1 for d in dominio) / len(dominio), 3),
        f"hit@{K}": round(sum(d["posicion"] is not None for d in dominio) / len(dominio), 3),
        "MRR": round(sum(1 / d["posicion"] for d in dominio if d["posicion"]) / len(dominio), 3),
        "score_max_medio_dominio": round(statistics.mean(d["score_max"] for d in dominio), 4),
        "score_max_medio_fuera_dominio": round(statistics.mean(d["score_max"] for d in fuera), 4) if fuera else None,
        "por_bloque": por_bloque,
        "fallos": [d for d in dominio if d["posicion"] != 1],
        "segundos": seg,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-actual", action="store_true")
    args = ap.parse_args()
    casos = json.loads(RUTA_BATERIA.read_text(encoding="utf-8"))

    configs = [(CHUNK_STRATEGY, CHUNK_SIZE, CHUNK_OVERLAP, True)]
    if not args.solo_actual:
        configs = [(e, s, o, True) for e, s, o in CONFIGURACIONES_COMPARADAS]
        configs.append((CHUNK_STRATEGY, CHUNK_SIZE, CHUNK_OVERLAP, False))  # ablación de prefijos

    resultados = []
    for est, size, ov, pref in configs:
        print(f"Evaluando {est} size={size} overlap={ov} prefijos={pref} ...")
        r = evaluar_configuracion(est, size, ov, casos, pref)
        print(f"  hit@1={r['hit@1']} hit@{K}={r[f'hit@{K}']} MRR={r['MRR']} "
              f"score dominio={r['score_max_medio_dominio']} fuera={r['score_max_medio_fuera_dominio']}")
        resultados.append(r)

    RUTA_SALIDA.write_text(json.dumps({"k": K, "n_preguntas": len(casos), "configuraciones": resultados},
                                      indent=2, ensure_ascii=False), encoding="utf-8")
    lineas = [f"# Recuperación del RAG (k={K}, {len(casos)} consultas)\n",
              f"| Estrategia | size | overlap | prefijos | chunks | hit@1 | hit@{K} | MRR | score dominio | score fuera |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in resultados:
        lineas.append(f"| {r['estrategia']} | {r['chunk_size']} | {r['overlap']} | {'sí' if r['prefijos_nomic'] else 'no'} "
                      f"| {r['chunking']['n_chunks']} | {r['hit@1']} | {r[f'hit@{K}']} | {r['MRR']} "
                      f"| {r['score_max_medio_dominio']} | {r['score_max_medio_fuera_dominio']} |")
    actual = next(r for r in resultados if r["estrategia"] == CHUNK_STRATEGY and r["chunk_size"] == CHUNK_SIZE
                  and r["prefijos_nomic"])
    lineas += ["", f"## Fallos de la configuración actual ({CHUNK_STRATEGY}, {CHUNK_SIZE}/{CHUNK_OVERLAP})", "",
               "| id | bloque | posición | fuente top-1 |", "|---|---|---|---|"]
    lineas += [f"| {f['id']} | {f['bloque']} | {f['posicion'] or 'no recuperado'} | {f['top1_fuente']} |"
               for f in actual["fallos"]] or ["| - | - | - | - |"]
    RUTA_MD.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"\nGuardado {RUTA_SALIDA} y {RUTA_MD}")


if __name__ == "__main__":
    main()

"""Batería end-to-end del agente: acierto por bloque y fallos con su causa.

Cada caso de eval/baterias/bateria_preguntas.json puede comprobar:
- herramientas_esperadas: todas deben usarse (lista vacía = no se exige ninguna).
- argumentos_esperados: {herramienta: {arg: valor}} al menos una llamada con esos argumentos.
- min_llamadas: {herramienta: n} (p. ej. comparar dos meses = 2 llamadas).
- campos_en_respuesta: [[herramienta, campo]] el valor OBSERVADO debe aparecer en la respuesta.
- contiene_alguno: lista de grupos; de cada grupo debe aparecer al menos una expresión.
- no_contiene: expresiones prohibidas.
- sin_cifras_mw: la respuesta no puede dar cifras de demanda (casos sin datos).
- cifras_respaldadas: toda cifra de demanda de la respuesta debe estar en alguna observación.

Causas de fallo (la primera que se detecta): error_ejecucion, limite_pasos, herramienta_faltante,
argumentos_incorrectos, llamadas_insuficientes, cifra_no_coincide, cifra_inventada, contenido_incorrecto,
contenido_prohibido.

Uso (desde la raíz del proyecto; requiere Ollama):
    python -m eval.run_bateria
    python -m eval.run_bateria --variante base --sufijo base
    python -m eval.run_bateria --ids MULTI_01 OOD_01 --verbose
"""
import argparse
from pathlib import Path
import json
import re
import time
import unicodedata

from src.agent.agente import AgenteDemandaElectrica
from src.agent.validador import cifras_no_respaldadas, interpretaciones_numero, numeros_en_texto
from src.config import LLM_MODEL, LLM_SEED, PROMPT_VARIANTE, ROOT, TEMPERATURE

RUTA_BATERIA = ROOT / "eval" / "baterias" / "bateria_preguntas.json"
DIR_SALIDA = ROOT / "eval" / "resultados"
ORDEN_BLOQUES = ["historico", "regresion", "clasificacion", "rag", "multi_herramienta", "fuera_de_rango",
                 "adversario_ambiguo"]


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFD", str(t).lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def _contiene(texto: str, expresion: str) -> bool:
    """Búsqueda sin tildes ni mayúsculas, con límite de palabra al inicio (y al final si es corta)."""
    e = re.escape(_norm(expresion))
    patron = rf"(?<!\w){e}" + (r"(?!\w)" if len(expresion) <= 3 else "")
    return re.search(patron, _norm(texto)) is not None


def _valor_en_texto(valor, texto: str) -> bool:
    if isinstance(valor, bool) or valor is None:
        return True
    if isinstance(valor, str):
        return _contiene(texto, valor)
    for cands in numeros_en_texto(texto):
        if any(abs(v - float(valor)) <= max(0.005 * abs(float(valor)), 0.051) for v in cands):
            return True
    return False


def _hay_cifras_mw(texto: str) -> bool:
    for m in re.finditer(r"\d[\d.,]*\d|\d", texto):
        vals = interpretaciones_numero(m.group(0).strip(".,"))
        if any(v >= 1000 and not (2000 <= v <= 2100 and v.is_integer()) for v in vals):
            return True
    return False


def evaluar_caso(caso: dict, res: dict) -> tuple[bool, str | None, dict]:
    """Devuelve (acierto, causa_del_fallo, detalle_de_comprobaciones)."""
    llamadas = [t for t in res["traza"] if t.get("tipo") == "herramienta"]
    usadas = [t["herramienta"] for t in llamadas]
    resp = res["respuesta"]
    chk = {}

    if res.get("error_ejecucion"):
        return False, "error_ejecucion", chk
    if res.get("limite_pasos_agotado"):
        return False, "limite_pasos", chk

    esperadas = set(caso.get("herramientas_esperadas", []))
    chk["herramientas"] = esperadas.issubset(usadas)
    if not chk["herramientas"]:
        return False, "herramienta_faltante", chk

    for tool, args in caso.get("argumentos_esperados", {}).items():
        ok = any(t["herramienta"] == tool and all(str(t["argumentos"].get(k)).strip() == str(v)
                                                 for k, v in args.items()) for t in llamadas)
        chk[f"args_{tool}"] = ok
        if not ok:
            return False, "argumentos_incorrectos", chk

    for tool, n in caso.get("min_llamadas", {}).items():
        ok = usadas.count(tool) >= n
        chk[f"min_llamadas_{tool}"] = ok
        if not ok:
            return False, "llamadas_insuficientes", chk

    for tool, campo in caso.get("campos_en_respuesta", []):
        obs = [t["resultado"] for t in llamadas if t["herramienta"] == tool and campo in t["resultado"]]
        ok = bool(obs) and any(_valor_en_texto(o[campo], resp) for o in obs)
        chk[f"campo_{campo}"] = ok
        if not ok:
            return False, "cifra_no_coincide", chk

    if caso.get("sin_cifras_mw"):
        chk["sin_cifras_mw"] = not _hay_cifras_mw(resp)
        if not chk["sin_cifras_mw"]:
            return False, "cifra_inventada", chk
    if caso.get("cifras_respaldadas"):
        dudosas = cifras_no_respaldadas(resp, [t["resultado"] for t in llamadas], caso["pregunta"])
        chk["cifras_respaldadas"] = not dudosas
        if dudosas:
            return False, "cifra_inventada", chk

    for grupo in caso.get("contiene_alguno", []):
        ok = any(_contiene(resp, e) for e in grupo)
        chk[f"contiene_{grupo[0]}"] = ok
        if not ok:
            return False, "contenido_incorrecto", chk

    for prohibida in caso.get("no_contiene", []):
        if _contiene(resp, prohibida):
            chk[f"no_contiene_{prohibida}"] = False
            return False, "contenido_prohibido", chk
    return True, None, chk


def ejecutar_bateria(variante=PROMPT_VARIANTE, temperature=TEMPERATURE, seed=LLM_SEED, ids=None,
                     plantilla="{pregunta}", sufijo="", verbose=False, guardar=True, ruta_bateria=RUTA_BATERIA) -> dict:
    casos = json.loads(Path(ruta_bateria).read_text(encoding="utf-8"))
    if ids:
        casos = [c for c in casos if c["id"] in ids]
    agente = AgenteDemandaElectrica(temperature=temperature, seed=seed, variante_prompt=variante)
    detalles = []
    for caso in casos:
        print(f"[{caso['id']}] {caso['pregunta']}")
        t0 = time.perf_counter()
        try:
            res = agente.consultar(plantilla.format(pregunta=caso["pregunta"]), verbose=verbose)
        except Exception as e:  # p. ej. Ollama caído
            res = {"respuesta": "", "traza": [], "herramientas_usadas": [], "pasos": 0, "incidencias": {},
                   "error_ejecucion": str(e)}
        lat = round(time.perf_counter() - t0, 2)
        ok, causa, chk = evaluar_caso(caso, res)
        print(f"   -> {'OK' if ok else 'FALLO (' + causa + ')'} | {res['herramientas_usadas']} | {lat}s")
        detalles.append({
            "id": caso["id"], "bloque": caso["bloque"], "pregunta": caso["pregunta"],
            "herramientas_esperadas": caso.get("herramientas_esperadas", []),
            "herramientas_usadas": res["herramientas_usadas"], "acierto": ok, "causa_fallo": causa,
            "comprobaciones": chk, "pasos": res["pasos"], "incidencias": res.get("incidencias", {}),
            "latencia_s": lat, "respuesta": res["respuesta"], "nota": caso.get("nota"),
            "error_ejecucion": res.get("error_ejecucion"), "traza": res["traza"],
        })

    resumen = resumir(detalles)
    salida = {"modelo": LLM_MODEL, "variante_prompt": variante, "temperature": temperature, "seed": seed,
              "plantilla_usuario": plantilla, **resumen, "casos": detalles}
    if guardar:
        nombre = "bateria_agente" + (f"_{sufijo}" if sufijo else "")
        (DIR_SALIDA / f"{nombre}.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
        (DIR_SALIDA / f"{nombre}.md").write_text(informe_md(salida), encoding="utf-8")
        print(f"\nGuardado eval/resultados/{nombre}.json y .md")
    print(f"Acierto global: {resumen['acierto_global']:.1%} | por bloque: "
          + ", ".join(f"{b}={v['acierto']:.0%}" for b, v in resumen["por_bloque"].items()))
    return salida


def resumir(detalles: list[dict]) -> dict:
    n = len(detalles)
    por_bloque = {}
    for b in [b for b in ORDEN_BLOQUES if any(d["bloque"] == b for d in detalles)]:
        g = [d for d in detalles if d["bloque"] == b]
        por_bloque[b] = {"n": len(g), "aciertos": sum(d["acierto"] for d in g),
                         "acierto": round(sum(d["acierto"] for d in g) / len(g), 4),
                         "latencia_media_s": round(sum(d["latencia_s"] for d in g) / len(g), 2)}
    causas = {}
    for d in detalles:
        if d["causa_fallo"]:
            causas[d["causa_fallo"]] = causas.get(d["causa_fallo"], 0) + 1
    return {
        "total_casos": n,
        "acierto_global": round(sum(d["acierto"] for d in detalles) / n, 4) if n else 0,
        "por_bloque": por_bloque,
        "fallos_por_causa": causas,
        "pasos_medios": round(sum(d["pasos"] for d in detalles) / n, 2) if n else 0,
        "latencia_media_s": round(sum(d["latencia_s"] for d in detalles) / n, 2) if n else 0,
        "correcciones_formato": sum(d["incidencias"].get("formato", 0) for d in detalles),
        "respuestas_rechazadas_por_cifras": sum(d["incidencias"].get("cifras", 0) for d in detalles),
    }


def informe_md(s: dict) -> str:
    l = [f"# Batería del agente ({s['modelo']}, prompt={s['variante_prompt']}, temperature={s['temperature']}, "
         f"seed={s['seed']})", "",
         f"**Acierto global: {s['acierto_global']:.1%}** ({sum(d['acierto'] for d in s['casos'])}/{s['total_casos']}) · "
         f"pasos medios {s['pasos_medios']} · latencia media {s['latencia_media_s']} s · "
         f"correcciones de formato {s['correcciones_formato']} · respuestas rechazadas por cifras "
         f"{s['respuestas_rechazadas_por_cifras']}", "",
         "## Acierto por bloque", "", "| Bloque | Casos | Aciertos | Acierto | Latencia media (s) |", "|---|---|---|---|---|"]
    for b, v in s["por_bloque"].items():
        l.append(f"| {b} | {v['n']} | {v['aciertos']} | {v['acierto']:.0%} | {v['latencia_media_s']} |")
    l += ["", "## Fallos por causa", "", "| Causa | Nº |", "|---|---|"]
    l += [f"| {c} | {n} |" for c, n in s["fallos_por_causa"].items()] or ["| (ninguno) | 0 |"]
    l += ["", "## Detalle de los fallos", "",
          "| id | bloque | causa | herramientas usadas | respuesta (recortada) |", "|---|---|---|---|---|"]
    for d in s["casos"]:
        if not d["acierto"]:
            r = (d["respuesta"] or d.get("error_ejecucion") or "").replace("\n", " ").replace("|", "/")[:160]
            l.append(f"| {d['id']} | {d['bloque']} | {d['causa_fallo']} | {', '.join(d['herramientas_usadas']) or '-'} | {r} |")
    l += ["", "> Rellenar en docs/MEDICION.md la causa raíz de cada fallo (por qué ocurrió y cómo se corregiría)."]
    return "\n".join(l) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", default=PROMPT_VARIANTE, choices=["few_shot", "base"])
    ap.add_argument("--temperature", type=float, default=TEMPERATURE)
    ap.add_argument("--seed", type=int, default=LLM_SEED)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--sufijo", default="")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--bateria", default=str(RUTA_BATERIA),
                    help="JSON de preguntas (p. ej. eval/baterias/bateria_nuevas.json, el conjunto ciego)")
    a = ap.parse_args()
    ejecutar_bateria(a.variante, a.temperature, a.seed, a.ids, sufijo=a.sufijo, verbose=a.verbose,
                     ruta_bateria=a.bateria)

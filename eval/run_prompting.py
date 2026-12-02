"""Experimento de prompting "antes / después" sobre la batería completa del agente.

Mismo input (las 37 preguntas), mismas condiciones (temperature=0, seed fija) y solo cambia el prompt:

| Configuración        | System prompt               | Mensaje de usuario                 |
|----------------------|-----------------------------|------------------------------------|
| base                 | reglas + formato            | la pregunta tal cual               |
| base_cot             | reglas + formato            | "piensa qué partes tiene..." + pregunta |
| few_shot (actual)    | reglas + formato + ejemplos | la pregunta tal cual               |

Uso (desde la raíz del proyecto; requiere Ollama):
    python -m eval.run_prompting
"""
import json

from eval.run_bateria import ejecutar_bateria
from src.agent.prompts import PROMPT_COT, PROMPT_DIRECTO
from src.config import LLM_MODEL, LLM_SEED, ROOT

RUTA_SALIDA = ROOT / "eval" / "resultados" / "comparativa_prompting.json"
RUTA_MD = ROOT / "eval" / "resultados" / "comparativa_prompting.md"

CONFIGURACIONES = {
    "base": ("base", PROMPT_DIRECTO),
    "base_cot": ("base", PROMPT_COT),
    "few_shot": ("few_shot", PROMPT_DIRECTO),
}


def main():
    resultados = {}
    for nombre, (variante, plantilla) in CONFIGURACIONES.items():
        print(f"\n===== {nombre} =====")
        r = ejecutar_bateria(variante=variante, temperature=0.0, seed=LLM_SEED, plantilla=plantilla,
                             sufijo=f"prompting_{nombre}")
        resultados[nombre] = {k: r[k] for k in ("acierto_global", "por_bloque", "fallos_por_causa", "pasos_medios",
                                                "latencia_media_s", "correcciones_formato",
                                                "respuestas_rechazadas_por_cifras")}
        resultados[nombre]["por_caso"] = {d["id"]: d["acierto"] for d in r["casos"]}

    RUTA_SALIDA.write_text(json.dumps({"modelo": LLM_MODEL, "temperature": 0.0, "seed": LLM_SEED,
                                       "configuraciones": resultados}, indent=2, ensure_ascii=False), encoding="utf-8")
    bloques = list(next(iter(resultados.values()))["por_bloque"])
    l = [f"# Comparativa de prompting ({LLM_MODEL}, temperature=0, seed={LLM_SEED})", "",
         "| Métrica | " + " | ".join(resultados) + " |", "|---|" + "---|" * len(resultados),
         "| **Acierto global** | " + " | ".join(f"{v['acierto_global']:.0%}" for v in resultados.values()) + " |"]
    for b in bloques:
        l.append(f"| {b} | " + " | ".join(f"{v['por_bloque'][b]['acierto']:.0%}" for v in resultados.values()) + " |")
    for k, et in (("pasos_medios", "Pasos medios"), ("latencia_media_s", "Latencia media (s)"),
                  ("correcciones_formato", "Correcciones de formato"),
                  ("respuestas_rechazadas_por_cifras", "Respuestas rechazadas por cifras")):
        l.append(f"| {et} | " + " | ".join(str(v[k]) for v in resultados.values()) + " |")
    cambian = [i for i in resultados["base"]["por_caso"]
               if resultados["base"]["por_caso"][i] != resultados["few_shot"]["por_caso"][i]]
    l += ["", "## Casos que cambian entre base y few_shot (candidatos a captura antes/después)", ""]
    l += [f"- {i}: base={'OK' if resultados['base']['por_caso'][i] else 'FALLO'} → "
          f"few_shot={'OK' if resultados['few_shot']['por_caso'][i] else 'FALLO'}" for i in cambian] or ["- ninguno"]
    RUTA_MD.write_text("\n".join(l) + "\n", encoding="utf-8")
    print(f"\nGuardado {RUTA_SALIDA} y {RUTA_MD}")


if __name__ == "__main__":
    main()

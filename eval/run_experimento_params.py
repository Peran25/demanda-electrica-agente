"""Experimento de temperature y seed: mismo input, N repeticiones por configuración.

Para cada pregunta y configuración se lanza el MISMO mensaje N veces (primer turno del agente
y, en la pregunta abierta, la respuesta completa) y se mide:
- salidas_distintas: cuántas respuestas textualmente diferentes aparecen en las N repeticiones.
- json_valido: % de salidas que cumplen el formato.
- accion_correcta: % de veces que se elige la herramienta esperada en el primer paso.
- longitud media de la salida.

Preguntas:
- P_TOOL: pide una herramienta concreta (comprueba si la temperatura rompe el formato o la elección).
- P_ABIERTA: la respuesta final es texto libre (aquí la variabilidad sí se nota).

Configuraciones: temperature 0 con dos seeds distintas, y temperature 0.8 y 1.5 con seed fija y
con seed variable en cada repetición.

Uso (desde la raíz del proyecto; requiere Ollama):
    python -m eval.run_experimento_params            # N=5
    python -m eval.run_experimento_params --n 10
"""
import argparse
import json
import time

import ollama

from src.agent.prompts import construir_system_prompt
from src.agent.validador import validar_salida_llm
from src.config import LLM_MODEL, PROMPT_VARIANTE, ROOT

RUTA_SALIDA = ROOT / "eval" / "resultados" / "experimento_temperatura_seed.json"
RUTA_MD = ROOT / "eval" / "resultados" / "experimento_temperatura_seed.md"

P_TOOL = ("Para el 2024-01-11 20:00, predice la demanda eléctrica, comprueba si es hora pico crítica e "
          "indica qué periodo tarifario corresponde.")
ACCION_ESPERADA = "predecir_demanda"
# Para la pregunta abierta se da ya la observación, de modo que el modelo solo redacta
P_ABIERTA_OBS = {"fecha_hora": "2024-01-11 20:00", "demanda_predicha_MW": 36674.1,
                 "demanda_real_registrada_MW": 38012.2, "error_absoluto_MW": 1338.1, "temp_media_C": 7.8}

CONFIGS = [
    {"nombre": "T0_seed42", "temperature": 0.0, "seed": 42},
    {"nombre": "T0_seed7", "temperature": 0.0, "seed": 7},
    {"nombre": "T0.8_seed42_fija", "temperature": 0.8, "seed": 42},
    {"nombre": "T0.8_seed_variable", "temperature": 0.8, "seed": None},
    {"nombre": "T1.5_seed_variable", "temperature": 1.5, "seed": None},
]


def _llamar(mensajes, temperature, seed):
    opts = {"temperature": temperature}
    if seed is not None:
        opts["seed"] = seed
    return ollama.chat(model=LLM_MODEL, messages=mensajes, options=opts)["message"]["content"]


def ejecutar(n: int) -> dict:
    sp = construir_system_prompt(PROMPT_VARIANTE)
    msgs_tool = [{"role": "system", "content": sp}, {"role": "user", "content": P_TOOL}]
    msgs_abierta = [
        {"role": "system", "content": sp},
        {"role": "user", "content": "Predice la demanda del 2024-01-11 20:00 y explícame el resultado."},
        {"role": "assistant", "content": '{"accion": "predecir_demanda", "argumentos": {"fecha_hora": "2024-01-11 20:00"}}'},
        {"role": "user", "content": f"OBSERVACIÓN de 'predecir_demanda':\n{json.dumps(P_ABIERTA_OBS)}\n\nResponde."},
    ]
    resultados = []
    for cfg in CONFIGS:
        for etiqueta, msgs in (("herramienta", msgs_tool), ("abierta", msgs_abierta)):
            salidas, validas, correctas, lat = [], 0, 0, []
            for i in range(n):
                seed = cfg["seed"] if cfg["seed"] is not None else 1000 + i
                t0 = time.perf_counter()
                s = _llamar(msgs, cfg["temperature"], seed)
                lat.append(time.perf_counter() - t0)
                v = validar_salida_llm(s)
                validas += v.es_valida
                correctas += (v.accion == (ACCION_ESPERADA if etiqueta == "herramienta" else "responder"))
                salidas.append(s)
            fila = {
                "configuracion": cfg["nombre"], "temperature": cfg["temperature"],
                "seed": cfg["seed"] if cfg["seed"] is not None else "variable (1000+i)",
                "pregunta": etiqueta, "repeticiones": n,
                "salidas_distintas": len(set(salidas)),
                "json_valido_%": round(100 * validas / n, 1),
                "accion_correcta_%": round(100 * correctas / n, 1),
                "longitud_media_caracteres": round(sum(map(len, salidas)) / n, 1),
                "latencia_media_s": round(sum(lat) / n, 2),
                "salidas": salidas,
            }
            print(f"{cfg['nombre']:<20} {etiqueta:<11} distintas={fila['salidas_distintas']}/{n} "
                  f"json={fila['json_valido_%']}% accion_ok={fila['accion_correcta_%']}%")
            resultados.append(fila)
    return {"modelo": LLM_MODEL, "variante_prompt": PROMPT_VARIANTE, "n": n, "pregunta_herramienta": P_TOOL,
            "resultados": resultados}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    salida = ejecutar(ap.parse_args().n)
    RUTA_SALIDA.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    l = [f"# Temperature y seed ({salida['modelo']}, {salida['n']} repeticiones por celda)", "",
         "| Configuración | temperature | seed | Pregunta | Salidas distintas | JSON válido | Acción correcta | Longitud media |",
         "|---|---|---|---|---|---|---|---|"]
    for r in salida["resultados"]:
        l.append(f"| {r['configuracion']} | {r['temperature']} | {r['seed']} | {r['pregunta']} | "
                 f"{r['salidas_distintas']}/{r['repeticiones']} | {r['json_valido_%']}% | {r['accion_correcta_%']}% | "
                 f"{r['longitud_media_caracteres']} |")
    l += ["", "## Ejemplos de salida (pregunta abierta) para las capturas antes/después", ""]
    for r in salida["resultados"]:
        if r["pregunta"] == "abierta" and r["configuracion"] in ("T0_seed42", "T1.5_seed_variable"):
            for i, s in enumerate(r["salidas"][:2]):
                l += [f"**{r['configuracion']} · repetición {i + 1}**", "", "```", s.strip(), "```", ""]
    RUTA_MD.write_text("\n".join(l) + "\n", encoding="utf-8")
    print(f"\nGuardado {RUTA_SALIDA} y {RUTA_MD}")


if __name__ == "__main__":
    main()

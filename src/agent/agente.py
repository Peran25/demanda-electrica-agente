"""Agente ReAct sobre demanda eléctrica peninsular (Ollama + ML + RAG).

Bucle de cada consulta (máximo MAX_PASOS_AGENTE pasos):
  1. El LLM recibe system prompt + conversación y devuelve un JSON.
  2. validador.validar_salida_llm comprueba el formato. Si falla -> se le pide corregir.
  3. Si pide una herramienta -> se ejecuta en local y su resultado vuelve como OBSERVACIÓN.
  4. Si responde -> validar_respuesta_final comprueba que no haya cifras inventadas.
     Si las hay -> se le devuelve el motivo y se repite (una sola corrección por cifras).

Uso interactivo (desde la raíz del proyecto):
    python -m src.agent.agente
"""
import json

from src.agent.herramientas import CATALOGO_HERRAMIENTAS
from src.agent.prompts import construir_system_prompt
from src.agent.validador import validar_respuesta_final, validar_salida_llm
from src.config import LLM_MODEL, LLM_NUM_CTX, LLM_SEED, MAX_PASOS_AGENTE, PROMPT_VARIANTE, TEMPERATURE


class AgenteDemandaElectrica:
    def __init__(
        self,
        modelo: str = LLM_MODEL,
        temperature: float = TEMPERATURE,
        seed: int = LLM_SEED,
        max_pasos: int = MAX_PASOS_AGENTE,
        variante_prompt: str = PROMPT_VARIANTE,
        control_cifras: bool = True,
    ):
        self.modelo = modelo
        self.temperature = temperature
        self.seed = seed
        self.max_pasos = max_pasos
        self.system_prompt = construir_system_prompt(variante_prompt)
        self.control_cifras = control_cifras

    def _llamar_llm(self, mensajes: list[dict]) -> str:
        import ollama  # import diferido: permite testear el agente con un LLM simulado

        resp = ollama.chat(
            model=self.modelo,
            messages=mensajes,
            options={"temperature": self.temperature, "seed": self.seed, "num_ctx": LLM_NUM_CTX},
        )
        return resp["message"]["content"]

    def consultar(self, pregunta: str, verbose: bool = False) -> dict:
        """Ejecuta el ciclo ReAct completo y devuelve respuesta + traza auditable."""
        mensajes = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": pregunta}]
        traza, herramientas_usadas, observaciones = [], [], []
        incidencias = {"formato": 0, "cifras": 0, "herramienta_error": 0}
        llamadas_previas = set()
        correccion_cifras_hecha = False

        for paso in range(1, self.max_pasos + 1):
            salida_raw = self._llamar_llm(mensajes)
            v = validar_salida_llm(salida_raw)
            mensajes.append({"role": "assistant", "content": salida_raw})

            if not v.es_valida:
                incidencias["formato"] += 1
                traza.append({"paso": paso, "tipo": "error_formato", "salida_llm": salida_raw, "error": v.error})
                if verbose:
                    print(f"[Paso {paso}] Formato inválido: {v.error}")
                mensajes.append({"role": "user", "content": f"ERROR DE FORMATO: {v.error} "
                                                            "Responde ÚNICAMENTE con un JSON válido."})
                continue

            if v.accion == "responder":
                ok, motivo = validar_respuesta_final(
                    v.respuesta, herramientas_usadas,
                    observaciones if (self.control_cifras and not correccion_cifras_hecha) else None,
                    pregunta,
                    control_estricto=self.control_cifras,
                )
                if ok:
                    traza.append({"paso": paso, "tipo": "respuesta", "salida_llm": salida_raw})
                    return self._resultado(pregunta, v.respuesta, herramientas_usadas, traza, paso, incidencias)
                incidencias["cifras"] += 1
                correccion_cifras_hecha = True
                traza.append({"paso": paso, "tipo": "respuesta_rechazada", "salida_llm": salida_raw, "motivo": motivo})
                if verbose:
                    print(f"[Paso {paso}] Respuesta rechazada: {motivo}")
                mensajes.append({"role": "user", "content": f"CORRIGE TU RESPUESTA: {motivo}"})
                continue

            # Ejecutar herramienta local
            nombre, args = v.accion, v.argumentos
            clave = (nombre, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if verbose:
                print(f"[Paso {paso}] {nombre}({args})")
            if clave in llamadas_previas:
                resultado = {"aviso": "Ya llamaste a esta herramienta con estos mismos argumentos. Usa la "
                                      "observación anterior, llama a otra herramienta o responde."}
            else:
                llamadas_previas.add(clave)
                try:
                    resultado = CATALOGO_HERRAMIENTAS[nombre](**args)
                except TypeError as e:
                    resultado = {"error": f"Argumentos incorrectos para {nombre}: {e}"}
                except Exception as e:  # p. ej. Qdrant sin indexar
                    resultado = {"error": f"Fallo al ejecutar {nombre}: {e}"}
            if "error" in resultado:
                incidencias["herramienta_error"] += 1

            herramientas_usadas.append(nombre)
            observaciones.append(resultado)
            traza.append({"paso": paso, "tipo": "herramienta", "salida_llm": salida_raw, "herramienta": nombre,
                          "argumentos": args, "resultado": resultado})
            mensajes.append({
                "role": "user",
                "content": (f"OBSERVACIÓN de '{nombre}':\n{json.dumps(resultado, ensure_ascii=False)}\n\n"
                            "Si ya tienes TODA la información que pide la pregunta, responde con "
                            "{\"accion\": \"responder\", ...}. Si falta alguna parte, invoca otra herramienta."),
            })

        return self._resultado(pregunta, "No se pudo completar una respuesta válida dentro del límite de pasos.",
                               herramientas_usadas, traza, self.max_pasos, incidencias, agotado=True)

    @staticmethod
    def _resultado(pregunta, respuesta, herramientas, traza, pasos, incidencias, agotado=False) -> dict:
        return {
            "pregunta": pregunta,
            "respuesta": respuesta,
            "herramientas_usadas": herramientas,
            "traza": traza,
            "pasos": pasos,
            "incidencias": incidencias,
            "limite_pasos_agotado": agotado,
        }


def main():
    agente = AgenteDemandaElectrica()
    print(f"Agente listo ({LLM_MODEL}, temperature={TEMPERATURE}, seed={LLM_SEED}, prompt={PROMPT_VARIANTE}). "
          "Escribe 'salir' para terminar.\n")
    while True:
        try:
            q = input("Tú > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"salir", "exit", "quit"}:
            break
        res = agente.consultar(q, verbose=True)
        print(f"\nAgente > {res['respuesta']}\n")
        print(f"  [Herramientas: {res['herramientas_usadas']} | Pasos: {res['pasos']} | "
              f"Incidencias: {res['incidencias']}]\n")


if __name__ == "__main__":
    main()

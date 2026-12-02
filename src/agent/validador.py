"""Validación de la salida del LLM (estructura JSON) y de la respuesta final (cifras).

Dos controles:
1. validar_salida_llm: el texto es un JSON con "accion" válida y argumentos en forma de dict.
2. validar_respuesta_final: la respuesta no tiene plantillas sin rellenar y TODA cifra de
   magnitud de demanda (>= 1.000) aparece en alguna observación de herramienta o en la
   pregunta (tolerancia 0,5 %). Es el control anti-alucinación numérica.
"""
import json
import re
from dataclasses import dataclass

from src.agent.herramientas import CATALOGO_HERRAMIENTAS

TOLERANCIA_RELATIVA = 0.005


@dataclass
class AccionValidada:
    es_valida: bool
    accion: str
    argumentos: dict
    respuesta: str
    error: str = ""


def extraer_json(texto: str) -> dict:
    """Extrae y parsea un objeto JSON incluso si viene envuelto en ```json ... ```."""
    limpio = texto.strip()
    bloque = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", limpio, flags=re.DOTALL)
    if bloque:
        limpio = bloque.group(1)
    else:
        inicio, fin = limpio.find("{"), limpio.rfind("}")
        if inicio != -1 and fin > inicio:
            limpio = limpio[inicio : fin + 1]
    return json.loads(limpio, strict=False)


def _invalida(error: str, accion: str = "") -> AccionValidada:
    return AccionValidada(es_valida=False, accion=accion, argumentos={}, respuesta="", error=error)


def validar_salida_llm(texto_crudo: str) -> AccionValidada:
    """Comprueba que la salida del LLM cumpla el esquema esperado."""
    try:
        data = extraer_json(texto_crudo)
    except Exception as e:
        return _invalida(f"La salida no es un JSON válido ({e}). Responde SOLO con JSON.")
    if not isinstance(data, dict) or "accion" not in data:
        return _invalida("Falta la clave obligatoria 'accion' en el JSON.")

    accion = str(data["accion"]).strip()
    if accion == "responder":
        respuesta = str(data.get("respuesta", "")).strip()
        if len(respuesta) < 10:
            return _invalida("La clave 'respuesta' está vacía o es demasiado corta.", "responder")
        return AccionValidada(es_valida=True, accion="responder", argumentos={}, respuesta=respuesta)

    if accion not in CATALOGO_HERRAMIENTAS:
        return _invalida(f"Herramienta desconocida '{accion}'. Válidas: {list(CATALOGO_HERRAMIENTAS)} o 'responder'.",
                         accion)
    argumentos = data.get("argumentos", {})
    if not isinstance(argumentos, dict):
        return _invalida("La clave 'argumentos' debe ser un objeto JSON (diccionario).", accion)
    return AccionValidada(es_valida=True, accion=accion, argumentos=argumentos, respuesta="")


# ---------------------------------------------------------------------------
# Control de cifras
# ---------------------------------------------------------------------------
_PATRON_NUMERO = re.compile(r"\d[\d.,\u202f]*\d|\d")


def interpretaciones_numero(token: str) -> set[float]:
    """Valores posibles de un número escrito en formato español o inglés ('38.012,2', '38012.2', '38,012')."""
    t = token.replace(" ", "").replace(" ", "")
    candidatos = set()
    for miles, decimal in ((".", ","), (",", ".")):
        s = t
        if miles in s and decimal in s and s.rfind(miles) > s.rfind(decimal):
            continue
        s = s.replace(miles, "").replace(decimal, ".")
        try:
            candidatos.add(float(s))
        except ValueError:
            pass
    return candidatos


def numeros_en_texto(texto: str) -> list[set[float]]:
    return [interpretaciones_numero(m.group(0).strip(".,")) for m in _PATRON_NUMERO.finditer(texto)]


def _numeros_de_objeto(obj) -> set[float]:
    salida = set()
    if isinstance(obj, dict):
        for v in obj.values():
            salida |= _numeros_de_objeto(v)
    elif isinstance(obj, list):
        for v in obj:
            salida |= _numeros_de_objeto(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        salida.add(float(obj))
    elif isinstance(obj, str):
        for c in numeros_en_texto(obj):
            salida |= c
    return salida


def _es_magnitud_demanda(valores: set[float]) -> bool:
    """Cifras que podrían ser MW: >= 1000 y que no sean un año (2000-2100 sin decimales)."""
    return any(v >= 1000 and not (2000 <= v <= 2100 and v.is_integer()) for v in valores)


def cifras_no_respaldadas(respuesta: str, observaciones: list, pregunta: str = "") -> list[str]:
    conocidos = _numeros_de_objeto(observaciones) | _numeros_de_objeto(pregunta)
    sin_respaldo = []
    for m in _PATRON_NUMERO.finditer(respuesta):
        valores = interpretaciones_numero(m.group(0).strip(".,"))
        if not _es_magnitud_demanda(valores):
            continue
        ok = any(abs(v - k) <= TOLERANCIA_RELATIVA * max(abs(k), 1.0) for v in valores for k in conocidos)
        if not ok:
            sin_respaldo.append(m.group(0).strip())
    return sin_respaldo


def validar_respuesta_final(respuesta: str, herramientas_usadas: list[str], observaciones: list | None = None,
                            pregunta: str = "") -> tuple[bool, str]:
    """Criterios mínimos de calidad antes de entregar la respuesta al usuario."""
    if not respuesta or not respuesta.strip():
        return False, "Respuesta vacía."
    if "TODO" in respuesta or "<tu respuesta" in respuesta or "<respuesta" in respuesta:
        return False, "La respuesta contiene plantillas sin rellenar."
    if observaciones is not None:
        dudosas = cifras_no_respaldadas(respuesta, observaciones, pregunta)
        if dudosas:
            return False, (f"Las cifras {dudosas} no aparecen en ninguna OBSERVACIÓN. Usa solo datos de las "
                           "herramientas (o llama a la herramienta que falta) y vuelve a responder.")
    return True, "OK"

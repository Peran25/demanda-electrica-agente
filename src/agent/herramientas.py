"""Herramientas locales del agente (CSV procesados, modelos ML y RAG Qdrant).

Reglas de diseño:
- NUNCA se llama a APIs externas desde aquí: todo es local y reproducible.
- Cada herramienta valida sus argumentos y el rango de fechas, y devuelve
  {"error": ...} con un mensaje accionable en vez de lanzar excepciones. Así el
  agente puede corregirse o explicar la limitación al usuario.
- El modelo de ML usado se decide en config.py (MODELO_*, HORIZONTE), no aquí.
"""
import pandas as pd

from src.config import (
    DATA_PROCESSED,
    HORIZONTE,
    MODELO_CLASIFICACION,
    MODELO_MULTICLASE,
    MODELO_REGRESION,
    TOP_K,
)
from src.ml.comun import cargar_modelo, nivel_a_nombre

RUTA_LIMPIA = DATA_PROCESSED / "demanda_limpia.csv"
RUTA_FEATURES = DATA_PROCESSED / "dataset_features.csv"

_CACHE: dict = {}  # evita releer CSV y modelos en cada turno


def _df(clave: str, ruta) -> pd.DataFrame:
    if clave not in _CACHE:
        df = pd.read_csv(ruta)
        df["dt_madrid"] = pd.to_datetime(df["dt_utc"], utc=True).dt.tz_convert("Europe/Madrid")
        _CACHE[clave] = df
    return _CACHE[clave]


def _modelo(tarea: str, nombre: str) -> dict:
    clave = f"{tarea}:{HORIZONTE}:{nombre}"
    if clave not in _CACHE:
        _CACHE[clave] = cargar_modelo(tarea, nombre, HORIZONTE)
    return _CACHE[clave]


def _fila_por_fecha_hora(fecha_hora: str) -> tuple[pd.DataFrame | None, dict | None]:
    """Localiza la fila de features de una hora concreta o devuelve un error explicativo."""
    df = _df("features", RUTA_FEATURES)
    ts = pd.to_datetime(str(fecha_hora).strip(), errors="coerce")
    if pd.isna(ts):
        return None, {"error": f"Formato de fecha_hora inválido: '{fecha_hora}'. Usa 'YYYY-MM-DD HH:00' "
                               "con una fecha y hora que existan (horas de 00 a 23)."}
    if ts.tzinfo is None:
        # Cambio de hora: la hora 02:00 del último domingo de marzo no existe -> se avanza a 03:00
        ts = ts.tz_localize("Europe/Madrid", ambiguous=True, nonexistent="shift_forward")
    ts = ts.floor("h")
    ini, fin = df["dt_madrid"].min(), df["dt_madrid"].max()
    if ts < ini or ts > fin:
        return None, {"error": f"Fuera de rango: '{fecha_hora}'. Solo hay datos y features entre "
                               f"{ini:%Y-%m-%d %H:%M} y {fin:%Y-%m-%d %H:%M}. No se puede predecir ni "
                               "clasificar fuera de ese periodo."}
    fila = df[df["dt_madrid"] == ts]
    if fila.empty:
        return None, {"error": f"No hay registro para '{fecha_hora}' (posible hora ausente por cambio de hora)."}
    return fila, None


def consultar_historico(fecha: str | None = None, anio: int | None = None, mes: int | None = None,
                        dia: int | None = None) -> dict:
    """Estadísticas históricas reales (demanda y temperatura) de un día, un mes o un año.

    Args:
        fecha: 'YYYY-MM-DD' (día), 'YYYY-MM' (mes) o 'YYYY' (año). Opcional.
        anio: año 2021-2024 (opcional). mes: 1-12 (opcional, junto con anio).
        dia: 1-31 (opcional, junto con anio y mes). Se acepta porque el LLM tiende a pedir
            {"anio", "mes", "dia"} en lugar de {"fecha"} (CLF_05, ADV_07 y OOD_03 en la batería).
    """
    df = _df("limpia", RUTA_LIMPIA)
    try:
        anio = int(anio) if anio is not None else None
        mes = int(mes) if mes is not None else None
        dia = int(dia) if dia is not None else None
    except (TypeError, ValueError):
        return {"error": "Los argumentos 'anio', 'mes' y 'dia' deben ser números enteros."}
    if mes is not None and not 1 <= mes <= 12:
        return {"error": f"Mes inválido: {mes}. Debe estar entre 1 y 12."}
    if dia is not None and not fecha:
        if anio is None or mes is None:
            return {"error": "Para consultar un día indica 'fecha': 'YYYY-MM-DD' (o 'anio', 'mes' y 'dia')."}
        try:
            fecha = pd.Timestamp(year=anio, month=mes, day=dia).strftime("%Y-%m-%d")
        except ValueError:
            return {"error": f"Fecha inexistente: {anio}-{mes:02d}-{dia:02d}."}

    fecha_txt = df["dt_madrid"].dt.strftime("%Y-%m-%d")
    filtro = pd.Series(True, index=df.index)
    if fecha:
        f = str(fecha).strip()
        if len(f) == 4 and f.isdigit():
            filtro &= df["dt_madrid"].dt.year == int(f)
        elif len(f) == 7:
            filtro &= fecha_txt.str.startswith(f)
        else:
            filtro &= fecha_txt == f[:10]
    else:
        if anio is None and mes is None:
            return {"error": "Indica 'fecha' o 'anio' (y opcionalmente 'mes')."}
        if anio is not None:
            filtro &= df["dt_madrid"].dt.year == anio
        if mes is not None:
            filtro &= df["dt_madrid"].dt.month == mes

    sel = df[filtro]
    if sel.empty:
        return {"error": "No hay registros históricos para esos filtros. Rango válido: 2021-01-01 a 2024-12-31."}
    fila_max = sel.loc[sel["demanda_real"].idxmax()]
    fila_min = sel.loc[sel["demanda_real"].idxmin()]
    return {
        "registros_horas": int(len(sel)),
        "demanda_media_MW": round(float(sel["demanda_real"].mean()), 1),
        "demanda_max_MW": round(float(fila_max["demanda_real"]), 1),
        "momento_max": str(fila_max["datetime"])[:16],
        "demanda_min_MW": round(float(fila_min["demanda_real"]), 1),
        "momento_min": str(fila_min["datetime"])[:16],
        "temp_media_C": round(float(sel["temp_media"].mean()), 1),
        "horas_festivo_nacional": int(sel["es_festivo"].sum()),
    }


def predecir_demanda(fecha_hora: str) -> dict:
    """Predice la demanda (MW) de una hora con el modelo de regresión configurado.

    Args:
        fecha_hora: 'YYYY-MM-DD HH:00' (ej. '2024-07-15 14:00').
    """
    fila, error = _fila_por_fecha_hora(fecha_hora)
    if error:
        return error
    b = _modelo("regresion", MODELO_REGRESION)
    pred = float(b["modelo"].predict(fila[b["features"]])[0])
    real = float(fila["demanda_real"].iloc[0])
    return {
        "fecha_hora": str(fila["datetime"].iloc[0])[:16],
        "modelo": b["nombre"],
        "horizonte": b["horizonte"],
        "demanda_predicha_MW": round(pred, 1),
        "demanda_real_registrada_MW": round(real, 1),
        "error_absoluto_MW": round(abs(pred - real), 1),
        "error_relativo_%": round(100 * abs(pred - real) / real, 2),
        "temp_media_C": round(float(fila["temp_media"].iloc[0]), 1),
        "es_festivo_nacional": bool(fila["es_festivo"].iloc[0]),
        "es_fin_de_semana": bool(fila["es_fin_semana"].iloc[0]),
    }


def clasificar_hora_pico(fecha_hora: str) -> dict:
    """¿Es hora pico crítica (>= P95 de train)? Incluye además el nivel de demanda (multiclase).

    Args:
        fecha_hora: 'YYYY-MM-DD HH:00' (ej. '2024-01-11 20:00').
    """
    fila, error = _fila_por_fecha_hora(fecha_hora)
    if error:
        return error
    b = _modelo("clasificacion", MODELO_CLASIFICACION)
    X = fila[b["features"]]
    umbral_decision = float(b.get("umbral_decision", 0.5))
    prob = float(b["modelo"].predict_proba(X)[0][1]) if hasattr(b["modelo"], "predict_proba") else None
    es_pico = (prob >= umbral_decision) if prob is not None else bool(b["modelo"].predict(X)[0])

    m = _modelo("multiclase", MODELO_MULTICLASE)
    nivel_pred = nivel_a_nombre(m["modelo"].predict(fila[m["features"]])[0])

    real = float(fila["demanda_real"].iloc[0])
    umbral_mw = float(b["umbrales"]["umbral_pico_MW"])
    return {
        "fecha_hora": str(fila["datetime"].iloc[0])[:16],
        "modelo_binario": b["nombre"],
        "es_hora_pico_critica_predicho": bool(es_pico),
        "probabilidad_pico": round(prob, 4) if prob is not None else None,
        "umbral_probabilidad": umbral_decision,
        "umbral_pico_MW": round(umbral_mw, 1),
        "modelo_multiclase": m["nombre"],
        "nivel_demanda_predicho": nivel_pred,
        "demanda_real_MW": round(real, 1),
        "fue_pico_real": real >= umbral_mw,
    }


def consultar_normativa(consulta: str, top_k: int = TOP_K) -> dict:
    """Busca en la base documental (RAG) normativa de peajes, periodos, récords y definiciones del sistema."""
    from src.rag.buscar import buscar_normativa  # import diferido: el ML funciona sin Qdrant instalado

    if not consulta or not str(consulta).strip():
        return {"error": "La consulta para el RAG está vacía."}
    hits = buscar_normativa(str(consulta), top_k=int(top_k))
    return {
        "consulta": consulta,
        "resultados": [{"fuente": h["fuente"], "score": h["score"], "fragmento": h["texto"]} for h in hits],
    }


CATALOGO_HERRAMIENTAS = {
    "consultar_historico": consultar_historico,
    "predecir_demanda": predecir_demanda,
    "clasificar_hora_pico": clasificar_hora_pico,
    "consultar_normativa": consultar_normativa,
}

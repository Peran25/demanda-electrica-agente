"""Utilidades comunes del ML: partición cronológica, etiquetas, entrenamiento y persistencia.

Protocolo (igual para regresión, clasificación binaria y multiclase):

1. Ajuste (fit) con 2021-2022 y evaluación en validación (2023)  -> ELEGIR modelo.
2. Reentreno de cada candidato con 2021-2023 y evaluación en test (2024) -> INFORMAR.

Así el año de test no interviene en ninguna decisión (ni en elegir el modelo ni
en elegir el umbral de decisión), y las cifras de test son una estimación honesta.
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.config import (
    ANIO_TEST,
    ANIO_VALIDACION,
    CORTES_NIVEL,
    DATA_PROCESSED,
    FEATURES_SOLO_H1,
    FEATURES_SOLO_H24,
    HORIZONTE,
    MODELS_DIR,
    NOMBRES_NIVEL,
    PERCENTIL_PICO,
    RESULTADOS_DIR,
)

RUTA_FEATURES = DATA_PROCESSED / "dataset_features.csv"

# Columnas que nunca son entrada del modelo (objetivo o identificadores)
COLS_NO_FEATURES = {"datetime", "dt_utc", "fecha", "demanda_real", "es_pico", "nivel"}


def columnas_features(df: pd.DataFrame, horizonte: str = HORIZONTE) -> list[str]:
    """Selecciona las columnas de entrada permitidas para el horizonte indicado."""
    if horizonte not in {"h1", "h24"}:
        raise ValueError("HORIZONTE debe ser 'h1' o 'h24'")
    excluidas = set(COLS_NO_FEATURES)
    excluidas |= set(FEATURES_SOLO_H1) if horizonte == "h24" else set(FEATURES_SOLO_H24)
    return [c for c in df.columns if c not in excluidas]


def umbrales_desde_train(demanda_train: pd.Series) -> dict:
    """Umbral de pico y cortes de nivel, calculados SOLO con train (2021-2023)."""
    return {
        "umbral_pico_MW": float(demanda_train.quantile(PERCENTIL_PICO)),
        "cortes_nivel_MW": [float(demanda_train.quantile(q)) for q in CORTES_NIVEL],
    }


def etiquetar(df: pd.DataFrame, umbrales: dict) -> pd.DataFrame:
    df = df.copy()
    df["es_pico"] = (df["demanda_real"] >= umbrales["umbral_pico_MW"]).astype(int)
    df["nivel"] = np.digitize(df["demanda_real"], umbrales["cortes_nivel_MW"]).astype(int)
    return df


def nivel_a_nombre(idx: int) -> str:
    return NOMBRES_NIVEL[int(idx)]


def cargar_particion(horizonte: str = HORIZONTE) -> dict:
    """Devuelve las particiones cronológicas etiquetadas y la lista de features."""
    df = pd.read_csv(RUTA_FEATURES)
    df["dt_utc"] = pd.to_datetime(df["dt_utc"], utc=True)
    df = df.sort_values("dt_utc").reset_index(drop=True)
    anio = df["dt_utc"].dt.tz_convert("Europe/Madrid").dt.year

    train = df[anio < ANIO_TEST]
    umbrales = umbrales_desde_train(train["demanda_real"])
    df = etiquetar(df, umbrales)

    return {
        "fit": df[anio < ANIO_VALIDACION].copy(),
        "val": df[anio == ANIO_VALIDACION].copy(),
        "train": df[anio < ANIO_TEST].copy(),
        "test": df[anio == ANIO_TEST].copy(),
        "features": columnas_features(df, horizonte),
        "umbrales": umbrales,
        "horizonte": horizonte,
    }


def evaluar_candidatos(candidatos: dict, part: dict, objetivo: str, evaluar, predecir=None) -> dict:
    """Entrena cada candidato dos veces (fit->val y train->test) y devuelve métricas y modelos.

    predecir(modelo, X) permite cambiar cómo se obtiene la predicción (p. ej. con umbral).
    """
    predecir = predecir or (lambda m, X: m.predict(X))
    feats = part["features"]
    salida = {}
    for nombre, plantilla in candidatos.items():
        t0 = time.perf_counter()
        m_val = clone(plantilla).fit(part["fit"][feats], part["fit"][objetivo])
        met_val = evaluar(part["val"][objetivo], predecir(m_val, part["val"][feats]))

        m_final = clone(plantilla).fit(part["train"][feats], part["train"][objetivo])
        met_test = evaluar(part["test"][objetivo], predecir(m_final, part["test"][feats]))
        seg = round(time.perf_counter() - t0, 1)
        print(f"  {nombre:<22} val={_resumen(met_val)}  test={_resumen(met_test)}  ({seg}s)")
        salida[nombre] = {
            "validacion": met_val,
            "test": met_test,
            "segundos_entrenamiento": seg,
            "_modelo_val": m_val,
            "_modelo": m_final,
        }
    return salida


def _resumen(m: dict) -> str:
    for k in ("RMSE", "f1", "f1_macro"):
        if k in m:
            return f"{k}={m[k]}"
    return ""


def elegir(resultados: dict, metrica: str, mayor_es_mejor: bool) -> str:
    clave = (lambda n: resultados[n]["validacion"][metrica])
    return max(resultados, key=clave) if mayor_es_mejor else min(resultados, key=clave)


def guardar_modelos(tarea: str, resultados: dict, elegido: str, part: dict, extra: dict | None = None):
    """Guarda TODOS los candidatos (para poder cambiar de modelo en vivo) y marca el elegido."""
    carpeta = MODELS_DIR / part["horizonte"]
    carpeta.mkdir(parents=True, exist_ok=True)
    for nombre, r in resultados.items():
        joblib.dump(
            {
                "tarea": tarea,
                "nombre": nombre,
                "modelo": r["_modelo"],
                "features": part["features"],
                "horizonte": part["horizonte"],
                "umbrales": part["umbrales"],
                "metricas_test": r["test"],
                **(extra or {}).get(nombre, {}),
            },
            carpeta / f"{tarea}__{nombre}.joblib",
        )
    (carpeta / f"{tarea}__ELEGIDO.txt").write_text(elegido, encoding="utf-8")


def cargar_modelo(tarea: str, nombre: str = "auto", horizonte: str = HORIZONTE) -> dict:
    carpeta = MODELS_DIR / horizonte
    if nombre == "auto":
        marca = carpeta / f"{tarea}__ELEGIDO.txt"
        if not marca.exists():
            raise FileNotFoundError(
                f"No hay modelos de '{tarea}' para el horizonte {horizonte}. "
                f"Ejecuta primero: python -m src.ml.{tarea}"
            )
        nombre = marca.read_text(encoding="utf-8").strip()
    ruta = carpeta / f"{tarea}__{nombre}.joblib"
    if not ruta.exists():
        disponibles = sorted(p.stem.split("__")[1] for p in carpeta.glob(f"{tarea}__*.joblib"))
        raise FileNotFoundError(f"No existe el modelo '{nombre}'. Disponibles: {disponibles}")
    return joblib.load(ruta)


def guardar_json(nombre_fichero: str, datos: dict):
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    limpio = _sin_privados(datos)
    (RESULTADOS_DIR / nombre_fichero).write_text(
        json.dumps(limpio, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _sin_privados(obj):
    if isinstance(obj, dict):
        return {k: _sin_privados(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_sin_privados(v) for v in obj]
    return obj

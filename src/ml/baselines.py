"""Baselines sin entrenamiento: el suelo que cualquier modelo tiene que superar.

Uso (desde la raíz del proyecto):
    python -m src.ml.baselines            # horizonte de config.HORIZONTE
    python -m src.ml.baselines --horizonte h1
"""
import argparse

import pandas as pd

from eval.metricas_ml import evaluar_clasificacion, evaluar_regresion
from src.config import HORIZONTE
from src.ml.comun import cargar_particion, guardar_json


def ejecutar_baselines(horizonte: str = HORIZONTE) -> dict:
    part = cargar_particion(horizonte)
    test = part["test"]
    umbral = part["umbrales"]["umbral_pico_MW"]
    y_reg, y_clf = test["demanda_real"], test["es_pico"]

    # Predicciones "ingenuas" permitidas en cada horizonte
    ingenuas = {
        "persistencia_24h": test["demanda_lag_24h"],    # misma hora de ayer
        "persistencia_168h": test["demanda_lag_168h"],  # misma hora hace una semana
    }
    if horizonte == "h1":
        ingenuas = {"persistencia_1h": test["demanda_lag_1h"], **ingenuas}

    resultados = {
        "horizonte": horizonte,
        "particion": {"test_filas": len(test)},
        "umbral_pico_MW": round(umbral, 2),
        "regresion": {n: evaluar_regresion(y_reg, p) for n, p in ingenuas.items()},
        "clasificacion": {
            "siempre_no": evaluar_clasificacion(y_clf, pd.Series(0, index=y_clf.index)),
            **{n: evaluar_clasificacion(y_clf, (p >= umbral).astype(int)) for n, p in ingenuas.items()},
        },
    }
    guardar_json(f"baselines_{horizonte}.json", resultados)
    for n, m in resultados["regresion"].items():
        print(f"  {n:<18} RMSE={m['RMSE']}  R2={m['R2']}")
    for n, m in resultados["clasificacion"].items():
        print(f"  {n:<18} acc={m['accuracy']}  F1={m['f1']}")
    return resultados


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizonte", default=HORIZONTE, choices=["h1", "h24"])
    ejecutar_baselines(ap.parse_args().horizonte)

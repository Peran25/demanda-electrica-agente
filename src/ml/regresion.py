"""Regresión de la demanda horaria con los modelos vistos en clase.

Modelos: lineal, polinómica (grado 2), árbol de decisión y red neuronal (MLP),
más dos ensembles de árboles como referencia (RandomForest, HistGradientBoosting).

Además:
- Pesos aprendidos de la regresión lineal (como en regre_simple.py).
- Regresión simple demanda diaria ~ temperatura (lineal vs polinómica grado 2 y 3),
  para ver la relación en U y sus pesos en unidades físicas.
- Curva de profundidad del árbol (train vs validación) para justificar max_depth.

Uso (desde la raíz del proyecto):
    python -m src.ml.regresion                  # horizonte de config.HORIZONTE
    python -m src.ml.regresion --horizonte h1
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from eval.metricas_ml import evaluar_regresion
from src.config import ANIO_TEST, HORIZONTE, SEED
from src.ml import figuras
from src.ml.comun import cargar_particion, elegir, evaluar_candidatos, guardar_json, guardar_modelos


def candidatos() -> dict:
    return {
        "Lineal": make_pipeline(StandardScaler(), LinearRegression()),
        # Grado 2 sobre ~30 variables = ~500 términos: Ridge evita que los pesos exploten
        "Polinomica_g2": make_pipeline(
            StandardScaler(), PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(), Ridge(alpha=10.0),
        ),
        "Arbol": DecisionTreeRegressor(max_depth=12, min_samples_leaf=20, random_state=SEED),
        "MLP": TransformedTargetRegressor(
            regressor=make_pipeline(
                StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                             max_iter=400, random_state=SEED),
            ),
            transformer=StandardScaler(),  # la red aprende mejor con el objetivo escalado
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=150, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=SEED
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=SEED
        ),
    }


def pesos_lineal(modelo, features: list[str]) -> dict:
    """Pesos de la regresión lineal sobre variables estandarizadas (comparables entre sí)."""
    lr = modelo.named_steps["linearregression"]
    pesos = sorted(zip(features, lr.coef_), key=lambda t: abs(t[1]), reverse=True)
    return {
        "nota": "Pesos sobre variables estandarizadas: MW de cambio por 1 desviación típica.",
        "intercepto_MW": round(float(lr.intercept_), 2),
        "pesos": {f: round(float(w), 2) for f, w in pesos},
    }


def curva_profundidad(part: dict) -> list[dict]:
    feats = part["features"]
    filas = []
    for d in (2, 4, 6, 8, 10, 12, 16, 20, None):
        m = DecisionTreeRegressor(max_depth=d, min_samples_leaf=20, random_state=SEED)
        m.fit(part["fit"][feats], part["fit"]["demanda_real"])
        rmse = lambda df: float(np.sqrt(mean_squared_error(df["demanda_real"], m.predict(df[feats]))))
        filas.append({"max_depth": d if d else "sin_limite",
                      "RMSE_fit": round(rmse(part["fit"]), 1), "RMSE_val": round(rmse(part["val"]), 1)})
    return filas


def regresion_temperatura(part: dict) -> dict:
    """Demanda media diaria de días laborables frente a temperatura media diaria."""
    def diario(df):
        d = df[df["es_laborable"] == 1].copy()
        d["dia"] = pd.to_datetime(d["datetime"].str.slice(0, 10))
        return d.groupby("dia").agg(demanda=("demanda_real", "mean"), temp=("temp_media", "mean"))

    tr, te = diario(part["train"]), diario(part["test"])
    salida = {"n_dias_train": len(tr), "n_dias_test": len(te), "modelos": {}}
    ajustes = {}
    for grado in (1, 2, 3):
        m = make_pipeline(PolynomialFeatures(degree=grado, include_bias=False), LinearRegression())
        m.fit(tr[["temp"]], tr["demanda"])
        pred = m.predict(te[["temp"]])
        lr = m.named_steps["linearregression"]
        pesos = {"w0": round(float(lr.intercept_), 2)}
        pesos.update({f"w{i + 1}": round(float(c), 4) for i, c in enumerate(lr.coef_)})
        nombre = "lineal" if grado == 1 else f"polinomica_g{grado}"
        salida["modelos"][nombre] = {
            "ecuacion": "demanda = " + " + ".join(
                [f"w{i}·T^{i}" if i > 1 else ("w1·T" if i == 1 else "w0") for i in range(grado + 1)]
            ),
            "pesos": pesos,
            "MSE_test": round(float(mean_squared_error(te["demanda"], pred)), 1),
            "R2_test": round(float(r2_score(te["demanda"], pred)), 4),
        }
        ajustes[nombre] = m
    if "polinomica_g2" in ajustes:
        w = salida["modelos"]["polinomica_g2"]["pesos"]
        salida["temperatura_minimo_consumo_C"] = round(-w["w1"] / (2 * w["w2"]), 1)
    figuras.curva_temperatura(tr, te, ajustes)
    return salida


def entrenar_regresion(horizonte: str = HORIZONTE) -> dict:
    part = cargar_particion(horizonte)
    print(f"Regresión [{horizonte}] fit={len(part['fit'])} val={len(part['val'])} "
          f"train={len(part['train'])} test={len(part['test'])} | {len(part['features'])} variables")

    res = evaluar_candidatos(candidatos(), part, "demanda_real", evaluar_regresion)
    elegido = elegir(res, "RMSE", mayor_es_mejor=False)
    guardar_modelos("regresion", res, elegido, part)

    salida = {
        "horizonte": horizonte,
        "criterio_seleccion": "menor RMSE en validación (2023)",
        "mejor_modelo": elegido,
        "particion": {k: len(part[k]) for k in ("fit", "val", "train", "test")},
        "features": part["features"],
        "modelos": {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in res.items()},
        "pesos_lineal": pesos_lineal(res["Lineal"]["_modelo"], part["features"]),
        "curva_profundidad_arbol": curva_profundidad(part),
        "regresion_temperatura": regresion_temperatura(part),
    }

    # Errores del modelo elegido por tipo de día (dónde falla)
    test = part["test"].copy()
    test["pred"] = res[elegido]["_modelo"].predict(test[part["features"]])
    test["err_abs"] = (test["pred"] - test["demanda_real"]).abs()
    test["tipo_dia"] = np.where(test["es_festivo"] == 1, "festivo",
                                np.where(test["es_fin_semana"] == 1, "fin_de_semana", "laborable"))
    salida["error_por_tipo_dia"] = {
        t: {"horas": int(len(g)), "MAE": round(float(g["err_abs"].mean()), 1)}
        for t, g in test.groupby("tipo_dia")
    }
    peores = test.nlargest(5, "err_abs")[["datetime", "demanda_real", "pred", "err_abs", "es_festivo"]]
    salida["peores_horas"] = [
        {"datetime": r.datetime, "real": round(r.demanda_real, 1), "pred": round(r.pred, 1),
         "error_abs": round(r.err_abs, 1), "es_festivo": int(r.es_festivo)}
        for r in peores.itertuples()
    ]
    guardar_json(f"regresion_{horizonte}.json", salida)
    figuras.real_vs_predicho(test, elegido, horizonte, ANIO_TEST)
    print(f"\nElegido por validación: {elegido} | test: {res[elegido]['test']}")
    return salida


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizonte", default=HORIZONTE, choices=["h1", "h24"])
    entrenar_regresion(ap.parse_args().horizonte)

"""Clasificación con los modelos vistos en clase.

1. BINARIA - ¿la hora es "pico crítico"? (demanda >= percentil 95 de train)
   Modelos: regresión logística, árbol, red (MLP) + RandomForest y HistGradientBoosting.
   Clase muy desbalanceada (~3-5 % positivos): se usa class_weight="balanced" donde existe
   y se elige el UMBRAL de probabilidad en validación (2023), nunca en test.

2. MULTICLASE - nivel de demanda: bajo / medio / alto / crítico
   (cortes en los percentiles 25, 75 y 95 de train).
   Modelos: logística multinomial, árbol, red (MLP) y HistGradientBoosting.

Uso (desde la raíz del proyecto):
    python -m src.ml.clasificacion                  # horizonte de config.HORIZONTE
    python -m src.ml.clasificacion --horizonte h1
"""
import argparse

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from eval.metricas_ml import evaluar_clasificacion, evaluar_multiclase
from src.config import HORIZONTE, NOMBRES_NIVEL, PERCENTIL_PICO, SEED
from src.ml import figuras
from src.ml.comun import cargar_particion, elegir, evaluar_candidatos, guardar_json, guardar_modelos


def candidatos_binaria() -> dict:
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
        ),
        "Arbol": DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, class_weight="balanced",
                                        random_state=SEED),
        # MLPClassifier no admite class_weight: se deja así a propósito para ver el efecto
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                          max_iter=400, random_state=SEED),
        ),
        "RandomForest": RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=5,
                                               class_weight="balanced", n_jobs=-1, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, class_weight="balanced", random_state=SEED
        ),
    }


def candidatos_multiclase() -> dict:
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)
        ),
        "Arbol": DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, class_weight="balanced",
                                        random_state=SEED),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                          max_iter=400, random_state=SEED),
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, class_weight="balanced", random_state=SEED
        ),
    }


def barrido_umbral(modelo, X, y) -> tuple[float, list[dict]]:
    """Precision/recall/F1 en validación para umbrales 0.05..0.95; devuelve el de mayor F1."""
    proba = modelo.predict_proba(X)[:, 1]
    filas = []
    for u in np.round(np.arange(0.05, 0.96, 0.05), 2):
        m = evaluar_clasificacion(y, (proba >= u).astype(int))
        filas.append({"umbral": float(u), "precision": m["precision"], "recall": m["recall"], "f1": m["f1"]})
    mejor = max(filas, key=lambda f: (f["f1"], -abs(f["umbral"] - 0.5)))
    return mejor["umbral"], filas


def entrenar_binaria(part: dict) -> dict:
    print("\nBinaria: hora pico crítica")
    res = evaluar_candidatos(candidatos_binaria(), part, "es_pico", evaluar_clasificacion)
    elegido = elegir(res, "f1", mayor_es_mejor=True)

    # Umbral de decisión del modelo elegido: se ajusta con el modelo entrenado en 2021-2022
    # y se evalúa en 2023; luego se aplica tal cual al modelo final sobre 2024.
    feats = part["features"]
    umbral, curva = barrido_umbral(res[elegido]["_modelo_val"], part["val"][feats], part["val"]["es_pico"])
    proba_test = res[elegido]["_modelo"].predict_proba(part["test"][feats])[:, 1]
    test_umbral = evaluar_clasificacion(part["test"]["es_pico"], (proba_test >= umbral).astype(int))

    extra = {n: {"umbral_decision": 0.5} for n in res}
    extra[elegido] = {"umbral_decision": umbral}
    guardar_modelos("clasificacion", res, elegido, part, extra)

    figuras.curva_umbral(curva, umbral, f"clasificacion_umbral_{part['horizonte']}.png")
    figuras.matriz_confusion(
        test_umbral["matriz_confusion"], ["no pico", "pico"],
        f"{elegido}, umbral {umbral:.2f} (test 2024)",
        f"clasificacion_matriz_confusion_{part['horizonte']}.png",
    )
    figuras.barras_metrica(list(res), [res[n]["test"]["f1"] for n in res],
                           "F1 en test 2024 por modelo (umbral 0,5)", "F1",
                           f"clasificacion_f1_modelos_{part['horizonte']}.png", destacar=elegido)

    y_test = part["test"]["es_pico"]
    return {
        "criterio_seleccion": "mayor F1 en validación (2023)",
        "mejor_modelo": elegido,
        "distribucion_test": {"positivos": int(y_test.sum()), "negativos": int((y_test == 0).sum()),
                              "porcentaje_positivos": round(100 * float(y_test.mean()), 2)},
        "distribucion_val": {"positivos": int(part["val"]["es_pico"].sum()),
                             "porcentaje_positivos": round(100 * float(part["val"]["es_pico"].mean()), 2)},
        "modelos_umbral_05": {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in res.items()},
        "umbral_decision": {
            "elegido_en_validacion": umbral,
            "curva_validacion": curva,
            "test_con_umbral_elegido": test_umbral,
        },
    }


def entrenar_multiclase(part: dict) -> dict:
    print("\nMulticlase: nivel de demanda")
    nombres = list(NOMBRES_NIVEL)
    evaluar = lambda y, p: evaluar_multiclase(y, p, nombres)  # noqa: E731
    res = evaluar_candidatos(candidatos_multiclase(), part, "nivel", evaluar)
    elegido = elegir(res, "f1_macro", mayor_es_mejor=True)
    guardar_modelos("multiclase", res, elegido, part)

    figuras.matriz_confusion(res[elegido]["test"]["matriz_confusion"], nombres,
                             f"{elegido}, nivel de demanda (test 2024)",
                             f"multiclase_matriz_confusion_{part['horizonte']}.png")
    cortes = part["umbrales"]["cortes_nivel_MW"]
    return {
        "criterio_seleccion": "mayor F1 macro en validación (2023)",
        "mejor_modelo": elegido,
        "clases": {
            "bajo": f"< {cortes[0]:.0f} MW (P25)",
            "medio": f"{cortes[0]:.0f} - {cortes[1]:.0f} MW (P25-P75)",
            "alto": f"{cortes[1]:.0f} - {cortes[2]:.0f} MW (P75-P95)",
            "critico": f">= {cortes[2]:.0f} MW (P95)",
        },
        "distribucion_test": {nombres[i]: int((part["test"]["nivel"] == i).sum()) for i in range(len(nombres))},
        "modelos": {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in res.items()},
    }


def entrenar_clasificacion(horizonte: str = HORIZONTE) -> dict:
    part = cargar_particion(horizonte)
    print(f"Clasificación [{horizonte}] | umbral pico P{int(PERCENTIL_PICO * 100)} = "
          f"{part['umbrales']['umbral_pico_MW']:.1f} MW")
    salida = {
        "horizonte": horizonte,
        "percentil": PERCENTIL_PICO,
        "umbral_pico_MW": round(part["umbrales"]["umbral_pico_MW"], 2),
        "binaria": entrenar_binaria(part),
        "multiclase": entrenar_multiclase(part),
    }
    guardar_json(f"clasificacion_{horizonte}.json", salida)
    return salida


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizonte", default=HORIZONTE, choices=["h1", "h24"])
    entrenar_clasificacion(ap.parse_args().horizonte)

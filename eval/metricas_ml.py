"""Métricas de evaluación del ML (las vistas en clase).

- Regresión: MSE, RMSE, MAE, MAPE y R².
- Clasificación binaria: matriz de confusión, accuracy, precision, recall y F1.
- Clasificación multiclase: matriz de confusión KxK, accuracy, P/R/F1 por clase y macro.
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
    recall_score,
)


def evaluar_regresion(y_true, y_pred) -> dict:
    """Métricas de regresión sobre demanda horaria (MWh en la hora = MW medios)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MSE": round(mse, 2),
        "RMSE": round(float(np.sqrt(mse)), 2),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "MAPE_%": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100.0), 3),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def evaluar_clasificacion(y_true, y_pred) -> dict:
    """Métricas binarias para detección de hora pico crítica (clase positiva = 1)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "matriz_confusion": cm.tolist(),  # [[TN, FP], [FN, TP]]
    }


def evaluar_multiclase(y_true, y_pred, nombres: list[str]) -> dict:
    """Métricas multiclase: por clase y promedio macro (todas las clases pesan igual)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    etiquetas = list(range(len(nombres)))
    p, r, f, soporte = precision_recall_fscore_support(
        y_true, y_pred, labels=etiquetas, zero_division=0
    )
    por_clase = {
        nombres[i]: {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f[i]), 4),
            "soporte": int(soporte[i]),
        }
        for i in etiquetas
    }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(np.mean(p)), 4),
        "recall_macro": round(float(np.mean(r)), 4),
        "f1_macro": round(float(np.mean(f)), 4),
        "por_clase": por_clase,
        "matriz_confusion": confusion_matrix(y_true, y_pred, labels=etiquetas).tolist(),
        "orden_clases": list(nombres),
    }

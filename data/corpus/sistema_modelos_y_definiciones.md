# Modelos y definiciones del sistema (documentación propia)

## Qué es una hora pico crítica

En este sistema, una hora es pico crítico cuando su demanda media es igual o superior al percentil 95 de la demanda horaria del periodo de entrenamiento (2021-2023). Ese umbral es de 33.930 MW (33.929,8 MW). Por construcción, en el entrenamiento son pico el 5 % de las horas. En 2024 solo lo fueron el 3,02 % (265 de 8.782 horas), porque la demanda de 2024 fue algo menor: hay un desplazamiento de distribución entre años.

Este umbral es una definición estadística propia del proyecto. No es una categoría oficial de Red Eléctrica ni coincide con el periodo tarifario "punta" de la CNMC: una hora puede ser punta tarifaria (P1) sin ser pico crítico, y al revés.

## Niveles de demanda (clasificación multiclase)

| Nivel | Demanda media horaria | Percentiles de entrenamiento |
|---|---|---|
| bajo | menos de 23.510 MW | por debajo de P25 |
| medio | de 23.510 a 30.209 MW | P25 a P75 |
| alto | de 30.209 a 33.930 MW | P75 a P95 |
| critico | 33.930 MW o más | P95 o más |

## Modelos probados

- Regresión (demanda en MW): lineal, polinómica de grado 2, árbol de decisión, red neuronal (MLP), RandomForest y HistGradientBoosting.
- Clasificación binaria (pico crítico sí/no): regresión logística, árbol, red neuronal (MLP), RandomForest y HistGradientBoosting. Como la clase positiva es rara, se usa class_weight="balanced" y el umbral de probabilidad se elige en validación.
- Clasificación multiclase (nivel de demanda): regresión logística multinomial, árbol, red neuronal (MLP) y HistGradientBoosting.

## Cómo se elige el modelo

Cada modelo se entrena con 2021-2022 y se compara en 2023 (validación). Gana el de menor RMSE (regresión), mayor F1 (binaria) o mayor F1 macro (multiclase) en validación. Después se reentrena con 2021-2023 y se mide una sola vez en 2024. El año de test no participa en ninguna decisión.

## Métricas usadas

- Regresión: MSE, RMSE (error típico en MW), MAE (error absoluto medio en MW), MAPE (error porcentual) y R² (proporción de varianza explicada).
- Clasificación: matriz de confusión, accuracy, precision, recall y F1. Con clases desbalanceadas la accuracy engaña: un modelo que dijera siempre "no es pico" acertaría el 97 % de las horas de 2024 sin detectar ningún pico. Por eso el criterio principal es F1.

## Limitaciones conocidas

- La temperatura usada es la observada, no la prevista. En producción solo habría una previsión, así que el error real sería algo mayor.
- Los festivos regionales, los puentes y días especiales como el 24 y el 31 de diciembre no están marcados como festivo nacional, y concentran los mayores errores.
- Los cambios de hora de marzo y octubre generan horas inexistentes o duplicadas. Se resuelven trabajando en UTC.

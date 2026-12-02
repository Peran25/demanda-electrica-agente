---
title: "Agente de predicción y análisis de la demanda eléctrica peninsular"
subtitle: "Trabajo de fin de curso · Modelos de Inteligencia Artificial · Sistemas de Aprendizaje Automático"
author: "Jaime Alcantarilla Perán"
lang: es
---

# 1. Problema y resultado

**Problema.** El sistema eléctrico peninsular tiene que anticipar cuánta electricidad se va a consumir cada
hora, detectar con antelación las horas en las que la demanda será crítica y relacionar esas horas con la
normativa de periodos tarifarios (CNMC) y de operación (Red Eléctrica). Responder a preguntas como *"¿el jueves a
las 20:00 será hora pico y en qué periodo cae?"* exige combinar datos históricos, modelos predictivos y
documentación normativa.

**Solución.** Un **sistema agéntico 100 % local** (Ollama) donde un LLM (`gemma3:4b`) decide en cada paso qué
herramienta usar entre cuatro: datos históricos, un modelo de **regresión**, dos **clasificadores** (binario y
multiclase) y un **RAG** sobre Qdrant con embeddings locales (`nomic-embed-text`). Un validador controla el
formato JSON de cada paso y rechaza respuestas con cifras que no salgan de una herramienta.

**Resultado global** (test = 2024, nunca usado para decidir nada):

| Componente | Resultado | Referencia (baseline) |
|---|---|---|
| Regresión de la demanda del día siguiente (h24), polinómica grado 2 | RMSE 895,6 MW · MAPE 2,43 % · R² 0,951 | Persistencia semanal: RMSE 1.884,5 · R² 0,782 |
| Detección de hora pico crítica (P95), HistGradientBoosting, umbral 0,70 | F1 0,724 · precision 0,681 · recall 0,774 | "Siempre no": accuracy 0,970 con F1 0 |
| Nivel de demanda (4 clases), HistGradientBoosting | F1 macro 0,848 · accuracy 0,897 | – |
| RAG: 6 documentos, 37 fragmentos, 27 consultas de prueba | ⟪PENDIENTE: hit@1 / hit@3 / MRR⟫ | 6 configuraciones de chunking comparadas |
| Agente: 37 preguntas en 7 bloques | ⟪PENDIENTE: acierto global y por bloque⟫ | Versión anterior: 6 preguntas, 5/6 en herramientas |
| Tests automáticos | 18/18 superados | – |

# 2. Arquitectura

```
                       ┌──────────────────────────────────────────────┐
  Usuario ──pregunta──▶│  AGENTE ReAct (src/agent/agente.py)          │
                       │  gemma3:4b · temperature 0 · seed 42         │
                       │  system prompt = reglas + formato + few-shot │
                       └───────┬──────────────────────────▲───────────┘
                    JSON acción│                          │OBSERVACIÓN (JSON)
                       ┌───────▼───────────┐              │
                       │ VALIDADOR         │──formato mal─▶ "corrige"
                       │ formato + cifras  │──cifra inventada─▶ "corrige"
                       └───────┬───────────┘
          ┌────────────────────┼──────────────────────┬────────────────────────┐
          ▼                    ▼                      ▼                        ▼
 consultar_historico   predecir_demanda      clasificar_hora_pico     consultar_normativa
  (CSV procesado)     (regresión ML h24)   (binario + multiclase)   (RAG: Qdrant + nomic)
          │                    │                      │                        │
 data/processed/      models/h24/regresion__*   models/h24/clasif..__*   qdrant_db/ ← data/corpus/
          ▲                    ▲                      ▲
          └──── pipeline: ESIOS + Open-Meteo + Nager.Date → limpieza UTC → features → entrenamiento
```

| Capa | Ficheros | Función |
|---|---|---|
| Datos | `src/data/descarga.py`, `limpieza.py`, `features.py` | Descarga con caché, cruce en UTC y 29 variables candidatas (calendario, temperatura, retardos); 25 se usan en h24 |
| ML | `src/ml/comun.py`, `baselines.py`, `regresion.py`, `clasificacion.py`, `figuras.py` | Protocolo fit/val/test, 6 regresores, 5 clasificadores binarios, 4 multiclase, figuras |
| RAG | `src/rag/chunking.py`, `indexar.py`, `buscar.py` | Chunking por secciones, embeddings con prefijo, Qdrant persistente |
| Agente | `src/agent/prompts.py`, `agente.py`, `herramientas.py`, `validador.py` | Bucle ReAct, 4 herramientas, controles |
| Evaluación | `eval/run_*.py`, `eval/baterias/*.json`, `eval/resultados/` | Baterías reproducibles, informes `.md` |
| Configuración | `src/config.py` | Todo lo que se puede cambiar en vivo y qué hay que relanzar después |

# 3. Cómo funciona el agente

## 3.1 Herramientas y cuándo se usa cada una

| Herramienta | Argumentos | Se usa cuando la pregunta… | Devuelve |
|---|---|---|---|
| `consultar_historico` | `fecha` o `anio` (+`mes`) | pide datos **observados** de un día, mes o año | media, máximo y su momento, mínimo, temperatura media, horas festivas |
| `predecir_demanda` | `fecha_hora` | pide **cuánto** consumirá una hora | predicción, valor real, error absoluto y relativo, temperatura, festivo |
| `clasificar_hora_pico` | `fecha_hora` | pregunta si una hora es **crítica** o su **nivel** | pico sí/no, probabilidad, umbral, nivel (bajo/medio/alto/crítico), valor real |
| `consultar_normativa` | `consulta` | pregunta por **periodos, peajes, récords, SRAD** o definiciones del sistema | los 3 fragmentos más parecidos, con su fuente y score |

Todas validan los argumentos y el rango de fechas (2021-01-08 23:00 → 2024-12-31 23:00) y, en lugar de fallar,
devuelven un `error` con instrucciones, para que el agente pueda corregirse o explicar la limitación.

## 3.2 Flujo de una consulta, paso a paso

| Paso | Qué ocurre | Control |
|---|---|---|
| 1 | Se envían al LLM el system prompt (reglas, formato JSON, descripción de herramientas y 4 ejemplos) y la pregunta | `PROMPT_VARIANTE` |
| 2 | El LLM devuelve `{"accion": ..., "argumentos": ...}` o `{"accion": "responder", ...}` | – |
| 3 | `validar_salida_llm` extrae el JSON (aunque venga en un bloque markdown) y comprueba la acción y los argumentos | Si falla, se devuelve "ERROR DE FORMATO" y se repite |
| 4 | Si es una herramienta, se ejecuta en local. Una llamada repetida con los mismos argumentos no se ejecuta otra vez y se avisa al LLM | Captura de errores y aviso de repetición |
| 5 | El resultado vuelve como `OBSERVACIÓN` con un recordatorio: "si falta alguna parte, invoca otra herramienta" | Regla de preguntas compuestas |
| 6 | Si responde, `validar_respuesta_final` comprueba que no haya plantillas sin rellenar y que **toda cifra ≥ 1.000 aparezca en alguna observación** (tolerancia del 0,5 %) | Rechazo anti-alucinación, una vez |
| 7 | Se devuelve la respuesta con la **traza completa**: salida del LLM, herramienta, argumentos y resultado de cada paso | Límite de 6 pasos |

**Ejemplo real** (salidas de las herramientas con los modelos del repositorio): *"Para el 2024-01-11 20:00
predice la demanda, dime si es hora pico y qué periodo del 2.0TD le corresponde"*:
1. `predecir_demanda` → 36.674,1 MW predichos (38.012,2 reales).
2. `clasificar_hora_pico` → pico sí, p = 0,9964, nivel crítico.
3. `consultar_normativa("periodo punta 2.0TD")` → "Punta (P1): de 10:00 a 14:00 y de 18:00 a 22:00".
4. Respuesta: jueves laborable a las 20:00, periodo punta P1.

# 4. Decisiones principales

El detalle y la evidencia de cada decisión están en `docs/DECISIONES.md`. Resumen:

| Ámbito | Decisión | Motivo en una línea |
|---|---|---|
| Horizonte | h24 (día siguiente) | Con h1, la persistencia ya da R² = 0,90: el modelo apenas aportaba |
| Evaluación | Validación 2023 para elegir y test 2024 para informar | Elegir mirando el test inflaba las cifras de la versión anterior |
| Regresión | Polinómica grado 2 | Mejor RMSE en validación, interpretable, entrena en 0,4 s |
| Clasificación | HistGradientBoosting con umbral 0,70 | Mejor F1 en validación; el umbral reduce las falsas alarmas un 25 % |
| Métrica de clasificación | F1 y matriz de confusión | Con un 3 % de positivos, la accuracy del clasificador trivial es del 97 % |
| Chunking | Secciones markdown, 600/80, con cabecera | Una regla normativa por fragmento, sin perder el contexto |
| Embeddings | nomic-embed-text con prefijos de tarea | Local, en español y con contexto largo |
| LLM | gemma3:4b, T = 0, seed = 42 | Corre en CPU; formato JSON estable y reproducible |
| Prompt | Reglas + formato + few-shot | Corrige el fallo de preguntas compuestas de la versión anterior |

# 5. Resultados de ML

**Regresión (h24, test 2024)**

| Modelo | RMSE (MW) | MAE (MW) | MAPE | R² |
|---|---|---|---|---|
| Persistencia 168 h | 1.884,5 | 1.230,4 | 4,61 % | 0,782 |
| Lineal | 1.284,5 | 957,2 | 3,69 % | 0,899 |
| **Polinómica g2** | **895,6** | **638,8** | **2,43 %** | **0,951** |
| Árbol | 1.136,5 | 768,5 | 2,91 % | 0,921 |
| MLP | 915,6 | 627,8 | 2,39 % | 0,949 |
| HistGradientBoosting | 819,9 | 569,8 | 2,16 % | 0,959 |

![Demanda real frente a predicha en dos semanas de 2024](figuras/regresion_real_vs_predicho_h24.png){width=95%}

**Clasificación binaria (hora pico, test 2024, 265 positivos de 8.782)**

| Modelo | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Siempre "no" | 0,970 | 0 | 0 | 0 |
| Regresión logística | 0,955 | 0,394 | 0,909 | 0,550 |
| Árbol | 0,965 | 0,454 | 0,785 | 0,575 |
| MLP | 0,981 | 0,681 | 0,676 | 0,678 |
| **HistGradientBoosting (umbral 0,70)** | **0,982** | **0,681** | **0,774** | **0,724** |

**Multiclase (nivel de demanda)**: HistGradientBoosting, F1 macro 0,848. Todos los errores se producen entre
niveles vecinos.

![Matriz de confusión multiclase](figuras/multiclase_matriz_confusion_h24.png){width=55%}

# 6. Evaluación del agente y del RAG

| Prueba | Script | Resultado |
|---|---|---|
| Recuperación del RAG (27 consultas, 6 configuraciones + ablación de prefijos) | `eval/run_rag.py` | ⟪PENDIENTE⟫ |
| Batería del agente (37 preguntas, 7 bloques, causa de cada fallo) | `eval/run_bateria.py` | ⟪PENDIENTE⟫ |
| Prompting: base / base + CoT / few-shot | `eval/run_prompting.py` | ⟪PENDIENTE⟫ |
| Temperature y seed (5 configuraciones × N repeticiones) | `eval/run_experimento_params.py` | ⟪PENDIENTE⟫ |
| Escenarios: típico, sin contexto, malintencionado o ambiguo, caso límite del ML, peor error | `docs/MEDICION.md` §5 | Salidas de herramientas documentadas; capturas ⟪PENDIENTE⟫ |

# 7. Limitaciones y mejoras

| Limitación | Efecto medido | Mejora propuesta |
|---|---|---|
| Solo festivos **nacionales** | MAE en festivos de 1.154 MW (frente a 644 en laborables); peores errores el lunes después de Reyes, en Nochebuena y el Lunes de Pascua | Festivos autonómicos ponderados por población y marca de "día después de festivo" |
| Temperatura observada y no prevista | El error real sería algo mayor | Usar previsiones meteorológicas archivadas |
| El binario y el multiclase pueden discrepar junto al umbral | Caso 2024-01-15 14:00 | Derivar "crítico" de la probabilidad del binario |
| Solo hay datos hasta 2024 | Sin predicciones de fechas futuras | Descarga incremental y reentreno periódico |
| LLM de 4B en CPU | Latencia de decenas de segundos por pregunta | Un modelo de 7B con GPU, o caché de respuestas |

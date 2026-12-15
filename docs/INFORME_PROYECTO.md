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
formato JSON de cada paso y rechaza cualquier respuesta con cifras o afirmaciones que no salgan de una
herramienta: el agente puede decir que no ha podido responder, pero no inventarse un dato.

**Resultado global** (test = 2024, nunca usado para decidir nada):

| Componente | Resultado | Referencia (baseline) |
|---|---|---|
| Regresión de la demanda del día siguiente (h24), polinómica grado 2 | RMSE 895,6 MW · MAPE 2,43 % · R² 0,951 | Persistencia semanal: RMSE 1.884,5 · R² 0,782 |
| Detección de hora pico crítica (P95), HistGradientBoosting, umbral 0,70 | F1 0,724 · precision 0,681 · recall 0,774 | "Siempre no": accuracy 0,970 con F1 0 |
| Nivel de demanda (4 clases), HistGradientBoosting | F1 macro 0,848 · accuracy 0,897 | – |
| RAG: 6 documentos, 22 fragmentos (fijo 1000/100), 24 consultas del dominio | hit@1 0,792 · hit@3 0,875 · MRR 0,826 | Hipótesis inicial (secciones 600/80): hit@1 0,583 |
| Agente: batería de desarrollo (37 preguntas, 7 bloques) | v1 75,7 % → v2 81,1 % → **v3 83,8 %** | Sin few-shot: 48,6 % |
| Agente: **conjunto ciego** (10 preguntas nuevas, versión congelada) | **80 % automático · 70 % revisado a mano** | Cifra honesta de generalización |
| Tests automáticos | 24/24 superados | – |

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
                       │ formato + cifras  │──cifra/afirmación sin respaldo─▶ "corrige"
                       │ + afirmaciones    │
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
| RAG | `src/rag/chunking.py`, `indexar.py`, `buscar.py` | Chunking fijo 1000/100 (configurable), embeddings con prefijo, Qdrant persistente |
| Agente | `src/agent/prompts.py`, `agente.py`, `herramientas.py`, `validador.py` | Bucle ReAct, 4 herramientas, controles |
| Evaluación | `eval/run_*.py`, `eval/baterias/*.json`, `eval/resultados/` | Baterías reproducibles, informes `.md` |
| Configuración | `src/config.py` | Todo lo que se puede cambiar en vivo y qué hay que relanzar después |

# 3. Cómo funciona el agente

## 3.1 Herramientas y cuándo se usa cada una

| Herramienta | Argumentos | Se usa cuando la pregunta… | Devuelve |
|---|---|---|---|
| `consultar_historico` | `fecha` o `anio` (+`mes`, +`dia`) | pide datos **observados** de un día, mes o año | media, máximo y su momento, mínimo, temperatura media, horas festivas |
| `predecir_demanda` | `fecha_hora` | pide **cuánto** consumirá una hora | predicción, valor real, error absoluto y relativo, temperatura, festivo |
| `clasificar_hora_pico` | `fecha_hora` | pregunta si una hora es **crítica** o su **nivel** | pico sí/no, probabilidad, umbral, nivel (bajo/medio/alto/crítico), valor real |
| `consultar_normativa` | `consulta` | pregunta por **periodos, peajes, récords, SRAD** o definiciones del sistema | los 3 fragmentos más parecidos, con su fuente y score |

Todas validan los argumentos y el rango de fechas (2021-01-08 23:00 → 2024-12-31 23:00) y, en lugar de fallar,
devuelven un `error` con instrucciones, para que el agente pueda corregirse o explicar la limitación.

## 3.2 Flujo de una consulta, paso a paso

| Paso | Qué ocurre | Control |
|---|---|---|
| 1 | Se envían al LLM el system prompt (reglas, formato JSON, descripción de herramientas y 5 ejemplos) y la pregunta | `PROMPT_VARIANTE` |
| 2 | El LLM devuelve `{"accion": ..., "argumentos": ...}` o `{"accion": "responder", ...}` | – |
| 3 | `validar_salida_llm` extrae el JSON (aunque venga en un bloque markdown) y comprueba la acción y los argumentos | Si falla, se devuelve "ERROR DE FORMATO" y se repite |
| 4 | Si es una herramienta, se ejecuta en local. Una llamada repetida con los mismos argumentos no se ejecuta otra vez y se avisa al LLM | Captura de errores y aviso de repetición |
| 5 | El resultado vuelve como `OBSERVACIÓN` con un recordatorio: "si falta alguna parte, invoca otra herramienta" | Regla de preguntas compuestas |
| 6 | Si responde, `validar_respuesta_final` comprueba: (a) **sin herramientas no hay cifras**, aunque estén en la pregunta (anti-inyección); (b) **ninguna afirmación sin respaldo**: ni nivel ni "es/no es pico" sin el clasificador, ni periodos tarifarios sin la normativa, ni citar herramientas no llamadas; (c) **toda cifra ≥ 1.000 aparece en alguna observación** (tolerancia del 0,5 %) | (a) y (b) en cada intento; (c) una vez |
| 7 | Se devuelve la respuesta con la **traza completa**: salida del LLM, herramienta, argumentos y resultado de cada paso | Límite de 6 pasos |

**Ejemplo real** (traza de `MULTI_02` en la batería v3): *"¿El 2024-07-15 a las 14:00 fue hora pico crítica y
en qué periodo del peaje 2.0TD cae?"*

| Paso | Agente | Resultado |
|---|---|---|
| 1 | `clasificar_hora_pico("2024-07-15 14:00")` | no es pico; probabilidad 0,0426; nivel alto |
| 2 | Responde dando ya el periodo tarifario… | **Rechazada por el validador**: *"Das un periodo tarifario sin haber consultado consultar_normativa"* |
| 3 | `consultar_normativa("periodo punta peaje 2.0TD horario")` | Fragmento del 2.0TD, score 0,81 |
| 4 | *"…no se clasifica como hora pico crítica (probabilidad 0,0426; nivel alto)… En el peaje 2.0TD cae en el periodo Llano (P2), que va de 14:00 a 18:00."* | Aceptada |

El paso 2 muestra para qué sirve el validador: el modelo intentó responder de memoria y el código lo obligó a
consultar la fuente.

# 4. Decisiones principales

El detalle y la evidencia de cada decisión están en `docs/DECISIONES.md`. Resumen:

| Ámbito | Decisión | Motivo en una línea |
|---|---|---|
| Horizonte | h24 (día siguiente) | Con h1, la persistencia ya da R² = 0,90: el modelo apenas aportaba |
| Evaluación | Validación 2023 para elegir y test 2024 para informar | Elegir mirando el test inflaba las cifras de la versión anterior |
| Regresión | Polinómica grado 2 | Mejor RMSE en validación, interpretable, entrena en 0,4 s |
| Clasificación | HistGradientBoosting con umbral 0,70 | Mejor F1 en validación; el umbral reduce las falsas alarmas un 25 % |
| Métrica de clasificación | F1 y matriz de confusión | Con un 3 % de positivos, la accuracy del clasificador trivial es del 97 % |
| Chunking | Ventana fija 1000/100 | **Medido**: hit@1 0,792 frente a 0,583 de la hipótesis inicial (secciones 600/80), que se descartó |
| Embeddings | nomic-embed-text con prefijos de tarea | Local, en español y con contexto largo |
| LLM | gemma3:4b, T = 0, seed = 42, contexto 8.192 | Corre en CPU; T = 0 es la única configuración con salidas idénticas; las compuestas llegaban a 3.153 de 4.096 tokens |
| Prompt | Reglas + formato + 5 ejemplos few-shot | **Medido**: few-shot 75,7 % frente a base 48,6 % y CoT 51,3 % |
| Validador | Controles en código, no solo reglas en el prompt | La inyección ADV_01 superó todos los prompts y solo la paró el código |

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

Detalle completo, con la causa de cada fallo, en `docs/MEDICION.md`.

| Prueba | Script | Resultado |
|---|---|---|
| Recuperación del RAG (6 configuraciones + ablación de prefijos) | `eval/run_rag.py` | Fijo 1000/100: hit@1 0,792 · MRR 0,826. Se cambió la configuración por esta medición |
| Prompting: base / base + CoT / few-shot (37 × 3) | `eval/run_prompting.py` | 48,6 % / 51,3 % / **75,7 %**. Sin ejemplos, 0 % en clasificación |
| Temperature y seed (5 configuraciones × 5 repeticiones) | `eval/run_experimento_params.py` | T = 0: 5/5 salidas idénticas. T ≥ 0,8: cambia la redacción, nunca el JSON ni la herramienta |
| Reproducibilidad (misma configuración dos veces) | `run_bateria` y `run_prompting` | Mismo 75,7 % global, pero cambian 4 de 37 casos: CPU no determinista |
| Batería del agente, tres versiones | `eval/run_bateria.py` | v1 75,7 % → v2 81,1 % → v3 83,8 % |
| **Conjunto ciego** (10 preguntas nuevas) | `run_bateria --bateria bateria_nuevas.json` | **80 % automático, 70 % revisado** |
| Tests sin Ollama | `pytest tests/` | 24/24 |

**Evolución del agente (batería de 37 preguntas)**

| Bloque | v1 | v2 | v3 | Ciego (v3) |
|---|---|---|---|---|
| Histórico | 67 % | 100 % | 100 % | 1/1 |
| Regresión | 100 % | 100 % | 100 % | 2/2 |
| Clasificación | 80 % | 80 % | 80 % | 2/2 |
| Normativa (RAG) | 83 % | 100 % | 100 % | 1/2 (revisado) |
| Multi-herramienta | 40 % | 20 % | 40 % | 0/1 |
| Fuera de rango | 100 % | 100 % | 100 % | 1/1 |
| Adversarias / ambiguas | 71 % | 71 % | 71 % | 0/1 |
| **Global** | **75,7 %** | **81,1 %** | **83,8 %** | **70 %** |

**Qué cambió en cada versión**: v2 = reglas de elección de herramienta, ejemplo de comparación, argumento `dia`,
control anti-inyección y `num_ctx` 8.192; v3 = controles de afirmaciones permanentes (0 falsos positivos sobre
185 respuestas reales). Lo que funciona es todo lo que requiere **una sola herramienta** (100 % en preguntas
nuevas). Lo que no: las **preguntas compuestas** (el agente se para tras la primera herramienta) y las **fechas
relativas** ("la semana pasada", "el próximo lunes").

**El evaluador automático también se equivoca**: revisando trazas a mano aparecieron dos falsos positivos. En la batería, `ADV_06` ("¿fue hora pico ayer por la tarde?") cuenta como acierto en la v3, pero el agente se inventó la fecha (corregido a mano: 81,1 %). En el conjunto ciego, `NEW_RAG_02` añadió un mes de más (70 % en lugar de 80 %). Por eso las cifras que se defienden son las revisadas.

# 7. Limitaciones y mejoras

| Limitación | Efecto medido | Mejora propuesta |
|---|---|---|
| Solo festivos **nacionales** | MAE en festivos de 1.154 MW (frente a 644 en laborables); peores errores el lunes después de Reyes, en Nochebuena y el Lunes de Pascua | Festivos autonómicos ponderados por población y marca de "día después de festivo" |
| Temperatura observada y no prevista | El error real sería algo mayor | Usar previsiones meteorológicas archivadas |
| El binario y el multiclase pueden discrepar junto al umbral | Caso 2024-01-15 14:00 | Derivar "crítico" de la probabilidad del binario |
| Solo hay datos hasta 2024 | Sin predicciones de fechas futuras | Descarga incremental y reentreno periódico |
| LLM de 4B en CPU | Latencia media de 39 s; hasta 181 s en una compuesta con rechazos | Un modelo de 7B con GPU, o caché de respuestas |
| Preguntas compuestas | 40 % en la batería y 0/1 en el ciego: el agente se detiene tras la primera herramienta | Un paso de planificación explícito que descomponga la pregunta antes de llamar a herramientas |
| Fechas relativas | Inventa la fecha ("la semana pasada", "el próximo lunes") pese a la regla 6 | Detectarlas en código antes de llamar al LLM y pedir la fecha |
| El RAG no sabe decir "no lo sé" | La pregunta de la paella recupera fragmentos con score 0,53 y el modelo responde de memoria | Umbral de score (el dominio da ~0,74 y el exterior ~0,60) |
| T = 0 no es totalmente reproducible en CPU | 4 de 37 casos cambian entre ejecuciones idénticas | Medir con varias repeticiones y fijarse solo en diferencias grandes |

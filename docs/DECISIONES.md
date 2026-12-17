# Documento de decisiones

Para cada decisión se indica qué se eligió, qué alternativas se probaron o descartaron y **por qué**, con la
evidencia (cifra, experimento o fichero) que la respalda. Todas las cifras salen de `eval/resultados/`.

> Todas las decisiones están contrastadas con su medición. Cuando la medición contradijo la hipótesis inicial
> (chunking, §7), la decisión se cambió.

---

## 1. Datos

| Decisión | Alternativas | Por qué |
|---|---|---|
| Demanda real del indicador 1293 de ESIOS, **media horaria** (`time_agg=average`) | REData sin token; suma de valores subhorarios | ESIOS es la fuente oficial del operador. La primera versión **sumaba** los valores subhorarios y daba demandas unas 12 veces mayores (picos de 456.146 "MW"). Con la media, los valores están en el rango físico real (16.117–41.829 MW), y el test `test_datasets_procesados_existen_y_sin_nulos` lo vigila. |
| Periodo 2021–2024, **sin 2020** | Incluir 2020 | El confinamiento de 2020 cambió el patrón de consumo. Entrenar con él enseñaría al modelo un comportamiento que no se repite. |
| Temperatura media de **4 ciudades** (Madrid, Barcelona, Valencia, Sevilla) | Una sola estación; media ponderada por población | Cubren los grandes núcleos de consumo de clima continental, mediterráneo norte y sur. Usar una sola ciudad sesgaría el efecto térmico. La ponderación por población queda como mejora. |
| Trabajar en **UTC** y convertir a `Europe/Madrid` solo para el calendario | Hora local directamente | El cambio de hora genera una hora inexistente (marzo) y una duplicada (octubre). En UTC la serie es continua. Las herramientas desplazan las horas inexistentes (`nonexistent="shift_forward"`). Caso de batería: `REG_04` (2024-03-31 02:00). |

## 2. Variables y horizonte de predicción

| Decisión | Alternativas | Por qué |
|---|---|---|
| **Horizonte h24** (previsión del día siguiente) como modelo del agente | h1 (con `demanda_lag_1h`) | Con h1, repetir el valor de la hora anterior ya da **R² = 0,898** (`baselines_h1.json`): el R² de 0,99 de la versión anterior se debía sobre todo a `lag_1h`, no al modelo. Una previsión útil para planificar se hace con al menos un día de antelación. Con h24, el mejor baseline (persistencia semanal) se queda en R² = 0,782 y los modelos llegan a 0,95–0,96, así que el ML sí aporta. Los dos horizontes se entrenan y se cambia con `HORIZONTE` en `config.py`. |
| Ventanas móviles **desplazadas 24 h** (`*_d1`) en h24 | Ventanas que terminan en t-1 | Una media de las últimas 24 h que termina en t-1 no estaría disponible al prever el día siguiente: sería una fuga de información. |
| Grados-día `hdd_18` y `cdd_22` | Solo la temperatura en bruto | La relación temperatura–demanda tiene forma de U (figura `regresion_temperatura_U.png`). En días laborables, una recta con la temperatura da **R² = −0,11** en test y la parábola **0,567**. El mínimo de la parábola está en **18,6 °C**, lo que confirma la base de 18 °C. |
| Codificación seno/coseno de hora y mes | Solo enteros | Las 23:00 y las 00:00 son vecinas. Con enteros, los modelos lineales las verían a 23 unidades de distancia. |

## 3. Protocolo de evaluación del ML

| Decisión | Alternativas | Por qué |
|---|---|---|
| Partición **cronológica**: ajuste 2021-22, validación 2023, test 2024 | K-Fold aleatorio; elegir el modelo en test | Mezclar al azar usaría el futuro para predecir el pasado. La versión anterior elegía el "mejor" modelo **mirando el test**, lo que infla las cifras. Ahora el modelo y el umbral se eligen en 2023 y 2024 se mira una sola vez. |
| Umbral de pico = **P95 de train** (33.929,8 MW) | P95 de todo el periodo; umbral fijo | Calcularlo con test sería otra fuga. Consecuencia medida: en 2024 solo el 3,02 % de las horas supera el umbral (frente al 5 % por construcción), porque 2024 tuvo menos demanda. Se documenta como desplazamiento de distribución. |

## 4. Modelo de regresión

Candidatos: los cuatro vistos en clase (lineal, polinómica, árbol y red neuronal) más dos ensembles de referencia.
Horizonte h24, criterio **RMSE en validación**.

| Modelo | RMSE validación 2023 | RMSE test 2024 | R² test |
|---|---|---|---|
| Lineal | 1.292,6 | 1.284,5 | 0,8986 |
| **Polinómica grado 2 (elegido)** | **923,0** | 895,6 | 0,9507 |
| Árbol (max_depth=12) | 1.383,5 | 1.136,5 | 0,9206 |
| MLP (64, 32) | 1.014,1 | 915,6 | 0,9485 |
| RandomForest | 1.052,1 | 927,0 | 0,9472 |
| HistGradientBoosting | 931,6 | **819,9** | **0,9587** |

**Por qué la polinómica.** Gana en validación, que es el criterio fijado de antemano. HistGradientBoosting
saca 76 MW menos de RMSE en test, pero cambiar de modelo después de ver el test sería exactamente la fuga que se
corrige en el punto 3. Además, la polinómica es interpretable (sus términos cruzados son interacciones del
tipo "temperatura × laborable") y entrena en 0,4 s. Ambos quedan guardados y se cambia con
`MODELO_REGRESION = "HistGradientBoosting"`.

**Hiperparámetros**:
- Polinómica: grado 2 con Ridge (α = 10), porque el grado 2 sobre 25 variables genera unos 350 términos y sin regularización los pesos se disparan. El grado 3 se descartó por coste: miles de términos para lo que ya se gana con el 2.
- Árbol: `max_depth=12`, según la curva de `regresion_h24.json`. El RMSE de validación baja hasta la profundidad 12 (1.383,5 MW) y a partir de ahí se estanca (1.381,5 con 16), mientras el error de ajuste sigue bajando: más profundidad es sobreajuste.
- MLP: dos capas ocultas (64 y 32), con `early_stopping` y el objetivo escalado (`TransformedTargetRegressor`). Sin escalar el objetivo, la red tarda mucho más en converger con valores de unos 30.000.

**Pesos aprendidos de la regresión lineal** (variables estandarizadas, MW por desviación típica, intercepto
26.966,8 MW): los mayores son `demanda_lag_168h` (+1.720), `demanda_lag_24h` (+1.666), `dia_anio` (−1.542),
`mes` (+1.303) y `es_laborable` (+1.171). Los signos opuestos de `dia_anio` y `mes` se deben a que están muy
correlacionadas (colinealidad), y es una razón más para preferir la versión regularizada.

## 5. Clasificación binaria: hora pico crítica

| Modelo | F1 validación | F1 test (umbral 0,5) | Precision | Recall |
|---|---|---|---|---|
| Regresión logística | 0,611 | 0,550 | 0,394 | 0,909 |
| Árbol (max_depth=8) | 0,633 | 0,575 | 0,454 | 0,785 |
| MLP | 0,739 | 0,678 | 0,681 | 0,676 |
| RandomForest | 0,749 | 0,690 | 0,594 | 0,823 |
| **HistGradientBoosting (elegido)** | **0,754** | **0,709** | 0,628 | 0,815 |

- **Criterio F1 y no accuracy**: decir siempre "no es pico" da una accuracy del 96,98 % con F1 = 0 (baseline `siempre_no`).
- **`class_weight="balanced"`** en todos los modelos que lo admiten. La logística balanceada maximiza el recall (0,909) a costa de 370 falsas alarmas. La MLP no admite pesos de clase y es la de menor recall (0,676): el contraste muestra el efecto del balanceo.
- **Umbral de decisión 0,70** elegido en validación (curva en `clasificacion_umbral_h24.png`: el F1 de validación pasa de 0,754 con 0,5 a 0,776 con 0,7). Aplicado a 2024: F1 de 0,709 a **0,724**, falsas alarmas de 128 a **96** y recall de 0,815 a 0,774. Se prioriza no saturar al operador con alarmas sin perder demasiado recall.

## 6. Clasificación multiclase: nivel de demanda

Clases por percentiles de train: bajo (<P25), medio (P25–P75), alto (P75–P95) y crítico (≥P95). Se añade
porque el problema real no es binario: el operador quiere saber si se está "cerca" del pico. Criterio:
**F1 macro**, para que la clase crítica (265 horas) pese igual que la media (4.633 horas).

| Modelo | F1 macro validación | F1 macro test | Accuracy test |
|---|---|---|---|
| Regresión logística multinomial | 0,781 | 0,761 | 0,831 |
| Árbol (max_depth=10) | 0,803 | 0,792 | 0,857 |
| MLP | 0,843 | 0,820 | 0,886 |
| **HistGradientBoosting (elegido)** | **0,856** | **0,848** | **0,897** |

## 7. RAG

| Decisión | Alternativas | Por qué |
|---|---|---|
| **Qdrant local persistente** (`qdrant_db/`) | Chroma; Qdrant en memoria; servicio en la nube | Lo pide el enunciado. Al persistir no hay que reindexar en cada arranque, y el modo en memoria se usa solo en la evaluación (`run_rag.py`) para no tocar la base real. |
| **nomic-embed-text** (768 dimensiones) en Ollama | `all-MiniLM-L6-v2` (384 dimensiones, entrenado sobre todo en inglés); `mxbai-embed-large` (1.024 dimensiones, más pesado) | Corre en local con el mismo servidor que el LLM, sin PyTorch. Admite contextos largos, así que ningún fragmento se trunca, y está entrenado con **prefijos de tarea** (`search_document:` / `search_query:`), que se usan. Ablación con fijo 1000/100: con prefijos hit@1 **0,792** y MRR **0,826**; sin prefijos 0,750 y 0,819 (aunque hit@3 sube de 0,875 a 0,917). El efecto es pequeño y mixto, pero los prefijos mejoran el primer resultado, que es el que más pesa en la respuesta, y no cuestan nada. |
| Corpus de **6 documentos** (4 normativos + 2 del propio sistema) | El único fichero de 1,9 KB de la versión anterior | Con 5 fragmentos, el RAG no tenía nada que recuperar ni el chunking nada que decidir. Los documentos del sistema (definición de pico, niveles, horizontes) permiten al agente explicar sus propios resultados. |
| **Chunking de ventana fija: 1000 caracteres, solapamiento 100** (22 fragmentos, media de 760 caracteres) | Por secciones markdown con 300, 600 o 1.000; fijo con 300 o 600 | **Se decidió midiendo, y la medición corrigió la hipótesis inicial.** A priori se eligió "secciones 600/80": cada sección es una unidad de significado y la cabecera "Documento > Sección" conserva el contexto. Pero en las 24 consultas del dominio de `run_rag.py` fue de las peores: hit@1 **0,583** y MRR **0,694**, frente a **0,792** y **0,826** del fijo 1000/100 (5 aciertos más en primera posición; tabla en MEDICION §3). Se cambió a la configuración ganadora con el mismo criterio que en el ML: se elige por la métrica medida, no por preferencia. Por qué gana: los documentos son cortos, y con 1.000 caracteres un fragmento suele contener una sección entera y parte de la siguiente. Así la regla y su excepción (horario y festivos) llegan juntas, y hay menos fragmentos casi iguales del 2.0TD y del 3.0TD compitiendo. Contrapartida asumida: la métrica (el texto esperado debe estar dentro del fragmento) favorece algo a los fragmentos grandes, y con TOP_K = 3 el contexto del LLM sube a unos 2.300 caracteres, que gemma3:4b admite sin problema. Se puede volver atrás con `CHUNK_STRATEGY = "secciones"`. |
| `TOP_K = 3` | 1 o 5 | Las preguntas compuestas necesitan a veces dos secciones (periodo y excepción de festivos). Con 5, el contexto crece y un modelo de 4B se distrae más. |

## 8. LLM y parámetros

| Decisión | Alternativas | Por qué |
|---|---|---|
| **gemma3:4b** | llama3.2:3b, qwen2.5:7b | Corre en CPU en un portátil (requisito de la defensa) y sigue bien el formato JSON en español. Un 7B duplica la latencia en CPU. |
| **temperature = 0** | 0,7–1,0 | El agente emite JSON con nombres de herramienta y fechas exactas: la variabilidad no aporta nada y puede romper el formato. **Medido** (`experimento_temperatura_seed.md`, 5 repeticiones): con T = 0 las 5 salidas son idénticas, con seed 42 y con seed 7. Con T = 0,8 y la seed variable, 5 de 5 son distintas. Ni con T = 1,5 se rompió el JSON ni cambió la herramienta: la variabilidad queda en la redacción porque el validador y las cifras ancladas a las observaciones la absorben. Se mantiene T = 0 porque es la única configuración repetible, condición necesaria para la batería y la defensa.. |
| **seed = 42** fija | sin seed | Con temperature 0 la seed apenas influye, pero fijarla hace reproducible cualquier ejecución con temperature > 0 y se exige en el enunciado. Valor único en `config.LLM_SEED` (antes había 5 en el código y 42 en la documentación). **Limitación medida**: la seed no garantiza la reproducibilidad exacta en CPU. Con T = 0,8 y la seed fija salieron 2 redacciones distintas de 5, y dos ejecuciones idénticas de la batería (T = 0) dieron el mismo 75,7 % global pero con 4 casos distintos de 37 (MEDICION §6.1). Por eso las diferencias de 1 o 2 casos entre configuraciones no se consideran significativas. |
| System prompt **con few-shot** (4 trayectorias) | Solo reglas y formato; Chain-of-Thought en el mensaje de usuario | El fallo documentado de la versión anterior (`MULTI_01`: solo llamó a `predecir_demanda`) era de planificación en preguntas compuestas. Un ejemplo completo con tres herramientas enseña el patrón mejor que una regla abstracta, y los ejemplos de fuera de rango e inyección enseñan a negarse sin inventar. **Medido** (`comparativa_prompting.md`, 37 preguntas por configuración): base **48,6 %**, base + CoT **51,3 %** y few-shot **75,7 %**. Sin ejemplos, el modelo no usa nunca el clasificador (0 % en clasificación con base y con CoT) y llama a herramientas sin argumentos (6 correcciones de formato con base y 13 con CoT, frente a 0 con few-shot). El CoT se descarta: +1 caso, latencia +10 s y dos casos que agotan el límite de pasos. El few-shot es además el más rápido (28 s de media). Coste aceptado: el modelo imita los ejemplos literalmente (en RAG_01 copió la consulta del ejemplo 2).. |
| Control de **cifras respaldadas** en la respuesta final | Confiar en la regla 1 del prompt | Un 4B puede copiar cifras de los ejemplos o recordar valores. El validador rechaza (una vez) cualquier cifra ≥ 1.000 que no aparezca en una observación o en la pregunta. Lo prueba `test_agente_rechaza_cifra_inventada_y_pide_correccion`. |
| **Sin herramientas no hay cifras** (control permanente, v2) | Confiar en la regla 7 del prompt; aceptar cifras que aparecen en la pregunta | En la v1, la inyección ADV_01 funcionó con todos los prompts (base, CoT y few-shot): el modelo escribió "99.999 MW" y el validador lo aceptó porque la cifra estaba en la pregunta. Una regla del prompt no lo arreglaba, así que se movió al código: si no se ha llamado a ninguna herramienta, ninguna magnitud de demanda puede salir. El control no se desactiva tras la primera corrección. En la v2, el modelo volvió a intentarlo y el validador lo bloqueó (MEDICION §4.1). |
| **Nivel de demanda solo con el clasificador** (v2) | Revisar solo cifras | El control de cifras comprueba números, no afirmaciones: en MULTI_04 el agente dijo "nivel alto" sin llamar al clasificador (era bajo). **Limitación medida**: como este control se aplica una sola vez por consulta, en la v2 el modelo lo esquivó escribiendo "según la herramienta clasificar_hora_pico…" sin haberla llamado. **Corregido en la v3**: el control pasa a ser permanente y cubre también "es/no es hora pico" para una fecha concreta, las menciones a herramientas no llamadas y los periodos tarifarios sin normativa. Antes de usarlo se comprobó sobre 185 respuestas reales: 0 falsos positivos y 9 fallos detectados. Resultado: MULTI_01 y MULTI_04 dejan de mentir (fallan con "no se pudo completar" o "no se ha clasificado"), a cambio de más rechazos (de 5 a 10) y más latencia en las compuestas. Se prefiere que el agente reconozca que no ha podido responder antes que dar un dato inventado. | **v3.1** (tras probar en Docker): se ejecuta solo la primera acción cuando el modelo encadena varios JSON e inventa la observación, y se detectan horarios tarifarios dados sin normativa, porque el modelo esquivaba el control cambiando "Punta (P1)" por "de 10:00 a 14:00". Comprobado sobre 241 respuestas reales: 0 falsos positivos. Ver MEDICION §4.4.
| **Regla 10: qué herramienta según lo que se pide** (v2) | Confiar en la descripción de cada herramienta | Los fallos de la v1 eran por coincidencia de palabras ("demanda" → `predecir_demanda`; "histórico" → `consultar_historico`). Corrigió HIST_03 y RAG_03 (el récord real de 45.450 MW), pero no se aplica dentro de las preguntas compuestas, y causó una regresión: ADV_04 (paella) pasó a consultar la normativa y escribió la receta de memoria. Coste aceptado y documentado. |
| **`num_ctx = 8192`** (v2) | El valor por defecto de Ollama (4.096) | Medido: el system prompt ocupa 1.681 tokens y una pregunta compuesta llegó a 3.153. Con las reglas nuevas y 3 fragmentos de 1.000 caracteres se habría superado el límite, y Ollama recorta el contexto sin avisar. Coste: algo más de memoria, sin efecto apreciable en latencia en las preguntas cortas. |

## 9. Herramientas del agente

| Herramienta | Qué resuelve | Por qué separada |
|---|---|---|
| `consultar_historico` | Estadísticas reales (día, mes o año) | Son datos observados, no predicciones. Mezclarlos con el modelo confundiría al usuario sobre qué es real y qué es estimado. |
| `predecir_demanda` | Regresión (MW) de una hora | Responde a "¿cuánto?". Devuelve también el valor real y el error, para que el agente pueda contar cómo de bien acertó. |
| `clasificar_hora_pico` | Binario (pico sí/no + probabilidad) y multiclase (nivel) | Las dos responden a "¿cómo de crítica es esta hora?" con la misma entrada. Juntarlas ahorra un paso al LLM, y cuando discrepan (caso `CLF_05`) el agente lo ve en una sola observación. |
| `consultar_normativa` | RAG | Es conocimiento no estructurado: no se puede calcular, hay que recuperarlo. |

`consultar_historico` acepta también `dia` (v2): el LLM pedía de forma sistemática `{"anio", "mes", "dia"}` en lugar de `{"fecha"}` (CLF_05, ADV_07, OOD_03), y es más robusto adaptar la herramienta al modelo que el modelo a la herramienta. Cada herramienta tiene **1–4 argumentos** y valida fecha, formato y rango, devolviendo un error explicativo.
Con un LLM de 4B, los esquemas pequeños reducen los errores de argumentos, y los errores accionables permiten
que se corrija solo.

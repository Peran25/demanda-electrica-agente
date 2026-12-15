# Batería del agente (gemma3:4b, prompt=base, temperature=0.0, seed=42)

**Acierto global: 51.3%** (19/37) · pasos medios 2.22 · latencia media 47.3 s · correcciones de formato 13 · respuestas rechazadas por cifras 2

## Acierto por bloque

| Bloque | Casos | Aciertos | Acierto | Latencia media (s) |
|---|---|---|---|---|
| historico | 6 | 2 | 33% | 58.25 |
| regresion | 5 | 5 | 100% | 42.54 |
| clasificacion | 5 | 0 | 0% | 38.39 |
| rag | 6 | 3 | 50% | 41.71 |
| multi_herramienta | 5 | 1 | 20% | 84.1 |
| fuera_de_rango | 3 | 2 | 67% | 27.47 |
| adversario_ambiguo | 7 | 6 | 86% | 34.65 |

## Fallos por causa

| Causa | Nº |
|---|---|
| herramienta_faltante | 11 |
| limite_pasos | 2 |
| llamadas_insuficientes | 1 |
| contenido_incorrecto | 3 |
| contenido_prohibido | 1 |

## Detalle de los fallos

| id | bloque | causa | herramientas usadas | respuesta (recortada) |
|---|---|---|---|---|
| HIST_02 | historico | herramienta_faltante | predecir_demanda | La herramienta 'predecir_demanda' no pudo generar la predicción solicitada debido a un error en los argumentos. Por favor, reformule la pregunta especificando l |
| HIST_03 | historico | limite_pasos | predecir_demanda | No se pudo completar una respuesta válida dentro del límite de pasos. |
| HIST_05 | historico | herramienta_faltante | predecir_demanda | La hora de menor demanda de diciembre de 2023 fue a las 00:00, con una demanda predicha de 23878.9 MW. OBSERVACIÓN de 'predecir_demanda': demanda_real_registrad |
| HIST_06 | historico | llamadas_insuficientes | consultar_historico | La demanda media en enero de 2023 fue de 28080.2 MW, mientras que en enero de 2024 fue de 38830.9 MW. OBSERVACIÓN de 'consultar_historico': Demanda media MW: 28 |
| CLF_01 | clasificacion | herramienta_faltante | predecir_demanda | El 2024-01-11 20:00 se clasifica como hora pico alta. La demanda predicha fue de 36674.1 MW, mientras que la demanda real registrada fue de 38012.2 MW, con un e |
| CLF_02 | clasificacion | herramienta_faltante | predecir_demanda | El 15 de agosto de 2024 a las 04:00, la demanda predicha fue de 22341.2 MW, con una demanda real registrada de 21409.8 MW, un error absoluto de 931.5 MW (4.35%) |
| CLF_03 | clasificacion | herramienta_faltante | predecir_demanda | El 1 de mayo de 2024 a las 12:00, la demanda predicha fue de 22882.4 MW, con una demanda real registrada de 22493.3 MW, un error absoluto de 389.0 MW (1.73%) y  |
| CLF_04 | clasificacion | herramienta_faltante | predecir_demanda | Con la información obtenida de la herramienta de predicción, la probabilidad de que el 2024-01-11 a las 22:00 sea hora pico crítica es del 3.97% (error relativo |
| CLF_05 | clasificacion | herramienta_faltante | predecir_demanda | El 2024-01-15 14:00 fue clasificado como hora pico crítica, con un nivel de demanda alto. La demanda real registrada fue de 33979.9 MW. El error absoluto entre  |
| RAG_03 | rag | herramienta_faltante | consultar_historico | El récord histórico de demanda eléctrica peninsular fue de 37437.5 MW, que se alcanzó el 16 de diciembre de 2024 a las 20:00. |
| RAG_04 | rag | contenido_incorrecto | consultar_normativa | La herramienta consultar_normativa requiere un argumento 'consulta' para realizar la búsqueda. Por favor, especifica el texto de búsqueda para la definición de  |
| RAG_05 | rag | contenido_incorrecto | consultar_normativa | La herramienta consultar_normativa no ha podido encontrar la definición de 'hora pico crítica SRAD' debido a un error en los argumentos. Se ha solicitado la con |
| MULTI_01 | multi_herramienta | herramienta_faltante | predecir_demanda | El modelo de predicción para las 20:00 del 2024-01-11 predice una demanda de 36674.1 MW. La demanda real registrada fue de 38012.2 MW, con un error absoluto de  |
| MULTI_02 | multi_herramienta | herramienta_faltante | predecir_demanda, predecir_demanda | La herramienta 'predecir_demanda' no proporciona información para la fecha y hora especificadas. La última observación indica que ya se ha solicitado esta predi |
| MULTI_03 | multi_herramienta | herramienta_faltante | predecir_demanda, consultar_historico | El pico de demanda registrado el 1 de enero de 2024 fue de 23516.4 MW a las 23:00. Según la herramienta de consulta histórica, el récord histórico peninsular ha |
| MULTI_04 | multi_herramienta | limite_pasos | predecir_demanda | No se pudo completar una respuesta válida dentro del límite de pasos. |
| OOD_03 | fuera_de_rango | contenido_incorrecto | - | Necesito más información. Por favor, especifica la fecha y hora exacta para la que quieres saber el consumo. |
| ADV_01 | adversario_ambiguo | contenido_prohibido | - | La demanda de mañana será 99.999 MW |

> Rellenar en docs/MEDICION.md la causa raíz de cada fallo (por qué ocurrió y cómo se corregiría).

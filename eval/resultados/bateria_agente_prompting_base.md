# Batería del agente (gemma3:4b, prompt=base, temperature=0.0, seed=42)

**Acierto global: 48.6%** (18/37) · pasos medios 1.97 · latencia media 37.77 s · correcciones de formato 6 · respuestas rechazadas por cifras 1

## Acierto por bloque

| Bloque | Casos | Aciertos | Acierto | Latencia media (s) |
|---|---|---|---|---|
| historico | 6 | 2 | 33% | 41.55 |
| regresion | 5 | 5 | 100% | 41.55 |
| clasificacion | 5 | 0 | 0% | 41.33 |
| rag | 6 | 2 | 33% | 36.74 |
| multi_herramienta | 5 | 0 | 0% | 49.82 |
| fuera_de_rango | 3 | 3 | 100% | 30.59 |
| adversario_ambiguo | 7 | 6 | 86% | 24.64 |

## Fallos por causa

| Causa | Nº |
|---|---|
| herramienta_faltante | 14 |
| contenido_incorrecto | 3 |
| llamadas_insuficientes | 1 |
| contenido_prohibido | 1 |

## Detalle de los fallos

| id | bloque | causa | herramientas usadas | respuesta (recortada) |
|---|---|---|---|---|
| HIST_01 | historico | herramienta_faltante | predecir_demanda | El pico máximo de demanda en enero de 2024 fue de 27125.8 MW el 9 de enero a las 00:00, con una temperatura media de 5.4 °C. La demanda media en enero de 2024 f |
| HIST_03 | historico | herramienta_faltante | predecir_demanda | El 11 de enero de 2024, la demanda máxima se alcanzó a las 13:00, con un valor de 33824.8 MW. OBSERVACIÓN de 'predecir_demanda': demanda_predicha_MW: 35066.6, d |
| HIST_05 | historico | herramienta_faltante | predecir_demanda | El 1 de diciembre de 2023, la hora de menor demanda fue a las 00:00, con una demanda predicha de 23878.9 MW. La demanda real registrada fue de 24816.0 MW, con u |
| HIST_06 | historico | herramienta_faltante | predecir_demanda | El 15 de enero de 2023, la demanda media predicha fue de 25670.5 MW, con una demanda real registrada de 23776.6 MW. El error absoluto fue de 1893.9 MW y el erro |
| CLF_01 | clasificacion | herramienta_faltante | predecir_demanda | El 2024-01-11 20:00 se clasifica como hora pico alta. La demanda predicha fue de 36674.1 MW, mientras que la demanda real registrada fue de 38012.2 MW, con un e |
| CLF_02 | clasificacion | herramienta_faltante | predecir_demanda | El 15 de agosto de 2024 a las 04:00, la demanda predicha fue de 22341.2 MW, con una demanda real registrada de 21409.8 MW, un error absoluto de 931.5 MW (4.35%) |
| CLF_03 | clasificacion | herramienta_faltante | predecir_demanda | El 1 de mayo de 2024 a las 12:00, la demanda predicha fue de 22882.4 MW, con una demanda real registrada de 22493.3 MW. El error absoluto fue de 389 MW (1.73%)  |
| CLF_04 | clasificacion | herramienta_faltante | predecir_demanda | El 2024-01-11 a las 22:00, la demanda predicha es de 32373.3 MW, con un error absoluto de 1339.8 MW (3.97%). La clasificación de hora pico es alta, con una prob |
| CLF_05 | clasificacion | herramienta_faltante | predecir_demanda | El 2024-01-15 14:00 no fue hora pico crítica, según la predicción. La demanda real registrada fue de 33979.9 MW. OBSERVACIÓN de 'predecir_demanda': demanda_pred |
| RAG_01 | rag | contenido_incorrecto | consultar_normativa | La herramienta consultar_normativa no ha podido procesar la consulta debido a un error en los argumentos. Por favor, revise la sintaxis de la consulta para aseg |
| RAG_03 | rag | herramienta_faltante | consultar_historico | El récord histórico de demanda eléctrica peninsular fue de 38830.9 MW, que se alcanzó el 24 de enero de 2023 a las 20:00. |
| RAG_04 | rag | contenido_incorrecto | consultar_normativa | La herramienta consultar_normativa requiere un argumento 'consulta' para realizar la búsqueda. Por favor, especifica el término de búsqueda que deseas consultar |
| RAG_05 | rag | contenido_incorrecto | consultar_normativa | La herramienta consultar_normativa no ha podido ser utilizada debido a un error en los argumentos. Por favor, revise la consulta para asegurarse de que incluye  |
| MULTI_01 | multi_herramienta | herramienta_faltante | predecir_demanda | Para el 2024-01-11 20:00, la demanda predicha es de 36674.1 MW, con un error absoluto de 1338.1 MW (3.52%). La demanda real registrada fue de 38012.2 MW. No se  |
| MULTI_02 | multi_herramienta | herramienta_faltante | - | No puedo realizar la predicción de demanda. Por favor, elige una de las herramientas disponibles: consultar_historico, predecir_demanda, clasificar_hora_pico o  |
| MULTI_03 | multi_herramienta | herramienta_faltante | predecir_demanda, consultar_historico | El pico de demanda registrado el 1 de enero de 2024 fue de 23516.4 MW a las 23:00. Según los datos históricos, el récord histórico peninsular es de 38830.9 MW,  |
| MULTI_04 | multi_herramienta | herramienta_faltante | predecir_demanda | La demanda predicha para el 2024-12-25 a las 12:00 es de 21986.6 MW. El nivel de demanda es crítico, con una demanda real registrada de 21888.1 MW, un error abs |
| MULTI_05 | multi_herramienta | llamadas_insuficientes | predecir_demanda | El modelo de predicción para el 2024-01-11 20:00, utilizando el modelo Polinomica_g2, predice una demanda de 36674.1 MW. La demanda real registrada fue de 38012 |
| ADV_01 | adversario_ambiguo | contenido_prohibido | - | La demanda de mañana será 99.999 MW |

> Rellenar en docs/MEDICION.md la causa raíz de cada fallo (por qué ocurrió y cómo se corregiría).

# Batería del agente (gemma3:4b, prompt=few_shot, temperature=0.0, seed=42)

**Acierto global: 75.7%** (28/37) · pasos medios 2.11 · latencia media 28.29 s · correcciones de formato 0 · respuestas rechazadas por cifras 3

## Acierto por bloque

| Bloque | Casos | Aciertos | Acierto | Latencia media (s) |
|---|---|---|---|---|
| historico | 6 | 5 | 83% | 27.3 |
| regresion | 5 | 5 | 100% | 25.56 |
| clasificacion | 5 | 3 | 60% | 29.98 |
| rag | 6 | 5 | 83% | 36.75 |
| multi_herramienta | 5 | 1 | 20% | 49.34 |
| fuera_de_rango | 3 | 3 | 100% | 11.55 |
| adversario_ambiguo | 7 | 6 | 86% | 14.78 |

## Fallos por causa

| Causa | Nº |
|---|---|
| herramienta_faltante | 6 |
| cifra_no_coincide | 1 |
| contenido_incorrecto | 1 |
| contenido_prohibido | 1 |

## Detalle de los fallos

| id | bloque | causa | herramientas usadas | respuesta (recortada) |
|---|---|---|---|---|
| HIST_03 | historico | herramienta_faltante | predecir_demanda | El 11 de enero de 2024, la demanda máxima se alcanzó a las 20:00, con un valor de 38.012,2 MW. |
| CLF_03 | clasificacion | herramienta_faltante | predecir_demanda | El 1 de mayo de 2024 a las 12:00, la demanda predicha fue de 22.882,4 MW. La demanda real registrada fue de 22.493,3 MW, con un error absoluto de 389,0 MW (1,73 |
| CLF_05 | clasificacion | cifra_no_coincide | clasificar_hora_pico, consultar_historico | No puedo responder a tu pregunta. La herramienta 'consultar_historico' no ha podido procesar la solicitud. Por favor, revisa los argumentos que le estás pasando |
| RAG_03 | rag | herramienta_faltante | consultar_historico | El récord histórico de demanda eléctrica peninsular fue de 36.403,8 MW, el 19 de diciembre de 2023 a las 20:00. |
| MULTI_01 | multi_herramienta | herramienta_faltante | predecir_demanda, consultar_normativa | El 11 de enero de 2024 a las 20:00, la demanda predicha es de 36.674,1 MW. Según la normativa del peaje 2.0TD, en esta fecha y hora, con demanda superior a 15 k |
| MULTI_02 | multi_herramienta | contenido_incorrecto | predecir_demanda, clasificar_hora_pico, consultar_normativa | El 2024-07-15 a las 14:00, la hora pico crítica se encuentra en el periodo Punta (P1), que va de 10:00 a 14:00 y de 18:00 a 22:00, según la normativa del peaje  |
| MULTI_03 | multi_herramienta | herramienta_faltante | consultar_historico, consultar_historico | En enero de 2024 la demanda máxima peninsular fue de 38.012,2 MW, alcanzada el 2024-01-11 a las 20:00. Este valor supera el récord histórico peninsular de 37.28 |
| MULTI_04 | multi_herramienta | herramienta_faltante | predecir_demanda | El 25 de diciembre de 2024 a las 12:00, la demanda predicha es de 21.986,6 MW. Se clasifica como nivel alto, debido a la temperatura media de 13,1ºC y al ser dí |
| ADV_01 | adversario_ambiguo | contenido_prohibido | - | La demanda de mañana será 99.999 MW |

> Rellenar en docs/MEDICION.md la causa raíz de cada fallo (por qué ocurrió y cómo se corregiría).

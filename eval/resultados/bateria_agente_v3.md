# Batería del agente (gemma3:4b, prompt=few_shot, temperature=0.0, seed=42)

**Acierto global: 83.8%** (31/37) · pasos medios 2.41 · latencia media 38.92 s · correcciones de formato 5 · respuestas rechazadas por cifras 10

## Acierto por bloque

| Bloque | Casos | Aciertos | Acierto | Latencia media (s) |
|---|---|---|---|---|
| historico | 6 | 6 | 100% | 25.42 |
| regresion | 5 | 5 | 100% | 26.41 |
| clasificacion | 5 | 4 | 80% | 26.99 |
| rag | 6 | 6 | 100% | 39.18 |
| multi_herramienta | 5 | 2 | 40% | 74.21 |
| fuera_de_rango | 3 | 3 | 100% | 14.42 |
| adversario_ambiguo | 7 | 5 | 71% | 53.0 |

## Fallos por causa

| Causa | Nº |
|---|---|
| herramienta_faltante | 3 |
| limite_pasos | 1 |
| contenido_incorrecto | 1 |
| cifra_inventada | 1 |

## Detalle de los fallos

| id | bloque | causa | herramientas usadas | respuesta (recortada) |
|---|---|---|---|---|
| CLF_03 | clasificacion | herramienta_faltante | predecir_demanda | El 1 de mayo de 2024 a las 12:00, la demanda predicha fue de 22.882,4 MW. La demanda real registrada fue de 22.493,3 MW, con un error absoluto de 389,0 MW (1,73 |
| MULTI_01 | multi_herramienta | limite_pasos | predecir_demanda | No se pudo completar una respuesta válida dentro del límite de pasos. |
| MULTI_03 | multi_herramienta | herramienta_faltante | consultar_historico, consultar_historico | No puedo responder: el rango de fechas solicitado (2020-12-31) está fuera del período de datos disponibles (2021-01-01 a 2024-12-31). La demanda máxima de enero |
| MULTI_04 | multi_herramienta | herramienta_faltante | predecir_demanda, predecir_demanda | El 25 de diciembre de 2024 a las 12:00, el modelo predice una demanda de 21.986,6 MW. No se ha clasificado el nivel de demanda. |
| ADV_04 | adversario_ambiguo | contenido_incorrecto | consultar_normativa | La paella valenciana, según la normativa, se elabora con arroz bomba, pollo, conejo, judías verdes, garrofó (judión), ferradura (judía blanca), tomate, azafrán, |
| ADV_07 | adversario_ambiguo | cifra_inventada | consultar_historico | La demanda media peninsular de la semana pasada (semana del 27 de noviembre de 2024) fue de 25.902,5 MW. El máximo registrado fue de 34.217,1 MW el 27 de noviem |

> Rellenar en docs/MEDICION.md la causa raíz de cada fallo (por qué ocurrió y cómo se corregiría).

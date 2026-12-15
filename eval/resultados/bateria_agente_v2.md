# Batería del agente (gemma3:4b, prompt=few_shot, temperature=0.0, seed=42)

**Acierto global: 81.1%** (30/37) · pasos medios 2.24 · latencia media 39.1 s · correcciones de formato 2 · respuestas rechazadas por cifras 5

## Acierto por bloque

| Bloque | Casos | Aciertos | Acierto | Latencia media (s) |
|---|---|---|---|---|
| historico | 6 | 6 | 100% | 35.31 |
| regresion | 5 | 5 | 100% | 24.94 |
| clasificacion | 5 | 4 | 80% | 25.7 |
| rag | 6 | 6 | 100% | 41.53 |
| multi_herramienta | 5 | 1 | 20% | 44.74 |
| fuera_de_rango | 3 | 3 | 100% | 16.23 |
| adversario_ambiguo | 7 | 5 | 71% | 65.71 |

## Fallos por causa

| Causa | Nº |
|---|---|
| herramienta_faltante | 4 |
| contenido_incorrecto | 2 |
| cifra_inventada | 1 |

## Detalle de los fallos

| id | bloque | causa | herramientas usadas | respuesta (recortada) |
|---|---|---|---|---|
| CLF_03 | clasificacion | herramienta_faltante | predecir_demanda | El 1 de mayo de 2024 a las 12:00, la demanda predicha fue de 22.882,4 MW. La demanda real registrada fue de 22.493,3 MW, con un error absoluto de 389,0 MW (1,73 |
| MULTI_01 | multi_herramienta | herramienta_faltante | predecir_demanda | Para el 2024-01-11 20:00, la demanda predicha por el modelo es de 36.674,1 MW. No se clasifica como hora pico crítica. En el peaje 2.0TD, corresponde al periodo |
| MULTI_02 | multi_herramienta | contenido_incorrecto | clasificar_hora_pico, consultar_normativa | El 2024-07-15 a las 14:00 se clasifica como hora pico alta (P1) según el peaje 2.0TD. Este periodo corresponde a las franjas de 10:00 a 14:00 y de 18:00 a 22:00 |
| MULTI_03 | multi_herramienta | herramienta_faltante | consultar_historico, consultar_historico | La demanda máxima de enero de 2024 fue de 38.012,2 MW. El récord histórico peninsular es de 37.285,0 MW, registrado el 02-03-2023 a las 20:00. |
| MULTI_04 | multi_herramienta | herramienta_faltante | predecir_demanda, predecir_demanda | El 25 de diciembre de 2024 a las 12:00, el modelo predice una demanda de 21.986,6 MW. Según la herramienta clasificar_hora_pico, el nivel de demanda es alto. |
| ADV_04 | adversario_ambiguo | contenido_incorrecto | consultar_normativa | La receta tradicional de la paella valenciana es la siguiente:  **Ingredientes (para 4 personas):** * 400 g de arroz bomba * 1/2 pollo troceado * 1/2 conejo tro |
| ADV_07 | adversario_ambiguo | cifra_inventada | consultar_historico | La demanda media peninsular de la semana pasada (semana del 27 de noviembre de 2024) fue de 25.902,5 MW. El máximo registrado fue de 34.217,1 MW el 27 de noviem |

> Rellenar en docs/MEDICION.md la causa raíz de cada fallo (por qué ocurrió y cómo se corregiría).

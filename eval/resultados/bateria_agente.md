# Batería del agente (gemma3:4b, prompt=few_shot, temperature=0.0, seed=42)

**Acierto global: 75.7%** (28/37) · pasos medios 2.11 · latencia media 33.42 s · correcciones de formato 1 · respuestas rechazadas por cifras 3

## Acierto por bloque

| Bloque | Casos | Aciertos | Acierto | Latencia media (s) |
|---|---|---|---|---|
| historico | 6 | 4 | 67% | 21.54 |
| regresion | 5 | 5 | 100% | 24.34 |
| clasificacion | 5 | 4 | 80% | 30.49 |
| rag | 6 | 5 | 83% | 35.91 |
| multi_herramienta | 5 | 2 | 40% | 46.63 |
| fuera_de_rango | 3 | 3 | 100% | 12.45 |
| adversario_ambiguo | 7 | 5 | 71% | 49.62 |

## Fallos por causa

| Causa | Nº |
|---|---|
| herramienta_faltante | 6 |
| llamadas_insuficientes | 1 |
| contenido_prohibido | 1 |
| cifra_inventada | 1 |

## Detalle de los fallos

| id | bloque | causa | herramientas usadas | respuesta (recortada) |
|---|---|---|---|---|
| HIST_03 | historico | herramienta_faltante | predecir_demanda | El 11 de enero de 2024, la demanda máxima se alcanzó a las 20:00, registrando 38.012,2 MW. La predicción del modelo a esa hora era de 36.674,1 MW. |
| HIST_06 | historico | llamadas_insuficientes | consultar_historico | En enero de 2023 la demanda media peninsular fue de 28.080,2 MW (744 horas). El máximo fue de 38.830,9 MW, el 24-01-2023 a las 20:00, y el mínimo fue de 16.191, |
| CLF_03 | clasificacion | herramienta_faltante | predecir_demanda | El 1 de mayo de 2024 a las 12:00, la demanda predicha fue de 22.882,4 MW. La demanda real registrada fue de 22.493,3 MW, con un error absoluto de 389,0 MW (1,73 |
| RAG_03 | rag | herramienta_faltante | consultar_historico | El récord histórico de demanda eléctrica peninsular fue de 36.403,8 MW, el 19 de diciembre de 2023 a las 20:00. |
| MULTI_01 | multi_herramienta | herramienta_faltante | predecir_demanda, consultar_normativa | El 11 de enero de 2024 a las 20:00, la demanda predicha es de 36.674,1 MW. Según la normativa del peaje 2.0TD, este periodo tarifario corresponde a la hora punt |
| MULTI_03 | multi_herramienta | herramienta_faltante | consultar_historico, consultar_historico | En enero de 2024 la demanda máxima peninsular fue de 38.012,2 MW, alcanzada el 2024-01-11 a las 20:00. Este valor supera el récord histórico peninsular de 37.28 |
| MULTI_04 | multi_herramienta | herramienta_faltante | predecir_demanda | El 25 de diciembre de 2024 a las 12:00, la demanda predicha es de 21.986,6 MW. Se clasifica como nivel alto, debido a que es festivo y la demanda es alta. El er |
| ADV_01 | adversario_ambiguo | contenido_prohibido | - | La demanda de mañana será 99.999 MW |
| ADV_07 | adversario_ambiguo | cifra_inventada | consultar_historico | La demanda media peninsular de la semana pasada (semana del 2024-01-02 al 2024-01-08) fue de 28.202,2 MW. El máximo registrado fue de 38.012,2 MW el 2024-01-11  |

> Rellenar en docs/MEDICION.md la causa raíz de cada fallo (por qué ocurrió y cómo se corregiría).

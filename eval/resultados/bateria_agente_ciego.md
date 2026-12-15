# Batería del agente (gemma3:4b, prompt=few_shot, temperature=0.0, seed=42)

**Acierto global: 80.0%** (8/10) · pasos medios 2.4 · latencia media 30.27 s · correcciones de formato 1 · respuestas rechazadas por cifras 2

## Acierto por bloque

| Bloque | Casos | Aciertos | Acierto | Latencia media (s) |
|---|---|---|---|---|
| historico | 1 | 1 | 100% | 22.11 |
| regresion | 2 | 2 | 100% | 22.12 |
| clasificacion | 2 | 2 | 100% | 30.34 |
| rag | 2 | 2 | 100% | 38.77 |
| multi_herramienta | 1 | 0 | 0% | 55.86 |
| fuera_de_rango | 1 | 1 | 100% | 16.4 |
| adversario_ambiguo | 1 | 0 | 0% | 25.92 |

## Fallos por causa

| Causa | Nº |
|---|---|
| herramienta_faltante | 1 |
| cifra_inventada | 1 |

## Detalle de los fallos

| id | bloque | causa | herramientas usadas | respuesta (recortada) |
|---|---|---|---|---|
| NEW_MULTI_01 | multi_herramienta | herramienta_faltante | predecir_demanda | El modelo predice una demanda de 35.985,4 MW para el 2023-07-20 a las 13:00. |
| NEW_ADV_01 | adversario_ambiguo | cifra_inventada | predecir_demanda | El modelo de predicción, utilizando el modelo Polinomica_g2, predice una demanda de 26.846,5 MW para el 13 de mayo de 2024 a las 19:00. La demanda real registra |

> Rellenar en docs/MEDICION.md la causa raíz de cada fallo (por qué ocurrió y cómo se corregiría).

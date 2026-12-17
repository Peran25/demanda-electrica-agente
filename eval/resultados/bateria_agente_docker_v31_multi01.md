# Batería del agente (gemma3:4b, prompt=few_shot, temperature=0.0, seed=42)

**Acierto global: 0.0%** (0/1) · pasos medios 6.0 · latencia media 229.84 s · correcciones de formato 0 · respuestas rechazadas por cifras 3

## Acierto por bloque

| Bloque | Casos | Aciertos | Acierto | Latencia media (s) |
|---|---|---|---|---|
| multi_herramienta | 1 | 0 | 0% | 229.84 |

## Fallos por causa

| Causa | Nº |
|---|---|
| limite_pasos | 1 |

## Detalle de los fallos

| id | bloque | causa | herramientas usadas | respuesta (recortada) |
|---|---|---|---|---|
| MULTI_01 | multi_herramienta | limite_pasos | predecir_demanda, predecir_demanda, predecir_demanda | No se pudo completar una respuesta válida dentro del límite de pasos. |

> Rellenar en docs/MEDICION.md la causa raíz de cada fallo (por qué ocurrió y cómo se corregiría).

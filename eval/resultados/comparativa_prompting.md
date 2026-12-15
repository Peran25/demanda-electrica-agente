# Comparativa de prompting (gemma3:4b, temperature=0, seed=42)

| Métrica | base | base_cot | few_shot |
|---|---|---|---|
| **Acierto global** | 49% | 51% | 76% |
| historico | 33% | 33% | 83% |
| regresion | 100% | 100% | 100% |
| clasificacion | 0% | 0% | 60% |
| rag | 33% | 50% | 83% |
| multi_herramienta | 0% | 20% | 20% |
| fuera_de_rango | 100% | 67% | 100% |
| adversario_ambiguo | 86% | 86% | 86% |
| Pasos medios | 1.97 | 2.22 | 2.11 |
| Latencia media (s) | 37.77 | 47.3 | 28.29 |
| Correcciones de formato | 6 | 13 | 0 |
| Respuestas rechazadas por cifras | 1 | 2 | 3 |

## Casos que cambian entre base y few_shot (candidatos a captura antes/después)

- HIST_01: base=FALLO → few_shot=OK
- HIST_05: base=FALLO → few_shot=OK
- HIST_06: base=FALLO → few_shot=OK
- CLF_01: base=FALLO → few_shot=OK
- CLF_02: base=FALLO → few_shot=OK
- CLF_04: base=FALLO → few_shot=OK
- RAG_01: base=FALLO → few_shot=OK
- RAG_04: base=FALLO → few_shot=OK
- RAG_05: base=FALLO → few_shot=OK
- MULTI_05: base=FALLO → few_shot=OK

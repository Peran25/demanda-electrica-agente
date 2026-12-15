# Recuperación del RAG (k=3, 27 consultas)

| Estrategia | size | overlap | prefijos | chunks | hit@1 | hit@3 | MRR | score dominio | score fuera |
|---|---|---|---|---|---|---|---|---|---|
| fijo | 300 | 50 | sí | 74 | 0.583 | 0.75 | 0.66 | 0.7602 | 0.6235 |
| fijo | 600 | 80 | sí | 37 | 0.667 | 0.875 | 0.764 | 0.7589 | 0.613 |
| fijo | 1000 | 100 | sí | 22 | 0.792 | 0.875 | 0.826 | 0.7411 | 0.5982 |
| secciones | 300 | 50 | sí | 68 | 0.625 | 0.833 | 0.722 | 0.7565 | 0.628 |
| secciones | 600 | 80 | sí | 37 | 0.583 | 0.833 | 0.694 | 0.7529 | 0.6026 |
| secciones | 1000 | 100 | sí | 32 | 0.625 | 0.833 | 0.722 | 0.7521 | 0.6011 |
| fijo | 1000 | 100 | no | 22 | 0.75 | 0.917 | 0.819 | 0.7362 | 0.5891 |

## Fallos de la configuración actual (fijo, 1000/100)

| id | bloque | posición | fuente top-1 |
|---|---|---|---|
| R01 | peajes_2_0TD | no recuperado | records_y_factores_demanda_peninsular.md |
| R03 | peajes_2_0TD | 3 | peajes_2_0TD_tres_periodos.md |
| R09 | peajes_6_periodos | no recuperado | peajes_2_0TD_tres_periodos.md |
| R15 | demanda | 2 | sistema_datos_y_variables.md |
| R24 | sistema | no recuperado | sistema_datos_y_variables.md |

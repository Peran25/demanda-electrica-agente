# Corpus del RAG: fuentes y licencias

Los documentos de este corpus son **resúmenes de elaboración propia** escritos a partir de las fuentes
oficiales indicadas, no copias literales. Se consultaron el 2 de diciembre de 2026.
Este fichero se excluye de la indexación.

| Documento | Fuentes | Condiciones |
|---|---|---|
| `peajes_2_0TD_tres_periodos.md` | Circular 3/2020 de la CNMC (BOE-A-2020-1066, https://www.boe.es/eli/es/cir/2020/01/15/3); preguntas frecuentes de la CNMC sobre la Circular 3/2020 (https://cnmc.es/file/304523/download); nota de prensa de la CNMC de 24/01/2020 | Reutilización de información del sector público (Ley 37/2007), citando la fuente |
| `peajes_3_0TD_seis_periodos_temporadas.md` | Circular 3/2020 de la CNMC; calendario de periodos peninsulares publicado por comercializadoras (p. ej. https://www.endesa.com/es/comunicacion/cartera/peajes-empresas-asesoramiento/periodos-horarios/peninsula) | Hechos regulatorios; texto propio |
| `records_y_factores_demanda_peninsular.md` | Red Eléctrica: *El sistema eléctrico español 2007* (https://www.ree.es/sites/default/files/downloadable/inf_sis_elec_ree_2007_elsectorelectrico_v2.pdf); *Síntesis 2020* (https://www.ree.es/sites/default/files/publication/2022/05/downloadable/sintesis_ree_2020_0.pdf); boletín mensual de enero de 2026 | Publicaciones de REE, uso con atribución |
| `respuesta_activa_demanda_srad.md` | CNMC, resolución DCOOR/DE/003/23 y nota de prensa de 24/10/2023 (https://www.cnmc.es/prensa/marco-regulatorio-srad-20231024); CNMC, revisión del SRAD de 11/11/2025 (https://cnmc.es/prensa/revision-regulacion-srad-20251111); notas de prensa de REE de 28/11/2025 y 28/05/2026 | Uso con atribución |
| `sistema_datos_y_variables.md` | Documentación propia del proyecto | Autor del proyecto |
| `sistema_modelos_y_definiciones.md` | Documentación propia del proyecto (cifras de `eval/resultados/`) | Autor del proyecto |

Si se reentrenan los modelos con otros parámetros (`PERCENTIL_PICO`, `CORTES_NIVEL`), hay que actualizar
`sistema_modelos_y_definiciones.md` y reindexar (`python -m src.rag.indexar`).

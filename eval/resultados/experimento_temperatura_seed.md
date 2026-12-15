# Temperature y seed (gemma3:4b, 5 repeticiones por celda)

| Configuración | temperature | seed | Pregunta | Salidas distintas | JSON válido | Acción correcta | Longitud media |
|---|---|---|---|---|---|---|---|
| T0_seed42 | 0.0 | 42 | herramienta | 1/5 | 100.0% | 100.0% | 81.0 |
| T0_seed42 | 0.0 | 42 | abierta | 1/5 | 100.0% | 100.0% | 259.0 |
| T0_seed7 | 0.0 | 7 | herramienta | 1/5 | 100.0% | 100.0% | 81.0 |
| T0_seed7 | 0.0 | 7 | abierta | 1/5 | 100.0% | 100.0% | 259.0 |
| T0.8_seed42_fija | 0.8 | 42 | herramienta | 1/5 | 100.0% | 100.0% | 81.0 |
| T0.8_seed42_fija | 0.8 | 42 | abierta | 2/5 | 100.0% | 100.0% | 249.8 |
| T0.8_seed_variable | 0.8 | variable (1000+i) | herramienta | 1/5 | 100.0% | 100.0% | 81.0 |
| T0.8_seed_variable | 0.8 | variable (1000+i) | abierta | 5/5 | 100.0% | 100.0% | 264.0 |
| T1.5_seed_variable | 1.5 | variable (1000+i) | herramienta | 1/5 | 100.0% | 100.0% | 81.0 |
| T1.5_seed_variable | 1.5 | variable (1000+i) | abierta | 5/5 | 100.0% | 100.0% | 258.4 |

## Ejemplos de salida (pregunta abierta) para las capturas antes/después

**T0_seed42 · repetición 1**

```
```json
{"accion": "responder", "respuesta": "El modelo predice una demanda de 36.674,1 MW para el 2024-01-11 a las 20:00. La demanda real registrada fue de 38.012,2 MW, con un error absoluto de 1.338,1 MW. La temperatura media a esa hora era de 7,8 °C."}
```
```

**T0_seed42 · repetición 2**

```
```json
{"accion": "responder", "respuesta": "El modelo predice una demanda de 36.674,1 MW para el 2024-01-11 a las 20:00. La demanda real registrada fue de 38.012,2 MW, con un error absoluto de 1.338,1 MW. La temperatura media a esa hora era de 7,8 °C."}
```
```

**T1.5_seed_variable · repetición 1**

```
```json
{"accion": "responder", "respuesta": "El 11 de enero de 2024 a las 20:00, la demanda predicha fue de 36.674,1 MW. La demanda real registrada fue de 38.012,2 MW, con un error absoluto de 1.338,1 MW y una temperatura media de 7,8 °C."}
```
```

**T1.5_seed_variable · repetición 2**

```
```json
{"accion": "responder", "respuesta": "El 11 de enero de 2024 a las 20:00, el modelo predice una demanda de 36.674,1 MW. La demanda real registrada fue de 38.012,2 MW, con un error absoluto de 1.338,1 MW y una temperatura media de 7,8 °C."}
```
```


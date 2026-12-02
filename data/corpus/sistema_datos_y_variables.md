# Datos y variables del sistema de predicción de demanda (documentación propia)

## Fuentes de datos

- Demanda: indicador 1293 de ESIOS (Red Eléctrica de España), "demanda real" del sistema peninsular. Se descarga con la API de ESIOS agregada por horas (media horaria, time_agg=average), de modo que cada valor es la demanda media de la hora en MW, equivalente a los MWh consumidos en esa hora. Periodo: del 1 de enero de 2021 al 31 de diciembre de 2024. El año 2020 se excluye por el patrón anómalo de consumo de la pandemia.
- Temperatura: API de archivo de Open-Meteo, temperatura horaria a 2 metros en Madrid, Barcelona, Valencia y Sevilla. La variable temp_media es la media de las cuatro ciudades.
- Festivos: API Nager.Date, festivos nacionales de España (variable es_festivo).

## Corrección de escala

En una primera versión, la demanda se agregó sumando los valores subhorarios en lugar de promediarlos, lo que daba cifras unas 12 veces mayores de lo real (picos de más de 450.000 MW). Se corrigió promediando, y ahora los valores están en el rango físico real de la península, entre unos 16.100 MW (mínimo) y 41.829 MW (máximo, 8 de enero de 2021, durante el temporal Filomena).

## Variables del modelo

- Calendario: hora, dia_semana, dia_anio, mes, es_fin_semana, es_laborable, es_festivo y su codificación cíclica (hora_sin, hora_cos, mes_sin, mes_cos), que evita el salto artificial entre las 23:00 y las 00:00 o entre diciembre y enero.
- Temperatura: temp_media, las cuatro temperaturas por ciudad, la media móvil de 24 horas y los grados-día hdd_18 = max(0, 18 - T) (calefacción) y cdd_22 = max(0, T - 22) (refrigeración), que recogen la forma en U.
- Retardos de la demanda: demanda_lag_24h (misma hora de ayer), demanda_lag_48h y demanda_lag_168h (misma hora hace una semana).
- Estadísticos móviles para el horizonte de 24 horas: demanda_media_24h_d1, demanda_std_24h_d1 y demanda_media_168h_d1, calculados con datos de hace al menos 24 horas.
- Solo en el horizonte de 1 hora: demanda_lag_1h y medias y desviaciones móviles que terminan en la hora anterior.

## Horizontes de predicción

- h24 (el que usa el agente por defecto): previsión del día siguiente. El modelo solo ve información disponible con al menos 24 horas de antelación (más la temperatura, que en un uso real sería una previsión meteorológica).
- h1: previsión a una hora vista. Puede usar la demanda de la hora anterior, lo que hace el problema mucho más fácil: solo repetir el valor de la hora anterior (persistencia de 1 hora) ya da un R² cercano a 0,90.

## Particiones

- Ajuste: 2021-2022. Validación: 2023 (para elegir el modelo y el umbral de decisión). Test: 2024 (solo para informar).
- La división es cronológica y nunca aleatoria, para no usar el futuro para predecir el pasado (fuga de datos o data leakage).

## Rango disponible para el agente

Las herramientas del agente solo responden para fechas y horas entre el 8 de enero de 2021 (o el 9 de enero, según el horizonte, por los retardos de una semana) y el 31 de diciembre de 2024. Para cualquier fecha posterior, como 2025 o 2026, el sistema no tiene datos y debe decirlo en lugar de inventar una cifra.

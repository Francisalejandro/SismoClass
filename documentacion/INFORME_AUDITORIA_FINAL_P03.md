# INFORME DE AUDITORÍA FINAL P03 — CIERRE DE COMPATIBILIDAD DE SEÑALES CON CNN V1

**Proyecto:** SismoDetect (nombre sujeto a confirmación definitiva)  
**Fecha:** 2026-12-24  
**Autor:** Auditoría experimental (OpenCode)  
**Estado:** Auditoría documental y experimental — **ninguna alternativa queda aprobada por este informe**  
**Ubicación:** `documentacion/INFORME_AUDITORIA_FINAL_P03.md`

---

## 1. Alcance y fuentes revisadas

### 1.1 Objetivo

Determinar, con evidencia verificable y sin confiar exclusivamente en los informes previos:

1. Qué registros cumplen los requisitos estructurales aprobados para CNN V1.
2. Qué registros permiten extraer una ventana válida de 3000 muestras y con qué variantes.
3. Qué método presenta mayor compatibilidad estructural, temporal y predictiva (sin equiparar automáticamente «mayor Macro F1» con «más compatible»).
4. Qué registros deben rechazarse y por qué, o quedar pendientes de validación.

### 1.2 Fuentes revisadas y verificadas

| Fuente | Uso en esta auditoría |
|---|---|
| `documentacion/INFORME_EVALUACION_P03.md` | Primera evaluación: REF, A, B1 (amplitud), B2 centrada en P, C |
| `documentacion/INFORME_SEGUNDA_EVALUACION_P03.md` | Segunda evaluación: B1-ACTUAL, B1-ENERGIA, B1-VENTANA, B2-P5 |
| `ia/pesos/cnn_v1/manifiesto_preprocesamiento.json` | Contrato CNN V1: `(3000,3)`, ZNE, 100 Hz, resta de media + estandarización con estadísticas de train |
| `ia/pesos/cnn_v1/INFORME_FINAL_CNN_V1.md` y `seleccion_umbral_v1.json` | Umbral congelado `0.2927532196044922`, métricas de referencia |
| `ia/pesos/cnn_v1/inventario_sha256.json` + `configuracion_entrenamiento.json` | Integridad de artefactos y configuración |
| `dataset_sismico_cubano/colab/splits_alternativo.csv` | Fuente canónica (1555 segmentos): etiqueta, `split_alternativo`, `t_inicio`, `p_seg`, `archivo_raw`, `sha256_raw`, `sha256_npy` |
| `dataset_sismico_cubano/scripts/procesar_senales.py` | Semántica real de `p_seg`/`t_inicio` (ver §2.3) y regla de corte P-5 s |
| CSV de inferencia de ambas evaluaciones (`resultados_inferencia.csv`, 6875 + 6672 filas) | Recálculo pareado independiente en esta auditoría |
| `windows_metadata.csv` de ambas evaluaciones y archivos `.npy` de ventanas | Disponibilidad de ventanas y equivalencias |
| Los 1555 MiniSEED y 1555 `.npy` referenciados | Auditoría estructural registro a registro (§4) |

### 1.3 Scripts de esta auditoría (fuera de producción)

Directorio: `D:\IA_Cache\Temp\opencode\p03_eval\auditoria_final\`

| Script | Propósito |
|---|---|
| `pareadas.py` | Conjuntos comunes REF/alterativa, duplicados, inconsistencias, métricas pareadas |
| `auditoria_estructural.py` | Inventario MiniSEED registro a registro (1555) |
| `analisis_auditoria.py` | `sha256_npy`, detalle de rechazados, subconjunto limpio (1ª pasada), equivalencia B2-P5 corregida |
| `correccion_alineacion.py` | Criterio de alineación revisado (≤1 muestra), clasificación final y métricas limpias revisadas |

Salidas principales: `metricas_pareadas.csv`, `metricas_pareadas_limpio.csv`, `metricas_pareadas_limpio2.csv`, `verificacion_pareada.json`, `inventario_estructural.csv`, `resumen_estructural.json`, `clasificacion_registros.csv`, `resumen_clasificacion.json`, `detalle_rechazados.json`, `inventario_registros_particulares.csv`, `resumen_auditoria.json`.

**Restricciones respetadas:** sin modificar producción, CNN V1, dataset, etiquetas, particiones, plan ni Git; sin implementar ninguna regla; sin instalar dependencias ni descargar archivos; sin eliminar resultados anteriores. No se eligió ningún parámetro usando test ni se ajustó el umbral.

---

## 2. Verificación de comparaciones pareadas

### 2.1 Inconsistencia encontrada en los informes previos

Ambos informes afirmaban comparaciones pareadas, pero sus **tablas globales presentaban denominadores distintos** para REF y cada alternativa (p. ej. REF n=1540 frente a B1-ACTUAL n=1444, B1-ENERGIA n=1442, B1-VENTANA n=1430, B2-P5 n=816). Esas tablas **no son pareadas**: mezclan el efecto del cambio de ventana con el efecto de excluir registros sin ventana válida. Esta auditoría las sustituye por comparaciones con conjuntos comunes exactos (§3).

### 2.2 Verificación ejecutada (`pareadas.py`)

Para cada alternativa (B1-ACTUAL, B1-ENERGIA, B1-VENTANA, B2-P5):

- Conjunto común = intersección exacta de `segmento_id` entre REF y la alternativa en `resultados_inferencia.csv` de la segunda evaluación.
- **Duplicados** por par `(segmento_id, alternativa)`: **0** en ambos CSV (6875 y 6672 filas).
- **Consistencia** en el conjunto común: `y_true`, `etiqueta` y `split` coinciden entre REF y la alternativa en el **100 %** de los registros (0 inconsistencias en las tres comprobaciones, para las cuatro alternativas).
- REF entre evaluaciones 1 y 2: mismos 1540 registros, **diferencia máxima de score = 0.0**, 0 diferencias de predicción/etiqueta/partición.
- Sin registros presentes en la alternativa y ausentes en REF (`solo_alterativa = 0` en los cuatro casos).

**Registros excluidos de cada comparación** (presentes en REF, sin ventana en la alternativa):

| Alternativa | Comunes | Solo REF (excluidos) | Excluidos sismo | Excluidos ruido |
|---|---:|---:|---:|---:|
| B1-ACTUAL | 1444 | 96 | 26 (20 train, 4 val, 2 test) | 70 (52 train, 8 val, 10 test) |
| B1-ENERGIA | 1442 | 98 | 30 (22/4/4) | 68 (52/10/6) |
| B1-VENTANA | 1430 | 110 | 42 (32/4/6) | 68 (56/6/6) |
| B2-P5 | 816 | 724 | 0 | 724 (580/72/72) — todo el ruido procesable |

### 2.3 Inconsistencia grave adicional detectada: definición de B2-P5 en la segunda evaluación

La segunda evaluación definió B2-P5 como «ventana que comienza 5 s antes de P» usando `t_P = t_inicio + p_seg`. **Esa fórmula es incorrecta** según el código de preparación del dataset:

- `procesar_senales.py:37`: `PRES_S = 5.0 # inicio del segmento antes del arribo P`
- `procesar_senales.py:195`: `inicio = t_origen + float(f["p_seg"]) - PRES_S`

Es decir, **`p_seg` es el tiempo de viaje origen→P (ak135), no el desplazamiento de P dentro del segmento**. El arribo P cae exactamente **5 s después de `t_inicio`** en la ventana de referencia de sismo. Por tanto:

- Inicio usado por la B2-P5 de la segunda evaluación: `t_inicio + p_seg − 5 s`
- Desfase respecto a la ventana de entrenamiento (REF): `p_seg − 5 s` → **mínimo 3.41 s, mediana 23.2 s, máximo 47.32 s; 0 de 827 sismos coinciden con REF**.

**Consecuencias:** las métricas etiquetadas «B2-P5» en la segunda evaluación **no** reproducen la ventana de entrenamiento; corresponden a ventanas desplazadas hacia la coda. No deben citarse como evidencia de compatibilidad temporal.

**Corrección verificada en esta auditoría:** la ventana B2-P5 *correctamente definida* (extraer 3000 muestras desde el índice temporal de `t_inicio`, i.e. P−5 s) es **idéntica, muestra a muestra, a la ventana REF en los 816 sismos** de la segunda evaluación (`analisis_auditoria.py`: iguales=816, distintos=0, maxdiff=0.0). B2-P5 corregida ≡ REF sobre sismo; no aporta una regla distinta y sigue condicionada a conocer P. En §3 y §6 se distingue siempre entre «B2-P5 (eval2, mal definida)» y «B2-P5 corregida».

### 2.4 Otras inconsistencias resueltas

| Inconsistencia | Resolución verificada |
|---|---|
| `sha256_npy` del split no coincide con el hash de bytes del archivo `.npy` (1555/1555) | No es corrupción: el valor del CSV es `SHA256(arr.tobytes())` (C-order, float32), sin cabecera `.npy`. Recalculado así: **1555/1555 coinciden**. Debe documentarse la definición (§10). |
| Primera evaluación: «múltiples fragmentos solo en HHE» | Incorrecto/incompleto: los 15 registros multifragmento tienen ≥2 fragmentos en **los tres** componentes (HHZ/HHN/HHE), con conteos de 2 a 7 por canal. |
| Validación previa no comprobaba alineación temporal entre componentes | Detectado 1 registro con desfase real de inicio (2.09 s en HHN) y 4 con diferencias de 1 µs (ruido de representación, <1 muestra): ver §4.3 y §7. |
| `metadata.csv` (1383 filas) no cubre los 1555 del split final | Confirmado (694 IDs solo en split, 522 solo en metadata). Se mantiene `splits_alternativo.csv` como fuente canónica; no afecta a esta auditoría. |

---

## 3. Métricas corregidas

Convención: **cada par REF-vs-alternativa se calcula sobre su conjunto comúnexacto** (mismos IDs, mismos denominadores, mismas etiquetas). Se presenta el conjunto común completo y, como análisis de sensibilidad, el subconjunto **estructuralmente limpio revisado** (§4.3 y §7: 1539 registros sin fallos estructurales; excluye los 16 incompatibles). Las diferencias entre ambas presentaciones son ≤0.002 en Macro F1: la exclusión estructural no altera las conclusiones. En B2-P5 las métricas de clase ruido son «—» (no hay ruido en el conjunto; especificidad y ROC AUC no definibles).

### 3.1 Global — conjunto común completo

| Par (n común) | Método | Acc | Prec sismo | Rec sismo | Espec. | F1 sismo | F1 ruido | Macro F1 | Bal. Acc | ROC AUC | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| REF vs B1-ACTUAL (1444) | REF | 0.9314 | — | 0.9418 | 0.9190 | — | — | 0.9308 | — | 0.9807 | 601 | 53 | 46 | 744 |
| | B1-ACTUAL | 0.8407 | 0.8784 | 0.8228 | 0.8624 | 0.8497 | 0.8306 | 0.8402 | 0.8426 | 0.9255 | 564 | 90 | 140 | 650 |
| REF vs B1-ENERGIA (1442) | REF | 0.9307 | — | 0.9415 | 0.9177 | — | — | 0.9300 | — | 0.9808 | 602 | 54 | 46 | 740 |
| | B1-ENERGIA | 0.8433 | 0.8889 | 0.8142 | 0.8780 | 0.8499 | 0.8360 | 0.8430 | 0.8461 | 0.9220 | 576 | 80 | 146 | 640 |
| REF vs B1-VENTANA (1430) | REF | 0.9329 | — | 0.9419 | 0.9223 | — | — | 0.9324 | — | 0.9812 | 605 | 51 | 45 | 729 |
| | B1-VENTANA | 0.8084 | 0.8956 | 0.7313 | 0.8994 | 0.8051 | 0.8116 | 0.8083 | 0.8153 | 0.8953 | 590 | 66 | 208 | 566 |
| REF vs B2-P5 eval2* (816) | REF | 0.9375 | 1.0000 | 0.9375 | — | 0.9677 | — | — | — | — | 0 | 0 | 51 | 765 |
| | B2-P5 eval2* | 0.9216 | 1.0000 | 0.9216 | — | 0.9592 | — | — | — | — | 0 | 0 | 64 | 752 |

\*B2-P5 de la segunda evaluación está **mal definida** (§2.3): ventana desplazada (mediana +23.2 s respecto a REF). Se muestra solo para trazabilidad; la B2-P5 corregida coincide con REF (§6). Las matrices de REF difieren ligeramente entre filas porque cada par usa su propio conjunto común: eso es correcto en un diseño pareado y debe leerse así.

### 3.2 Por partición — subconjunto estructural limpio revisado

Train y validación se muestran como evidencia exploratoria; **test se muestra separado como evaluación final** (sin usarlo para elegir parámetros). Valores: Macro F1 (Accuracy) de REF(común) → alternativa.

| Par | Train REF → Alt | Val REF → Alt | Test REF → Alt |
|---|---|---|---|
| vs B1-ACTUAL (n=1443 global) | 0.9304 (0.9310) → 0.8417 (0.8422) | 0.9149 (0.9155) → 0.8094 (0.8099) | 0.9493 (0.9504) → 0.8569 (0.8582) |
| vs B1-ENERGIA (n=1441) | 0.9303 (0.9309) → 0.8442 (0.8446) | 0.9063 (0.9071) → 0.8213 (0.8214) | 0.9506 (0.9510) → 0.8529 (0.8531) |
| vs B1-VENTANA (n=1429) | 0.9330 (0.9336) → 0.8103 (0.8103) | 0.9094 (0.9097) → 0.7776 (0.7778) | 0.9500 (0.9504) → 0.8221 (0.8227) |
| vs B2-P5 eval2* (n=816, solo sismo) | Rec: 0.9372 → 0.9250 | Rec: 0.9024 → 0.8780 | Rec: 0.9753 → 0.9383 |

Detalle completo (precisión, recall, especificidad, F1 por clase, ROC AUC y matrices por partición) en `metricas_pareadas.csv` y `metricas_pareadas_limpio2.csv` de la auditoría.

### 3.3 Lectura corregida de los resultados

- La degradación B1 frente a REF **no se explica por el entorno**: en comparaciones pareadas sobre idénticos registros, la caída de Macro F1 es de 0.090 (ACTUAL), 0.087 (ENERGIA) y 0.124 (VENTANA) a nivel global.
- **B1-ACTUAL y B1-ENERGIA son prácticamente indistinguibles**: global (limpio) Macro F1 0.8400 vs 0.8428; en test, ACTUAL 0.8569 > ENERGIA 0.8529; en validación, ENERGIA 0.8213 > ACTUAL 0.8094. El orden se invierte entre particiones: no hay evidencia para declarar una ganadora.
- **B1-VENTANA es consistentemente peor en recall de sismo** (global limpio 0.7313; test 0.7200) pese a su mayor especificidad (0.8992 global).
- Cambios pareados de predicción: ACTUAL 193/1444 (13.4 %), ENERGIA 200/1442 (13.9 %), VENTANA 244/1430 (17.1 %), B2-P5 eval2 37/816 (4.5 %, solo sismo y ventana desplazada).

---

## 4. Auditoría estructural

Método: lectura ObsPy de los 1555 MiniSEED referenciados (sin modificarlos), comparación con `splits_alternativo.csv`, SHA-256 recomputados y cálculo de picos B1 sobre la longitud común. Detalle completo en `inventario_estructural.csv` (1555 filas) y `resumen_estructural.json`.

### 4.1 Requisitos verificables con los datos disponibles (A)

| Requisito aprobado | Verificación | Resultado |
|---|---|---|
| Red CW | `stats.network` en MiniSEED + columna `red` | **1555/1555 CW** |
| Localización 00 | `stats.location` | **1555/1555 «00»** |
| Canales HHZ/HHN/HHE presentes | `stats.channel` por traza | **1555/1555** tienen exactamente {HHZ, HHN, HHE}; 0 faltantes; sin canales extra |
| Estación coincidente con split | `stats.station` vs `estacion` | **1555/1555** |
| fs = 100 Hz | `sampling_rate` por traza | **1555/1555** (100.0 en las tres componentes) |
| ≥3000 muestras | `npts` mínimo por registro | **1555/1555** cumplen (mínimos observados del orden de 19 000) |
| Datos finitos (sin NaN/Inf) | `np.isfinite` sobre las 3 componentes | **1555/1555** finitos |
| Integridad MiniSEED | SHA-256 de archivo vs `sha256_raw` | **1555/1555 coinciden** |
| Integridad ventana `.npy` | SHA-256 sobre `arr.tobytes()` vs `sha256_npy` | **1555/1555 coinciden** (definición aclarada, §2.4) |
| Existencia de archivos | Disco | **1555/1555** MiniSEED y `.npy` presentes; 0 errores de lectura |

### 4.2 Requisitos comprobados sobre MiniSEED (B)

| Requisito | Comprobación | Resultado |
|---|---|---|
| Un solo fragmento por componente | Conteo de trazas por canal | **1540/1555** con 1 por canal; **15** con 2–7 fragmentos por canal (los tres canales) |
| Continuidad / ausencia de huecos | (i) coherencia interna `npts` vs `(end−start)·fs+1` por traza; (ii) huecos entre fragmentos consecutivos | (i) **1555/1555 coherentes** dentro de cada traza. (ii) En los 15 multifragmento hay huecos reales entre fragmentos de **1.0 s a 66 s** (detalle en `detalle_rechazados.json`) |
| Alineación temporal entre componentes | Diferencias de `starttime` (HHN/HHE vs HHZ) | 1550 alineados exactos; 4 con offset de 1 µs (<1 muestra, irrelevante); **1 con offset real** (HHN +2.09 s, HHE +0.58 s: `RU_CCCC_20260727T161000_30s_1`) |
| Igualdad de `npts` entre componentes | Conteo por componente | 10 registros con `npts` desiguales; **con inicios alineados**, la extracción dentro de `min(npts)` sigue alineada en tiempo (observación no bloqueante, §4.3) |
| Sin interpolación/relleno/remuestreo/fusión | Revisión de scripts de extracción de las evaluaciones + esta auditoría | Ninguna evaluación fusionó fragmentos ni rellenó; la extracción fue por índices sobre trazas individuales |

### 4.3 Criterio de alineación adoptado en la clasificación (§7)

- **Bloqueante:** cualquier componente con ≠1 fragmento; inicio desplazado **>0.01 s (1 muestra)** respecto a HHZ.
- **No bloqueante (observación):** diferencias de `npts` con inicios alineados, y offsets ≤1 µs. Justificación: a igual `starttime`, el índice de muestra *k* designa el mismo instante en las tres componentes; una ventana extraída dentro de la longitud común está temporalmente alineada aunque las colas difieran. Exigir `npts` idénticos rechazaría registros utilizables sin ganancia de alineación. Este criterio requiere aprobación explícita (§10) porque endurece/suaviza la lectura de «correctamente alineados».

### 4.4 Requisitos no verificables con los datos disponibles (C) — pendientes

1. **Comportamiento en adquisición real** (descargas FDSN on-demand): duraciones, registros largos con varios eventos, múltiples máximos de energía y respuesta ante picos en los bordes no están cubiertos por este dataset (los MiniSEED auditados son los del dataset, de duraciones concretas). No se extrapola.
2. **Unidades en producción:** el dataset usa counts crudos de la red CW; que un cliente futuro descargue las mismas unidades/escala no puede verificarse hasta implementarlo.
3. **Calidad sismológica** (clipping, canales planos, timing GPS): fuera del listado estructural aprobado; no auditado (solo finitud).
4. **Regla de ventana final y destino de los registros sin ventana B1:** decisión pendiente (§10); esta auditoría no la presupone.
5. La verificación de que el cliente futuro exija red CW / localización 00 / HH* es **del futuro código de adquisición**, no de estos archivos (aquí solo se constata que los archivos del dataset sí los cumplen).

**No se afirma que los 1540 «procesables» de evaluaciones previas cumplan todos los requisitos:** con el criterio revisado, **1539** registros son estructuralmente válidos y **16** no (§5, §7).

---

## 5. Inventario de registros rechazados y pendientes

Inventario completo registro a registro (1555 filas, con picos, márgenes, fragmentos y motivos) en `clasificacion_registros.csv`; detalle de fragmentos/huecos en `detalle_rechazados.json`.

### 5.1 INCOMPATIBLES (16): fallo estructural obligatorio

| # | Segmento | Clase | Partición | Motivo verificado |
|---|---|---|---|---|
| 1 | SI_MASC_20200517T204745_30s | sismo | train | Multifragmento 2/2/2 (Z/N/E); hueco 63 s |
| 2 | SI_MASC_20200515T183414_30s | sismo | val | Multifragmento 3/4/4; huecos 0.01–1.0 s; npts desiguales entre primeras trazas |
| 3 | SI_CCCC_20160117T081802_30s | sismo | train | Multifragmento 2/2/2; hueco 1.0 s |
| 4 | SI_CCCC_20170120T061541_30s | sismo | train | Multifragmento 3/3/3; hueco 1.0 s |
| 5 | SI_CCCC_20160117T083051_30s | sismo | train | Multifragmento 2/2/2; hueco 1.0 s |
| 6 | SI_CCCC_20170122T230508_30s | sismo | train | Multifragmento 2/2/2; hueco 1.0 s |
| 7 | SI_CCCC_20170118T052050_30s | sismo | train | Multifragmento 2/2/2; hueco 1.0 s |
| 8 | SI_CCCC_20160119T014931_30s | sismo | test | Multifragmento 3/3/3; hueco 1.0 s |
| 9 | SI_MASC_20160425T032315_30s | sismo | test | Multifragmento 2/2/2; hueco 52 s |
| 10 | SI_CCCC_20160117T092007_30s | sismo | train | Multifragmento 7/7/7; huecos 1–4 s |
| 11 | SI_CCCC_20160117T091725_30s | sismo | train | Multifragmento 7/7/7; huecos 1–4 s |
| 12 | RU_MASC_20200425T205330_30s_0 | ruido | train | Multifragmento 2/2/2; hueco 66 s |
| 13 | RU_MASC_20200425T205600_30s_1 | ruido | train | Multifragmento 2/2/2; hueco 66 s |
| 14 | RU_MASC_20231207T201630_30s_0 | ruido | train | Multifragmento 3/3/3; huecos 9.1–11.3 s |
| 15 | RU_MASC_20240709T050630_30s_0 | ruido | train | Multifragmento 2/2/2; huecos 8.0–10.2 s |
| 16 | RU_CCCC_20260727T161000_30s_1 | ruido | train | Un fragmento, pero **inicios desalineados**: HHN +2.09 s, HHE +0.58 s vs HHZ |

Nota: los 15 primeros ya fueron excluidos por las evaluaciones previas (aunque atribuyendo el fallo solo a HHE); el nº 16 **fue procesado por error en ambas evaluaciones** (extracción por índice con componentes desplazadas en el tiempo). Su impacto es mínimo (1/1444) y se cuantifica en el subconjunto limpio (§3.2).

### 5.2 PENDIENTES DE VALIDACIÓN (60): estructuralmente válidos sin ventana B1

Registros que superan todo el control estructural pero cuyas **tres** variantes B1 no encuentran ventana centrada válida (pico a <1500 muestras del inicio o del final). **No son incompatibles**: es un fallo de la estrategia B1, no de la señal. 22 sismo y 38 ruido (train 45, val 9, test 6).

IDs: SI_CHIV_20210731T145807_30s, SI_MARV_20221114T045050_30s, SI_CHIV_20220327T134912_30s, SI_CHIV_20211106T154628_30s, SI_MASC_20200517T225214_30s, SI_CHIV_20221112T190926_30s, SI_CHIV_20221108T184200_30s, SI_MARV_20190420T071730_30s, SI_CHIV_20221223T085016_30s, SI_MARV_20221203T043406_30s, SI_MARV_20221113T011052_30s, SI_MARV_20221227T101915_30s, SI_MARV_20221218T002158_30s, SI_MASC_20160117T085213_30s, SI_MASC_20160117T065718_30s, SI_CCCC_20180720T182653_30s, SI_MARV_20230307T043019_30s, SI_MARV_20230319T074547_30s, SI_MARV_20230420T114551_30s, SI_CHIV_20230203T162158_30s, SI_MARV_20230204T065725_30s, SI_MARV_20230707T090650_30s, RU_SOR_20200522T095830_30s_0, RU_SOR_20200522T100100_30s_1, RU_CAIB_20220605T151430_30s_0, RU_CAIB_20220605T151700_30s_1, RU_CAIB_20220123T202930_30s_0, RU_CAIB_20220123T203200_30s_1, RU_MARV_20200627T231030_30s_0, RU_MARV_20200627T231300_30s_1, RU_MARV_20220919T063930_30s_0, RU_MARV_20220919T064200_30s_1, RU_CHIV_20220727T102030_30s_0, RU_CHIV_20220727T102300_30s_1, RU_MARV_20210214T025530_30s_0, RU_MARV_20210214T025800_30s_1, RU_MARV_20191024T212730_30s_0, RU_MARV_20191024T213000_30s_1, RU_NMDO_20191115T174730_30s_0, RU_NMDO_20191115T175000_30s_1, RU_MARV_20200816T013830_30s_0, RU_MARV_20200816T014100_30s_1, RU_MASC_20190210T185030_30s_0, RU_MASC_20190210T185300_30s_1, RU_CHIV_20220303T105330_30s_0, RU_CHIV_20220303T105600_30s_1, RU_CHIV_20190421T171530_30s_0, RU_CHIV_20190421T171800_30s_1, RU_CCCC_20200722T032730_30s_0, RU_CCCC_20200722T033000_30s_1, RU_SOR_20160808T101330_30s_0, RU_SOR_20160808T101600_30s_1, RU_MASC_20180915T050730_30s_0, RU_MASC_20180915T051000_30s_1, RU_CHIV_20250920T090130_30s_0, RU_CHIV_20250920T090400_30s_1, RU_CAIB_20210327T141530_30s_0, RU_CAIB_20210327T141800_30s_1, RU_CAIB_20230220T174330_30s_0, RU_CAIB_20230220T174600_30s_1.

### 5.3 Registros con comportamiento distinto entre variantes B1

Sobre los 1539 estructuralmente válidos: sin ventana ACTUAL 96, sin ENERGIA 98, sin VENTANA 110; **88 registros difieren en disponibilidad entre variantes** (al menos una tiene ventana y otra no), con picos que pueden diferir en cientos de segundos (p. ej. en varios registros la energía acumulada localiza el máximo al inicio/final mientras el pico instantáneo está en el interior). Relación completa con posiciones y márgenes en `clasificacion_registros.csv`.

### 5.4 Inconsistencias de metadatos/tiempos observadas

1. `p_seg` mal interpretado en la segunda evaluación (§2.3): es tiempo de viaje origen→P, no desplazamiento en el segmento.
2. 4 registros con `starttime` difiriendo en 1 µs entre componentes (artefacto de representación; sin efecto a 100 Hz).
3. 10 registros con `npts` desiguales entre componentes (desde ±1 muestra hasta ~10 s de cola): con inicios alineados no rompen la alineación de una ventana dentro de la longitud común.
4. `metadata.csv` incompleto respecto al split canónico (§2.4); sin efecto en esta auditoría al usar el split.
5. `sha256_npy` definido sobre `tobytes()`, no sobre el archivo: aclarado y verificado (§2.4).

---

## 6. Comparación metodológica de ventanas

Se distinguen tres ejes independientes. «Mayor Macro F1» **no** implica «mayor compatibilidad».

| Método | 1. Compatibilidad estructural | 2. Compatibilidad temporal con el entrenamiento | 3. Comportamiento predictivo (pareado, §3) |
|---|---|---|---|
| **REF** (P−5 s sismo / inicio ruido) | Ventana preexistente del dataset; exige conocer `t_inicio` | **Total**: es la ventana de entrenamiento. En sismo, pico de energía mediano a P+19.6 s (ventana P−5…P+25) | Macro F1 global 0.931 (su propio conjunto); test 0.950–0.954. Es el techo de referencia, no una regla de adquisición para señales desconocidas |
| **B1-ACTUAL** (`Σ|·|`) | Centrada en `argmax`; sin ventana si el pico está a <1500 muestras del borde (96/1539) | Baja-media: inicio mediano **P+9.6 s** (desplazado +14.6 s vs REF), IQR 0.4–21.7 s, extremos −164…+565 s. El máximo instantáneo puede ser coda, transitorio o evento secundario | Global limpio Macro F1 0.8400 (test 0.8569); cambios vs REF 13.4 %; recall sismo 0.8228 |
| **B1-ENERGIA** (`Σ(·²)`) | Igual que ACTUAL (98/1539 sin ventana) | Baja-media, casi idéntica a ACTUAL (mediana inicio−REF +9.8 s; diferencia de picos entre variantes: mediana 0 s, IQR −0.1…+0.13 s) | Global limpio 0.8428 (test 0.8529); cambios 13.9 %; recall 0.8142, especificidad 0.8779 |
| **B1-VENTANA** (acumulada 1 s) | Sin ventana en 110/1539; el suavizado desplaza el máximo hacia energía sostenida | Baja: inicio mediano P+11.2 s pero IQR muy amplio (0.5–53.6 s) y media +75 s: máximo riesgo de anclarse en coda/energía larga | Global limpio 0.8082 (test 0.8221); recall sismo 0.7313 — el más perjudicado; cambios 17.1 % |
| **B2-P5 corregida** (inicio = P−5 s) | Solo definible si se conoce P; en sismo = REF (816/816 idéntica) | **Total en sismo** (reproduce el corte de entrenamiento); nula en ruido (no hay P) | Idéntica a REF sobre sismo por construcción (arrays iguales). **Referencia condicionada a conocer P, no regla general** |
| B2-P5 eval2 (mal definida) | Extraíble en 816 sismos | **Nula**: desplazada mediana +23.2 s vs REF (coda) | No interpretable como compatibilidad; descartar sus métricas como evidencia temporal |

**Ventajas/limitaciones sintéticas:**

- REF/B2-P5 corregida: máxima fidelidad temporal, pero exigen información (P o `t_inicio` de entrenamiento) que la adquisición de una señal desconocida no tiene.
- B1-ACTUAL/ENERGIA: aplicables sin conocer clase ni P, con degradación pareada ~0.09 de Macro F1 y 6.2–6.4 % de registros sin ventana centrada válida. Entre ambas no hay diferencia estable entre particiones (§3.3).
- B1-VENTANA: sin ventaja observada; peor recall y mayor dispersión temporal. Su parámetro (1 s) fue fijado a priori, no validado aquí.
- Riesgo transversal de B1: en registros largos el máximo global puede caer en un evento secundario o en la coda tardía (colas de la distribución: inicio hasta +565…+574 s respecto a REF en sismo). El máximo de energía **no** se asume representativo del evento principal.

---

## 7. Clasificación de compatibilidad (basada en evidencia)

**Criterios aplicados:**

- **INCOMPATIBLE:** falla ≥1 requisito estructural obligatorio verificable (§4): multifragmento en cualquier componente, o inicios desalineados >1 muestra, o fs≠100, o componente ausente, o red/localización/estación incorrectas, o <3000 muestras, o datos no finitos, o SHA-256 del MiniSEED no coincidente.
- **COMPATIBLE:** supera todo lo anterior **y** al menos una variante B1 evaluada logra extraer una ventana centrada válida. (Si el usuario aprueba una única variante, la categoría de los registros sin ventana *en esa variante* pasaría a pendiente: ver sensibilidad abajo.)
- **PENDIENTE DE VALIDACIÓN:** estructuralmente válido pero **ninguna** variante B1 logra ventana (pico junto a un borde). Categoría de la *estrategia*, no de la señal.

| Categoría | Total | Sismo | Ruido | Train | Val | Test |
|---|---:|---:|---:|---:|---:|---:|
| COMPATIBLE | **1479** | 794 | 685 | 1187 | 145 | 147 |
| PENDIENTE DE VALIDACIÓN | **60** | 22 | 38 | 45 | 9 | 6 |
| INCOMPATIBLE | **16** | 11 | 5 | 13 | 1 | 2 |

Sensibilidad a la regla que finalmente se apruebe (sobre los 1539 estructuralmente válidos): con B1-ACTUAL serían compatibles 1443 y pendientes 96; con B1-ENERGIA, 1441 y 98; con B1-VENTANA, 1429 y 110. Los 16 incompatibles y la distinción estructural/estrategia no dependen de esa elección.

---

## 8. Limitaciones

1. **Etiquetas automáticas** del dataset (sin revisión sismológica humana completa): las métricas miden acuerdo con esas etiquetas, no verdad sismológica.
2. **Registros del dataset ≠ adquisición real futura:** duraciones y contextos de descarga difieren; el comportamiento de B1 con registros muy largos, varios eventos o picos empatados no se ha probado en descargas FDSN nuevas (no autorizadas en esta tarea).
3. **B2-P5 corregida no se infirió de nuevo** porque se verificó igualdad exacta de arrays con REF en 816/816 (determinismo del modelo al reutilizar scores de REF); no se presentan como inferencia independiente.
4. **Entorno de ejecución** Windows/Keras 3.15.1 frente a entrenamiento Linux/Keras 3.13.2: las métricas REF reproducen el informe CNN V1 con diferencias ≤0.0014; las comparaciones pareadas internas no dependen de esa diferencia.
5. **Tolerancia de alineación (≤1 muestra) y no-bloqueo por `npts` desiguales** son decisiones interpretativas de esta auditoría (§4.3), pendientes de aprobación; con tolerancia cero cambiarían las categorías de ≤11 registros (cuantificado en §5).
6. Sin escaneos de calidad adicionales (clipping, flatline, timing GPS) porque no forman parte de los requisitos aprobados listados para P03.

---

## 9. Recomendación técnica

**Esta auditoría no aprueba ninguna alternativa. La decisión corresponde al usuario (§10).**

Evidencia disponible para decidir:

1. **Compatibilidad estructural:** 1539/1555 registros superan los requisitos verificables; 16 deben rechazarse (15 multifragmento con huecos reales de 1–66 s y 1 desalineado 2.09 s). Ningún registro es incompatible por red (CW), localización (00), fs (100 Hz), componentes, finitud o integridad SHA-256: todos cumplen.
2. **Compatibilidad temporal:** solo REF —y, en sismo, B2-P5 corregida, que es idéntica a ella— reproduce la ventana de entrenamiento (P−5 s). Ninguna variante B1 la reproduce; su ancla (máximo de energía) se desplaza en mediana ~10 s y en cola hasta ~10 min respecto al corte de entrenamiento.
3. **Comportamiento predictivo pareado:** sobre conjuntos comunes y subconjunto limpio, B1-ACTUAL y B1-ENERGIA pierden ~0.087–0.091 de Macro F1 frente a REF, con el orden entre ambas **invertido entre validación y test**; B1-VENTANA pierde ~0.124 y sacrifica recall de sismo (0.73). La evidencia **no** permite declarar una variante B1 superior de forma robusta.

Recomendación técnica (no decisoria):

- Usar las **tablas pareadas de §3** y la **clasificación de §7** como base de la decisión, descartando las tablas globales no pareadas de los informes previos y la B2-P5 mal definida de la segunda evaluación.
- Corregir en la documentación del proyecto la semántica de `p_seg` (tiempo de viaje origen→P) y la definición de `sha256_npy`, con independencia de la regla que se elija.
- Si se adopta una regla B1 como regla general para señales desconocidas, asumir explícitamente su coste medido (≈9 puntos de Macro F1 en este dataset) y el destino de los registros sin ventana en el borde (96–110 según variante); si la fidelidad al entrenamiento es prioritaria, la única opción fiel exige resolver de antemano cómo se conocerá P (o `t_inicio`) en adquisición, lo que es una decisión de arquitectura posterior a P03.

---

## 10. Decisiones que requieren aprobación del usuario

| # | Decisión | Opciones / impacto |
|---|---|---|
| D1 | **Regla de selección de ventana** | (a) Regla tipo REF con P conocido (fidelidad total, condicionada); (b) B1-ACTUAL; (c) B1-ENERGIA; (d) B1-VENTANA; (e) diferir/decidir tras más evidencia. B1-ACTUAL vs B1-ENERGIA no se distinguen con la evidencia actual (orden invertido val/test) |
| D2 | **Criterio de alineación** | Aprobar tolerancia ≤1 muestra y tratar `npts` desiguales (con inicios alineados) como no bloqueantes, o exigir igualdad estricta (rechazaría hasta 11 registros adicionales) |
| D3 | **Registros con pico junto al borde** (60–110 según variante) | Rechazo, o una regla de rescate distinta (que sería una regla nueva a evaluar; el padding está prohibido por las decisiones aprobadas) |
| D4 | **Registros incompatibles** (16) | Confirmar rechazo por multifragmento/desalineación real, sin fusión ni interpolación (conforme a lo aprobado) |
| D5 | **Documentación de trazabilidad** | Fijar `sha256_npy = SHA256(arr.tobytes())` y corregir la semántica de `p_seg` en artefactos futuros |
| D6 | **Ámbito de la evidencia** | Aceptar que la validez se ha medido sobre los MiniSEED del dataset y decidir si se exige una prueba adicional sobre descargas FDSN reales de distinta duración/multi-evento antes de implementar |

---

## Anexo. Archivos generados por esta auditoría

Todos fuera del código de producción, en `D:\IA_Cache\Temp\opencode\p03_eval\auditoria_final\`:

`pareadas.py`, `auditoria_estructural.py`, `analisis_auditoria.py`, `correccion_alineacion.py`, `metricas_pareadas.csv`, `metricas_pareadas_limpio.csv`, `metricas_pareadas_limpio2.csv`, `verificacion_pareada.json`, `inventario_estructural.csv`, `resumen_estructural.json`, `resumen_auditoria.json`, `resumen_clasificacion.json`, `clasificacion_registros.csv`, `inventario_registros_particulares.csv`, `detalle_rechazados.json`.

**Confirmación:** no se modificaron producción, CNN V1 (pesos/umbral/normalización), dataset, etiquetas, particiones, plan de Fase 1, informe general ni Git; no se hicieron commits ni push; no se eliminaron resultados anteriores; no se implementó ninguna regla de ventanas.

---

**Fin del informe — Auditoría final P03**

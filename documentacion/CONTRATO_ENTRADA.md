# Contrato de entrada — Adquisición → Inferencia (SismoDetect)

**Proyecto:** SismoDetect  
**Documento:** `documentacion/CONTRATO_ENTRADA.md`  
**Versión:** 1.0 — consolidación de decisiones aprobadas y precisiones técnicas (aprobado)  
**Fecha:** 2026-12-24  
**Fecha de aprobación:** 2027-01-01  
**Estado:** **APROBADO.** Es el contrato técnico aprobado de la interfaz Adquisición → Inferencia de SismoClass. Puede utilizarse como base de implementación.

**Fuentes de referencia:** `documentacion/PLAN_MAESTRO.md` (v1.4.0), `documentacion/PLAN_FASE_1.md` (v1.4.0), decisiones P03 D1–D6 aprobadas, `documentacion/INSPECCION_CNN_V1.md`, `documentacion/AUDITORIA_FASE_0.md`, `documentacion/INFORME_EVALUACION_P03.md`, `documentacion/INFORME_SEGUNDA_EVALUACION_P03.md`, `documentacion/INFORME_AUDITORIA_FINAL_P03.md` y las 19 decisiones aprobadas que se enumeran en la sección 10. La planificación v1.4.0 es la referencia principal. Este documento no modifica la CNN V1, sus pesos, arquitectura, umbral, estadísticas ni procedimiento de entrenamiento.

**Nota de versión:** la v0.2 incorpora las decisiones aprobadas y cierra las precisiones P-02, P-05, P-07, P-08, P-09 y P-10, además de C-01 a C-05. No se ejecutó ningún cambio de código, modelo, base de datos ni dependencia.

---

## 1. Propósito, alcance y límites de responsabilidad

Este contrato define la interfaz lógica entre la **adquisición** (`apps.adquisicion.services`, F1.3) y el **preprocesamiento e inferencia** (`ia.procesamiento` e `ia.inferencia`, F1.4) para el flujo de la CNN V1.

Flujo lógico:

```text
apps.analisis (OrquestadorAdquisicion, F1.5) coordina:
  1. apps.catalogo: validación de estación y clasificación
  2. apps.adquisicion.services (F1.3): consulta y descarga FDSN, validación,
     selección de ventana D1, NPY crudo, hashes D5 y publicación
  3. verificación de integridad del NPY crudo (sha256_npy_array y sha256_npy_file)
  4. ia.procesamiento + ia.inferencia (F1.4): preprocesamiento, CNN V1,
     tensor final en NPY independiente y resultado
  5. apps.analisis: persistencia de Analisis y TENSOR_ENTRADA_CNN
```

### 1.1 Responsabilidades de adquisición (`apps.adquisicion`)

- Ejecutar la consulta FDSN y descargar el MiniSEED original conforme a la política de proveedor, timeouts, reintentos, límite de descarga y duración de la sección 2.
- Leer el MiniSEED original con ObsPy sin reescribirlo y realizar la validación estricta de estructura y QC de la sección 3.
- Calcular `sha256_miniseed` sobre todos los bytes del `.mseed` original recibido.
- Seleccionar la ventana de 3000 muestras según D1 (B1-ACTUAL como estrategia inicial) y las precisiones de la sección 4.
- Generar el `.npy` crudo oficial `(3000, 3)`, `float32`, ZNE, counts crudos, sin normalización.
- Calcular y verificar los hashes D5 que correspondan antes de publicar.
- Registrar el intento, el estado de validación, el motivo, el detalle, la fecha/hora y la etapa del fallo.
- Gestionar la publicación atómica, los escenarios de fallo A y B y la conservación o eliminación de archivos de la sección 6.
- No entregar NPY crudo a inferencia para registros rechazados, pendientes históricos ni nuevos registros sin ventana válida.

**Prohibiciones de adquisición:**

- No fusionar fragmentos, interpolar, rellenar, aplicar padding ni remuestrear.
- No usar `Stream.merge`, `fill_value='interpolate'` ni reparar cabeceras o muestras.
- No restar media ni estandarizar: eso corresponde exclusivamente a `ia.procesamiento`.
- No ejecutar la CNN, clasificar ni importar `ia`.
- No importar `apps.analisis` (evitar dependencia circular).
- No modificar el MiniSEED original ni el dataset externo.
- No aplicar criterios de QC no aprobados (porcentaje de ceros, amplitud mínima, clipping, filtros, detrend, etc.).

### 1.2 Responsabilidades de preprocesamiento e inferencia (`ia`)

- `ia.procesamiento.preprocesamiento` es el único responsable de la normalización CNN:
  1. restar la media temporal por segmento y canal;
  2. estandarizar con las estadísticas congeladas de entrenamiento (`media_train` y `desviacion_train`);
  3. producir el tensor final en `float32`.
- `ia.procesamiento` no recalcula estadísticas, no filtra, no aplica detrend, no remuestrea y no modifica el archivo crudo de entrada.
- Antes de cargar el modelo o ejecutar `predict`, la inferencia verifica `sha256_npy_array` y `sha256_npy_file` del NPY crudo contra los valores persistidos en `SenalProcesada` (decisión DA-09; sección 7).
- `ia.inferencia.pipeline` recibe la ruta del `.npy` crudo y los hashes esperados, ejecuta la verificación de integridad, el preprocesamiento, la CNN V1 con el umbral congelado `0.2927532196044922` y produce el `ResultadoInferencia` y el tensor final en un NPY independiente.
- `ia` no importa Django ni llama directamente a FDSN ni a la base de datos.
- Un rechazo de compatibilidad, de integridad o de validación de entrada no debe importar TensorFlow ni llamar al modelo.

### 1.3 Coordinación (F1.4/F1.5)

- `OrquestadorAdquisicion` (`apps.analisis.services`) es el único punto que coordina adquisición, verificación previa a inferencia, inferencia y persistencia de `Analisis` y `TENSOR_ENTRADA_CNN`.
- El orquestador lee de `SenalProcesada` los hashes `sha256_npy_array` y `sha256_npy_file` esperados y los entrega al pipeline de inferencia como datos; `ia` no consulta la base de datos.
- La vista web no invoca comandos de `manage.py` directamente.
- No debe existir doble normalización entre adquisición e inferencia.

---

## 2. Solicitud, proveedor FDSN y descarga

### 2.1 Solicitud lógica documentada

| Elemento | Valor o condición documentada | Fuente |
|---|---|---|
| Red | `CW` | F1.3, reglas 1–2; Plan Maestro §6 |
| Estación | Código de estación validado en el catálogo | F1.3-T9; F1.2 |
| Localización | `00` | F1.3, regla 2 |
| Canales | `HHZ`, `HHN`, `HHE` | F1.3, regla 1 |
| Frecuencia exigida | `100 Hz` exacta, sin banda de tolerancia | F1.3, reglas 3 y 6; decisión C-05 |
| Muestras de la ventana | `3000` muestras contiguas = `30 s` exactos a 100 Hz | F1.3, regla 4 |
| Datos de entrada | MiniSEED descargado desde FDSN | F1.3-T4, T9 |
| Proveedor principal | EarthScope/IRIS (FDSN) | Decisión DA-10 |
| Proveedores alternativos | Configurables, solo si cumplen íntegramente este contrato y la validación de la sección 3 | Decisión DA-11 |
| Parámetros de comando | `red`, `estacion`, `canales`, `t_inicio`, `duracion` | F1.3-T9 |
| Duración inicial de adquisición | `60 s`, ampliable cuando sea necesario para obtener una ventana válida, sin alterar los requisitos de la CNN | Decisión DA-19; F1.3 |
| Contexto del intento | `IntentoAdquisicion`: usuario, fecha/hora, red, estación, canales, `t_inicio`, `duracion`, endpoint FDSN, estado, motivo, detalle y etapa del fallo | F1.3-T1; sección 8 |

`t_inicio` y `duracion` son parámetros de la solicitud. La conversión a la consulta FDSN es: `starttime = t_inicio` y `endtime = t_inicio + duracion`, sobre el intervalo UTC semiabierto `[t_inicio, t_inicio + duracion)`. `t_inicio` es un dato aportado por el usuario o el flujo de aplicación; este contrato no fija una fecha concreta. `duracion` es la duración descargada solicitada en segundos; su valor inicial documentado es 60 s y puede ampliarse en una nueva solicitud cuando se necesite una ventana de 3000 muestras.

### 2.2 Lo que recibe físicamente la adquisición

- La respuesta MiniSEED de FDSN, que debe contener exactamente las tres componentes `HHZ`, `HHN`, `HHE` de la estación solicitada.
- Los bytes originales del MiniSEED, que se conservan sin modificación para el cálculo de `sha256_miniseed` y, si el registro se acepta y publica, para su retención permanente.
- Los metadatos de la consulta y del intento necesarios para la trazabilidad, incluido el proveedor y el endpoint utilizados.

### 2.3 Lo que la adquisición no recibe

- Etiquetas de clase (`sismo`/`ruido`).
- `p_seg` ni información del arribo P para la selección de ventana en producción.
- Arrays previamente normalizados, estandarizados o pertenecientes al dataset de entrenamiento.
- Carga manual de archivos MiniSEED/NPY: expresamente excluida de la Fase 1.

### 2.4 Política de proveedor, red, límites y duración

| Aspecto | Regla del contrato | Decisión |
|---|---|---|
| Proveedor principal | EarthScope/IRIS como proveedor FDSN principal | DA-10 |
| Proveedores alternativos | Configurables por el usuario; deben entregar MiniSEED que cumpla íntegramente los requisitos de entrada de la CNN y superar la misma validación estructural y de QC; no pueden relajar ninguna regla | DA-11 |
| Endpoint | El endpoint FDSN concreto es configuración; el proveedor y endpoint seleccionados se registran en el intento (`endpoint_fdsn`) | F1.3-T1; DA-10/DA-11 |
| Timeout de conexión | `10 s` | DA-12 |
| Timeout de lectura | `60 s` | DA-13 |
| Reintentos | Máximo 3 intentos totales: intento inicial + 2 reintentos adicionales, solo ante errores temporales | DA-14 |
| Pausas entre intentos | `2 s` tras el primer fallo y `5 s` tras el segundo | DA-15 |
| Errores no reintentables | Errores definitivos y HTTP 204 no se reintentan | DA-16 |
| Límite de descarga | `50 MB` iniciales, configurables por el usuario | DA-17 |
| Aplicación del límite | Se aplica durante la descarga; al superarlo se aborta la recepción y no se publica nada | DA-18 |
| Duración inicial | `60 s`; ampliable cuando sea necesario sin alterar los requisitos de la CNN | DA-19 |

Precisiones de aplicación:

- **Errores temporales reintentables:** fallo o timeout de conexión, timeout o error de lectura y respuestas HTTP `5xx`. Cada reintento es una nueva petición completa; no se reanuda, concatena ni publica una descarga parcial, y los temporales del intento fallido se eliminan.
- **Errores definitivos no reintentables:** respuestas HTTP `4xx` y cualquier error definitivo de la consulta. HTTP `204 No Content` (sin datos) no se reintenta. Tras agotar los intentos permitidos por errores temporales no se realizan más peticiones.
- **Límite de descarga:** se contabilizan los bytes recibidos durante la descarga en streaming y se aborta en cuanto se supera el límite, aunque la cabecera `Content-Length` no lo anuncie o anuncie menos. El valor inicial es `50 MB` (`52 428 800` bytes) y el usuario puede configurarlo. Superar el límite produce fallo de adquisición, no un registro válido.
- **Duración:** la duración de adquisición `60 s` es el valor inicial, no un máximo ni una obligación de entregar exactamente 60 s de datos si el proveedor devuelve otro tramo. Puede solicitarse una duración mayor cuando sea necesario. La ampliación afecta únicamente a la solicitud de descarga: la ventana de entrada a la CNN sigue siendo exactamente de 3000 muestras contiguas a 100 Hz y no se rellena, interpola ni completa artificialmente un registro sin ventana válida.
- **Proveedor alternativo:** el cambio de proveedor no cambia el formato lógico de entrada ni la validación; el proveedor elegido y el endpoint quedan trazados en el intento.

### 2.5 Fallo de la consulta o descarga

Si la consulta o descarga no llega a entregar un MiniSEED completo, no se crea ni publica `.mseed`, `.npy` ni registro de señal en ubicaciones definitivas; se eliminan los temporales del intento y se conserva en `IntentoAdquisicion` el estado `fallido` con el código, detalle, fecha/hora y etapa del fallo (sección 8).

---

## 3. MiniSEED original: estructura, formato y condiciones de aceptación

### 3.1 Estructura y formato

- El archivo recibido es un **MiniSEED** obtenido de FDSN y leído con ObsPy (`obspy.read`) desde el archivo o sus bytes originales.
- El archivo original se conserva sin reescritura para los registros aceptados y publicados; los datos representan **counts crudos** no modificados.
- Debe contener **exactamente tres componentes**: `HHZ`, `HHN`, `HHE`, con red `CW` y localización `00`.
- La correspondencia física de canales es fija: `HHZ` → componente Z, `HHN` → componente N, `HHE` → componente E (orden ZNE).
- La frecuencia de muestreo debe ser **exactamente `100 Hz`**.
- Cada componente debe contener **un solo fragmento** y no debe presentar huecos, discontinuidades ni interrupciones.
- Cada componente debe contener **al menos 3000 muestras contiguas** para poder extraer una ventana.

### 3.2 Lectura, `MaskedArray`, muestras enmascaradas y cabeceras (P-02 resuelto)

- **Lectura:** se usa el lector MiniSEED de ObsPy (`obspy.read`) sin opciones que fusionen, interpolen o rellenen datos. El archivo original no se modifica.
- **`MaskedArray` y muestras enmascaradas:** si los datos de una traza son un `numpy.ma.MaskedArray` y existe al menos una muestra enmascarada (`mask` verdadero), el registro se rechaza con `MUESTRA_ENMASCARADA`; no se usa `fill_value`, no se rellena ni se interpola. Si el `MaskedArray` no tiene ninguna muestra enmascarada, se usan sus valores numéricos subyacentes sin relleno; convertirlos a `ndarray` para validación o conversión no modifica el archivo original.
- **Cabeceras y codificación MiniSEED:** los campos de cabecera que se verifican son los estructurales: red, estación, localización, canal, `sampling_rate`, `starttime` y extensión/`npts` de los datos. La variante de MiniSEED, compresión, longitud de registro, blockettes, flags de calidad y metadatos adicionales son informativos: no se usan como criterio de aceptación ni para alterar muestras, siempre que ObsPy pueda leer el archivo íntegramente y se cumplan las reglas estructurales y de QC. Un archivo que ObsPy no puede leer se rechaza con `MINISEED_ILEGIBLE`; no se intenta reparar su cabecera.
- **Fragmentos y huecos:** si la lectura devuelve más de una traza para un mismo componente, el registro se rechaza con `MULTIFRAGMENTO`. Si existe una inconsistencia de continuidad o extensión entre metadatos y datos (hueco o discontinuidad dentro de una traza), se rechaza con `HUECO_O_DISCONTINUIDAD`. No se ejecuta `Stream.merge`, no se usa `fill_value='interpolate'` y no se unen fragmentos.
- **Integridad de los datos leídos:** no se aplican filtros, detrend, remuestreo, interpolación, padding ni correcciones; las muestras se validan y se convierten a `float32` únicamente para formar el NPY crudo cuando el registro es aceptado.

### 3.3 Condiciones de aceptación estructural y de calidad

| Requisito | Regla de aceptación | Si no se cumple |
|---|---|---|
| Lectura MiniSEED | ObsPy lee el archivo íntegramente | Rechazo: `MINISEED_ILEGIBLE` |
| Red | `CW` | Rechazo estructural: `RED_NO_CW` |
| Localización | `00` | Rechazo estructural: `LOCALIZACION_NO_00` |
| Estación | Coincide con la estación solicitada | Rechazo estructural: `ESTACION_NO_COINCIDE` |
| Canales | Exactamente `HHZ`, `HHN`, `HHE`; sin faltantes ni extras | Rechazo estructural: `COMPONENTES_INVALIDAS` |
| Fragmentos | Exactamente 1 fragmento por componente | Rechazo: `MULTIFRAGMENTO` |
| Continuidad | Sin gaps, huecos ni discontinuidades | Rechazo: `HUECO_O_DISCONTINUIDAD` |
| Frecuencia | Exactamente `100 Hz`, sin banda de tolerancia | Rechazo: `FRECUENCIA_NO_100HZ` |
| Muestras | `npts >= 3000` muestras contiguas por componente | Rechazo: `MUESTRAS_INSUFICIENTES` |
| Alineación temporal | Inicios alineados entre componentes; se admite una diferencia `<= 1 µs` exclusivamente como precisión o representación de metadatos; no se admite una diferencia de una muestra (`10 ms` a 100 Hz) ni un desplazamiento real | Rechazo: `DESALINEACION_TEMPORAL` |
| Muestras enmascaradas | Ninguna muestra enmascarada | Rechazo: `MUESTRA_ENMASCARADA` |
| Datos finitos | Sin `NaN` ni `Inf` en ninguna componente | Rechazo de QC: `DATO_NO_FINITO` |
| Canal constante | Cada canal debe ser no constante; es constante si todos sus valores son exactamente iguales (`máximo - mínimo == 0`, sin tolerancias) | Rechazo de QC: `CANAL_CONSTANTE` |
| Integridad MiniSEED | `sha256_miniseed` calculado sobre los bytes del `.mseed` original coincide con el archivo recibido/verificado | Rechazo de integridad: `HASH_MINISEED_NO_COINCIDE`; no se marca `adquirido` |

### 3.4 Reglas de alineación temporal entre componentes (D2)

- La tolerancia máxima de `1 µs` solo admite diferencias de precisión o representación de metadatos temporales.
- No permite corregir, desplazar, interpolar ni remuestrear componentes.
- No se admite como precisión una diferencia de una muestra (`10 ms` a 100 Hz).
- Las tres componentes deben corresponder a la misma ventana temporal y mantener la sincronización exigida.
- Se aceptan cantidades de muestras (`npts`) diferentes entre componentes únicamente si existe una ventana común de 3000 muestras, continua y correctamente alineada en las tres componentes. La ventana se busca sobre la longitud común alineada de las tres componentes (sección 4.1).
- Una diferencia de inicio superior a `1 µs` se considera desalineación real y produce rechazo, aunque sea inferior a una muestra.

### 3.5 Tratamiento de registros incompatibles, pendientes y sin ventana

- **Estructuralmente incompatible (D4):** falla un requisito estructural obligatorio (multifragmento, gap real, frecuencia distinta de 100 Hz, componente ausente/extra, red/localización/estación incorrecta, menos de 3000 muestras, desalineación real, MiniSEED ilegible, muestra enmascarada, etc.). No pasa a la CNN y no genera NPY.
- **Rechazo de QC e integridad:** datos no finitos, canal constante o hash MiniSEED no coincidente. No pasa a la CNN y no genera NPY.
- **Registros históricos incompatibles (P03):** los 16 registros estructuralmente incompatibles identificados en P03 se conservan permanentemente junto con sus hashes y metadatos de auditoría; su rechazo para procesamiento no implica eliminación física (D4 y DA-05).
- **Pendientes históricos (D3):** los 60 registros identificados en P03 son estructuralmente válidos pero no tienen ventana centrada válida bajo ninguna variante B1. Permanecen en estado `PENDING_VALIDATION`, no se clasifican automáticamente como incompatibles, no pasan a la CNN y se conservan para reevaluación conforme a D1.
- **Nuevos registros sin ventana (DA-08):** todo registro nuevo estructuralmente válido que no permita extraer una ventana completa de 3000 muestras con B1-ACTUAL recibe el estado `SIN_VENTANA_VALIDA`. No genera NPY, no pasa a inferencia y su intento queda `rechazado` con motivo `SIN_VENTANA_VALIDA` (sección 8). Este estado es distinto de `PENDING_VALIDATION`, reservado a los 60 registros históricos.
- No se aplican criterios adicionales no aprobados (por ejemplo, umbrales de amplitud mínima, porcentaje de ceros, clipping, flatline adicional o filtros) sin autorización expresa.

### 3.6 Hash del MiniSEED original

`sha256_miniseed` es el SHA-256 en hexadecimal minúscula de **todos los bytes del archivo `.mseed` original**, sin modificar. Es obligatorio en `SenalOriginal` (F1.3-T2) para registros conservados y forma parte de la política D5 (sección 6). En registros nuevos rechazados, el archivo se elimina conforme a DA-04, pero si el hash fue calculado puede conservarse como metadato de evidencia en el intento (`hash_original`) o en el registro de señal, sin que ello implique conservar el archivo. En registros históricos y aceptados publicados, el archivo original y su hash se conservan para trazabilidad y auditoría.

### 3.7 Criterios históricos frente al Plan v1.4.0 (C-05 resuelto)

La planificación vigente v1.4.0 es la referencia normativa. Las propuestas históricas de `AUDITORIA_FASE_0.md` §7.6 no forman parte de este contrato ni se incorporan como requisitos:

| Propuesta histórica (Fase 0) | Regla vigente del contrato |
|---|---|
| Frecuencia dentro de `±0.01 Hz` | `100 Hz` exacta, sin banda de tolerancia |
| Tolerancia de inicio de `1 ms` | Tolerancia máxima de `1 µs` solo para precisión/representación de metadatos; no para desplazamientos reales ni una muestra |
| Tomar las primeras 3000 muestras | Ventana B1-ACTUAL centrada en el pico según D1 (sección 4) |
| QC adicional: más de 50 % de ceros, desviación cero, amplitud menor que 2 counts, etc. | QC limitado a datos finitos, ausencia de muestras enmascaradas y canal no constante (`máximo - mínimo == 0` exacto); sin criterios adicionales |
| Codificación o convención de fin de traza de 3000/3001/6001 muestras | Solo se exige exactamente un fragmento por componente, sin huecos, `npts >= 3000` y ventana contigua de 3000 muestras; no se completa ni repara el registro |

Los registros históricos del dataset conservan su inventario y sus hashes; los 16 incompatibles y los 60 pendientes mantienen el tratamiento de D3/D4 y DA-05. La reclasificación histórica no se reescribe en este contrato.

## 4. Selección de ventana (D1), NPY crudo oficial y metadatos

### 4.1 Regla aprobada D1 y precisión de B1-ACTUAL

- Estrategia inicial aprobada: **B1-ACTUAL**.
- B1-ENERGÍA se mantiene como alternativa experimental documentada, no adoptada como regla inicial.
- B1-VENTANA no se adopta como estrategia inicial.
- La selección es determinista y no utiliza la clase ni `p_seg` ni el arribo P.

**Definición de B1-ACTUAL:**

```text
Sea L = longitud común alineada de las tres componentes, en muestras
        (L = min(npts_Z, npts_N, npts_E) sobre el tramo común alineado).
Para i = 0 .. L-1:
    amplitud_combinada[i] = abs(Z[i]) + abs(N[i]) + abs(E[i])
pico = argmax(amplitud_combinada)   # si hay empate, primer máximo: menor índice
ventana = [pico - 1500, pico + 1499] (3000 muestras, índices inclusivos)
```

Precisiones de implementación (P-03 resuelto):

- **Dominio de búsqueda:** la amplitud combinada se calcula sobre la longitud común alineada de las tres componentes, desde el inicio común hasta `L - 1`; no se usan las colas de componentes con mayor `npts`. Si los inicios difieren en `<= 1 µs` (precisión de metadatos, D2), no se desplaza ni interpola ninguna muestra y se conserva la correspondencia de índices.
- **Desempate (DA-07):** si hay varios índices con el máximo exacto de `amplitud_combinada`, se selecciona el primero (el de menor índice). Esto coincide con el comportamiento determinista de `argmax`.
- **Validez de la ventana:** la ventana solo es válida si entra completa dentro de `[0, L-1]`: `pico >= 1500` y `pico + 1499 <= L - 1` (equivale a `pico <= L - 1500`). Si el pico está en el borde y no permite una ventana completa, no se genera ventana ni NPY, no se aplica padding ni extensión artificial y el registro no pasa a la CNN.
- **Registros nuevos sin ventana (DA-08):** si el registro supera la validación estructural y de QC de la sección 3 pero no tiene ventana completa bajo B1-ACTUAL, recibe estado `SIN_VENTANA_VALIDA` (sección 8). No se generaliza `PENDING_VALIDATION`: ese estado queda reservado a los 60 registros históricos de P03 (D3).
- **Sin ventana no hay inferencia:** no se entrega NPY crudo ni ruta a inferencia cuando no existe ventana válida.

### 4.2 Producto NPY crudo oficial

| Aspecto | Especificación del contrato | Decisión o fuente |
|---|---|---|
| Formato de archivo | NPY estándar de NumPy, versión de formato `1.0`, generado por `numpy.save`/escritura oficial de NumPy con el NumPy fijado en `requirements/tensorflow.txt`; sin pickle | DA-01; P-10 |
| Nombre de campo en modelo | `archivo_npy` en `SenalProcesada` | F1.3-T3 |
| Ubicación definitiva | `data/npys_crudos/` | F1.3-T8 |
| Forma oficial | `(3000, 3)` — 3000 muestras temporales × 3 componentes | DA-01; F1.3-T7; F1.4 |
| Dtype | `float32` IEEE-754, serializado como `float32` little-endian (`<f4`) | DA-01; P-10 |
| Orden lógico de componentes | ZNE: `HHZ` = Z, `HHN` = N, `HHE` = E; `canales_orden = "ZNE"` | DA-01; F1.3 |
| Organización del array | Eje 0: tiempo (0 a 2999); eje 1: componentes Z, N, E | DA-01 |
| Disposición de memoria | C-order (contigua en filas; `fortran_order = False` en la cabecera `.npy`) | D5; P-10 |
| Unidades | Counts crudos del MiniSEED, sin transformar | F1.3-T7 |
| Normalización en esta etapa | Ninguna: sin resta de media ni estandarización | F1.3-T7; F1.4 |
| Duración de la ventana | 30 s exactos a 100 Hz | F1.3, regla 4 |
| Archivo de origen | MiniSEED original conservado en `data/registros/` (para registros aceptados) | F1.3-T8 |
| Relación con el original | `SenalProcesada.senal_original_id` es FK no única a `SenalOriginal` | F1.3-T3 |

**Relación con el dataset histórico y comparación de hashes (C-01 y DA-02):**

- La forma oficial del NPY crudo producido por adquisición es `(3000, 3)`, ZNE, `float32` y C-order.
- Los `.npy` históricos del dataset están almacenados como `(3, 3000)` (ZNE, `float32`, counts) y se transponen a `(3000, 3)` para la entrada de la CNN. Esa representación `(3, 3000)` no es la salida oficial de adquisición y no se genera como NPY crudo en F1.3.
- Los hashes del dataset y los hashes del NPY crudo oficial solo pueden compararse cuando **forma, orden de componentes, dtype y disposición de memoria** son idénticos en ambos arrays. `SHA256(arr.tobytes())` depende de todos esos factores; dos arrays con los mismos valores pero forma o disposición distintas no tienen por qué producir el mismo hash.
- Por tanto, no se exige ni se asume igualdad directa entre el `sha256_npy_array` de un NPY crudo `(3000, 3)` y un hash histórico calculado sobre `(3, 3000)`. Si se realiza una comparación de trazabilidad o una prueba, se documenta la transformación aplicada y ambos arrays se llevan a la representación idéntica exigida; nunca se modifica el archivo histórico del dataset para hacerlo coincidir. La verificación histórica 1555/1555 de P03 corresponde a las representaciones entonces comparadas y se conserva como antecedente, sin reescribir sus hashes.

### 4.3 Metadatos y definiciones temporales (DA-06)

Todos los tiempos son **UTC absolutos**. La serialización usa UTC con zona/no ambigüedad y precisión suficiente para no perder el microsegundo exigido por D2 (por ejemplo ISO-8601 `YYYY-MM-DDTHH:MM:SS.ffffffZ`); no se redondea a milisegundos ni segundos. Los cálculos internos conservan la precisión de `obspy.UTCDateTime`.

| Campo | Definición exacta |
|---|---|
| `t_inicio` (en `SenalOriginal`) | Instante UTC del inicio del **registro descargado** (origen temporal del tramo recibido). En `IntentoAdquisicion`, `t_inicio` es el parámetro solicitado de la consulta. |
| `t_fin` | Instante UTC del final exclusivo del **registro descargado**: `t_fin = t_inicio + npts_descargado / fs`, con `fs = 100 Hz`. |
| `duracion` | Duración del **registro descargado** en segundos: `duracion = t_fin - t_inicio`. No es la duración de la ventana seleccionada. |
| `ventana_inicio` | Instante UTC del primer sample de la ventana seleccionada de 3000 muestras: `t_inicio + i_ventana_inicio / fs`. |
| `ventana_fin` | Instante UTC del final exclusivo de la ventana seleccionada: `ventana_inicio + 3000 / 100 = ventana_inicio + 30 s`. La muestra índice 2999 ocurre en `ventana_inicio + 29.99 s`. |
| `muestras_ventana` | Entero fijo `3000` para toda ventana válida. |
| `canales_orden` | Valor canónico `"ZNE"` para el eje de componentes: columna 0 = `HHZ` (Z), columna 1 = `HHN` (N), columna 2 = `HHE` (E). |
| `fs` | Frecuencia de muestreo verificada, exactamente `100 Hz`. |
| `p_seg` | **No es un campo del registro ni de la ventana.** Es el tiempo de viaje origen→P calculado con el modelo ak135, tal como se documenta en el dataset de entrenamiento y en el Plan v1.4.0 §6. No se almacena en `SenalOriginal`, `SenalProcesada`, `Analisis` ni `TENSOR_ENTRADA_CNN`, y no se usa para seleccionar la ventana en producción (DA-03). |

Precisiones:

- La relación entre índices y tiempo es `t(k) = ventana_inicio + k / 100 Hz`, para `k = 0 .. 2999`.
- `duracion` (registro descargado) y la duración de la ventana (`ventana_fin - ventana_inicio = 30 s`) son magnitudes distintas y no deben confundirse (F1.3, regla 11). Un registro descargado de 60 s puede producir una ventana de 30 s; la duración descargada no cambia los requisitos de la CNN.
- `p_seg` (DA-03) es el tiempo de tránsito desde el hipocentro hasta el arribo de la onda P calculado con ak135; no es el desplazamiento de P dentro del segmento, no es un desplazamiento temporal y no debe confundirse con `t_inicio`, `ventana_inicio` ni `ventana_fin`. La redacción de D5 que podía leerse como «posición de la ventana» queda precisada por esta decisión aprobada; el Plan no se modifica en esta tarea.
- Las precisiones de discretización de muestras no se usan para corregir desplazamientos reales: la tolerancia de `1 µs` de D2 es solo de representación de metadatos.

### 4.4 Metadatos que acompañan al NPY crudo

En los modelos definidos por F1.3:

- `SenalOriginal`: `archivo_miniseed`, `sha256_miniseed`, estación, intento, `t_inicio`, `t_fin`, `duracion`, `fs`, `canales`, `estado_validacion`, `error_detalle`, `ventana_inicio`, `ventana_fin`, `muestras_ventana`.
- `SenalProcesada`: `archivo_npy`, `sha256_npy_array`, `sha256_npy_file`, `senal_original_id`, `canales_orden` (`"ZNE"`), `n_muestras` (`3000`).
- `IntentoAdquisicion`: datos del intento, estado y motivo/detalle según la sección 8 (incluye campos opcionales de hash e información de modelo).

El contrato lógico de entrega a inferencia exige que el NPY crudo exista en la ruta publicada, corresponda a una `SenalProcesada` cuyo registro original y hashes D5 hayan sido verificados antes de la publicación, y que sus dos hashes de NPY (`sha256_npy_array` y `sha256_npy_file`) coincidan con los de `SenalProcesada` antes de ejecutar inferencia.

### 4.5 Entrega a inferencia

- La interfaz lógica de entrada a `InferenciaPipeline` es `ejecutar(ruta_npy_crudo, hashes_esperados)` (sección 7): la ruta al `.npy` crudo publicado y validado, más los dos hashes esperados de `SenalProcesada`.
- La adquisición entrega además la trazabilidad asociada en los modelos/registros definidos: `SenalOriginal`, `SenalProcesada`, hashes D5 y metadatos de ventana.
- Si el registro fue rechazado, quedó en `PENDING_VALIDATION` histórico o quedó en `SIN_VENTANA_VALIDA`, **no se entrega NPY crudo a inferencia**.
- Antes de inferir se verifican `sha256_npy_array` y `sha256_npy_file` del NPY crudo contra `SenalProcesada` (DA-09); un fallo de integridad detiene la inferencia antes de cargar el modelo o ejecutar `predict` (sección 7).

**Salida esperada de inferencia (contraste de responsabilidades):**

- Tensor final de entrada a la CNN: `(3000, 3)`, `float32`, orden ZNE, estandarizado, conservado en un NPY independiente.
- El NPY final tiene sus propios `sha256_npy_array` y `sha256_npy_file`, calculados sobre el tensor final y su archivo, sin reutilizar los hashes del NPY crudo.
- Resultado semántico de clasificación: puntuación del modelo, umbral aplicado `0.2927532196044922`, clase `sismo` si `puntuacion >= umbral` y `ruido` en caso contrario, versión del modelo y advertencia de que la puntuación sigmoide no es una probabilidad calibrada.
- La persistencia de `Analisis` y `TENSOR_ENTRADA_CNN` corresponde al orquestador de `apps.analisis` (F1.4/F1.5), no a la adquisición.

---

## 5. Preprocesamiento exacto y precisión numérica en `ia.procesamiento` (P-09 resuelto)

La adquisición entrega counts crudos en un NPY `float32` `(3000, 3)` ZNE. El preprocesamiento de inferencia debe respetar el orden exacto verificado en la CNN V1:

1. **Resta de media temporal por segmento y canal** sobre las 3000 muestras de cada componente.
2. **Estandarización global por canal** con las estadísticas congeladas de entrenamiento, sin recalcularlas:
   - `media_train` (Z, N, E): `[0.0006783410790376365, 0.0007371546817012131, 3.24415486829821e-05]`
   - `desviacion_train` (Z, N, E): `[14287.1103515625, 15959.3994140625, 13554.525390625]`
3. **Salida en `float32`** con forma `(3000, 3)` y orden ZNE.

**Procedimiento numérico vinculante:**

- Sea `x` el array crudo cargado del NPY, con forma `(3000, 3)`, dtype `float32` (`<f4`), C-order y columnas Z, N, E. No se convierte silenciosamente una forma o dtype distintos: si no cumple, se rechaza antes de preprocesar.
- Los cálculos intermedios se realizan en `float64`: `x64 = x.astype(np.float64)`.
- Media temporal por canal: `m = np.mean(x64, axis=0)` sobre las 3000 muestras de cada columna; resta: `x1 = x64 - m[None, :]`.
- Estadísticas congeladas: se cargan del artefacto `estadisticas_normalizacion.npz` con sus valores `float32` originales y se convierten a `float64` sin recalcular ni modificar el artefacto. Estandarización: `z = (x1 - media_train.astype(np.float64)[None, :]) / desviacion_train.astype(np.float64)[None, :]`.
- Conversión final: `tensor = z.astype(np.float32)` con redondeo estándar IEEE-754 al más cercano par; resultado C-contiguo, forma `(3000, 3)`, orden ZNE, dtype `float32` (`<f4`). No se añade redondeo, recorte (`clip`), épsilon ni ninguna otra corrección.
- La precisión de las operaciones intermedias queda fijada en `float64` y la salida en `float32`; esto no cambia las estadísticas congeladas, la fórmula ni la CNN V1. La paridad numérica con el tensor de referencia debe cumplir `máximo(abs(tensor - tensor_ref)) < 1e-5` (F1.4-T7).

Los valores anteriores están documentados en `INSPECCION_CNN_V1.md` y en los artefactos congelados de CNN V1; la fuente operativa debe ser el artefacto congelado, nunca un cálculo nuevo. No se aplica normalización independiente por segmento, SMOTE ni aumento artificial de datos; la estandarización usa exclusivamente las estadísticas congeladas de entrenamiento. Tampoco se aplican filtros, detrend, interpolación, padding ni remuestreo no documentados. La adquisición no resta media ni estandariza.

---

## 6. Política de hashes D5, conservación y eliminación

### 6.1 Definiciones obligatorias de hashes y serialización NPY (P-10 resuelto)

| Hash | Definición exacta | Cobertura |
|---|---|---|
| `sha256_miniseed` | `SHA256(bytes del archivo .mseed original)` | Todos los bytes del MiniSEED original, sin modificar |
| `sha256_npy_array` | `SHA256(arr.tobytes(order='C'))` con `arr` `float32` little-endian (`<f4`), C-contiguo, sin cabecera `.npy` | Contenido numérico del array |
| `sha256_npy_file` | `SHA256(bytes del archivo .npy completo, incluida la cabecera)` | Todos los bytes del archivo físico `.npy` |

Precisiones de serialización y cálculo (P-10):

- Los hashes se representan en hexadecimal minúscula de 64 caracteres.
- Todo `.npy` producido o aceptado por el contrato usa formato `.npy` versión `1.0`, `float32` little-endian `(<f4)`, C-order (`fortran_order=False`), sin pickle ni arrays de objetos. La cabecera se genera con el escritor oficial de NumPy (versión fijada en `requirements/tensorflow.txt`); no se edita manualmente.
- `sha256_npy_array` se calcula sobre los bytes exactos de `arr.tobytes(order='C')` del array `float32` C-contiguo en el orden ZNE; no incluye cabecera.
- `sha256_npy_file` se calcula sobre todos los bytes del archivo físico tal como quedó escrito, cabecera incluida.
- `sha256_npy_array` y `sha256_npy_file` son hashes distintos y no deben confundirse. Cualquier verificación de archivo comprueba ambos.

### 6.2 Asignación por modelo

| Modelo | Hash obligatorio | Objeto sobre el que se calcula |
|---|---|---|
| `SenalOriginal` | `sha256_miniseed` | Archivo `.mseed` original |
| `SenalProcesada` | `sha256_npy_array` | Array crudo almacenado en `archivo_npy` (`(3000, 3)`, ZNE) |
| `SenalProcesada` | `sha256_npy_file` | Archivo `.npy` crudo completo de `archivo_npy` |
| `TENSOR_ENTRADA_CNN` | `sha256_npy_array` | Tensor final estandarizado almacenado en `archivo_npy` (`(3000, 3)`, ZNE) |
| `TENSOR_ENTRADA_CNN` | `sha256_npy_file` | Archivo `.npy` final completo de `archivo_npy` |

`sha256_npy_file` es obligatorio en `SenalProcesada` y `TENSOR_ENTRADA_CNN` desde la actualización v1.4.0 de D5; no es una propuesta pendiente.

### 6.2.1 Nota de correspondencia con el modelo de persistencia (Fase 3)

El contrato nombra los campos de hash `sha256_miniseed`, `sha256_npy_array` y `sha256_npy_file`. El modelo de persistencia implementado en Fase 3 (ver `CIERRE_FASE_3.md`, bloques 3.2–3.5) expone campos de hash bajo los nombres `sha256_tensor` (contenido del array/tensor, equivalente lógico a `sha256_npy_array`) y `sha256_npy` (archivo `.npy` completo, equivalente lógico a `sha256_npy_file`), además de `sha256_miniseed` asociado al MiniSEED original en el flujo de adquisición. Los nombres difieren entre contrato y modelo, pero la semántica de integridad (contenido numérico vs. archivo completo) se conserva. El equipo que implemente XAI o continúe el desarrollo debe usar los nombres de campo del modelo de persistencia vigente al persistir y verificar.

### 6.3 Verificación y publicación

- **Antes de publicar:** la adquisición escribe en `data/temporal/` y calcula/verifica los hashes D5 que correspondan: `sha256_miniseed`, `sha256_npy_array` y `sha256_npy_file`. Un registro solo se marca `adquirido` si el archivo publicado existe y los hashes aprobados que le corresponden coinciden.
- **Antes de inferir (DA-09):** el pipeline recalcula `sha256_npy_file` sobre los bytes del archivo crudo y `sha256_npy_array` sobre el array cargado en la representación oficial, y compara ambos con los valores persistidos en `SenalProcesada`. Si alguno no coincide, o si forma/dtype/orden/disposición no son los oficiales, se aborta antes de cargar el modelo y no se crea `Analisis` ni `TENSOR_ENTRADA_CNN`.
- **Verificación posterior:** `verificar_archivos` recalcula los hashes y compara con la BD; reporta discrepancias y archivos sin registro confirmado sin modificar ni borrar archivos.
- **Escenario A:** fallo antes de publicar → no existe archivo final en `data/registros/` ni en `data/npys_crudos/`; los temporales y la descarga del intento nuevo se eliminan conforme a DA-04 y el fallo queda registrado en `IntentoAdquisicion`.
- **Escenario B:** publicación exitosa y fallo posterior del `commit` de PostgreSQL → el archivo puede permanecer publicado sin registro válido (huérfano); se conserva el MiniSEED, no se borra automáticamente y la recuperación es no destructiva y sujeta a autorización administrativa.
- **Autorización administrativa:** cualquier borrado o modificación de archivos ya publicados en `data/registros/` o `data/npys_crudos/` requiere autorización administrativa explícita.

### 6.4 Conservación y eliminación de archivos (P-07 y C-03 resueltos)

Las decisiones DA-04 y DA-05 tienen alcances distintos y no se contradicen: DA-04 regula las descargas nuevas rechazadas; DA-05, D3 y D4 regulan los registros históricos y su conservación.

| Caso | Tratamiento del archivo MiniSEED y del NPY | Tratamiento del registro y metadatos |
|---|---|---|
| Registro histórico incompatible P03 (16) | Se conserva permanentemente el `.mseed` histórico y sus hashes; no se borra ni modifica | Se conserva el registro de auditoría y la causa de incompatibilidad (D4 y DA-05) |
| Registro histórico pendiente P03 (60) | Se conserva permanentemente el `.mseed` histórico y sus hashes; no se borra ni modifica | Permanece `PENDING_VALIDATION` para reevaluación según D1 (D3) |
| Nuevo registro aceptado y publicado | `.mseed` en `data/registros/` y `.npy` crudo en `data/npys_crudos/`; conservación permanente; sin borrado automático | `SenalOriginal` y `SenalProcesada` con hashes y metadatos completos; intento `adquirido` |
| Nuevo registro rechazado antes de publicar (estructural, QC, sin ventana o integridad) | Se **elimina** la descarga MiniSEED y los temporales/NPY parciales del intento; no queda archivo en `data/registros/` ni en `data/npys_crudos/` (DA-04) | Se conserva `IntentoAdquisicion` con estado, motivo (código), detalle, fecha/hora y etapa; si se calculó hash, se conserva como metadato de evidencia sin conservar el archivo; no se crea `SenalProcesada` publicada |
| Fallo FDSN, timeout, error definitivo o límite excedido | No hay MiniSEED descargado completo; se eliminan temporales y descargas parciales | Intento `fallido` con código, detalle, fecha/hora y etapa |
| Escenario A: fallo antes de publicar | No se publica archivo final; se eliminan temporales y la descarga del intento nuevo | Fallo registrado en `IntentoAdquisicion` en operación independiente |
| Escenario B: publicación exitosa y fallo posterior de `commit` | El archivo publicado se conserva; se detecta/reporta como huérfano; sin borrado automático | Recuperación no destructiva solo con autorización administrativa explícita |
| Dataset externo histórico | Nunca se modifica ni se elimina por este contrato | Se conservan hashes y trazabilidad originales |

DA-04 no autoriza a borrar archivos históricos del dataset, ni archivos ya publicados, ni huérfanos del Escenario B. DA-05 no obliga a conservar la descarga de un rechazo nuevo: la conservación permanente de MiniSEED se aplica a los registros históricos de P03 (D3/D4) y a los registros nuevos aceptados y publicados.

En un rechazo nuevo, el registro persistente mínimo es `IntentoAdquisicion`. Si se conserva además una fila `SenalOriginal` de metadatos, su ruta `archivo_miniseed` no debe identificar un archivo publicado inexistente (la descarga fue eliminada); el hash, si se calculó, puede conservarse como evidencia. Nunca queda un archivo del intento en `data/registros/` ni en `data/npys_crudos/`.

### 6.5 Comparación de hashes con el dataset (DA-02)

Un hash `sha256_npy_array` solo es comparable con otro hash de array si ambos se calcularon sobre arrays con **idéntica forma, idéntico orden de componentes, idéntico dtype e idéntica disposición de memoria (C-order)**. En particular:

- El NPY crudo oficial de adquisición es `(3000, 3)` `float32` ZNE C-order.
- El `.npy` histórico del dataset es `(3, 3000)` `float32` ZNE y se transpone a `(3000, 3)` para la CNN; su hash histórico no es directamente comparable con el del NPY crudo oficial.
- Las comparaciones de trazabilidad se documentan con la representación exacta usada; nunca se declara una discrepancia de integridad por comparar arrays con forma, orden, dtype o disposición diferentes.

## 7. Interfaz de inferencia, verificación de hashes y `ResultadoInferencia` (P-08 resuelto)

### 7.1 Firma lógica y verificación previa (DA-09; P-06 resuelto)

La interfaz lógica de inferencia es:

```text
InferenciaPipeline.ejecutar(ruta_npy_crudo, hashes_esperados) -> ResultadoInferencia
```

- `ruta_npy_crudo`: ruta al `.npy` crudo publicado y validado.
- `hashes_esperados`: par obligatorio `{sha256_npy_array, sha256_npy_file}` leído por `OrquestadorAdquisicion` de la fila `SenalProcesada`. `ia` no importa Django ni consulta la base de datos; recibe los hashes como datos.
- Se mantiene `ruta_npy_crudo` como primer argumento de F1.4-T4; el segundo argumento explicita el dato de integridad requerido por DA-09. La verificación es obligatoria y ocurre dentro del mismo pipeline antes de cargar el modelo o ejecutar `predict`.

Orden obligatorio antes de inferir:

1. Leer el archivo crudo una sola vez y calcular `sha256_npy_file` sobre sus bytes exactos.
2. Interpretar esos mismos bytes con `np.load(..., allow_pickle=False)`, comprobando formato `.npy` válido, forma `(3000, 3)`, dtype `float32` little-endian (`<f4`), C-order (`fortran_order=False`) y datos finitos. Cualquier incumplimiento es `ERROR_INTEGRIDAD_NPY`.
3. Calcular `sha256_npy_array = SHA256(arr.tobytes(order='C'))` sobre el array cargado y comparar ambos hashes con `hashes_esperados`.
4. Si falta alguno de los dos hashes esperados o cualquiera no coincide, abortar con `ERROR_INTEGRIDAD_NPY` antes de cargar el modelo y antes de ejecutar `predict`; no se crea `Analisis` ni `TENSOR_ENTRADA_CNN` y no se devuelve clasificación. No se usa un archivo alternativo ni se reintenta con otro NPY.
5. Solo si la verificación es correcta: ejecutar el preprocesamiento de la sección 5, cargar el modelo de forma perezosa y ejecutar `predict`. El NPY final se escribe en un archivo independiente con el formato de la sección 6 (`(3000, 3)`, `<f4`, C-order, ZNE), y se le calculan sus propios `sha256_npy_array` y `sha256_npy_file`.

El orquestador comprueba que `SenalProcesada.canales_orden == "ZNE"` antes de invocar la inferencia; el NPY no contiene etiquetas de canal, por lo que la correspondencia ZNE descansa en esa comprobación y en la generación de adquisición.

La verificación de `sha256_miniseed` no se repite obligatoriamente antes de inferir; se verifica en adquisición y en `verificar_archivos`. La obligación previa a inferencia de DA-09 se limita a los dos hashes del NPY crudo.

### 7.2 Clasificación y umbral congelado

- El modelo es la CNN V1 congelada; su versión documentada en el artefacto de selección de umbral es `CNN_V1`.
- El umbral aplicado es exactamente `0.2927532196044922` (no `0.5` ni un valor redondeado).
- `score` es el valor escalar de salida sigmoide del modelo; no se redondea antes de comparar.
- `clase = "sismo"` si `score >= 0.2927532196044922`; en caso contrario `clase = "ruido"`.
- La puntuación sigmoide **no es una probabilidad calibrada**; el resultado incluye esa advertencia y la interfaz no debe presentarla como probabilidad calibrada de sismo.
- La carga del modelo es perezosa y thread-safe; la verificación SHA-256 de los artefactos del modelo corresponde a F1.4-T1/T5 y no se altera por este contrato.

### 7.3 Esquema exacto de `ResultadoInferencia`

`ResultadoInferencia` es un objeto/dataclass de `ia` independiente de Django, con estos campos lógicos mínimos y obligatorios:

| Campo | Tipo | Contenido |
|---|---|---|
| `archivo_npy` | `str` | Ruta del NPY final independiente que conserva el tensor exacto de entrada a la CNN |
| `sha256_npy_array` | `str` | SHA-256 hex minúscula de `tensor.tobytes(order='C')` del tensor final `(3000, 3)` `float32` ZNE |
| `sha256_npy_file` | `str` | SHA-256 hex minúscula de todos los bytes del archivo `.npy` final, incluida su cabecera |
| `forma` | `tuple[int, int]` | `(3000, 3)` |
| `dtype` | `str` | `"float32"` (serializado como `<f4` little-endian) |
| `canales_orden` | `str` | `"ZNE"` (eje 1: `HHZ`, `HHN`, `HHE`) |
| `modelo_version` | `str` | Versión del modelo congelado utilizada (`"CNN_V1"`) |
| `umbral_usado` | `float` | `0.2927532196044922` |
| `score` | `float` | Salida sigmoide del modelo para el tensor; sin redondear |
| `clase` | `str` | `"sismo"` si `score >= umbral_usado`; `"ruido"` en caso contrario |
| `score_calibrado` | `bool` | `False` (la salida sigmoide no es probabilidad calibrada) |
| `advertencia_score` | `str` | `"La puntuación sigmoide no es una probabilidad calibrada."` |

Los hashes del campo corresponden al tensor final y a su archivo, nunca a los del NPY crudo. El `ResultadoInferencia` no incluye datos de conexión ni credenciales.

**Mapeo de persistencia (responsabilidad del orquestador):**

| Campo de `ResultadoInferencia` | Destino |
|---|---|
| `archivo_npy`, `sha256_npy_array`, `sha256_npy_file`, `forma`, `dtype`, `canales_orden`, `modelo_version`, `umbral_usado` | `TENSOR_ENTRADA_CNN` (con `analisis_id` FK única) |
| `modelo_version`, `umbral_usado`, `score`, `clase`, y el resultado serializado | `Analisis` (`modelo_version`, `umbral_usado`, `score`, `clase`, `resultado_json`) |
| `score_calibrado`, `advertencia_score` | Incluidos en `Analisis.resultado_json` y en la presentación al usuario |

`Analisis` conserva además usuario, `senal_procesada` (FK no única), fecha y `parametros_consulta_fdsn`; `TENSOR_ENTRADA_CNN` conserva la FK única a `Analisis`. La creación de ambos registros es atómica respecto de la transacción de persistencia del orquestador y ocurre solo tras una inferencia con integridad verificada.

---

## 8. Estados, códigos de error y detalle (P-05 resuelto)

### 8.1 Estados de `IntentoAdquisicion`

Se conservan los estados aprobados por el Plan v1.4.0:

| Estado | Significado |
|---|---|
| `creado` | Intento creado y confirmado en la transacción A, antes de iniciar la descarga |
| `en_adquisicion` | Consulta FDSN y descarga en curso |
| `en_validacion` | MiniSEED recibido; validación estructural, QC, ventana y generación de NPY/hashes en curso |
| `adquirido` | Registro aceptado, archivos publicados, hashes verificados y `SenalOriginal`/`SenalProcesada` persistidos |
| `rechazado` | Se recibieron datos, pero el registro no puede pasar a la CNN: fallo estructural, QC, integridad o `SIN_VENTANA_VALIDA` |
| `fallido` | No se pudo obtener o completar la adquisición por error FDSN, timeout agotado, límite excedido o error técnico antes de publicar |
| `cancelado` | Cancelación explícita del intento; no es un resultado automático de validación |

Transiciones: `creado → en_adquisicion → en_validacion → adquirido | rechazado`; un fallo técnico o de descarga en `en_adquisicion`/`en_validacion` lleva a `fallido`; una cancelación explícita lleva a `cancelado`. Un intento `adquirido` no se cambia a `rechazado` retroactivamente: una discrepancia posterior se reporta mediante `verificar_archivos`.

### 8.2 Estados de validación de `SenalOriginal.estado_validacion`

| Estado | Significado y uso |
|---|---|
| `VALIDA` | Supera validación estructural y QC, tiene ventana completa B1-ACTUAL y NPY crudo publicado con hashes verificados. Es el único estado que pasa a inferencia para registros nuevos |
| `SIN_VENTANA_VALIDA` | Registro nuevo estructural y QC válido, pero B1-ACTUAL no puede extraer una ventana completa de 3000 muestras. No genera NPY ni pasa a inferencia (DA-08) |
| `RECHAZADA` | Registro nuevo que falla validación estructural, QC o integridad. No genera NPY ni pasa a inferencia |
| `PENDING_VALIDATION` | Estado reservado exclusivamente a los 60 registros históricos identificados en P03 (D3). Se conservan para reevaluación; no se asigna automáticamente a registros nuevos |

Los 16 registros históricos incompatibles de P03 mantienen su categoría de incompatibilidad y su conservación conforme a D4/DA-05; no se convierten en rechazos nuevos ni se eliminan.

### 8.3 Códigos de motivo y correspondencia

`motivo_rechazo` almacena el código estable en mayúsculas ASCII; `error_detalle` contiene el detalle legible y los datos objetivos. En el intento deben quedar registrados además la fecha/hora y la etapa del fallo (requisito del Plan F1.3).

| Código | Situación | `IntentoAdquisicion.estado` | `SenalOriginal.estado_validacion` |
|---|---|---|---|
| `FDSN_SIN_DATOS_204` | Respuesta HTTP 204; no se reintenta | `fallido` | — |
| `FDSN_ERROR_DEFINITIVO` | Respuesta HTTP 4xx o error definitivo FDSN; no se reintenta | `fallido` | — |
| `FDSN_ERROR_TEMPORAL_AGOTADO` | Error temporal de conexión/lectura o HTTP 5xx tras agotar los 3 intentos | `fallido` | — |
| `LIMITE_DESCARGA_EXCEDIDO` | La descarga supera el límite configurado durante la recepción | `fallido` | — |
| `ERROR_TECNICO` | Fallo técnico local inesperado antes de publicar (detalle con etapa) | `fallido` | — |
| `CANCELADO_USUARIO` | Cancelación explícita del intento | `cancelado` | — |
| `MINISEED_ILEGIBLE` | ObsPy no puede leer el MiniSEED íntegramente | `rechazado` | `RECHAZADA` |
| `RED_NO_CW` | Red distinta de `CW` | `rechazado` | `RECHAZADA` |
| `LOCALIZACION_NO_00` | Localización distinta de `00` | `rechazado` | `RECHAZADA` |
| `ESTACION_NO_COINCIDE` | Estación distinta de la solicitada | `rechazado` | `RECHAZADA` |
| `COMPONENTES_INVALIDAS` | Canales distintos de exactamente `HHZ`, `HHN`, `HHE` (faltantes o extras) | `rechazado` | `RECHAZADA` |
| `MULTIFRAGMENTO` | Más de un fragmento en cualquier componente | `rechazado` | `RECHAZADA` |
| `HUECO_O_DISCONTINUIDAD` | Gap, hueco o inconsistencia de continuidad/extensión | `rechazado` | `RECHAZADA` |
| `FRECUENCIA_NO_100HZ` | Frecuencia de muestreo distinta de 100 Hz exacta | `rechazado` | `RECHAZADA` |
| `MUESTRAS_INSUFICIENTES` | Menos de 3000 muestras contiguas por componente | `rechazado` | `RECHAZADA` |
| `DESALINEACION_TEMPORAL` | Inicios desalineados más de `1 µs` o diferencia real de una muestra | `rechazado` | `RECHAZADA` |
| `MUESTRA_ENMASCARADA` | Existe al menos una muestra enmascarada | `rechazado` | `RECHAZADA` |
| `DATO_NO_FINITO` | `NaN` o `Inf` en alguna componente | `rechazado` | `RECHAZADA` |
| `CANAL_CONSTANTE` | Canal con `máximo - mínimo == 0` exacto | `rechazado` | `RECHAZADA` |
| `HASH_MINISEED_NO_COINCIDE` | `sha256_miniseed` no coincide antes de publicar | `rechazado` | `RECHAZADA` |
| `HASH_NPY_NO_COINCIDE` | `sha256_npy_array` o `sha256_npy_file` no coinciden antes de publicar | `rechazado` | `RECHAZADA` |
| `SIN_VENTANA_VALIDA` | Registro nuevo válido sin ventana completa B1-ACTUAL | `rechazado` | `SIN_VENTANA_VALIDA` |

El código `ERROR_INTEGRIDAD_NPY` es propio de la frontera de inferencia (sección 7.1), no de `IntentoAdquisicion`; aborta la inferencia antes de cargar el modelo.

### 8.4 Contenido mínimo de `error_detalle`, fecha y etapa

`error_detalle` debe permitir reproducir y auditar el motivo sin incluir secretos, credenciales, tokens ni contraseñas:

- **Errores FDSN/descarga:** proveedor, endpoint, código/estado HTTP o excepción, número de intento (1 a 3), timeout aplicado y causa final; en `LIMITE_DESCARGA_EXCEDIDO`, límite configurado y bytes recibidos al abortar.
- **Errores MiniSEED/estructurales/QC:** valores observados y esperados (red, estación, localización, canales), frecuencia observada, `npts` o muestras por componente, número de fragmentos, huecos, desfase temporal, cantidad de muestras enmascaradas, canal y valores mínimo/máximo en `CANAL_CONSTANTE`, excepción de lectura si aplica.
- **Errores de integridad:** hash esperado y observado, archivo afectado y etapa de verificación.
- **`SIN_VENTANA_VALIDA`:** `pico` calculado, longitud común `L`, márgenes respecto a los bordes y motivo por el que la ventana `[pico-1500, pico+1499]` no entra completa.
- **Error técnico:** etapa y excepción; sin datos sensibles.

La `etapa` usa valores estables: `consulta_fdsn`, `descarga`, `lectura_miniseed`, `validacion_estructural`, `qc`, `seleccion_ventana`, `generacion_npy`, `verificacion_hashes`, `publicacion`, `commit`.

### 8.5 Fallos posteriores a la adquisición

- **Integridad del NPY antes de inferencia:** `ERROR_INTEGRIDAD_NPY`; no se carga el modelo, no se ejecuta `predict` y no se crea `Analisis` ni `TENSOR_ENTRADA_CNN`. El intento no se revierte a otro estado; la incidencia se reporta al orquestador y por `verificar_archivos`.
- **Escenario B (fallo de `commit` tras publicar):** el archivo publicado sin fila de BD confirmada se reporta como huérfano o «archivo publicado sin registro confirmado»; no se elimina automáticamente. Cualquier recuperación o borrado posterior requiere autorización administrativa explícita.

---

## 9. Ejemplos ilustrativos

Los ejemplos son esquemáticos: no representan una descarga real ni fijan valores de tiempo, estación, contenido no documentado ni credenciales. Los hashes se muestran como marcadores.

### 9.1 Entrada válida (esquema)

```text
Solicitud lógica: red=CW, estación validada en catálogo, localización=00,
                  canales=HHZ/HHN/HHE, t_inicio UTC, duracion=60 s (inicial, ampliable)
Proveedor: EarthScope/IRIS (o alternativo configurado que cumpla el contrato)
Consulta: starttime=t_inicio, endtime=t_inicio+duracion  ([t_inicio, t_inicio+duracion))
Respuesta FDSN: HTTP 200, MiniSEED con tres componentes, una traza por componente
  CW.STA.00.HHZ  fs=100.0 Hz  npts>=3000  un fragmento  sin gaps  finito  no constante
  CW.STA.00.HHN  fs=100.0 Hz  npts>=3000  un fragmento  sin gaps  finito  no constante
  CW.STA.00.HHE  fs=100.0 Hz  npts>=3000  un fragmento  sin gaps  finito  no constante
  Inicios alineados dentro de <=1 µs (solo precisión de metadatos; sin desplazar muestras)
```

Selección B1-ACTUAL sobre la longitud común alineada `L`:

```text
amplitud[i] = abs(Z[i]) + abs(N[i]) + abs(E[i]),  i = 0 .. L-1
pico = primer argmax(amplitud)   # empate: menor índice
ventana = [pico - 1500, pico + 1499]   # válida solo si pico >= 1500 y pico+1499 <= L-1
```

### 9.2 Salida cruda de adquisición (esquema)

```text
data/npys_crudos/<archivo>.npy
  formato:  NPY versión 1.0, generado con NumPy, sin pickle
  forma:    (3000, 3)
  dtype:    float32 little-endian (<f4)
  orden:    C-order (fortran_order=False)
  unidades: counts crudos
  eje 0:    muestra temporal 0..2999
  eje 1:    Z, N, E  (HHZ, HHN, HHE)  -> canales_orden = "ZNE"
  sin resta de media; sin estandarización

Tiempos (UTC absolutos):
  t_inicio        = inicio del registro descargado
  t_fin           = fin exclusivo del registro descargado = t_inicio + npts_descargado/100
  duracion        = t_fin - t_inicio (duración descargada, no la ventana)
  ventana_inicio  = t_inicio + i_ventana_inicio/100
  ventana_fin     = ventana_inicio + 30 s (fin exclusivo)
  muestras_ventana = 3000
  p_seg: no almacenado ni usado en producción (tiempo de viaje origen->P, ak135)

Metadatos/hashes asociados:
  SenalOriginal:   archivo_miniseed, sha256_miniseed, t_inicio, t_fin, duracion,
                   fs=100, canales, estado_validacion, error_detalle,
                   ventana_inicio, ventana_fin, muestras_ventana
  SenalProcesada:  archivo_npy, sha256_npy_array, sha256_npy_file,
                   senal_original_id, canales_orden="ZNE", n_muestras=3000

Definiciones de hash (hex minúscula):
  sha256_miniseed  = SHA256(bytes del .mseed original)
  sha256_npy_array = SHA256(arr.tobytes(order='C'))   # float32 <f4, C-order, sin cabecera
  sha256_npy_file  = SHA256(bytes del .npy completo)  # incluye cabecera NPY v1.0
```

### 9.3 Casos de rechazo, fallo o pendiente (esquema)

| Caso | Resultado y código |
|---|---|
| HTTP 204 del proveedor | `fallido` / `FDSN_SIN_DATOS_204`; sin reintento |
| HTTP 503 repetido en 3 intentos | `fallido` / `FDSN_ERROR_TEMPORAL_AGOTADO`; pausas 2 s y 5 s |
| HTTP 404 definitivo | `fallido` / `FDSN_ERROR_DEFINITIVO`; sin reintento |
| Descarga supera 50 MB configurados | `fallido` / `LIMITE_DESCARGA_EXCEDIDO`; aborto durante la recepción |
| MiniSEED ilegible por ObsPy | `rechazado` / `MINISEED_ILEGIBLE`; descarga eliminada |
| `fs = 99.99 Hz` | `rechazado` / `FRECUENCIA_NO_100HZ` |
| Falta `HHE` o aparece un cuarto canal | `rechazado` / `COMPONENTES_INVALIDAS` |
| Dos fragmentos en cualquier componente | `rechazado` / `MULTIFRAGMENTO`; no fusionar |
| Gap o discontinuidad | `rechazado` / `HUECO_O_DISCONTINUIDAD`; no interpolar ni rellenar |
| `npts = 2999` | `rechazado` / `MUESTRAS_INSUFICIENTES` |
| Existe `NaN` o `Inf` | `rechazado` / `DATO_NO_FINITO` (QC) |
| Existe muestra enmascarada | `rechazado` / `MUESTRA_ENMASCARADA`; no rellenar |
| Canal con todos sus valores iguales | `rechazado` / `CANAL_CONSTANTE` (`máximo - mínimo == 0`) |
| Inicio de HHN desplazado 2.09 s | `rechazado` / `DESALINEACION_TEMPORAL` |
| Inicio desplazado 1 µs | Aceptable solo como precisión de representación; no se corrige ni desplaza |
| `npts` distinto entre componentes con ventana común alineada de 3000 muestras | Aceptable únicamente si la ventana común es continua, alineada y completa |
| Registro válido sin ventana B1 completa por pico cerca del borde | `rechazado` / `SIN_VENTANA_VALIDA`; `SenalOriginal.estado_validacion="SIN_VENTANA_VALIDA"`; sin NPY |
| 60 registros históricos P03 sin ventana | Conservados en `PENDING_VALIDATION`; no se clasifican como incompatibles (D3) |
| `sha256_miniseed` no coincide antes de publicar | `rechazado` / `HASH_MINISEED_NO_COINCIDE`; no se publica |
| `sha256_npy_array` o `sha256_npy_file` no coinciden antes de publicar | `rechazado` / `HASH_NPY_NO_COINCIDE`; no se publica |
| NPY crudo alterado antes de inferencia | `ERROR_INTEGRIDAD_NPY`; se aborta antes de cargar el modelo |
| Fallo de `commit` tras publicar (Escenario B) | Archivo huérfano detectado; se conserva; sin borrado automático |

### 9.4 Tensor final y `ResultadoInferencia` (esquema)

```text
Entrada a ia.procesamiento: NPY crudo (3000, 3), float32 <f4, C-order, ZNE, counts
Verificación previa obligatoria:
  sha256_npy_file  = SHA256(bytes del archivo .npy crudo) == SenalProcesada.sha256_npy_file
  sha256_npy_array = SHA256(arr.tobytes(order='C'))       == SenalProcesada.sha256_npy_array
Salida: tensor final (3000, 3), float32 <f4, C-order, ZNE, estandarizado
  - media temporal por canal en float64 y resta en float64
  - estandarización con media_train/desviacion_train congeladas (float64 -> float32 final)
  - sin recálculo de estadísticas; sin filtros, detrend, interpolación ni padding
  - archivo NPY independiente con sha256_npy_array y sha256_npy_file propios

ResultadoInferencia (ejemplo esquemático de campos):
  archivo_npy        = "data/tensores/<archivo>.npy"
  sha256_npy_array   = "<sha256 hex minúscula del tensor final>"
  sha256_npy_file    = "<sha256 hex minúscula del archivo final completo>"
  forma              = (3000, 3)
  dtype              = "float32"
  canales_orden      = "ZNE"
  modelo_version     = "CNN_V1"
  umbral_usado       = 0.2927532196044922
  score              = <salida sigmoide sin redondear>
  clase              = "sismo" si score >= 0.2927532196044922; "ruido" en otro caso
  score_calibrado    = False
  advertencia_score  = "La puntuación sigmoide no es una probabilidad calibrada."
```

## 10. Decisiones aprobadas incorporadas en la versión 0.2

Las 19 decisiones aprobadas por el propietario se incorporan sin reinterpretación. Se les asigna un identificador estable `DA-xx` para trazabilidad.

| ID | Decisión aprobada | Incorporación en el contrato |
|---|---|---|
| DA-01 | NPY crudo oficial `(3000, 3)`, componentes ZNE | §4.2, §4.3, §6.1 |
| DA-02 | Comparar hashes del dataset únicamente con idéntica forma, orden, dtype y disposición | §4.2, §6.5 |
| DA-03 | `p_seg` es tiempo de viaje origen→P calculado con ak135 | §4.3 |
| DA-04 | Eliminar descargas nuevas rechazadas; conservar registro, metadatos y motivo | §2.5, §6.3, §6.4, §8.3 |
| DA-05 | Conservar registros históricos incompatibles y sus hashes | §3.5, §6.4 |
| DA-06 | Definiciones de `t_inicio`, `t_fin`, `duracion`, `ventana_inicio` y `ventana_fin` | §4.3 |
| DA-07 | Desempate B1-ACTUAL: seleccionar el primer máximo | §4.1 |
| DA-08 | Nuevos registros sin ventana: estado `SIN_VENTANA_VALIDA` | §4.1, §8.2, §8.3 |
| DA-09 | Verificar `sha256_npy_array` y `sha256_npy_file` antes de inferencia | §1.2, §4.5, §6.3, §7.1 |
| DA-10 | EarthScope/IRIS como proveedor principal | §2.1, §2.4 |
| DA-11 | Permitir proveedores alternativos configurables si cumplen íntegramente el contrato de entrada de la CNN | §2.1, §2.4 |
| DA-12 | Timeout de conexión: `10 s` | §2.4 |
| DA-13 | Timeout de lectura: `60 s` | §2.4 |
| DA-14 | Dos reintentos adicionales ante errores temporales; máximo tres intentos totales | §2.4 |
| DA-15 | Pausas de `2 s` y `5 s` entre intentos | §2.4 |
| DA-16 | No reintentar errores definitivos ni HTTP 204 | §2.4, §8.3 |
| DA-17 | Límite inicial de descarga: `50 MB`, configurable por el usuario | §2.4 |
| DA-18 | Aplicar el límite durante la descarga | §2.4 |
| DA-19 | Duración inicial de adquisición: `60 s`, ampliable cuando sea necesario sin alterar los requisitos de la CNN | §2.1, §2.4, §4.3 |

---

## 11. Contradicciones y puntos pendientes resueltos

### 11.1 Contradicciones y observaciones documentales (C-01 a C-05)

| ID | Observación de la v0.1 | Resolución en la v0.2 |
|---|---|---|
| C-01 | Discrepancia de forma del `.npy`: plan `(3000, 3)` frente a dataset `(3, 3000)` | **Resuelta.** El NPY crudo oficial es `(3000, 3)` ZNE (DA-01). El `.npy` histórico del dataset es `(3, 3000)` y se transpone para la CNN. Los hashes solo se comparan con forma, orden, dtype y disposición idénticas (DA-02); no se modifica el dataset ni sus hashes |
| C-02 | Redacción de `p_seg` en D5 como «posición de la ventana» | **Resuelta.** `p_seg` es el tiempo de viaje origen→P calculado con ak135; no se almacena en los modelos de Fase 1 ni se usa en selección de ventana (DA-03). La definición prevalece sin modificar el Plan |
| C-03 | Retención de MiniSEED rechazado frente al Escenario A | **Resuelta.** Los rechazos nuevos eliminan la descarga y conservan registro, metadatos y motivo (DA-04); los registros históricos incompatibles y sus hashes se conservan (DA-05, D4); los aceptados publicados se conservan; los huérfanos del Escenario B no se borran automáticamente |
| C-04 | Ambigüedad de `t_inicio`, `t_fin`, `duracion`, `ventana_inicio`, `ventana_fin` | **Resuelta.** Definiciones UTC exactas en §4.3 (DA-06), incluida la distinción entre registro descargado y ventana seleccionada |
| C-05 | Criterios históricos de validación de Fase 0 frente al Plan v1.4.0 | **Resuelta.** Prevalece el Plan v1.4.0; las propuestas históricas de `AUDITORIA_FASE_0.md` §7.6 no son normativas (§3.7) |

### 11.2 Puntos técnicos pendientes (P-01 a P-11)

| ID | Punto de la v0.1 | Resolución en la v0.2 |
|---|---|---|
| P-01 | Reglas exactas de consulta FDSN | **Resuelto** en §2.1 y §2.4: EarthScope/IRIS principal, alternativos configurables que cumplan el contrato, `starttime=t_inicio`, `endtime=t_inicio+duracion`, timeouts 10 s/60 s, 3 intentos con pausas 2 s/5 s, sin reintentar definitivos ni 204, límite 50 MB configurable aplicado durante la descarga, duración inicial 60 s ampliable (DA-10 a DA-19) |
| P-02 | Detalles internos y lectura de MiniSEED, `MaskedArray`, máscaras y cabeceras | **Resuelto** en §3.2: lectura ObsPy sin fusionar ni rellenar; muestras enmascaradas rechazadas (`MUESTRA_ENMASCARADA`); `MaskedArray` sin máscaras usa valores subyacentes; variantes de codificación/cabeceras no estructurales son informativas; solo se verifican los campos estructurales |
| P-03 | Desempate y dominio de búsqueda de B1-ACTUAL | **Resuelto** en §4.1: búsqueda sobre la longitud común alineada `L`; empate por el primer máximo; ventana válida solo si entra completa sin padding (DA-07) |
| P-04 | Semántica y formato de campos temporales | **Resuelto** en §4.3: tiempos UTC absolutos, semántica de cada campo y serialización con precisión de microsegundo (DA-06) |
| P-05 | Correspondencia de estados, códigos de error y detalle | **Resuelto** en §8: estados de intento y validación, mapa causa→estado, catálogo de códigos `motivo_rechazo`, contenido mínimo de `error_detalle`, fecha y etapa |
| P-06 | Verificación de hashes por inferencia | **Resuelto** en §7.1: obligatoria antes de cargar el modelo, abortando ante discrepancia (DA-09) |
| P-07 | Conservación de MiniSEED en rechazos | **Resuelto** en §6.4: borrado de descargas nuevas rechazadas y conservación de históricos, aceptados publicados y huérfanos (DA-04, DA-05) |
| P-08 | Esquema de transporte y `ResultadoInferencia`; representación de `canales_orden` | **Resuelto** en §7.3: campos, tipos, semántica, `canales_orden="ZNE"` y mapeo a `Analisis` y `TENSOR_ENTRADA_CNN` |
| P-09 | Precisión numérica de la normalización | **Resuelto** en §5: acumulación y operaciones intermedias en `float64`; salida final `float32`; paridad máxima absoluta `< 1e-5` |
| P-10 | Versión NPY y endianness | **Resuelto** en §4.2 y §6.1: `.npy` versión 1.0, `float32` little-endian (`<f4`), C-order, sin pickle; hashes en hex minúscula sobre bytes exactos |
| P-11 | Estado de nuevos registros sin ventana | **Resuelto** en §4.1 y §8: `SIN_VENTANA_VALIDA` para registros nuevos; `PENDING_VALIDATION` solo para los 60 históricos (DA-08) |

No quedan contradicciones ni precisiones técnicas abiertas dentro del contrato.

---

## 12. Estado de aprobación

- **No hay decisiones funcionales nuevas pendientes.** Las 19 decisiones ya aprobadas están incorporadas; D1–D6 no se contradicen y la CNN V1, sus pesos, arquitectura, umbral, estadísticas y entrenamiento no se modifican.
- **Estado de aprobación:** El `CONTRATO_ENTRADA.md` v1.0 fue aprobado por el propietario del proyecto con fecha 2027-01-01. Queda identificado como el contrato técnico aprobado de la interfaz Adquisición → Inferencia y puede utilizarse como base de implementación.
- No se solicita aprobación adicional para las precisiones técnicas P-02, P-05, P-07, P-08, P-09, P-10 ni para C-01 a C-05: son resoluciones técnicas derivadas de las decisiones ya aprobadas y no cambian el comportamiento funcional acordado.
- La sincronización posterior de estos detalles en `PLAN_FASE_1.md` (nuevo estado `SIN_VENTANA_VALIDA`, códigos de error, esquema de `ResultadoInferencia`, firma con hashes esperados, política de borrado de rechazos nuevos y timeouts/límites FDSN) es una actualización documental derivada, no una nueva decisión funcional; no se ha modificado el Plan en esta tarea.

---

## 13. Matriz de trazabilidad contrato ↔ planes

| Requisito del contrato | Sección del contrato | Plan Maestro v1.4.0 | Plan Fase 1 v1.4.0 / tareas | Decisión o estado |
|---|---|---|---|---|
| Alcance, arquitectura y responsabilidades sin dependencia circular | §1 | §3, §4, §6 | §5, F1.3-T9, F1.4, F1.5-T1/T3, F1.5 | Aprobado; D1–D6 intactas |
| Proveedor principal, alternativos, timeouts, reintentos, pausas, límite y duración | §2.1, §2.4 | §3, §6 | F1.3-T9, F1.3-T11, F1.3-T12, §12 | DA-10 a DA-19 |
| Validación estructural MiniSEED, ObsPy, canales, fragmentos, continuidad y QC | §3 | §6 | F1.3-T4, F1.3-T6, reglas 1–7, D2, D4 | Aprobado; C-05 precisado |
| Lectura de `MaskedArray`, muestras enmascaradas y cabeceras MiniSEED | §3.2 | §6 | F1.3-T4, F1.3-T6 | P-02 resuelto |
| Criterios históricos Fase 0 no normativos frente al Plan v1.4.0 | §3.7 | §6, §7 | D1, D2, D4, F1.3 reglas 1–10; `AUDITORIA_FASE_0.md` §7.6 histórico | C-05 resuelto |
| Estrategia de ventana B1-ACTUAL, dominio común, desempate y validez | §4.1 | §6, §7 (D1) | D1, F1.3-T5, regla de selección D1 | D1 aprobada; DA-07 |
| Nuevos registros sin ventana `SIN_VENTANA_VALIDA`; históricos `PENDING_VALIDATION` | §4.1, §8.2 | §7 (D3) | D3, F1.3-T5, §8 | D3 aprobada; DA-08 (sincronización documental pendiente en el Plan) |
| NPY crudo oficial `(3000, 3)` ZNE `float32` C-order | §4.2, §6.1 | §6 | F1.3-T7, F1.3-T8, §6, F1.4 | DA-01, DA-02; P-10 resuelto |
| Comparación de hashes con dataset solo con idéntica forma, orden, dtype y disposición | §4.2, §6.5 | §6, §7 (D5) | D5, §6; informes P03 | DA-02; C-01 resuelto |
| Definiciones temporales y `p_seg` | §4.3 | §6, §7 (D5) | F1.3-T1, F1.3-T2, regla 11, §6 | DA-03, DA-06; C-02/C-04 resueltos |
| Preprocesamiento único y precisión numérica | §5 | §6 | F1.4-T3, F1.4-T4, F1.4-T7; `INSPECCION_CNN_V1.md` §5 | P-09 resuelto |
| Política D5 de tres hashes, definiciones, serialización y asignación | §6.1, §6.2 | §7 (D5), §9 | D5, §6, F1.3-T2, F1.3-T3, F1.3-T8, F1.3-T10, F1.4-T8 | D5 v1.4.0; P-10 resuelto |
| Publicación atómica, Escenarios A/B, verificación no destructiva | §6.3, §6.4 | §6, §9 | F1.3-T8, F1.3-T9, F1.3-T10, F1.3-T11, §5 | D1–D6 no modificadas; DA-04/DA-05 |
| Conservación/eliminación de archivos en rechazos, históricos y huérfanos | §6.4 | §6, §7 (D4) | D3, D4, F1.3-T8, F1.3-T9, F1.3-T10 | DA-04, DA-05; C-03/P-07 resueltos |
| Verificación obligatoria de `sha256_npy_array` y `sha256_npy_file` antes de inferencia | §7.1 | §6, §9 | F1.4-T4 (firma con hashes esperados), F1.4-T8 | DA-09; P-06/P-08 resueltos |
| Umbral congelado, versión del modelo y esquema `ResultadoInferencia` | §7.2, §7.3 | §6, §9 | F1.4-T1, F1.4-T2, F1.4-T4, F1.4-T8; `INSPECCION_CNN_V1.md` §6 | Aprobado; P-08 resuelto |
| Estados, transiciones, códigos de error y detalle | §8 | §6 | F1.3-T1, F1.3-T2, F1.3-T4, F1.3-T6, F1.3-T9, §5 | P-05 resuelto; DA-08 |
| Pruebas FDSN simuladas obligatorias y externas complementarias | §2.4 (política de proveedor) | §7 (D6) | D6, F1.3-T11, F1.3-T12, F1.6-T4, F1.6-T5, §13 | D6 aprobada |
| Sin carga manual de MiniSEED/NPY y sin XAI en Fase 1 | §2.3 | §3 | §5, F1.5 | Aprobado; alcance sin cambios |
| Integridad de CNN V1 y dataset sin modificación | Todo el contrato | §6, §7 | F1.4-T1, F1.4-T2, F1.4-T5, F1.4-T7 | Aprobado; sin cambios |

---

## 14. Dictamen y estado final

**Estado:** `CONTRATO_ENTRADA.md` **v1.0 — APROBADO (2027-01-01)**.

- Las 19 decisiones aprobadas están incorporadas (sección 10).
- C-01 a C-05 y P-01 a P-11 quedan resueltos sin contradicciones abiertas (sección 11).
- No hay decisiones funcionales nuevas pendientes; el documento fue aprobado por el propietario del proyecto con fecha 2027-01-01 (sección 12).
- La planificación v1.4.0 y D1–D6 no se contradicen; la CNN V1, sus pesos, arquitectura, umbral, estadísticas y entrenamiento no se modifican.
- Esta revisión fue exclusivamente documental: no se modificó código, modelos, migraciones, base de datos, dependencias, CNN V1 ni dataset; no se ejecutó F1.3 ni otra fase; no se realizaron commits ni push.
- Cualquier cambio de alcance o modificación de las decisiones aprobadas requiere decisión expresa del propietario.

---

**Fin del Contrato de Entrada v1.0 — APROBADO (2027-01-01).**  
Cualquier cambio de alcance o modificación de las decisiones aprobadas requiere revisión y decisión expresa del propietario.

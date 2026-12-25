# Plan Maestro — SismoDetect

**Proyecto:** Sistema web para la consulta, análisis y clasificación de señales sísmicas en Cuba mediante inteligencia artificial  
**Nombre del producto:** SismoDetect (sujeto a confirmación definitiva del profesor)  
**Fecha:** 2026-12-24  
**Versión:** 1.4.0 — actualización aprobada de D5: incorporación de `sha256_npy_file`
**Estado:** D5 actualizada y aprobada (v1.4.0); resto del plan pendiente de aprobación del usuario  

---

## 1. Visión general

SismoDetect es un sistema web local (ejecución manual en Windows) que permite consultar estaciones sísmicas de la red CW, adquirir registros MiniSEED mediante FDSN (IRIS/EarthScope), validar su integridad estructural, preparar ventanas de entrada de 3000 muestras a 100 Hz con tres componentes (HHZ/HHN/HHE, orden ZNE), ejecutar la CNN V1 congelada para clasificar cada señal como «ruido» o «sismo», y presentar los resultados mediante una interfaz web con historial de intentos.

La explicabilidad (XAI) queda excluida de la Fase 1 y corresponde al trabajo posterior del Equipo 2.

---

## 2. Fases del sistema

| Fase | Nombre | Estado | Alcance |
|------|--------|--------|---------|
| **Fase 0** | Base técnica | ✅ Cerrada (2026-11-27) | Entorno Django 6.1.3, PostgreSQL 18.7, modelo de usuario personalizado (`cuentas.Usuario`), 19/19 migraciones aplicadas, artefactos CNN V1 verificados, repositorio Git publicado. No hay usuarios ni grupos creados. |
| **Fase 1** | Implementación del recorrido funcional | ✅ Completada técnicamente (v1.4.0) | Consulta de estaciones, adquisición FDSN, validación MiniSEED, integración CNN V1, interfaz web, historial de intentos, registro público y pruebas E2E. Ver detalle en `documentacion/PLAN_FASE_1.md`. |
| **Fase 2** | Explicabilidad (XAI) | 🔲 Diferida | Trabajo del Equipo 2. No se incluye en Fase 1. No debe simularse. |

---

## 3. Alcance de la Fase 1

La Fase 1 debe permitir construir el recorrido funcional principal del sistema:

1. Consultar estaciones sísmicas disponibles.
2. Identificar estaciones y canales potencialmente compatibles.
3. Consultar y adquirir registros sísmicos mediante FDSN.
4. Descargar y conservar los MiniSEED originales.
5. Verificar integridad, estructura y compatibilidad de las señales.
6. Preparar las ventanas de entrada según la política aprobada.
7. Ejecutar CNN V1.
8. Guardar los resultados y el historial de intentos.
9. Presentar los resultados mediante la interfaz web.
10. Gestionar usuarios, permisos y administración.

**No incluir:** XAI, carga manual de archivos MiniSEED/NPY, API REST pública, notificaciones push/email avanzadas, mapa interactivo, Transformers, endurecimiento de producción completo.

---

## 4. Subfases de la Fase 1

| Subfase | Nombre | Dependencia | Estado |
|---------|--------|-------------|--------|
| **F1.1** | Entorno, usuarios y administración | Fase 0 cerrada | ✅ Completada técnicamente (requiere autorización para crear usuarios en producción) |
| **F1.2** | Catálogo de estaciones y canales | Fase 0 cerrada (trabajo de catálogo independiente); integración de administración depende de F1.1 | ✅ Completada técnicamente |
| **F1.3** | Adquisición y validación de MiniSEED | F1.2 (catálogo + clasificación) | ✅ Completada técnicamente (las decisiones P03 D1–D6 están aprobadas; requieren `CONTRATO_ENTRADA.md` y dependencias `obspy`/`pytest-django` no verificadas) |
| **F1.4** | Integración de CNN V1 | F1.3 (`.npy` crudos válidos) | ✅ Completada técnicamente (las decisiones P03 D1–D3 están aprobadas; requieren `CONTRATO_ENTRADA.md` y dependencias no verificadas). Los modelos `Analisis` y `TENSOR_ENTRADA_CNN` se declaran en F1.4 (sin vistas); F1.5 incorpora después vistas, URLs, templates, historial y protección. F1.4 **no** depende de que F1.5 cree previamente el modelo `Analisis`. |
| **F1.5** | Interfaz web e historial | F1.1 (auth), F1.4 (inferencia) | ✅ Completada técnicamente |
| **F1.6** | Integración y pruebas | F1.5 (UI), F1.1 (auth) | ✅ Completada técnicamente |

---

## 5. Relación con fases posteriores y actividades anteriores integradas

La organización F1.1–F1.6 integra y desglosa las actividades que en la planificación anterior (v4.4/v4.5 del PLAN_FASE_1 de planificación) estaban distribuidas entre la fase de usuarios (D01–D09), el catálogo FDSN, la adquisición MiniSEED, la integración CNN V1, la interfaz web y el registro público. Ninguna decisión aprobada de la Fase 0 ni de P03 se elimina ni se reabre:

- **Fase 0 (cerrada):** base técnica, modelo de usuario, migraciones 19/19, artefactos CNN V1 verificados. Continúa vigente; no se modifica.
- **F1.1** asume el protocolo del superusuario temporal, grupo `Administradores` y Administrador definitivo (D01–D09).
- **F1.2** asume el catálogo dinámico FDSN con clasificación CNN V1 y la separación entre validación de catálogo (metadatos) y validación de adquisición (datos reales). El trabajo de modelo y servicio de catálogo puede avanzar en paralelo a F1.1; solo la integración de administración del catálogo (admin, permisos de visibilidad) depende de F1.1.
- **F1.3** asume la adquisición y validación MiniSEED con la regla de ventana 3000 muestras (D1 aprobada: B1-ACTUAL como estrategia inicial), el criterio de alineación (D2 aprobada: tolerancia 1 μs solo para precisión/representación) y el destino de registros en el borde (D3 aprobada: 60 registros `PENDING_VALIDATION`); incluye consistencia entre transacciones PostgreSQL y archivos físicos sin afirmar rollback de sistema de archivos por parte de la BD, con distinción explícita entre el escenario de fallo antes de publicar (sin archivo final publicado) y el escenario de publicación exitosa seguida de fallo de commit (archivo huérfano detectado y conservado, recuperación no destructiva). Las pruebas FDSN simuladas, reproducibles y sin Internet son obligatorias para cerrar F1.3; las pruebas reales contra IRIS/EarthScope son complementarias y condicionadas a disponibilidad del proveedor (D6).
- **F1.4** asume la integración CNN V1 con preprocesamiento exacto en `ia.procesamiento`, umbral congelado y tensor NPY independiente; declara los modelos `Analisis` y `TENSOR_ENTRADA_CNN` en `apps.analisis` (sin vistas ni templates).
- **F1.5** asume la interfaz web (vistas, URLs, templates), el historial de intentos y la protección; los modelos de análisis ya están declarados en F1.4. La vista no llama directamente a `manage.py`: invoca `OrquestadorAdquisicion` en `apps.analisis.services`. El servicio de adquisición reside en `apps.adquisicion.services` y no importa `apps.analisis` ni `ia`; el orquestador es el único que coordina adquisición, inferencia y persistencia. El comando de adquisición en `apps.adquisicion` invoca directamente al servicio de adquisición (uso manual/mantenimiento); un comando de flujo completo, si se necesita, se propone en `apps.analisis/management/commands/` invocando al orquestador, sin dependencia circular.
- **F1.6** asume el registro público de usuarios y las pruebas E2E del recorrido completo.

**Fase 1 → Fase 2 (XAI):** La Fase 1 debe conservar el tensor exacto de entrada a la CNN en NPY independiente (con los SHA-256 aprobados por D5: `sha256_npy_array` del array y `sha256_npy_file` del archivo `.npy` completo; forma, dtype, orden, versión, umbral) para permitir que el Equipo 2 implemente XAI en Fase 2 sin modificar Fase 1.

**Fase 1 → futuro:** Recalibración de umbral, reentrenamiento, modelos Transformers y endurecimiento de producción quedan fuera de la Fase 1.

---

## 6. Restricciones técnicas aprobadas

- Django 6.1.3 + PostgreSQL 18.7 + Python 3.13.
- Arquitectura local-first, ejecución manual en Windows.
- Interfaz HTML, CSS y JavaScript. Sin CDN ni mapas externos.
- CNN V1 como modelo congelado (pesos, umbral `0.2927532196044922`, estadísticas de normalización).
- Entrada `(3000, 3)`, canales ZNE, 100 Hz.
- Red CW, localización `00`, canales HHZ/HHN/HHE para el flujo compatible.
- Sin interpolación, padding, remuestreo ni combinación de fragmentos.
- Conservación permanente de los MiniSEED originales.
- Historial de intentos exitosos y fallidos.
- Cada análisis debe identificar la versión exacta del modelo utilizado.
- Usuarios normales y administradores con permisos diferenciados.
- Sin carga manual de MiniSEED.

---

## 7. Decisiones P03 APROBADAS (D1–D6)

Las seis decisiones P03 han sido aprobadas por el propietario del proyecto. Su estado es **APROBADA** y se incorporan tal como fueron aprobadas:

| ID | Decisión | Estado | Subfase afectada |
|----|----------|--------|------------------|
| **D1** | Estrategia de selección de ventana (B1-ACTUAL inicial; B1-ENERGÍA alternativa experimental; B1-VENTANA no adoptada) | APROBADA | F1.3, F1.4 |
| **D2** | Tolerancia de alineación temporal (1 μs solo para precisión/representación de metadatos; no permite desplazamientos reales entre componentes) | APROBADA | F1.3 |
| **D3** | Registros pendientes de validación (60 registros `PENDING_VALIDATION`; no incompatibles automáticamente; reevaluación con D1) | APROBADA | F1.3, F1.4 |
| **D4** | Rechazo de los 16 registros estructuralmente incompatibles | APROBADA | F1.3 |
| **D5** | Documentación de trazabilidad: SHA-256 de los bytes del archivo MiniSEED original, SHA-256 de `arr.tobytes()` (C-order, float32, sin cabecera `.npy`) del contenido numérico del array y SHA-256 de todos los bytes del archivo `.npy` completo, incluida su cabecera; semántica de `p_seg`. Asignación: `sha256_miniseed` en `SenalOriginal`; `sha256_npy_array` y `sha256_npy_file` en `SenalProcesada` y `TENSOR_ENTRADA_CNN` | APROBADA (tres hashes) | F1.3, F1.4 |
| **D6** | Pruebas FDSN/IRIS/EarthScope (simuladas obligatorias; reales complementarias condicionadas) | APROBADA | F1.3, F1.6 |

---

## 8. Hitos principales (planificación por bloques de prioridad)

| Hito | Entregable | Prioridad | Dependencias | Estado |
|------|------------|-----------|--------------|--------|
| H1 | Entorno listo, superusuario temporal, grupo `Administradores`, Administrador definitivo | Imprescindible | Fase 0 cerrada; autorización de usuario | ✅ Completada técnicamente |
| H2 | Catálogo de estaciones desde FDSN con clasificación CNN V1 | Imprescindible | Fase 0 cerrada (trabajo de catálogo independiente); integración de administración depende de H1 | ✅ Completada técnicamente |
| H3 | Adquisición y validación MiniSEED con ventana 3000 muestras (regla D1 B1-ACTUAL) | Imprescindible | H2; `CONTRATO_ENTRADA.md` aprobado; `obspy` instalado y verificado | ✅ Completada técnicamente |
| H4 | Integración CNN V1 con preprocesamiento exacto y tensor NPY independiente | Imprescindible | H3; `CONTRATO_ENTRADA.md` aprobado | ✅ Completada técnicamente |
| H5 | Interfaz web con consulta, adquisición, resultados e historial | Imprescindible | H4 | ✅ Completada técnicamente |
| H6 | Registro público, pruebas E2E del recorrido completo, cierre de Fase 1 | Imprescindible | H5 | ✅ Completada técnicamente |
| H7 | Documentación actualizada y matriz de trazabilidad | Importante | H6 | ✅ Completada técnicamente |

**No se comprometen fechas de calendario exactas** porque la entrega universitaria prevista para enero de 2027 no tiene día confirmado. La planificación se expresa en bloques de prioridad y dependencias reales, sin reducir controles científicos de validación para cumplir un plazo.

---

## 9. Entregables documentales de la Fase 1

| Documento | Ubicación | Estado |
|-----------|-----------|--------|
| Plan Maestro | `documentacion/PLAN_MAESTRO.md` | Este documento (v1.4.0) |
| Plan detallado Fase 1 | `documentacion/PLAN_FASE_1.md` | v1.4.0 |
| Matriz de trazabilidad | Dentro de `documentacion/PLAN_FASE_1.md` | v1.4.0 |
| Lista de decisiones pendientes | Dentro de `documentacion/PLAN_FASE_1.md` | v1.4.0 |

**Actualización aprobada v1.4.0 (respecto a v1.3.2):**

1. **D5 — incorporación de `sha256_npy_file`:** el propietario aprobó expresamente incorporar a D5 el SHA-256 de todos los bytes del archivo `.npy` completo, incluida su cabecera. Queda obligatorio en `SenalProcesada` y `TENSOR_ENTRADA_CNN`, junto con `sha256_npy_array`; `SenalOriginal` mantiene `sha256_miniseed`. Se actualizan D5, modelos, tareas, reglas de validación, criterios de aceptación, matriz de trazabilidad, riesgos y sección 6 de `PLAN_FASE_1.md`.
2. **Decisiones no modificadas:** D1–D4 y D6 permanecen intactas; D5 conserva su alcance aprobado y se amplía únicamente con el hash expresamente autorizado. No se introducen otras decisiones.

**Revisión correctiva v1.3.2 (respecto a v1.3.1, histórica):**

1. **Asignación de hashes por modelo:** sin modificar D5, `sha256_miniseed` corresponde a `SenalOriginal` (F1.3-T2); `sha256_npy_array` corresponde a `SenalProcesada` (F1.3-T3) sobre el array crudo de su `archivo_npy`, y a `TENSOR_ENTRADA_CNN` (F1.4-T8) sobre el tensor final de su `archivo_npy`. `sha256_npy_file` sigue siendo una propuesta pendiente y no obligatoria.
2. **Definición de canal constante:** un canal es constante cuando todos sus valores son exactamente iguales entre sí (rango `máximo - mínimo` exactamente igual a cero), precisado en F1.3-T4, F1.3-T6 y la regla 7 de QC, sin tolerancias, umbrales ni criterios adicionales.

Se mantienen intactas D1–D6 y el resto del contenido.

**Revisión correctiva v1.3.1 (respecto a v1.3):**

1. **D5:** se mantienen como obligatorios y aprobados únicamente el SHA-256 del MiniSEED original y el SHA-256 de `arr.tobytes()`. El SHA-256 del archivo `.npy` completo (`sha256_npy_file`) queda separado como **propuesta técnica adicional pendiente de aprobación del propietario**, no como parte de D5 ni como requisito de cierre de F1.3/F1.4.
2. **Arquitectura sin dependencia circular:** el servicio de adquisición (`apps.adquisicion.services`) ejecuta la adquisición y no importa `apps.analisis` ni `ia`; el `OrquestadorAdquisicion` (`apps.analisis.services`) coordina catálogo, adquisición, inferencia y persistencia; la vista invoca al orquestador; el comando de `apps.adquisicion` invoca directamente al servicio de adquisición. Un comando de flujo completo, si se necesita, se propone en `apps.analisis/management/commands/`.
3. **Cierre F1.3 y D6:** las pruebas FDSN simuladas, reproducibles y sin Internet son obligatorias para cerrar F1.3 (respuestas controladas y fixtures MiniSEED representativos, verificando adquisición, validación, ventana, almacenamiento, hashes y errores). Las pruebas reales contra IRIS/EarthScope son complementarias y su indisponibilidad no bloquea el cierre.
4. **Publicación y commit:** se distinguen dos escenarios: (A) fallo antes de publicar → no existe archivo final publicado, temporales gestionados según política y fallo registrado en PostgreSQL; (B) publicación exitosa con fallo posterior del commit → el archivo final puede existir sin referencia válida en BD, se registra/detecta como huérfano, se conserva el MiniSEED original y la recuperación es no destructiva y sujeta a autorización administrativa.

Se mantienen intactas las decisiones D1–D6 aprobadas (D5 con el alcance aquí precisado) y no se modifica el alcance ni se reabre ninguna decisión.

---

## 10. Criterios de calidad del plan

- Completo, pero sin tareas innecesarias.
- Técnicamente viable en el entorno disponible (Windows, Python 3.13, Django 6.1.3, PostgreSQL 18.7).
- Compatible con las decisiones aprobadas.
- Ordenado por dependencias reales.
- Dividido en bloques pequeños y verificables.
- Acompañado de criterios de aceptación.
- Preparado para que OpenCode pueda ejecutar cada bloque posteriormente sin reinterpretar decisiones ya aprobadas.

---

## 11. Limitaciones documentadas de la Fase 1

La Fase 1 está completada técnicamente con las siguientes limitaciones, que deben mantenerse transparentes en cualquier publicación o continuación:

- **Paridad numérica con el entrenamiento histórico:** no se demostró paridad bit-a-bit con el entrenamiento original de CNN V1. No se dispone del script original de entrenamiento ni de los scores históricos individuales por segmento.
- **Precisión de la media temporal:** no se pudo determinar con evidencia documental la precisión numérica (float32 vs float64) utilizada históricamente para calcular la media temporal por segmento y canal durante el entrenamiento.
- **Paridad entre sistemas:** no se garantiza paridad bit-a-bit entre sistemas operativos, hardware y versiones diferentes de bibliotecas (TensorFlow, Keras, NumPy).
- **Equivalencia funcional:** la coincidencia de métricas y matrices de confusión con el informe de CNN V1 (`INFORME_FINAL_CNN_V1.md`) se obtuvo sobre el conjunto de prueba reconstruido (`split_alternativo`) y debe interpretarse como evidencia de equivalencia funcional en ese conjunto, nunca como demostración de identidad de todas las predicciones históricas.
- **`CONTRATO_ENTRADA.md`:** continúa siendo un borrador no aprobado (v0.2) y no debe utilizarse como base de implementación hasta aprobación expresa del propietario.
- **Bloqueos restantes:** la autorización para crear usuarios en producción, la aprobación de `CONTRATO_ENTRADA.md` y la verificación de dependencias `obspy`/`pytest-django` siguen pendientes.

---

## 12. Confirmación de restricciones

- ✅ No se implementó código durante la elaboración de este plan.
- ✅ No se modificó código de producción, modelos, migraciones ni base de datos.
- ✅ No se modificaron pesos ni datos de CNN V1.
- ✅ No se instalaron dependencias.
- ✅ No se realizó ningún commit ni push.
- ✅ No se modificaron archivos de Fase 0.
- ✅ No se cambió el nombre del producto en el proyecto (se mantiene «SismoDetect» hasta confirmación del profesor).
- ✅ No se aprobaron D1–D6 por cuenta propia (están aprobadas por el propietario del proyecto).
- ✅ Revisión correctiva v1.3.2 exclusivamente documental: no se implementó código, no se modificó la base de datos ni la CNN V1 ni el dataset, no se instalaron dependencias y no se realizaron operaciones Git.
- ✅ Actualización aprobada v1.4.0 exclusivamente documental: incorporación de `sha256_npy_file` a D5 por aprobación expresa del propietario; no se modificó código, base de datos, CNN V1, dataset ni dependencias con motivo de esta actualización.
- ✅ Los informes internos (`INFORME_*`, `AUDITORIA_*`, `REVISION_*`, `INVESTIGACION_*`, `CONTRATO_ENTRADA.md`) se conservan exclusivamente en el equipo local y no se publican en GitHub.

---
**Fin del Plan Maestro v1.4.0 (actualización aprobada de D5: incorporación de `sha256_npy_file`) — Resto del plan pendiente de aprobación del usuario.**
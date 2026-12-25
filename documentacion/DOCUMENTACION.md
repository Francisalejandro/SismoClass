# Documentación del proyecto SismoDetect

**Proyecto:** SismoDetect — Sistema web para la consulta, análisis y clasificación de señales sísmicas en Cuba mediante inteligencia artificial  
**Nombre del producto:** SismoDetect (sujeto a confirmación definitiva del profesor)  
**Estado:** Fase 0 cerrada; Fase 1 completada técnicamente (v1.4.0)

Este documento es el índice de entrada a la documentación del proyecto. Organiza los documentos en dos categorías:

1. **Documentación principal (publicable):** documentos que se publicarán en GitHub.
2. **Informes técnicos internos (solo equipo local):** informes de desarrollo, auditorías, diagnósticos y borradores que se conservan exclusivamente en el equipo local y no se publican en GitHub.

---

## 1. Documentación principal (publicable)

| Documento | Descripción | Versión |
|---|---|---|
| `README.md` | Presentación del proyecto, estado actual, estructura, entorno, documentación y enlaces. | vigente |
| `documentacion/PLAN_MAESTRO.md` | Plan maestro de SismoDetect: visión general, fases, subfases, restricciones técnicas, decisiones P03, hitos, criterios de calidad y confirmación de restricciones. | v1.4.0 |
| `documentacion/PLAN_FASE_1.md` | Plan detallado de implementación de la Fase 1: estado real, alcance, decisiones P03 D1–D6, organización F1.1–F1.6, SHA-256 y trazabilidad, clasificación de estaciones, matriz de trazabilidad, cronograma, riesgos, dependencias, historial de versiones y confirmación de restricciones. | v1.4.0 |

---

## 2. Informes técnicos internos (solo equipo local)

Los siguientes documentos se conservan en `documentacion/` únicamente en el equipo local. **No se publican en GitHub.**

| Documento | Tipo | Descripción |
|---|---|---|
| `documentacion/AUDITORIA_FASE_0.md` | Informe de auditoría | Auditoría histórica del estado inicial (2026-11-25). |
| `documentacion/AUDITORIA_PREPARACION_MIGRACIONES.md` | Informe técnico | Preparación de migraciones de base de datos. |
| `documentacion/FASE_01_MODELO_USUARIOS.md` | Informe técnico | Decisiones D01–D09 y protocolo del modelo de usuarios (Fase 0 técnica). |
| `documentacion/INFORME_ESTRUCTURA_INICIAL.md` | Informe histórico | Estructura inicial del proyecto (2026-11-17). No representa el estado actual. |
| `documentacion/INFORME_IMPLEMENTACION.md` | Informe de implementación | Estado vigente de la Fase 0: base técnica verificada y migrada. |
| `documentacion/INFORME_PREPARACION_GIT.md` | Informe histórico | Preparación y publicación inicial en GitHub (2026-11-27). |
| `documentacion/INSPECCION_CNN_V1.md` | Informe técnico | Inspección técnica del modelo CNN V1: arquitectura, entrada, umbral, estadísticas. |
| `documentacion/INVESTIGACION_AUTODETECTOR_MIGRACIONES.md` | Diagnóstico | Investigación del autodetector de migraciones de Django. |
| `documentacion/REVISION_ADMIN_CUENTAS.md` | Informe de seguridad | Política de permisos del panel de administración y sus límites. |
| `documentacion/REVISION_MIGRACION_CUENTAS.md` | Informe técnico | Generación, revisión y aplicación de `cuentas.0001_initial`. |
| `documentacion/INFORME_AUDITORIA_FINAL_P03.md` | Informe de investigación | Auditoría final P03: cierre de compatibilidad de señales con CNN V1. |
| `documentacion/INFORME_EVALUACION_P03.md` | Informe de investigación | Evaluación experimental P03: selección de ventana de 3000 muestras. |
| `documentacion/INFORME_SEGUNDA_EVALUACION_P03.md` | Informe de investigación | Segunda evaluación experimental P03: validación metodológica de B1, B2 y ventanas. |
| `documentacion/CONTRATO_ENTRADA.md` | Borrador no aprobado | Contrato de entrada Adquisición → Inferencia (v0.2). No aprobado. |

---

## 3. Estado de los bloques de la Fase 1

| Bloque | Subfase | Estado |
|---|---|---|
| B1 | F1.1 — Entorno, usuarios y administración | ✅ Completada técnicamente |
| B2 | F1.2 — Catálogo de estaciones y canales | ✅ Completada técnicamente |
| B3 | F1.3 — Adquisición y validación de MiniSEED (modelos + validación) | ✅ Completada técnicamente |
| B4 | F1.3 — Adquisición y validación de MiniSEED (ventana + servicio + comando) | ✅ Completada técnicamente |
| B5 | F1.4 — Integración de CNN V1 | ✅ Completada técnicamente |
| B6 | F1.5 — Interfaz web e historial | ✅ Completada técnicamente |
| B7 | F1.6 — Registro público y pruebas E2E | ✅ Completada técnicamente |
| B8 | Documentación actualizada, matriz de trazabilidad, informe cierre | ✅ Completada técnicamente |

---

## 4. Limitaciones documentadas

- No se demostró paridad numérica bit-a-bit con el entrenamiento histórico de CNN V1. No se dispone del script original de entrenamiento ni de los scores históricos individuales por segmento.
- No se pudo determinar con evidencia documental la precisión numérica (float32 vs float64) utilizada históricamente para calcular la media temporal por segmento y canal durante el entrenamiento.
- No se garantiza paridad bit-a-bit entre sistemas operativos, hardware y versiones diferentes de bibliotecas (TensorFlow, Keras, NumPy).
- La coincidencia de métricas y matrices de confusión con el informe de CNN V1 se obtuvo sobre el conjunto de prueba reconstruido (`split_alternativo`) y debe interpretarse como evidencia de equivalencia funcional en ese conjunto, nunca como demostración de identidad de todas las predicciones históricas.
- `documentacion/CONTRATO_ENTRADA.md` continúa siendo un borrador no aprobado (v0.2) y no debe utilizarse como base de implementación hasta aprobación expresa del propietario.
- Bloqueos restantes: autorización para crear usuarios en producción, aprobación de `CONTRATO_ENTRADA.md`, verificación de dependencias `obspy`/`pytest-django`.

---

## 5. Repositorio

https://github.com/Francisalejandro/SismoDetect

---

## 6. Confirmación de restricciones

- No se implementó código durante la consolidación documental.
- No se modificó código de producción, modelos, migraciones, base de datos, CNN V1, dataset ni dependencias.
- No se realizaron commits ni push durante la consolidación documental.
- Los informes internos se conservan exclusivamente en el equipo local y no se publican en GitHub.
- No se cambió el nombre del producto (se mantiene «SismoDetect»).

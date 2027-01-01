# SismoClass

Sistema web para la consulta, análisis y clasificación de señales sísmicas en
Cuba mediante inteligencia artificial.

> La explicabilidad se mantiene como funcionalidad complementaria del sistema.
> SismoClass **no predice terremotos ni es un sistema de alerta temprana**.

**Estado:** Fase 0 — base técnica verificada y **cerrada oficialmente** el
2026-11-27. **Fase 1 — implementación del recorrido funcional completada técnicamente**
(v1.4.0). **Fase 5 — Interfaz web finalizada:** desarrollo de la interfaz web
concluido; funcionalidades integradas y verificadas (autenticación, registro,
panel, mapa de Cuba, consultas, adquisición IRIS, análisis e historial). Primera
publicación completada en GitHub (commit inicial `e4c00a0`).

---

## Entorno actual

| Elemento | Versión / valor |
|---|---|
| Python | 3.13.0 |
| Django | 6.1.3 |
| PostgreSQL | 18.7 |
| Base de datos | `sismodetect` |
| Usuario de conexión | `sismodetect_app` (sin `CREATEDB`, `CREATEROLE` ni superusuario) |
| Adaptador | `psycopg[binary]` 3.3.9 |
| TensorFlow / Keras / NumPy | 2.21.0 / 3.15.1 / 2.5.5 |

El entorno virtual `.venv` existe en este equipo y **no se incluye en el
repositorio**. Las credenciales se leen desde `.env`, que está ignorado por
Git; no se registran secretos en este archivo ni en la documentación.

---

## Estructura

| Ruta | Contenido actual |
|---|---|
| `config/` | Configuración Django (`settings`, `urls`, `wsgi`, `asgi`). |
| `apps/catalogo/` | Aplicación Django creada (esqueleto, sin modelos aún). |
| `apps/adquisicion/` | Aplicación Django creada (esqueleto, sin modelos aún). |
| `apps/analisis/` | Aplicación Django creada (esqueleto, sin modelos aún). |
| `apps/cuentas/` | Modelo de usuario, admin, migración y 52 pruebas. |
| `apps/interfaz/` | Aplicación Django creada (esqueleto, sin modelos aún). |
| `ia/pesos/cnn_v1/` | Artefactos congelados de la CNN V1. |
| `data/`, `logs/`, `static/`, `templates/` | Carpetas base con marcadores. |
| `documentacion/` | Informes y decisiones del proyecto. |
| `requirements/` | `base.txt`, `tensorflow.txt`, `dev.txt`, `dev-ia.txt`. |
| `tests/` | Espacio reservado para pruebas generales. |

El modelo de usuario activo es `cuentas.Usuario` (`AUTH_USER_MODEL`), basado en
`AbstractUser`, con campo `rol` (`administrador` / `usuario`) y dos
`CheckConstraint`. No existe `auth_user`.

---

## Implementado

- Proyecto Django 6.1.3 con configuración para PostgreSQL 18.7 y base
  `sismodetect`; conexión verificada con el rol `sismodetect_app`.
- Cinco aplicaciones Django registradas; `manage.py check` y
  `manage.py check --database default` sin incidencias.
- Modelo personalizado `cuentas.Usuario`, `UsuarioManager`, `es_administrador`
  y dos restricciones `CHECK` activas en PostgreSQL.
- Controles del panel de administración **implementados en código**:
  listas blancas de campos, filtrado de consulta, denegación de acceso a otros
  administradores, protección de contraseñas, bloqueo de borrado y protección
  frente a la auto-desactivación. Cubiertos por 52 pruebas unitarias.
- **19/19 migraciones aplicadas** el 2026-11-27: 10 tablas en `public`,
  `cuentas_usuario` presente y `auth_user` ausente. No hay usuarios ni grupos
  creados.
- Seis artefactos de la CNN V1 verificados por SHA-256, modelo cargable con
  entrada `(None, 3000, 3)`, umbral y estadísticas congelados.
- Integración de la CNN V1 completada técnicamente:
  - `ia/gestor_modelos/gestor.py`: `ModeloCNNV1` (singleton thread-safe, carga perezosa, verificación SHA-256).
  - `ia/modelos/cnn_v1.py`: `CNNV1Adapter` (wrapper Keras, arquitectura validada contra la congelada).
  - `ia/procesamiento/preprocesamiento.py`: preprocesamiento único (resta de media temporal, estandarización con estadísticas congeladas, salida float32).
  - `ia/inferencia/pipeline.py`: `InferenciaPipeline.ejecutar` (orquestación, umbral congelado, tensor NPY independiente).
  - 110 pruebas del Bloque 3 (seguridad H-01 a H-08); 174 pruebas conjuntas Bloques 1-3; Ruff limpio.
- Dataset externo de 1555 segmentos, con partición canónica verificada.

---

## Elementos para continuidad (otro equipo)

El desarrollo de Fase 5 está concluido. Los siguientes elementos quedan
pendientes para la continuidad del trabajo por el otro equipo:

- Identidad visual: Propuesta C ya seleccionada y aprobada; no se generan
  nuevas propuestas ni se repite el proceso de diseño con `oil-ui`
  (bloques 5.2/5.3 no se reabren).
- Recuperación de contraseña: flujo diseñado pero **diferido** por ausencia
  de servidor de correo real (D5.12); no se implementó en esta fase.
- Fila `ModeloIA` CNN_V1 en base de datos (D4.6 aprobada, no ejecutada;
  requiere autorización expresa).
- Confirmar población de coordenadas de `Estacion` para que el mapa muestre
  datos reales.
- Creación del superusuario, grupo `Administradores` y Administrador
  definitivo; verificación real de `/admin/` con usuarios y sesiones
  (requiere autorización).
- Copias de seguridad y endurecimiento para producción.
- Ajuste de pruebas: algunas suites de `apps.analisis` tienen fallos/errores
  preexistentes no relacionados con Fase 5.

---

## Dataset externo

El dataset usado para entrenar y evaluar la CNN V1 **no está dentro de este
repositorio**. La copia local verificada se encuentra en:

```text
D:\Escuela\Inteligencia Artificial\Dataset\dataset_sismico_cubano
```

La fuente canónica de la partición final es `colab/splits_alternativo.csv`
(columna `split_alternativo`), con resumen en
`colab/split_alternativo_resumen.json`: 1245 entrenamiento / 155 validación /
155 prueba. `metadata.csv` (1383 filas) y la columna antigua `split` son
referencias históricas, no la partición vigente. Ver
`documentacion/INFORME_IMPLEMENTACION.md`, sección 14.

---

## Comprobaciones habituales

```powershell
cd 'D:\Escuela\Inteligencia Artificial\SismoClass'
.\.venv\Scripts\Activate.ps1

python manage.py check
python manage.py check --database default
python manage.py showmigrations
python manage.py makemigrations --check --dry-run
python manage.py test apps.cuentas -v 1
```

`manage.py makemigrations --check --dry-run` informa `No changes detected` con
la configuración actual. No se debe generar una migración cosmética sin revisar
antes su contenido y su SQL.

Para instalar dependencias en un equipo nuevo:

```powershell
python -m pip install -r requirements\base.txt        # Django sin IA
python -m pip install -r requirements\tensorflow.txt  # Django con CNN/IA
```

---

## Documentación

### Documentación principal (publicable)

| Documento | Uso |
|---|---|
| `README.md` | Estado del proyecto, estructura, dataset externo, organización documental. |
| `documentacion/PLAN_MAESTRO.md` | Plan maestro de SismoDetect (v1.4.0). |
| `documentacion/PLAN_FASE_1.md` | Plan detallado de implementación de la Fase 1 (v1.4.0). |

### Informes técnicos internos (solo equipo local, no se publican en GitHub)

Los siguientes informes se conservan en `documentacion/` únicamente en el equipo local. No se publican en GitHub:

| Documento | Uso |
|---|---|
| `documentacion/AUDITORIA_FASE_0.md` | Auditoría histórica del estado inicial (2026-11-25). |
| `documentacion/AUDITORIA_PREPARACION_MIGRACIONES.md` | Preparación de migraciones. |
| `documentacion/FASE_01_MODELO_USUARIOS.md` | Decisiones D01–D09 y protocolo (Fase 0 técnica). |
| `documentacion/INFORME_ESTRUCTURA_INICIAL.md` | Estructura inicial del proyecto (histórico). |
| `documentacion/INFORME_IMPLEMENTACION.md` | Estado vigente de la Fase 0. |
| `documentacion/INFORME_PREPARACION_GIT.md` | Preparación y publicación inicial en GitHub. |
| `documentacion/INSPECCION_CNN_V1.md` | Inspección técnica del modelo CNN V1. |
| `documentacion/INVESTIGACION_AUTODETECTOR_MIGRACIONES.md` | Diagnóstico del autodetector de migraciones. |
| `documentacion/REVISION_ADMIN_CUENTAS.md` | Política de permisos del admin y sus límites. |
| `documentacion/REVISION_MIGRACION_CUENTAS.md` | Generación, revisión y aplicación de `cuentas.0001`. |
| `documentacion/INFORME_AUDITORIA_FINAL_P03.md` | Auditoría final P03 (investigación interna). |
| `documentacion/INFORME_EVALUACION_P03.md` | Evaluación experimental P03 (investigación interna). |
| `documentacion/INFORME_SEGUNDA_EVALUACION_P03.md` | Segunda evaluación experimental P03 (investigación interna). |
| `documentacion/CONTRATO_ENTRADA.md` | Contrato técnico aprobado v1.0 (2027-01-01). |

Repositorio: https://github.com/Francisalejandro/SismoClass

La Fase 0 está oficialmente cerrada. La Fase 1 está completada técnicamente.
La Fase 5 (interfaz web) está finalizada. El proyecto queda preparado para
la continuidad del trabajo por el otro equipo.

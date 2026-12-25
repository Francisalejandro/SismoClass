# Plan detallado de implementación — Fase 1 de SismoDetect

**Proyecto:** SismoDetect — Sistema web para la consulta, análisis y clasificación de señales sísmicas en Cuba mediante inteligencia artificial  
**Nombre del producto:** SismoDetect (sujeto a confirmación definitiva del profesor)  
**Fecha:** 2026-12-24  
**Versión:** 1.4.0 — actualización aprobada de D5: incorporación de `sha256_npy_file`
**Estado:** D5 actualizada y aprobada (v1.4.0); resto de la planificación pendiente de aprobación del usuario
**Relación:** Se basa en `documentacion/PLAN_MAESTRO.md` (v1.4.0) y `documentacion/INFORME_AUDITORIA_FINAL_P03.md`

---

## 0. Estado real del proyecto (base de partida)

| Elemento | Estado real | Fuente |
|----------|-------------|--------|
| Django | 6.1.3, `manage.py check` sin incidencias | `config/settings.py`, `README.md` |
| PostgreSQL | 18.7, base `sismodetect`, rol `sismodetect_app` (sin `CREATEDB`, sin `CREATEROLE`, no superusuario), 10 tablas | `INFORME_IMPLEMENTACION.md` §5, §13 |
| App `cuentas` | Modelo `Usuario` completo, `UsuarioAdmin` reforzado, 52 pruebas `SimpleTestCase`, migración `0001_initial` aplicada | `apps/cuentas/`, `FASE_01_MODELO_USUARIOS.md` |
| Apps `catalogo`, `adquisicion`, `analisis`, `interfaz` | Esqueletos vacíos (`models.py`, `views.py`, `tests.py` con `pass`) | `apps/*/` |
| CNN V1 | 6 artefactos + inventario SHA-256 correctos; modelo carga `(None, 3000, 3)`; umbral `0.2927532196044922` | `ia/pesos/cnn_v1/`, `INSPECCION_CNN_V1.md` |
| Paquetes `ia/` | `ia/gestor_modelos/gestor.py`, `ia/modelos/cnn_v1.py`, `ia/procesamiento/preprocesamiento.py`, `ia/inferencia/pipeline.py` implementados; 110 pruebas del Bloque 3; 174 pruebas conjuntas Bloques 1-3; Ruff limpio | `ia/`, `documentacion/INFORME_BLOQUE_4_1_VALIDACION.md`, `documentacion/INFORME_BLOQUE_4_DIAGNOSTICO.md` |
| Dependencias instaladas | Django, psycopg, python-dotenv, TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.5.5, h5py 3.14.0, obspy==1.5.2, pytest==9.2.0, pytest-django==4.14.0, pytest-cov==7.1.0, ruff==0.17.8 | `requirements/`, `INSPECCION_CNN_V1.md` |
| Dependencias FALTANTES (NO VERIFICADA) | `obspy`, `pytest`, `pytest-django`, `pytest-cov`, `ruff` | `INSPECCION_CNN_V1.md` §8.3 |
| Dependencias NO NECESARIAS en Fase 1 | `Pillow`, `scikit-learn` (ver sección 12) | `INSPECCION_CNN_V1.md` §8.3 |
| URLs | Solo `admin/` | `config/urls.py` |
| Templates/Static | Solo marcadores `.gitkeep` | `templates/`, `static/` |
| Dataset externo | `D:\Escuela\Inteligencia Artificial\Dataset\dataset_sismico_cubano` (fuera del repo) | `README.md` §9 |
| Git | Publicado en `https://github.com/Francisalejandro/SismoDetect` (commit `e4c00a0`) | `INFORME_IMPLEMENTACION.md` §15 |
| Fase 0 | Cerrada oficialmente el 2026-11-27 | `README.md`, `INFORME_IMPLEMENTACION.md` |

**Verificaciones de integridad:** 6/6 SHA-256 de CNN V1 correctos. Pruebas `cuentas`: 52/52 OK.

---

## 1. Alcance de la Fase 1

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

**No incluir:** XAI (corresponde al Equipo 2, Fase 2), carga manual de archivos MiniSEED/NPY, API REST pública, notificaciones push/email avanzadas, mapa interactivo, Transformers, endurecimiento de producción completo.

---

## 2. Actividades de planificación anterior integradas en F1.1–F1.6

La organización F1.1–F1.6 integra y desglosa las actividades que figuraban en la planificación previa de Fase 1 (versiones 4.4/4.5 de planificación), sin eliminar alcance ni decisiones aprobadas:

| Actividad previa | Dónde queda integrada en F1.1–F1.6 |
|------------------|------------------------------------|
| Protocolo superusuario temporal, grupo `Administradores`, Administrador definitivo (D01–D09) | F1.1 |
| Modelo de usuario personalizado, restricciones `CHECK`, protección del administrador | F1.1 (heredado de Fase 0, cerrado) |
| Catálogo dinámico FDSN con clasificación CNN V1 | F1.2 |
| Separación validación de catálogo (metadatos) vs validación de adquisición (datos reales) | F1.2 y F1.3 |
| Estaciones de entrenamiento (9 explícitas) y GTBY pendiente | F1.2 |
| Adquisición MiniSEED, validación estricta, regla ventana 3000, SHA-256, NPY crudo | F1.3 |
| Transaccionalidad en dos fases (IntentoAdquisicion) y consistencia con archivos físicos | F1.3 |
| Integración CNN V1, preprocesamiento único en `ia.procesamiento`, umbral congelado | F1.4 |
| Tensor NPY independiente, paridad numérica < 1e-5, modelos `Analisis` + `TENSOR_ENTRADA_CNN` | F1.4 |
| Interfaz web (vistas, URLs, templates), historial, protección | F1.5 |
| Registro público de usuarios, pruebas E2E | F1.6 |

Todas las decisiones técnicas y funcionales ya aprobadas (D01–D09, restricciones del admin, umbral CNN V1, estadísticas congeladas, prohibición de interpolación/padding/resampling/fusión, arquitectura `apps.analisis` + `ia.inferencia`, PostgreSQL existente sin recrear) se mantienen vigentes y no se reabren.

---

## 3. Decisiones P03 aprobadas (D1–D6)

Las seis decisiones P03 han sido aprobadas por el propietario del proyecto. Su estado es **APROBADA** y dejan de estar pendientes. Las decisiones no se modifican; se incorporan tal como fueron aprobadas.

### D1 — Estrategia de selección de ventana (APROBADA)

**Decisión del propietario:** Adoptar B1-ACTUAL como estrategia inicial de selección de ventana. Mantener B1-ENERGÍA como alternativa experimental. No adoptar B1-VENTANA como estrategia inicial.

**Evidencia experimental disponible (informe final P03, tabla §3.1, conjunto común pareado):**
- B1-ACTUAL (n=1444): Macro F1 0.8402, recall sismo 0.8228, 96 registros sin ventana válida (6.2%)
- B1-ENERGIA (n=1442): Macro F1 0.8430, recall sismo 0.8142, 98 registros sin ventana válida (6.4%)
- B1-VENTANA (n=1430): Macro F1 0.8083, recall sismo 0.7313, 110 registros sin ventana válida (7.1%)
- B2-P5 (solo sismo, n=816): Macro F1 artificialmente limitada (sin ruido en el conjunto evaluable), no clasificable para ruido
- REF (ventana de entrenamiento, n=1540): Macro F1 0.9309, pero requiere conocimiento del arribo P o `t_inicio`

**Consecuencias para la implementación:** La regla determina el servicio de selección de ventana en `apps.adquisicion.services.miniseed`. La estrategia inicial es B1-ACTUAL (ventana centrada en el pico de amplitud combinada |Z|+|N|+|E|). B1-ENERGÍA queda como alternativa experimental documentada. B1-VENTANA no se adopta como estrategia inicial.

**Restricciones de la decisión:**
- No modificar la CNN V1, sus pesos, su preprocesamiento ni sus datos de entrenamiento.
- No presentar la elección como demostración de superioridad estadística definitiva.
- Documentar las razones de la elección y los resultados experimentales que la respaldan.

---

### D2 — Tolerancia de alineación temporal (APROBADA)

**Decisión del propietario:** Admitir una tolerancia máxima de 1 μs exclusivamente para diferencias de precisión o representación de metadatos temporales. Esta tolerancia no permite desplazamientos temporales reales entre componentes.

**Evidencia experimental disponible:**
- 1550 registros alineados exactos
- 4 registros con offset de 1 µs (<1 muestra, irrelevante)
- 1 registro con offset real de 2.09 s en HHN (INCOMPATIBLE)
- 10 registros con `npts` desiguales entre componentes (inicios alineados, colas diferentes)

**Requisitos de implementación:**
- No admitir diferencias de una muestra como si fueran simples diferencias de precisión.
- Las tres componentes deben corresponder a la misma ventana temporal y mantener la sincronización exigida.
- Se pueden aceptar cantidades de muestras (`npts`) diferentes únicamente cuando exista una ventana común de 3000 muestras, continua y correctamente alineada en las tres componentes.
- Rechazar desalineaciones reales, discontinuidades y huecos.

**Documentación obligatoria:** La tolerancia de 1 μs no debe utilizarse para corregir, desplazar ni interpolar señales.

---

### D3 — Registros pendientes de validación (APROBADA)

**Decisión del propietario:** Mantener los 60 registros identificados como `PENDING_VALIDATION`. No clasificarlos automáticamente como incompatibles. Permitir su reevaluación aplicando la estrategia de ventana aprobada en D1.

**Evidencia experimental disponible:**
- B1-ACTUAL: 96 registros sin ventana válida
- B1-ENERGIA: 98 registros sin ventana válida
- B1-VENTANA: 110 registros sin ventana válida
- 60 registros quedan sin ventana bajo ninguna variante B1 (22 sismo, 38 ruido)
- Estos registros son estructuralmente válidos (superan todos los requisitos de P03) pero no tienen ventana centrada válida bajo B1.

**Requisitos de implementación:**
- No interpolar, rellenar, desplazar ni modificar artificialmente las señales.
- Si no se consigue una ventana válida de 3000 muestras, el registro no podrá pasar al procesamiento de la CNN.
- Conservar el estado y la trazabilidad de cada reevaluación.
- La reevaluación no implica alterar las etiquetas originales ni modificar el dataset de entrenamiento.

---

### D4 — Registros estructuralmente incompatibles (APROBADA)

**Decisión del propietario:** Rechazar los 16 registros estructuralmente incompatibles para el flujo de procesamiento de la CNN. Documentar las causas de incompatibilidad detectadas en la evaluación P03. Conservar permanentemente los MiniSEED originales. Conservar sus hashes y registros de auditoría. No confundir rechazo para procesamiento con eliminación física del archivo.

**Evidencia experimental disponible:** Inventario estructural de 1555 registros; 16 incompatibles identificados en `clasificacion_registros.csv` y `detalle_rechazados.json` (15 multifragmento con huecos reales de 1–66 s, 1 desalineado 2.09 s).

---

### D5 — Política de integridad y hashes (APROBADA; actualizada v1.4.0)

**Decisión del propietario:** Mantener tres comprobaciones independientes:
1. SHA-256 de los bytes del archivo MiniSEED original.
2. SHA-256 de los bytes exactos del array NumPy mediante el procedimiento documentado (`arr.tobytes()`).
3. SHA-256 de todos los bytes del archivo `.npy` completo, incluida su cabecera (`sha256_npy_file`).

Preservar la semántica de `p_seg` como referencia de posición de la ventana dentro del registro de origen. No modificar su significado ni confundirlo con un desplazamiento temporal.

**Requisitos de implementación (aprobados vía D5, actualizada por aprobación expresa del propietario):**
- Documentar qué representación exacta se utiliza para calcular cada hash, de forma que las verificaciones sean reproducibles.
- `sha256_miniseed = SHA256(bytes del archivo .mseed original)`: integridad del archivo MiniSEED original.
- `sha256_npy_array = SHA256(arr.tobytes())` (C-order, float32, sin cabecera `.npy`): integridad del contenido numérico del array, trazabilidad experimental verificada en P03 (1555/1555 coinciden).
- `sha256_npy_file = SHA256(bytes del archivo .npy completo, incluyendo cabecera)`: integridad del archivo físico `.npy` almacenado en disco. No debe confundirse con `sha256_npy_array`: uno cubre el contenido numérico del array y el otro todos los bytes del archivo `.npy`, cabecera incluida.
- `sha256_miniseed` es el hash aprobado y obligatorio de `SenalOriginal` (F1.3-T2), calculado sobre los bytes del archivo MiniSEED original.
- `sha256_npy_array` es el hash aprobado y obligatorio de `SenalProcesada` (F1.3-T3), calculado sobre el array crudo almacenado en su `archivo_npy`, y de `TENSOR_ENTRADA_CNN` (F1.4-T8), calculado sobre el tensor final almacenado en su `archivo_npy`. En ambos casos se calcula como `SHA256(arr.tobytes())` (C-order, float32, sin cabecera `.npy`).
- `sha256_npy_file` es el hash aprobado y obligatorio de `SenalProcesada` (F1.3-T3), calculado sobre todos los bytes del archivo `.npy` completo almacenado en su `archivo_npy`, y de `TENSOR_ENTRADA_CNN` (F1.4-T8), calculado sobre todos los bytes del archivo `.npy` completo que conserva el tensor final en su `archivo_npy`. En ambos casos incluye la cabecera `.npy`.

**Incorporación aprobada en v1.4.0:** `sha256_npy_file` queda incorporado a D5 como tercer hash obligatorio en `SenalProcesada` y `TENSOR_ENTRADA_CNN`. D5 ya no contiene propuestas de hashes pendientes de aprobación.

---

### D6 — Pruebas FDSN/IRIS/EarthScope (APROBADA)

**Decisión del propietario:** Las pruebas FDSN simuladas y reproducibles serán obligatorias. Las pruebas reales contra IRIS/EarthScope serán complementarias. La indisponibilidad temporal del proveedor externo no impedirá cerrar la fase si se cumplen todas las pruebas simuladas obligatorias.

**Requisitos de implementación:**
- Las pruebas reales, cuando se ejecuten, deberán registrar proveedor, estación, consulta, fecha, resultado y evidencia obtenida.
- Una prueba simulada nunca podrá presentarse como evidencia de conectividad real.
- La prueba E2E obligatoria usa FDSN simulado con mock/respuestas controladas y fixtures MiniSEED.
- La prueba externa real contra IRIS/EarthScope es complementaria y condicionada a disponibilidad del proveedor; no bloquea el cierre de la fase si no está disponible.

---

## 4. Organización de la Fase 1 (F1.1 a F1.6)

### F1.1 — Entorno, usuarios y administración

**Objetivo:** Habilitar usuarios reales, grupo `Administradores` y verificar acceso HTTP real a `/admin/` siguiendo el protocolo aprobado (D01–D09).

**Dependencias:** Fase 0 cerrada (19/19 migraciones aplicadas, `cuentas.0001_initial` en PostgreSQL).

**Tareas:**

| # | Tarea | Archivos | Verificación | Criterio de aceptación |
|---|-------|----------|--------------|------------------------|
| F1.1-T1 | Instalar `pytest`, `pytest-django`, `pytest-cov`, `ruff` en `.venv` | `requirements/dev.txt` | `pytest --version`, `ruff --version` | Versiones instaladas |
| F1.1-T2 | Crear superusuario temporal `bootstrap_temp` | Consola Django (`createsuperuser`) | `is_superuser=True`, `rol=administrador` | Cuenta creada |
| F1.1-T3 | Acceder a Django Admin con `bootstrap_temp` | Navegador → `/admin/` | Login exitoso | Acceso HTTP real verificado |
| F1.1-T4 | Crear grupo `Administradores` con permisos `add_usuario`, `change_usuario`, `view_usuario` | `/admin/` → Grupos | Grupo con permisos exactos | Sin `delete_usuario`, sin `auth.*` |
| F1.1-T5 | Crear Administrador definitivo: `rol=administrador`, `is_staff=True`, `is_superuser=False`, grupo `Administradores` | `/admin/` → Cuentas → Usuarios | Cuenta con atributos exactos | `is_superuser=False` |
| F1.1-T6 | Cerrar sesión temporal; iniciar con Administrador definitivo | Navegador | Login exitoso | Acceso a `/admin/` |
| F1.1-T7 | Verificar acceso a `/admin/`, Cuentas → Usuarios, gestión de usuarios normales | Navegación manual | Funcionalidad completa | El administrador definitivo gestiona usuarios normales y consulta análisis conforme a su rol; no gestiona, edita ni elimina otros administradores; no modifica roles, permisos, `is_staff` ni `is_superuser` de otros usuarios normales desde el administrador ordinario; no puede desactivarse a sí mismo mediante la administración ordinaria |
| F1.1-T8 | Exportar `LogEntry` de `bootstrap_temp` antes de borrarlo | `manage.py shell` | Historial guardado | Documento actualizado |
| F1.1-T9 | Eliminar `bootstrap_temp` | `manage.py shell` → delete | Usuario no existe | `exists() = False` |
| F1.1-T10 | Verificar que Administrador definitivo sigue funcionando tras borrado | Login + navegación | Sin regresiones | Acceso continuo |
| F1.1-T11 | Verificar rechazo real de `CHECK` con `INSERT` inválido | `manage.py shell` / `psql` | `IntegrityError` en restricciones | Rechazo verificado |
| F1.1-T12 | Añadir tests de integración con BD real (`TransactionTestCase`) para `cuentas` | `apps/cuentas/tests.py` | `pytest -k integracion` pasa | Tests pasan |
| F1.1-T13 | Configurar `ALLOWED_HOSTS`, `CSRF_TRUSTED_ORIGINS`, `SECURE_SSL_REDIRECT=False` para local | `config/settings.py` | `check --deploy` solo warnings esperados | Warnings separados de errores |

**Criterio de cierre F1.1:** Administrador definitivo logueado en `/admin/`, gestiona usuarios normales, grupo `Administradores` verificado, `CHECK` rechazan `INSERT` inválido, 0 regresiones en tests existentes, `bootstrap_temp` eliminado.

---

### F1.2 — Catálogo de estaciones y canales

**Objetivo:** Consulta IRIS/EarthScope → modelo BD → cacheo local con TTL + evaluación automática de clasificación CNN V1 (solo metadatos).

**Separación explícita:**
- **A. Validación de catálogo** (solo metadatos): red, estación, familia de canales, localización, componentes declarados, frecuencia declarada, metadatos disponibles.
- **B. Validación de adquisición** (datos reales): cantidad de muestras, frecuencia efectiva, continuidad, fragmentos, gaps, valores numéricos, orden ZNE, ventana final.

La clasificación del catálogo **no puede garantizar** existencia de ventana de 3000 muestras, continuidad real, ausencia de gaps/NaN/Inf, ni validez definitiva para CNN V1.

**Trabajo independiente de F1.1:** El desarrollo del catálogo FDSN (modelo `Estacion`, servicio `FDSNClient`, comando `sync_catalogo`, reglas de clasificación) puede desarrollarse en paralelo a F1.1, ya que solo depende de la existencia de la base de datos Fase 0, no de usuarios ni permisos de administración.

**Integración que depende de F1.1:** La administración del catálogo a través de la interfaz web (`admin` para `Estacion`, filtros, permisos de visibilidad) requiere que F1.1 haya creado el grupo `Administradores` y el Administrador definitivo con los permisos aprobados.

**Tareas:**

| # | Tarea | Archivos | Verificación | Criterio de aceptación |
|---|-------|----------|--------------|------------------------|
| F1.2-T1 | Instalar `obspy` | `requirements/` o nuevo `requirements/fdsn.txt` | `obspy.__version__` | Versión instalada y verificable |
| F1.2-T2 | Modelo `Estacion` con `clasificacion_cnn_v1` (choices: entrenamiento, experimental_ood, suplementaria, incompatible) + campo `clasificacion_pendiente` (bool) + `equivalente_entrenamiento_v1` (bool derivado) | `apps/catalogo/models.py` | `makemigrations catalogo` | 1 migración generada |
| F1.2-T3 | Modelo `CatalogoFDSN` (endpoint, último_sync, estado) | `apps/catalogo/models.py` | Idem | Migración aplicada |
| F1.2-T4 | Servicio `FDSNClient` (wrapper `obspy.clients.fdsn.Client`) con reintentos, timeout, logging | `apps/catalogo/services/fdsn.py` | Prueba unitaria mock | Servicio funcional |
| F1.2-T5 | Comando `sync_catalogo` | `apps/catalogo/management/commands/sync_catalogo.py` | `python manage.py sync_catalogo --dry-run` | Comando ejecuta sin errores |
| F1.2-T6 | Clasificación CNN V1 al sincronizar: evaluar red, familia, localización, componentes, frecuencia, metadatos | `apps/catalogo/services/clasificacion.py` | Tests con estaciones conocidas | 4 categorías asignadas correctamente |
| F1.2-T7 | Estaciones de entrenamiento (9 explícitas): MARV292, CHIV251, CCCC215, QMBU193, NMDO183, MASC174, CAIB93, CAMR85, SOR69 → `entrenamiento` | Idem | Idem | 9 estaciones clasificadas |
| F1.2-T8 | Estaciones CW-HH-00 con HHZ/HHN/HHE/100Hz no en lista de entrenamiento → categoría `experimental_ood` (candidatas a evaluación experimental OOD, clasificación definitiva pendiente). `experimental_ood` es una categoría de clasificación, no un estado de evaluación; las estaciones asignadas a ella siguen candidatas hasta decisión definitiva del propietario. | Idem | Idem | Categoría asignada correctamente; no se presenta como OOD definitivo |
| F1.2-T9 | GTBY → clasificación pendiente (`clasificacion_pendiente=True`); no asignar ninguna categoría sin autorización | Idem | Idem | Sin categoría definitiva |
| F1.2-T10 | Estaciones con metadatos insuficientes → `clasificacion_pendiente=True` (no `incompatible` automáticamente); evaluar caso por caso | Idem | Idem | Criterio respetado |
| F1.2-T11 | Canales EH/HN: no se clasifican universalmente como `incompatible`; evaluar caso por caso (con `clasificacion_pendiente=True` mientras no haya evidencia) | Idem | Idem | Criterio respetado |
| F1.2-T12 | Cacheo: TTL configurable (p. ej. 7 días), invalidación manual | `apps/catalogo/services/cache.py` | Test de expiración | Cache funciona |
| F1.2-T13 | Admin para `Estacion` (solo lectura para no superusuarios, búsqueda por código/red, filtro `clasificacion_cnn_v1`) | `apps/catalogo/admin.py` | `check --tag admin` 0 | Admin funcional |
| F1.2-T14 | Tests: consulta real a IRIS (opcional, `@pytest.mark.integration`), mock FDSN, evaluación clasificación | `apps/catalogo/tests.py` | Cobertura ≥ 80% en servicios | Cobertura cumplida |

**Reglas de clasificación CNN V1 (no negociables):**
1. `entrenamiento`: solo las 9 estaciones explícitas.
2. `experimental_ood`: estaciones CW-HH-00 con HHZ/HHN/HHE/100Hz no en lista de entrenamiento → **categoría de evaluación experimental OOD**, candidatas a clasificación definitiva pendiente; no presentarlas como OOD definitivo ni como equivalentes a estaciones conocidas.
3. `suplementaria`: categoría disponible, sin estación asignada; GTBY pendiente.
4. `incompatible`: estaciones que no cumplen red CW o localización 00, o que tras evaluación individual justificada no cumplen los requisitos estructurales para el flujo compatible. **Una estación con metadatos insuficientes no se clasifica automáticamente como `incompatible`: queda `clasificacion_pendiente=True` hasta que exista evidencia suficiente.** EH/HN no se clasifican universalmente como incompatibles.
5. `equivalente_entrenamiento_v1` = `True` solo para `entrenamiento`.
6. No usar `metadata (split)` como criterio de clasificación.
7. Separar compatibilidad de metadatos de validación real de la señal adquirida.

**Representación de estaciones pendientes:** El modelo enumera cuatro categorías de clasificación CNN V1. Las estaciones sin evidencia suficiente (metadatos insuficientes, GTBY, EH/HN sin evaluar) no reciben categoría definitiva: se marcan con `clasificacion_pendiente=True` y se resuelven por decisión del propietario o tras evaluación individual documentada. El campo `clasificacion_pendiente` es un **indicador de estado**, no una quinta categoría. Las estaciones en `experimental_ood` ya tienen una categoría asignada (de evaluación experimental) y siguen siendo candidatas hasta decisión definitiva.

**Criterio de cierre F1.2:** `sync_catalogo` pobla estaciones con clasificación correcta; `equivalente_entrenamiento_v1` derivado correctamente; estaciones sin evidencia suficiente quedan `clasificacion_pendiente=True`; estaciones CW-HH-00 no entrenamiento en `experimental_ood` sin presentar como OOD definitivo; cache TTL funciona; admin muestra filtro de clasificación; tests pasan.

---

### F1.3 — Adquisición y validación de MiniSEED

**Objetivo:** Descarga MiniSEED desde FDSN → validación estricta sin fusión/interpolación/resampling/padding → selección determinista de ventana de 3000 muestras según D1 (B1-ACTUAL como estrategia inicial) → almacenamiento de originales con los SHA-256 aprobados por D5 + conversión a NPY crudo float32. La lógica de adquisición reside en `apps.adquisicion.services` (sin importar `apps.analisis` ni `ia`). El cierre debe poder demostrarse con pruebas FDSN simuladas, reproducibles y sin Internet (D6); las pruebas reales son complementarias.

**Garantía transaccional en dos fases:**
- **Fase A:** Crear `IntentoAdquisicion` en transacción independiente y confirmar (estado `creado`).
- **Fase B:** Ejecutar descarga, validación y procesamiento en segunda transacción.
- Si error: revertir operaciones de adquisición; mantener `IntentoAdquisicion`; actualizar en operación independiente con estado de fallo + motivo/fecha/etapa.
- Estados: `creado` → `en_adquisicion` → `en_validacion` → `adquirido` | `rechazado` | `fallido` | `cancelado`.

**Consistencia transacción BD ↔ archivos físicos (estrategia documental):**

Las transacciones PostgreSQL **no revierten automáticamente los archivos del sistema** (un `ROLLBACK` de BD no deshace un renombrado ni escritura en el sistema de archivos). La estrategia documental para mantener la consistencia entre BD y disco es:

**Estados posibles del proceso:**
1. `intentado`: `IntentoAdquisicion` creado en Fase A (estado `creado`).
2. `archivo_publicado`: archivo MiniSEED y/o NPY crudo publicado en ubicación definitiva (`data/registros/`, `data/npys_crudos/`), con hashes verificados, pero aún sin fila de BD que lo confirme como adquirido.
3. `adquirido`: registro BD existe, archivo publicado, hashes coinciden, `IntentoAdquisicion` en estado `adquirido`.
4. `rechazado` / `fallido`: intento registrado en BD con motivo, sin archivo publicado en ubicación definitiva (o archivo temporal eliminado).
5. `huérfano` (sin registro BD): archivo publicado en `data/registros/` sin fila de BD correspondiente (por ejemplo, tras fallo de `commit` de PostgreSQL tras publicación).

**Escenarios de fallo y publicación (deben verificarse de forma independiente):**

- **Escenario A — Fallo antes de publicar el archivo:** ocurre en la fase B antes del renombrado a ubicación definitiva (descarga, validación, procesamiento o verificación de hashes previa a la publicación). **No debe existir un archivo final publicado** en `data/registros/` ni en `data/npys_crudos/`. Los archivos temporales del intento en `data/temporal/` se gestionan según la política documentada (limpieza de temporales del intento fallido). PostgreSQL registra el fallo en `IntentoAdquisicion` (actualizado en operación independiente con estado `rechazado` o `fallido` y motivo/fecha/etapa).
- **Escenario B — Publicación exitosa y fallo posterior del `commit` de PostgreSQL:** el archivo se publica en su ubicación definitiva y después falla el `commit` de la transacción B. **PostgreSQL no revierte automáticamente el sistema de archivos**: el archivo final puede existir sin una referencia válida en la base de datos. El archivo se registra o permite detectar como huérfano/sin registro confirmado mediante `verificar_archivos`. El MiniSEED original se conserva; la recuperación es no destructiva (no se borran automáticamente archivos huérfanos) y cualquier acción administrativa de recuperación o limpieza debe respetar las autorizaciones documentadas en esta sección.

**Qué ocurre antes y después de publicar el archivo:**
- **Antes de publicar:** el archivo se escribe en `data/temporal/` con nombre temporal único trazable al intento; se calculan y verifican los hashes aprobados por D5 que correspondan (`sha256_miniseed`, `sha256_npy_array` y `sha256_npy_file`).
- **Después de publicar:** el archivo se renombra/mueve a su ubicación definitiva. Este renombrado es atómico en Windows/NTFS cuando ocurre dentro del mismo volumen, pero **no es revertido por un `ROLLBACK` de PostgreSQL**. Si la transacción de BD falla tras la publicación, el archivo permanece en disco pero no hay fila de BD que lo confirme (Escenario B).

**Qué se registra en PostgreSQL:**
- `IntentoAdquisicion` (Fase A, estado `creado`; luego actualizado a `adquirido`/`rechazado`/`fallido` en operación independiente).
- `SenalOriginal` (con `sha256_miniseed`) y `SenalProcesada` (con `sha256_npy_array` del array crudo y `sha256_npy_file` del archivo `.npy` completo, ambos calculados sobre los archivos almacenados en su `archivo_npy`) con rutas de archivo; en F1.4, `TENSOR_ENTRADA_CNN` registra su propio `sha256_npy_array` del tensor final y `sha256_npy_file` del archivo `.npy` completo del tensor final, ambos calculados sobre los archivos almacenados en su `archivo_npy`. Un registro solo se marca `adquirido` si el archivo publicado existe y los hashes aprobados que le corresponden coinciden.

**Cómo se detectan archivos sin referencia:**
- El comando `verificar_archivos` recalcula los hashes de los archivos publicados en `data/registros/` y `data/npys_crudos/` y los compara con las filas de `SenalOriginal` y `SenalProcesada`.
- Cualquier archivo publicado sin fila BD correspondiente se reporta como «archivo publicado sin registro confirmado» (huérfano respecto a BD), sin eliminarlo ni modificarlo.
- Cualquier fila BD que referencie un archivo ausente se reporta como inconsistencia.

**Qué puede hacer una futura operación de recuperación:**
- Volver a vincular un archivo publicado sin registro BD a un `IntentoAdquisicion` existente, tras verificación manual de hashes y trazabilidad, **solo con autorización administrativa explícita**.
- Registrar la inconsistencia en un log de operación para revisión del administrador.
- Nunca eliminar automáticamente un archivo de `data/registros/` (conservación permanente de MiniSEED originales).

**Qué acciones requieren autorización o intervención administrativa:**
- Cualquier borrado o modificación de archivos ya publicados en `data/registros/`.
- Cualquier vinculación manual de archivo huérfano a registro BD.
- Cualquier cambio de estado de `IntentoAdquisicion` que no siga el flujo normal de validación.

**Distinción:**
- **Propuesta arquitectónica:** escritura temporal + publicación atómica + comando de verificación no destructivo.
- **Decisión pendiente de aprobación:** si se implementa un mecanismo de recuperación automática que vincule archivos huérfanos a intentos (requiere decisión del propietario).
- **Implementación futura:** ningún modelo o campo nuevo se declara como aprobado en este plan; cualquier campo adicional para registro de operación requiere migración y autorización.

**Tareas:**

| # | Tarea | Archivos | Verificación | Criterio de aceptación |
|---|-------|----------|--------------|------------------------|
| F1.3-T1 | Modelo `IntentoAdquisicion` (usuario FK, fecha_hora, red, estacion_codigo, canales, t_inicio, duracion, endpoint_fdsn, estado, motivo_rechazo, hash_original opcional, info_modelo opcional) | `apps/adquisicion/models.py` | `makemigrations adquisicion` | Migración aplicada |
| F1.3-T2 | Modelo `SenalOriginal` (archivo_miniseed, `sha256_miniseed` — SHA-256 de los bytes del `.mseed` original —, estacion FK, intento FK, t_inicio, t_fin, duracion, fs, canales, estado_validacion, error_detalle, ventana_inicio, ventana_fin, muestras_ventana) | `apps/adquisicion/models.py` | Idem | Migración aplicada |
| F1.3-T3 | Modelo `SenalProcesada` (archivo_npy, `sha256_npy_array` obligatorio —aprobado vía D5, calculado como `SHA256(arr.tobytes())` del array crudo almacenado en `archivo_npy`— y `sha256_npy_file` obligatorio —aprobado vía D5, calculado como `SHA256(bytes del archivo .npy completo, incluyendo cabecera)` del archivo almacenado en `archivo_npy`—, senal_original_id FK NO única, canales_orden, n_muestras) | `apps/adquisicion/models.py` | Idem | FK no única verificada; `sha256_npy_array` y `sha256_npy_file` obligatorios y correctamente calculados |
| F1.3-T4 | Servicio `MiniSEEDReader` (usa `obspy.read`; valida: 3 componentes HHZ/HHN/HHE, un solo fragmento por componente, continuidad sin gaps, 100 Hz exacta, ≥3000 muestras contiguas, sin NaN/Inf, no constante —canal constante: todos sus valores exactamente iguales, rango `máximo - mínimo` exactamente igual a cero—) | `apps/adquisicion/services/miniseed.py` | Tests con fixtures válidos/inválidos | Validación estructural correcta |
| F1.3-T5 | Selección determinista de ventana según D1 (B1-ACTUAL como estrategia inicial): si > 3000 → ventana contigua de 3000; si < 3000 → rechazar | `apps/adquisicion/services/miniseed.py` | Tests de selección de ventana | Regla D1 implementada tras aprobación |
| F1.3-T6 | Rechazo explícito de: múltiples fragmentos, huecos, fs ≠ 100 Hz, < 3000 muestras, canales faltantes, NaN/Inf, canal constante (todos sus valores exactamente iguales; rango `máximo - mínimo` exactamente igual a cero). Sin `merge(method=1, fill_value='interpolate')` | `apps/adquisicion/services/miniseed.py` | Tests de rechazo para cada caso | Cada tipo de señal inválida rechazado |
| F1.3-T7 | Servicio `ProcesadorSenal` (solo guarda NPY crudo float32 ZNE, 3000×3, con metadatos de ventana en BD; no resta media ni estandariza) | `apps/adquisicion/services/procesador.py` | Vector de prueba conocido → NPY crudo correcto | Sin normalización en esta capa |
| F1.3-T8 | Política de almacenamiento con escritura temporal y publicación atómica: `data/temporal/` → verificación de los hashes aprobados por D5 (`sha256_miniseed`, `sha256_npy_array` y `sha256_npy_file` según corresponda) → `data/registros/` (`.mseed`, permanente) y `data/npys_crudos/` (`.npy` crudos). Documentar explícitamente que PostgreSQL no revierte la publicación de archivos. Cubrir por separado: **Escenario A** (fallo antes de publicar: no existe archivo final publicado, temporales gestionados según política, fallo registrado en PostgreSQL) y **Escenario B** (publicación exitosa + fallo posterior de `commit`: el archivo final puede existir sin referencia BD válida, se detecta como huérfano, se conserva el MiniSEED original, recuperación no destructiva y sin borrado automático) | `apps/adquisicion/services/almacen.py` | Archivos publicados con nombres trazables; test independiente de Escenario A (sin archivo final ni temporales) y de Escenario B (archivo huérfano detectado por `verificar_archivos`, no borrado) | Publicación atómica verificada; escenarios A y B cubiertos de forma independiente; consistencia BD↔archivos documentada |
| F1.3-T9 | Servicio de adquisición `ServicioAdquisicion` en `apps/adquisicion/services/adquisicion.py` (ejecuta FDSN, descarga MiniSEED, valida estructura, extrae ventana, genera y almacena arrays, calcula los hashes aprobados D5 (`sha256_miniseed`, `sha256_npy_array` y `sha256_npy_file`), persiste/publica archivos y registra resultados y fallos de adquisición; **no importa `apps.analisis` ni `ia`**) y comando `descargar_procesar` (params: red, estacion, canales, t_inicio, duracion; crea `IntentoAdquisicion` en transacción A; fase B en transacción B; rollback de B no elimina intento; limpieza de temporales del intento en fallo del Escenario A; en Escenario B, si falla `commit` tras publicar, el archivo queda publicado y se reporta como sin registro confirmado) que invoca **directamente** a `ServicioAdquisicion` para uso manual/mantenimiento. No invoca `OrquestadorAdquisicion` ni `apps.analisis` | `apps/adquisicion/services/adquisicion.py`, `apps/adquisicion/management/commands/descargar_procesar.py` | Descarga simulada + valida + guarda; rollback no elimina intento; Escenario A y Escenario B verificados por separado; verificación de que `apps.adquisicion` no importa `apps.analisis` ni `ia` | Transaccionalidad verificada; comando delega en el servicio de adquisición sin dependencia circular; consistencia BD↔archivos respetada |
| F1.3-T10 | Comando `verificar_archivos` para recuperación/verificación: recalcula los hashes aprobados D5 de archivos publicados (`sha256_miniseed`, `sha256_npy_array` y `sha256_npy_file` según corresponda) y los compara con BD; reporta discrepancias sin modificar nada ni borrar archivos de `data/registros/`; detecta archivos publicados sin registro confirmado (huérfanos) sin eliminarlos | `apps/adquisicion/management/commands/verificar_archivos.py` | Ejecución sobre datos de prueba con un archivo alterado detecta la discrepancia; archivo publicado sin fila BD se reporta como huérfano sin borrar | Verificación de integridad funcional y no destructiva |
| F1.3-T11 | **Pruebas FDSN simuladas obligatorias, reproducibles y sin Internet** (mock/respuestas controladas y fixtures MiniSEED representativos): adquisición, validación, extracción de ventana, almacenamiento, hashes aprobados D5 (`sha256_miniseed`, `sha256_npy_array` y `sha256_npy_file`) y manejo de errores; MiniSEED válidos e inválidos (múltiples fragmentos, gap, < 3000, fs distinta, NaN, canal constante); **Escenario A** (fallo antes de publicar no deja archivo final ni huérfanos en `data/temporal/`); **Escenario B** (archivo publicado con fallo posterior de `commit` de PostgreSQL se detecta como sin registro confirmado y no se elimina). Ninguna prueba simulada se presenta como prueba externa real | `apps/adquisicion/tests.py` | Cobertura ≥ 80%; fixtures en `tests/fixtures/miniseed/`; suite completa pasa sin acceso a Internet | Fixtures reproducibles; pruebas simuladas obligatorias y ambos escenarios verificados de forma independiente |
| F1.3-T12 | Prueba de integración externa real contra IRIS/EarthScope (`@pytest.mark.integration`): **complementaria** y condicionada a disponibilidad del proveedor; registra proveedor, estación, consulta, fecha, resultado y evidencia; si el proveedor no está disponible se omite/documenta y no bloquea el cierre de F1.3 | `apps/adquisicion/tests.py` o `tests/test_integracion_externa.py` | Pasa cuando el proveedor está disponible; se omite/documenta si no | Verificación complementaria no bloqueante (D6) |

**Reglas de validación y selección de ventana (no negociables):**
1. Exactamente 3 componentes: HHZ, HHN, HHE (orden ZNE).
2. Red CW, familia HH, localización `00`.
3. Frecuencia 100 Hz exacta.
4. Ventana seleccionada: exactamente 3000 muestras = 30 s exactos, contiguas.
5. Un solo fragmento por componente.
6. Sin gaps, discontinuidades ni huecos.
7. QC: no NaN, no Inf, no canal constante. Un canal es constante cuando todos sus valores son exactamente iguales entre sí (rango `máximo - mínimo` exactamente igual a cero).
8. `sha256_miniseed` del `.mseed` original en `SenalOriginal`; `sha256_npy_array = SHA256(arr.tobytes())` del `.npy` crudo en `SenalProcesada` y `sha256_npy_file = SHA256(bytes del archivo .npy completo, incluyendo cabecera)` del archivo `.npy` almacenado en `archivo_npy` en `SenalProcesada` (todos aprobados por D5 y obligatorios en su modelo correspondiente); en F1.4, `TENSOR_ENTRADA_CNN` registra su `sha256_npy_array` del tensor final y su `sha256_npy_file` del archivo `.npy` completo del tensor final, ambos calculados sobre los archivos almacenados en su `archivo_npy`.
9. No fusión, no interpolación, no resampling, no padding.
10. No restar media ni estandarizar (responsabilidad de `ia.procesamiento`).
11. Diferenciar `duracion_descargada` de `ventana_seleccionada`.

**Regla de selección de ventana:** Según D1 aprobada (B1-ACTUAL como estrategia inicial; B1-ENERGÍA como alternativa experimental; B1-VENTANA no adoptada).

**Pruebas de F1.3 (D6 aprobada):**
- **Obligatorias:** pruebas FDSN simuladas, reproducibles y sin Internet, con respuestas controladas y fixtures MiniSEED representativos. Deben verificar adquisición, validación, extracción de ventana, almacenamiento, hashes aprobados y manejo de errores, así como los Escenarios A y B de publicación/commit de forma independiente.
- **Complementarias:** pruebas reales contra IRIS/EarthScope, condicionadas a disponibilidad del proveedor. Si el proveedor no está disponible, esto no impide cerrar F1.3 siempre que las pruebas simuladas obligatorias pasen.
- Una prueba simulada nunca se presenta como prueba externa real.

**Criterio de cierre F1.3:** Pruebas FDSN simuladas obligatorias reproducibles sin Internet pasan: el flujo simulado adquiere, valida estrictamente, selecciona ventana determinista de 3000 muestras (regla D1 aprobada), guarda `.mseed` + `.npy` crudo con los SHA-256 aprobados por D5 (`sha256_miniseed`, `sha256_npy_array` y `sha256_npy_file`) mediante publicación atómica y gestiona errores; BD poblada con estado de validación, detalle de rechazo y metadatos de ventana; `IntentoAdquisicion` registrado para cada intento; **Escenario A** verificado (fallo antes de publicar: sin archivo final publicado, temporales gestionados según política, fallo registrado en PostgreSQL); **Escenario B** verificado (publicación exitosa + fallo de `commit`: archivo huérfano detectado, MiniSEED conservado, recuperación no destructiva, sin borrado automático); `verificar_archivos` detecta discrepancias sin borrar originales; tests pasan sin Internet. La prueba real contra IRIS/EarthScope es complementaria y condicionada a disponibilidad del proveedor; su ausencia no bloquea el cierre si las pruebas simuladas obligatorias pasan.

---

### F1.4 — Integración de CNN V1

**Objetivo:** Carga perezosa del modelo + preprocesamiento exacto y único en `ia.procesamiento` + inferencia con umbral congelado `0.2927532196044922` + persistencia de resultados y tensor exacto de entrada en NPY independiente.

**Condición especial P03:** antes de implementar esta subfase, deben estar aprobadas las decisiones D1–D3 de P03 (ya aprobadas por el propietario; se incorporan como requisitos de entrada a F1.4).

**Dependencia con F1.5 (sin circularidad):** El modelo `Analisis` (con `senal_procesada_id` FK no única) y el modelo `TENSOR_ENTRADA_CNN` (con `analisis_id` FK única) se declaran en `apps.analisis/models.py` dentro de F1.4, pero sin vistas ni templates. F1.5 añade únicamente las vistas, URLs, templates, historial y protección. Así no hay dependencia circular: `ia.inferencia` (sin Django) genera el tensor y devuelve metadata; `apps.analisis` (Django) persiste `Analisis` y `TENSOR_ENTRADA_CNN`. **F1.4 no depende de que F1.5 cree previamente el modelo `Analisis`.**

**Tareas:**

| # | Tarea | Archivos | Verificación | Criterio de aceptación |
|---|-------|----------|--------------|------------------------|
| F1.4-T1 | `ia/gestor_modelos/gestor.py`: `ModeloCNNV1` (singleton thread-safe, carga perezosa, verifica SHA-256 contra `inventario_sha256.json`, expone `predecir(tensor)`) | `ia/gestor_modelos/gestor.py` | `pytest ia/gestor_modelos/test_gestor.py` | Gestor funcional |
| F1.4-T2 | `ia/modelos/cnn_v1.py`: adaptador `CNNV1Adapter` (wrapper Keras, expone `input_shape`, `output_shape`, `version`, `threshold`) | `ia/modelos/cnn_v1.py` | Test de contrato | Adaptador funcional |
| F1.4-T3 | `ia/procesamiento/preprocesamiento.py`: único responsable de normalización CNN (`validar_entrada`, `verificar_orden_zne`, `restar_media_temporal`, `estandarizar`, `pipeline_completo`) | `ia/procesamiento/preprocesamiento.py` | Tests con vectores conocidos; salida idéntica a dataset | No duplicar en `apps.adquisicion` |
| F1.4-T4 | `ia/inferencia/pipeline.py`: `InferenciaPipeline.ejecutar(ruta_npy_crudo)` → `ResultadoInferencia` (carga modelo → `pipeline_completo` → predict → umbral `0.2927532196044922` → dataclass con tensor exacto en NPY independiente) | `ia/inferencia/pipeline.py` | Test E2E con `.npy` del dataset | Pipeline funcional |
| F1.4-T5 | Verificación SHA-256 del modelo al cargar (fallar explícito si no coincide) | `ia/gestor_modelos/gestor.py` | Test con hash alterado | Fallo explícito |
| F1.4-T6 | Fijar Keras y NumPy en `requirements/tensorflow.txt` | `requirements/tensorflow.txt` | `pip check` | Versiones fijadas |
| F1.4-T7 | Paridad numérica del tensor: prueba con ≥ 1 señal real del dataset → tensor de entrada idéntico entre entrenamiento e inferencia (tolerancia < 1e-5) | `ia/*/test_*.py` | 6/6 hashes verificados; paridad confirmada | Paridad < 1e-5 |
| F1.4-T8 | Modelos `Analisis` y `TENSOR_ENTRADA_CNN` en `apps.analisis/models.py`: `Analisis` (usuario FK, senal_procesada FK NO única, resultado_json, fecha, modelo_version, umbral_usado `0.2927532196044922`, score, clase, parametros_consulta_fdsn); `TENSOR_ENTRADA_CNN` (archivo_npy, `sha256_npy_array` obligatorio —aprobado vía D5, calculado como `SHA256(arr.tobytes())` del tensor final almacenado en `archivo_npy`— y `sha256_npy_file` obligatorio —aprobado vía D5, calculado como `SHA256(bytes del archivo .npy completo, incluyendo cabecera)` del archivo almacenado en `archivo_npy`—, forma, dtype, canales_orden, modelo_version, umbral_usado `0.2927532196044922`, analisis_id FK ÚNICA) | `apps/analisis/models.py` | `makemigrations analisis` | Migración aplicada; FKs correctas y sin circularidad; `sha256_npy_array` y `sha256_npy_file` obligatorios y correctamente calculados |

**Límites de responsabilidad (sin doble normalización):**
- `apps.adquisicion.services.procesador`: solo guarda NPY crudo (float32, ZNE, 3000×3) con metadatos de ventana. **No resta media, no estandariza.**
- `ia.procesamiento.preprocesamiento`: único módulo que resta media temporal por canal y estandariza con estadísticas congeladas.
- `ia.inferencia.pipeline`: orquesta carga → `pipeline_completo` → predict → umbral → guarda tensor exacto en NPY independiente.

**Tres representaciones diferenciadas:**
1. `.mseed` original (counts, sin modificar, SHA-256 verificado).
2. `.npy` crudo de adquisición: ventana 3000 muestras, ZNE, float32, sin restar media, sin estandarizar.
3. Tensor final de entrada a CNN: float32 `(3000, 3)` estandarizado, consumido por `predict`, conservado en NPY independiente con los SHA-256 aprobados por D5: `sha256_npy_array` del array y `sha256_npy_file` del archivo `.npy` completo.

**Criterio de cierre F1.4:** Pipeline ejecuta correctamente sobre `.npy` crudo del dataset; umbral congelado `0.2927532196044922` aplicado; SHA-256 verificado en carga; carga perezosa thread-safe; paridad numérica del tensor verificada con tolerancia < 1e-5; tensor exacto conservado en NPY independiente con `sha256_npy_array` y `sha256_npy_file` (ambos aprobados por D5); sin doble normalización; 0 regresiones en tests de `cuentas`.

---

### F1.5 — Interfaz web e historial

**Objetivo:** UI para consultar catálogo con clasificación CNN V1, seleccionar criterios de adquisición FDSN (HHZ, HHN, HHE), lanzar descarga/procesamiento, ver resultados e historial. Sin subida manual de archivos.

**Arquitectura de módulos (mantenida):**
- `apps.analisis`: aplicación Django responsable de persistencia y presentación de análisis e intentos (modelos ya declarados en F1.4; vistas, URLs, templates en F1.5).
- `ia/inferencia`: paquete Python de lógica de inferencia (sin dependencias de Django).
- No crear `apps.inferencia`: duplicaría responsabilidades.

**Separación entre vista, servicio y comando (arquitectura sin dependencia circular):**
La vista Django **no** ejecuta directamente un comando de `manage.py` para realizar el flujo principal. La arquitectura se separa en tres capas con dependencias unidireccionales:

- **Capa 1 — Servicio de adquisición (`apps.adquisicion.services`):** ejecuta adquisición FDSN, descarga MiniSEED, validación estructural, extracción de ventana, generación/almacenamiento de arrays, cálculo de hashes aprobados y persistencia/publicación de archivos, y registra resultados y fallos propios de la adquisición. **No importa `apps.analisis` ni `ia`.**
- **Capa 2 — Orquestador de aplicación (`apps.analisis.services`):** coordina consulta del catálogo, validación de criterios de selección, invocación del servicio de adquisición, invocación del pipeline de inferencia CNN V1, persistencia de `Analisis` y `TENSOR_ENTRADA_CNN`, y entrega del resultado a la interfaz. Puede importar los servicios inferiores; estos no deben importar el orquestador.
- **Capa 3 — Interfaces de ejecución:** la vista Django invoca `OrquestadorAdquisicion`; el comando de adquisición en `apps.adquisicion` invoca directamente al servicio de adquisición para uso manual o mantenimiento. Si se necesita un comando de flujo completo, se propone ubicarlo en `apps.analisis/management/commands/` (por ejemplo `descargar_procesar.py`) e invocar `OrquestadorAdquisicion`, sin invertir dependencias ni crear importaciones circulares.

Restricciones: no duplicar lógica; no permitir importaciones circulares; `apps.adquisicion` no importa `apps.analisis` ni `ia`; `ia` no importa Django; el orquestador es el único componente que coordina adquisición + inferencia + persistencia de análisis. La lógica de negocio **no depende** de la interfaz web ni de la consola.

**Flujo completo documentado:**
Adquisición (servicio de adquisición: FDSN, validación, almacenamiento MiniSEED, extracción de ventana, NPY crudo, hashes) → preprocesamiento (`ia.procesamiento`) → CNN (`ia.inferencia`) → persistencia (`OrquestadorAdquisicion` en `apps.analisis`: `Analisis` + `TENSOR_ENTRADA_CNN`) → consulta y visualización.

**Tareas:**

| # | Tarea | Archivos | Verificación | Criterio de aceptación |
|---|-------|----------|--------------|------------------------|
| F1.5-T1 | Servicio de aplicación `OrquestadorAdquisicion` en `apps.analisis.services` que coordina: consulta/validación del catálogo (`apps.catalogo`) y criterios de selección → invocación del **servicio de adquisición** `ServicioAdquisicion` (`apps.adquisicion.services`, no del comando) → `InferenciaPipeline` (`ia.inferencia`) → persistencia `Analisis` + `TENSOR_ENTRADA_CNN` → entrega del resultado a la interfaz. La vista invoca este orquestador; el servicio de adquisición no importa `apps.analisis` ni `ia` | `apps/analisis/services/orquestador.py` | Test unitario con mocks de capa inferior; verificación de ausencia de importaciones circulares (`apps.adquisicion` no importa `apps.analisis` ni `ia`) | Servicio reutilizable sin duplicar lógica ni dependencia circular |
| F1.5-T2 | Vistas, URLs y templates para `Analisis` y `IntentoAdquisicion` (modelos declarados en F1.4) | `apps/analisis/views.py`, `apps/analisis/urls.py`, `templates/analisis/` | `resolve('/analisis/consultar/')` | Vistas funcionales |
| F1.5-T3 | Vista `ConsultaAdquisicionView` (GET formulario con criterios FDSN; POST invoca `OrquestadorAdquisicion` síncrono con timeout; el orquestador persiste `Analisis` y `TENSOR_ENTRADA_CNN`, y la vista redirige a detalle) | `apps/analisis/views.py` | Test con cliente Django | Vista funcional; no llama a `manage.py` directamente |
| F1.5-T4 | Vista `AnalisisDetalleView` (muestra clase, score, umbral `0.2927532196044922`, metadata, parámetros FDSN, enlace a `.mseed` original, tensor entrada CNN, clasificación estación) | `apps/analisis/views.py` | Template renderiza | Detalle completo |
| F1.5-T5 | Vista `AnalisisListView` (paginado, filtro por usuario/fecha/clase/estación/clasificación) | `apps/analisis/views.py` | Admin ve todo; usuario normal ve solo suyo | Filtros funcionales |
| F1.5-T6 | Vista `IntentoAdquisicionListView` (historial de intentos con estado, motivo, timestamps) | `apps/analisis/views.py` | Admin ve todo; usuario normal ve solo suyo | Historial completo |
| F1.5-T7 | Templates HTML/CSS/JS propios, locales, sin CDN | `templates/analisis/` | Templates responden 200 | Templates funcionales |
| F1.5-T8 | `config/urls.py`: incluir `path('analisis/', include('apps.analisis.urls'))` | `config/urls.py`, `apps/analisis/urls.py` | `resolve('/analisis/consultar/')` | URLs resueltas |
| F1.5-T9 | Protección: solo usuarios autenticados (`LoginRequiredMixin`); admin ve todo; usuario normal ve solo suyo | `views.py` | Test de permisos | Criterio funcional: usuario normal no puede acceder ni gestionar el administrador; código HTTP concreto verificado con pruebas de la implementación real |
| F1.5-T10 | Seguridad de archivos: MiniSEED, NPY crudos y tensores de entrada solo descargables/consultables mediante autorización del servidor | `apps/analisis/views.py`, `apps/adquisicion/services/almacen.py` | Test de acceso denegado sin autenticación; usuario normal no ve archivos de otros | Autorización del servidor verificada |
| F1.5-T11 | **Propuesta de ubicación para comando de flujo completo (si se necesita para ejecución manual o mantenimiento):** comando `descargar_procesar` en `apps/analisis/management/commands/descargar_procesar.py` que invoca el **mismo** `OrquestadorAdquisicion` que usa la vista; no duplica lógica. Justificación: mantiene la dirección de dependencias vista/comando → orquestador → servicio de adquisición, sin que `apps.adquisicion` importe `apps.analisis`. El comando `descargar_procesar` de `apps.adquisicion` queda reservado para adquisición directa (F1.3-T9) | `apps/analisis/management/commands/descargar_procesar.py` | El comando de flujo completo y la vista producen el mismo resultado con los mismos parámetros; `apps.adquisicion` no importa `apps.analisis` | No duplicación de lógica; sin dependencia circular |
| F1.5-T12 | Tests: consulta FDSN válida → lanza adquisición → guarda `Analisis` → muestra detalle; criterios inválidos → error amigable; intentos fallidos listados | `apps/analisis/tests.py` | Cobertura ≥ 70% | Tests pasan |

**Ejecución síncrona inicial:** Evaluar primero ejecución síncrona con límites de tiempo y manejo de errores. Documentar si se requiere solución asíncrona posterior.

**Criterio de cierre F1.5:** Usuario autenticado consulta catálogo, selecciona criterios FDSN, lanza adquisición, ve resultado (clase, score, umbral `0.2927532196044922`, metadata, tensor entrada, clasificación estación) → historial lista sus análisis e intentos; admin gestiona usuarios normales y consulta análisis conforme a su rol; no subida manual; templates 200; tests pasan; archivos protegidos por autorización del servidor; la vista invoca `OrquestadorAdquisicion` y este invoca el servicio de adquisición; si existe comando de flujo completo, invoca el mismo orquestador sin duplicar lógica ni crear dependencia circular.

---

### F1.6 — Registro público y pruebas E2E

**Objetivo:** Completar el ciclo de usuario y validar flujos reales.

**Definición precisa de la prueba E2E obligatoria:**
La prueba E2E obligatoria es una **prueba funcional completa del flujo de aplicación** implementada con el cliente de pruebas de Django (`LiveServerTestCase` o `Client`) o herramientas de integración equivalentes. Debe cubrir: registro → login → consulta catálogo → adquisición con FDSN simulado (mock/respuestas controladas y fixtures MiniSEED) → resultado → historial. **No es una prueba de navegador automatizado** (no se presenta una prueba del cliente Django como si fuera una prueba de Playwright/Selenium).

Una prueba de navegador real (por ejemplo, Playwright) es opcional y solo si se considera necesaria y viable; no es requisito de cierre. Una prueba externa real contra IRIS/EarthScope es una **verificación complementaria**, condicionada a disponibilidad del proveedor, no un requisito de cierre.

**Tareas:**

| # | Tarea | Archivos | Verificación | Criterio de aceptación |
|---|-------|----------|--------------|------------------------|
| F1.6-T1 | Vista `RegistroUsuarioView` (formulario username, email, password1, password2; crea `rol=usuario`, `is_staff=False`) | `apps/cuentas/views.py` + `apps/cuentas/forms.py` | `GET /cuentas/registro/`, `POST` crea usuario | Registro funcional |
| F1.6-T2 | Template `registration/registro.html` | `templates/registration/registro.html` | Renderiza sin errores | Template funcional |
| F1.6-T3 | URLs `cuentas/` (login, logout, registro, password change) | `apps/cuentas/urls.py`, `config/urls.py` | `resolve('/cuentas/registro/')` | URLs resueltas |
| F1.6-T4 | Prueba E2E obligatoria y reproducible sin Internet: registro → login → consulta catálogo → adquisición con FDSN simulado (mock/respuestas controladas y fixtures MiniSEED) → resultado → historial, usando `LiveServerTestCase` o cliente de pruebas Django. Debe poder repetirse en Windows sin depender de Internet ni del proveedor | `tests/test_e2e.py` | Flujo completo pasa sin red | E2E reproducible obligatoria |
| F1.6-T5 | Prueba de integración externa real contra IRIS/EarthScope (`@pytest.mark.integration`), condicionada a disponibilidad del proveedor; no bloquea el cierre si el proveedor no responde | `tests/test_integracion_externa.py` (o equivalente) | Pasa cuando IRIS disponible; se omite/documenta si no | Verificación complementaria |
| F1.6-T6 | Verificar que usuario normal no accede ni gestiona el administrador | Tests | Criterio funcional: acceso denegado; el código HTTP concreto se verifica con pruebas de la implementación real, sin asumirlo anticipadamente | Permisos correctos |
| F1.6-T7 | Documentar flujos en `README.md`, `INFORME_IMPLEMENTACION.md` e informe general del propietario | `README.md`, `documentacion/INFORME_IMPLEMENTACION.md` | Secciones actualizadas | Documentación al día |

**Criterio de cierre F1.6:** Usuario se registra, loguea, consulta catálogo, lanza adquisición, ve resultado e historial; admin gestiona usuarios; 0 regresiones; prueba E2E reproducible sin Internet pasa; documentación al día. La prueba externa real queda como verificación complementaria condicionada a disponibilidad. Playwright no es dependencia obligatoria.

---

## 5. Recorrido funcional y orquestación

El recorrido completo desde la consulta hasta la clasificación se coordina mediante el **servicio de aplicación `OrquestadorAdquisicion`** en `apps.analisis.services`, que no importa TensorFlow y actúa como punto único de coordinación. La adquisición se ejecuta en el **servicio de adquisición** de `apps.adquisicion.services`, que no importa `apps.analisis` ni `ia`:

```
Usuario → interfaz (apps.analisis.views)
  → OrquestadorAdquisicion (apps.analisis.services)
    → 1. catálogo y criterios (apps.catalogo) — validar estación y clasificación (metadatos)
    → 2. ServicioAdquisicion (apps.adquisicion.services, NO el comando):
         transacción A: crear IntentoAdquisicion
         transacción B: FDSN/descarga MiniSEED, validación estricta, ventana 3000,
                        NPY crudo, hashes aprobados D5, publicación atómica
    → 3. InferenciaPipeline (ia.inferencia) — carga perezosa modelo, preprocesamiento en ia.procesamiento, predict, umbral 0.2927532196044922, tensor NPY independiente
    → 4. Persistencia (apps.analisis) — crear Analisis + TENSOR_ENTRADA_CNN (FK analisis_id única)
    → 5. Respuesta a interfaz: clase, score, umbral, metadata, tensor, clasificación estación
```

**Interfaces de ejecución:** la vista Django invoca `OrquestadorAdquisicion`. El comando `descargar_procesar` de `apps.adquisicion` invoca directamente `ServicioAdquisicion` (uso manual/mantenimiento de adquisición). Si se necesita un comando de flujo completo, se propone en `apps.analisis/management/commands/` (por ejemplo `descargar_procesar.py`) invocando el mismo `OrquestadorAdquisicion`, justificado para mantener dependencias unidireccionales sin que `apps.adquisicion` importe `apps.analisis`.

**Responsabilidades por capa:**
- `apps.catalogo`: estaciones, canales, clasificación CNN V1 (solo metadatos).
- `apps.adquisicion` (Capa 1 — servicio de adquisición): cliente FDSN, descarga MiniSEED, lectura con ObsPy, validación estructural, extracción de ventana, validador de compatibilidad, generación y almacenamiento de arrays, cálculo de hashes aprobados D5, persistencia y publicación de archivos, registro de resultados y fallos de adquisición (escritura temporal + publicación atómica). **No importa `apps.analisis` ni `ia`.**
- `ia/` (independiente de Django): gestor de modelos, adaptador CNN V1, preprocesamiento único, pipeline de inferencia, tensor NPY independiente. **No importa Django.**
- `apps.analisis` (Capa 2 — orquestador y presentación): `OrquestadorAdquisicion` coordina catálogo + servicio de adquisición + inferencia + persistencia de `Analisis` y `TENSOR_ENTRADA_CNN`; además contiene vistas, URLs, templates, historial. **Es el único punto que coordina adquisición + IA + persistencia.** Puede importar los servicios inferiores; estos no lo importan a él.
- `ia.inferencia` no llama directamente a FDSN ni renderiza HTML. `apps.adquisicion` no importa `ia`. `ia` no importa Django. No existen importaciones circulares entre `apps.adquisicion` y `apps.analisis`.

---

## 6. SHA-256 y trazabilidad (D5 actualizada v1.4.0)

### Definición de los tres hashes aprobados (obligatorios, aprobados vía D5)

| Hash | Definición | Qué cubre | Uso |
|------|------------|-----------|-----|
| `sha256_miniseed` | `SHA256(bytes del archivo .mseed original)` | Archivo MiniSEED original | Integridad del archivo original |
| `sha256_npy_array` | `SHA256(arr.tobytes())` (C-order, float32, sin cabecera `.npy`) | Contenido numérico del array | Trazabilidad experimental verificada en P03 (1555/1555 coinciden); comparación con el dataset |
| `sha256_npy_file` | `SHA256(bytes del archivo .npy completo, incluyendo cabecera)` | Archivo físico `.npy` almacenado en disco | Integridad del archivo `.npy` completo; recuperación íntegra del archivo |

`sha256_miniseed` es obligatorio en `SenalOriginal` (F1.3-T2), calculado sobre los bytes del archivo MiniSEED original. `sha256_npy_array` es obligatorio en `SenalProcesada` (F1.3-T3), calculado sobre el array crudo almacenado en su `archivo_npy`, y en `TENSOR_ENTRADA_CNN` (F1.4-T8), calculado sobre el tensor final almacenado en su `archivo_npy`. `sha256_npy_file` es obligatorio en `SenalProcesada` (F1.3-T3) y en `TENSOR_ENTRADA_CNN` (F1.4-T8), calculado sobre todos los bytes del archivo `.npy` completo, incluida la cabecera, almacenado en su respectivo `archivo_npy`. **D5 está aprobada y actualizada** con este alcance exacto: SHA-256 del MiniSEED original, SHA-256 de `arr.tobytes()` y SHA-256 del archivo `.npy` completo. La integridad del contenido numérico del array (`sha256_npy_array`) no debe confundirse con la integridad del archivo físico `.npy` (`sha256_npy_file`).

### Incorporación aprobada de `sha256_npy_file` a D5

El propietario aprobó expresamente incorporar `sha256_npy_file` a la política D5 de integridad. `sha256_npy_file` ya no es una propuesta pendiente ni opcional: es obligatorio en `SenalProcesada` y `TENSOR_ENTRADA_CNN`. Las tareas (F1.3-T3, F1.4-T8), los modelos, las reglas de validación, los criterios de aceptación y la matriz de trazabilidad exigen los tres hashes aprobados por D5 en sus modelos correspondientes. La diferencia entre `sha256_npy_array` y `sha256_npy_file` se mantiene explícita.

### Tratamiento documental de `p_seg`

- **Significado:** `p_seg` es el **tiempo de viaje origen→P calculado con el modelo ak135** (tiempo de tránsito desde el hipocentro al arribo de la onda P), tal como se usa en `procesar_senales.py` del dataset (`inicio = t_origen + p_seg − 5 s`). **No** es el desplazamiento de P dentro del segmento; el arribo P cae exactamente **5 s después de `t_inicio`** en la ventana de referencia de sismo.
- **Procedencia:** columna de `splits_alternativo.csv` del dataset externo, derivada del cálculo ak135 durante la preparación del dataset. Solo existe para segmentos de sismo.
- **Dónde se conserva:** únicamente en **documentación y metadatos de referencia experimental** (informes P03, notas del dataset). **No se almacena en los modelos de la Fase 1** (`SenalOriginal`, `SenalProcesada`, `Analisis`, `TENSOR_ENTRADA_CNN`) porque la inferencia en producción no conoce el arribo P de una señal desconocida. No se introduce en la inferencia sin justificación y sin decisión del propietario.
- **Diferencia respecto a los tiempos de la ventana:** los campos `ventana_inicio`/`ventana_fin`/`t_inicio` de `SenalOriginal` son tiempos absolutos UTC de la ventana seleccionada por la regla D1 (aprobada). `p_seg` es un tiempo de viaje relativo del dataset de entrenamiento; no debe confundirse con `ventana_inicio` ni usarse para derivar ventanas en producción.

---

## 7. Clasificación de estaciones (P02)

Se mantienen las reglas aprobadas en la corrección P02 del plan de planificación (v4.5):

- **`entrenamiento`**: solo las 9 estaciones explícitas.
- **`experimental_ood`**: estaciones CW-HH-00 con HHZ/HHN/HHE/100Hz no en lista de entrenamiento → **categoría de evaluación experimental OOD**, candidatas a clasificación definitiva pendiente. Es una **categoría de clasificación**, no un mero estado de evaluación; las estaciones asignadas a ella siguen candidatas hasta decisión definitiva del propietario. No presentarlas como OOD definitivo ni como equivalentes a estaciones conocidas.
- **`suplementaria`**: categoría disponible, sin estación asignada; GTBY pendiente.
- **`incompatible`**: estaciones que no cumplen red CW o localización 00, o que tras evaluación individual justificada no cumplen los requisitos estructurales para el flujo compatible. **Las estaciones con metadatos insuficientes no se declaran automáticamente `incompatible`: quedan `clasificacion_pendiente=True` hasta que exista evidencia suficiente.** EH/HN no se clasifican universalmente como incompatibles; se evalúan caso por caso.
- `equivalente_entrenamiento_v1` = `True` solo para `entrenamiento`.
- No usar `metadata (split)` como criterio de clasificación.
- Separar compatibilidad de metadatos de validación real de la señal adquirida.

GTBY no se asigna a `suplementaria` ni a ninguna otra categoría sin autorización del propietario.

---

## 8. Matriz de trazabilidad

| Requisito | Decisión aprobada | Subfase | Tareas | Pruebas | Criterios de aceptación |
|-----------|-------------------|---------|--------|---------|------------------------|
| Autenticación y administración | D01–D09, D04–D09 | F1.1 | F1.1-T1 a F1.1-T13 | 52 tests `cuentas` + integración | Admin definitivo en `/admin/`; grupo verificado; política de admin respetada |
| Catálogo dinámico con clasificación CNN V1 | No usar `metadata (split)`; 4 categorías + indicador `clasificacion_pendiente`; GTBY pendiente | F1.2 | F1.2-T1 a F1.2-T14 | Cobertura ≥ 80% en servicios | `sync_catalogo` con clasificación correcta; pendientes marcados |
| Adquisición MiniSEED sin reparación | No interpolar/rellenar/remuestrear/fusionar; 3 componentes HHZ/HHN/HHE; 100 Hz; 3000 muestras; D1 ventana B1-ACTUAL; D5 tres hashes aprobados (`sha256_miniseed`, `sha256_npy_array`, `sha256_npy_file`); D6 simuladas obligatorias | F1.3 | F1.3-T1 a F1.3-T12 | Cobertura ≥ 80%; fixtures válidos/inválidos; pruebas FDSN simuladas sin Internet; pruebas de Escenario A y Escenario B independientes; externa complementaria | Ventana 3000 según regla D1 aprobada; consistencia BD↔archivos; `.mseed` + `.npy` con los SHA-256 aprobados D5; Escenario A sin archivo final y Escenario B con huérfano detectado y conservado; archivos publicados sin registro se detectan y no se borran |
| Integración CNN V1 | Umbral congelado `0.2927532196044922`; estadísticas congeladas; entrada `(3000,3)`; sin doble normalización; D5 tres hashes aprobados | F1.4 | F1.4-T1 a F1.4-T8 | Paridad tensor < 1e-5; 6/6 hashes; `sha256_npy_array` y `sha256_npy_file` obligatorios | Pipeline E2E; tensor NPY independiente; `sha256_npy_array` y `sha256_npy_file` obligatorios |
| Interfaz web e historial | No subida manual; ejecución síncrona inicial; separación vista/orquestador/servicio de adquisición sin dependencia circular; archivos protegidos | F1.5 | F1.5-T1 a F1.5-T12 | Cobertura ≥ 70%; verificación de importaciones sin ciclos | Usuario ve resultados e historial; archivos con autorización; vista invoca `OrquestadorAdquisicion`; servicio de adquisición no importa `apps.analisis` ni `ia` |
| Registro público y E2E | Rol `usuario` por defecto; sin creación de admin desde web | F1.6 | F1.6-T1 a F1.6-T7 | E2E reproducible sin Internet; externa condicionada | Registro → login → adquisición → historial |

---

## 9. Decisiones P03 aprobadas y bloqueos restantes

### Decisiones P03 APROBADAS (D1–D6)

| ID | Decisión | Estado | Bloquea | Subfase |
|----|----------|--------|---------|---------|
| D1 | Estrategia de selección de ventana (B1-ACTUAL inicial; B1-ENERGÍA alternativa experimental; B1-VENTANA no adoptada) | **APROBADA** | No (ya aprobada) | F1.3, F1.4 |
| D2 | Tolerancia de alineación temporal (1 μs solo para precisión/representación; no para corrección ni interpolar) | **APROBADA** | No (ya aprobada) | F1.3 |
| D3 | Registros pendientes de validación (60 registros `PENDING_VALIDATION`; no incompatibles automáticamente; reevaluación con D1) | **APROBADA** | No (ya aprobada) | F1.3, F1.4 |
| D4 | Rechazo de los 16 registros estructuralmente incompatibles | **APROBADA** | No (ya aprobada) | F1.3 |
| D5 | Política de integridad y hashes (SHA-256 del MiniSEED original + SHA-256 `arr.tobytes()` + SHA-256 del archivo `.npy` completo, incluida cabecera; `p_seg` documentado). Actualizada en v1.4.0 por aprobación expresa del propietario | **APROBADA** (tres hashes) | No (ya aprobada) | F1.3, F1.4 |
| D6 | Pruebas FDSN/IRIS/EarthScope (simuladas obligatorias; reales complementarias condicionadas) | **APROBADA** | No (ya aprobada) | F1.3, F1.6 |

### Bloqueos que permanecen (no son decisiones P03)

| ID | Decisión | Estado | Bloquea | Subfase |
|----|----------|--------|---------|---------|
| — | Autorización para protocolo `bootstrap_temp` / grupo `Administradores` / Administrador definitivo | Pendiente | **Sí** | F1.1 |
| — | Aprobación de `documentacion/CONTRATO_ENTRADA.md` (bloqueante para F1.3) | Pendiente | **Sí** | F1.3 |
| — | Instalación de dependencias `obspy`, `pytest-django` (NO VERIFICADA) | Pendiente | **Sí** | F1.2, F1.3 |
| — | Definición de rango de ganancia instrumental / procedimiento StationXML | Pendiente | No | F1.3 |
| — | Confirmación de la ubicación propuesta para el comando de flujo completo en `apps.analisis/management/commands/` (si se necesita) | Pendiente (propuesta documentada) | No | F1.5 |

---

## 10. Cronograma propuesto (entrega enero 2027, día no confirmado)

La planificación se expresa en **bloques de prioridad** y dependencias reales, sin comprometer fechas de calendario exactas porque la entrega universitaria de enero de 2027 no tiene día confirmado. No se reducen controles científicos de validación para cumplir el plazo.

| Bloque | Prioridad | Subfases | Contenido principal | Hito verificable | Estado |
|--------|-----------|----------|---------------------|------------------|--------|
| B1 | Imprescindible | F1.1 | Entorno, usuarios, admin, tests integración, `pytest-cov` | H1: Administrador definitivo en `/admin/` | ✅ Completada técnicamente |
| B2 | Imprescindible | F1.2 | `obspy`, modelo `Estacion` (con `clasificacion_pendiente`), `sync_catalogo`, clasificación | H2: Catálogo poblado | ✅ Completada técnicamente |
| B3 | Imprescindible | F1.3 (modelos + validación) | Modelos `IntentoAdquisicion`, `SenalOriginal`, `SenalProcesada`; `MiniSEEDReader`; reglas de rechazo; fixtures MiniSEED y pruebas simuladas sin Internet | Modelos BD aplicados | ✅ Completada técnicamente |
| B4 | Imprescindible | F1.3 (ventana + servicio + comando) | Selección ventana (regla D1 B1-ACTUAL), `ProcesadorSenal`, `ServicioAdquisicion` en `apps.adquisicion.services`, comando `descargar_procesar` delegando en el servicio, publicación atómica, `verificar_archivos`, pruebas simuladas FDSN obligatorias y Escenarios A/B; prueba real complementaria condicionada | H3: Adquisición + ventana funcionando con pruebas simuladas sin Internet | ✅ Completada técnicamente |
| B5 | Imprescindible | F1.4 | Gestor modelos, adaptador, preprocesamiento, pipeline inferencia, modelos `Analisis`+`TENSOR_ENTRADA_CNN`, paridad tensor | H4: CNN V1 integrada | ✅ Completada técnicamente |
| B6 | Imprescindible | F1.5 | Servicio `OrquestadorAdquisicion`, vistas, URLs, templates, permisos, seguridad de archivos; arquitectura sin dependencia circular; comando de flujo completo propuesto en `apps.analisis/management/commands/` | H5: Interfaz web funcional | ✅ Completada técnicamente |
| B7 | Imprescindible | F1.6 | Registro público, prueba E2E reproducible sin Internet, prueba externa condicionada, documentación | H6: Cierre de Fase 1 | ✅ Completada técnicamente |
| B8 | Importante | — | Documentación actualizada, matriz de trazabilidad, informe cierre | H7: Documentación al día | ✅ Completada técnicamente |

**Tareas paralelizables:** F1.2 (catálogo FDSN) puede avanzar en paralelo a F1.1 para el trabajo de modelo y servicio de catálogo; solo la integración de administración del catálogo (admin, permisos de visibilidad) depende de F1.1. Tests unitarios de `ia/` (F1.4) con vectores sintéticos pueden desarrollarse antes de tener `.npy` reales.

**Funcionalidades imprescindibles para la entrega:** B1–B7 completas (F1.1 a F1.6 con registro público y prueba E2E reproducible sin Internet).

**Posponibles (mejoras para después):** Asincronía (Celery/RQ), endurecimiento de producción, notificaciones por correo, panel administrativo propio avanzado, exportación PDF, mapa con teselas externas.

---

## 11. Riesgos y prioridades

| Riesgo | Probabilidad | Impacto | Mitigación | Prioridad |
|--------|--------------|---------|------------|-----------|
| `obspy` incompatible con Python 3.13/Windows | Media | Alto | Verificar compatibilidad antes de autorizar instalación | Alta |
| `pytest-django` incompatible con Django 6.1.3 | Media | Medio | Verificar en changelog/PyPI antes de instalar | Media |
| `sismodetect_app` sin `CREATEDB` para pruebas | Media | Medio | Usar base de pruebas separada (`sismodetect_test`) creada por rol con privilegios; nunca `CREATE`/`DROP` sobre `sismodetect`; configuración de pruebas explícita y aislada | Alta |
| Tiempo insuficiente para entrega enero 2027 | Alta | Alto | Priorizar Must; paralelizar F1.1/F1.2; recortar Should/Could; no reducir controles científicos | Alta |
| Fallos FDSN / IRIS no responde | Media | Medio | Timeouts, reintentos, cache TTL; E2E reproducible sin Internet; prueba externa condicionada | Media |
| Doble normalización (adquisición + `ia.procesamiento`) | Media | Alto | Responsabilidad única documentada; code review en F1.4 | Alta |
| Confusión entre `sha256_npy_array` y `sha256_npy_file` | Media | Medio | Definiciones diferenciadas y explícitas (contenido numérico vs archivo `.npy` completo con cabecera); pruebas que calculan y verifican ambos hashes por separado en `SenalProcesada` y `TENSOR_ENTRADA_CNN` | Media |
| Estaciones experimentales como equivalentes | Media | Alto | Clasificación 4 categorías; `equivalente_entrenamiento_v1` solo para entrenamiento; `clasificacion_pendiente` para sin evidencia | Alta |
| Asincronía prematura | Media | Medio | Ejecución síncrona primero; documentar decisión posterior | Media |
| Archivos huérfanos / inconsistencia BD↔disco | Media | Medio | Escritura temporal + publicación atómica; distinguir Escenario A (fallo antes de publicar, sin archivo final) y Escenario B (fallo de `commit` tras publicar, huérfano detectado); `verificar_archivos`; nunca borrar `data/registros/`; recuperación no destructiva sujeta a autorización | Alta |
| Playwright como dependencia obligatoria | Media | Bajo | E2E obligatoria con cliente de pruebas Django; Playwright opcional, no obligatorio | Medio |

---

## 12. Dependencias

| Paquete | Clasificación | Versión | Uso | Estado |
|---------|---------------|---------|-----|--------|
| `obspy` | Necesaria Fase 1 | No fijada (NO VERIFICADA) | FDSN, MiniSEED | ⚠️ Verificar antes de instalar |
| `pytest` | Necesaria Fase 1 | 8.3.x | Tests | No instalada |
| `pytest-django` | Necesaria Fase 1 | 4.8.x (NO VERIFICADA) | Tests con BD | ⚠️ Verificar antes de instalar |
| `pytest-cov` | Necesaria Fase 1 | 5.0.x | Cobertura (criterios ≥80%/≥70%) | No instalada |
| `ruff` | Necesaria Fase 1 | 0.6.x | Lint/format | No instalada |
| `Pillow` | Opcional | — | Imágenes (futuro) | No necesaria en Fase 1 |
| `scikit-learn` | Opcional | — | Métricas (futuro) | No necesaria en Fase 1; las métricas P03 se calcularon sin ella |

**Justificación:** `Pillow` y `scikit-learn` no son necesarias para la Fase 1. `scikit-learn` no es requisito para aplicar el umbral congelado; las métricas experimentales de P03 se calcularon sin ella. Se excluyen de las dependencias obligatorias y se dejan como opcionales para fases posteriores. `pytest-cov` sí se incluye porque el plan establece criterios de cobertura (≥80% servicios, ≥70% vistas). Playwright no se incluye como dependencia obligatoria; la prueba E2E obligatoria usa el cliente de pruebas de Django.

---

## 13. Interfaz y pruebas E2E

**Interfaz:** HTML, CSS y JavaScript propios, locales, sin CDN. No se justifica Bootstrap 5 como dependencia externa; la arquitectura aprobada (local-first, sin CDN) se cumple mejor con CSS propio. Las plantillas se crean en `templates/analisis/` y `templates/registration/`.

**Prueba E2E obligatoria y reproducible:** un recorrido completo (registro → login → consulta catálogo → adquisición con FDSN simulado mediante mock/respuestas controladas y fixtures MiniSEED → resultado → historial) implementado con `LiveServerTestCase` o cliente de pruebas Django. **Debe poder repetirse sin depender de Internet ni de la disponibilidad del proveedor.** Es obligatoria para el cierre de F1.6. No depende necesariamente de Playwright. No se presenta como prueba de navegador automatizado.

**Prueba de integración externa real:** contra IRIS/EarthScope (`@pytest.mark.integration`), condicionada a disponibilidad del proveedor. Es una **verificación complementaria**, no un requisito de cierre: si IRIS no responde, la prueba se omite/documenta sin bloquear el cierre de F1.6. Cuando se ejecute, registrará proveedor, estación, consulta, fecha, resultado y evidencia obtenida. Una prueba simulada nunca se presentará como evidencia de conectividad real.

---

## 14. Historial de versiones documentales

### 14.1 Revisión correctiva v1.3.1 respecto a v1.3

| Punto | Cambio |
|-------|--------|
| RC1. D5 — separación de hashes | D5 aprobada mantiene como obligatorios solo el SHA-256 del MiniSEED original y el SHA-256 de `arr.tobytes()` (`sha256_npy_array`). `sha256_npy_file` (SHA-256 del archivo `.npy` completo) queda separado como **propuesta técnica adicional PENDIENTE DE APROBACIÓN DEL PROPIETARIO**, fuera de D5 y no obligatoria para F1.3/F1.4. Actualizadas definiciones, tablas de modelos y tareas (F1.3-T3, F1.4-T8), reglas de validación, criterios de aceptación, matriz de trazabilidad, sección 6 y bloqueos no decisorios; se diferencia integridad del contenido numérico de integridad del archivo físico `.npy` |
| RC2. Arquitectura sin dependencia circular | Servicio de adquisición en `apps.adquisicion.services` (no importa `apps.analisis` ni `ia`); `OrquestadorAdquisicion` en `apps.analisis.services` coordina catálogo + servicio de adquisición + inferencia + persistencia; la vista invoca el orquestador; el comando `descargar_procesar` de `apps.adquisicion` invoca directamente el servicio de adquisición; el comando de flujo completo, si se necesita, se propone en `apps.analisis/management/commands/` invocando el orquestador (propuesta justificada, sin crear archivos). Actualizados diagrama, responsabilidades, tareas (F1.3-T9, F1.5-T1/T3/T11), pruebas, criterios, matriz, cronograma y riesgos |
| RC3. Cierre F1.3 con pruebas simuladas (D6) | Establecido explícitamente que las pruebas FDSN simuladas, reproducibles y sin Internet (respuestas controladas y fixtures MiniSEED representativos) son obligatorias y verifican adquisición, validación, extracción de ventana, almacenamiento, hashes aprobados y manejo de errores; las pruebas reales contra IRIS/EarthScope son complementarias y su indisponibilidad no impide cerrar F1.3 si las simuladas obligatorias pasan; una prueba simulada nunca se presenta como real. Actualizados objetivo, tareas (F1.3-T11/T12), criterio de cierre, matriz, cronograma, dependencias y sección 13 |
| RC4. Escenarios de publicación y commit | Diferenciados de forma explícita e independiente: **Escenario A** (fallo antes de publicar: no existe archivo final publicado, temporales gestionados según política, fallo registrado en PostgreSQL) y **Escenario B** (publicación exitosa y fallo posterior del `commit`: el archivo final puede existir sin referencia válida en BD, se registra/detecta como huérfano, se conserva el MiniSEED original, recuperación no destructiva, sin borrado automático, acciones administrativas sujetas a autorización). Actualizadas tareas F1.3-T8/T9/T11, criterios, matriz, riesgos y sección 5 |
| Versionado | Se conserva la planificación v1.3 como revisión correctiva v1.3.1; no se crea nueva planificación ni se cambia el alcance; D1–D6 permanecen APROBADAS; no se implementó nada |

### 14.2 Revisión correctiva v1.3.2 respecto a v1.3.1

| Punto | Cambio |
|-------|--------|
| RC5. Asignación de hashes por modelo | Precisada la asignación sin modificar D5: `sha256_miniseed` corresponde a `SenalOriginal` (F1.3-T2); `sha256_npy_array` corresponde a `SenalProcesada` (F1.3-T3) sobre el array crudo de su `archivo_npy`, y a `TENSOR_ENTRADA_CNN` (F1.4-T8) sobre el tensor final de su `archivo_npy`. Corregidas las referencias de F1.3-T2/T3, F1.4-T8, D5, sección 6, reglas de F1.3 y registro en PostgreSQL; `sha256_npy_file` continúa pendiente y no obligatorio |
| RC6. Definición de canal constante | Precisado en F1.3-T4, F1.3-T6 y regla 7 de QC que un canal es constante cuando todos sus valores son exactamente iguales entre sí (rango `máximo - mínimo` exactamente igual a cero), sin tolerancias, umbrales ni criterios adicionales |
| Versionado | Actualizada la revisión documental de v1.3.1 a v1.3.2; D1–D6 permanecen intactas; no se implementó nada |

### 14.3 Actualización aprobada v1.4.0 respecto a v1.3.2

| Punto | Cambio |
|-------|--------|
| RD1. Incorporación de `sha256_npy_file` a D5 | Aprobación expresa del propietario para incorporar `sha256_npy_file = SHA256(bytes del archivo .npy completo, incluyendo cabecera)` a la política D5. Queda obligatorio en `SenalProcesada` (F1.3-T3) y `TENSOR_ENTRADA_CNN` (F1.4-T8), junto con `sha256_npy_array`; `SenalOriginal` mantiene `sha256_miniseed`. Actualizadas D5, sección 6, registro en PostgreSQL, modelos, tareas, reglas de validación, criterios de aceptación, matriz de trazabilidad, riesgos y bloqueos. Se mantiene explícita la diferencia entre el hash del contenido numérico del array y el hash del archivo `.npy` completo |
| Versionado | Actualizada la planificación de v1.3.2 a v1.4.0. D1–D4 y D6 permanecen intactas; D5 conserva su alcance y se amplía únicamente con el hash expresamente autorizado. Actualización exclusivamente documental: no se implementó código ni se alteró el dataset, la CNN V1 o la base de datos por esta revisión |

### 14.4 Versión 1.3 respecto a la 1.2

| Punto | Cambio |
|-------|--------|
| C1. Consistencia BD↔archivos | F1.3 ampliada: escenario de archivo publicado con fallo de `commit` de PostgreSQL definido explícitamente; estados posibles del proceso; antes/después de publicar; qué se registra en BD; detección de archivos sin referencia; recuperación no destructiva; acciones que requieren autorización administrativa; distinción propuesta/pendiente/implementación; no se afirma que PostgreSQL revierta renombrado de sistema de archivos |
| C2. Separación vista/servicio/comando | Añadido servicio `OrquestadorAdquisicion`; vista no llama a `manage.py` directamente; comando Django invoca mismo servicio; flujo completo documentado; no duplicación de lógica |
| C3. Dependencias F1.1/F1.2 | Tabla de dependencias corregida: trabajo de catálogo independiente de F1.1; integración de administración depende de F1.1; cronograma y criterios actualizados |
| C4. Clasificación y experimental_ood | `experimental_ood` definida como categoría de evaluación experimental, no como estado; `clasificacion_pendiente` como indicador de estado para sin evidencia; no se mezcla categoría con estado |
| C5. Coherencia D6 con cierre F1.3 | Criterio de cierre F1.3 no exige descarga real como obligatoria; prueba externa real condicionada a disponibilidad; E2E simulada obligatoria reproducible sin Internet |
| C6. Precisión del umbral | Verificado: `0.2927532196044922` en todas las definiciones técnicas, configuración y criterios de implementación; sin redondeo ni sustitución por `0.5` |
| C7. Seguridad y administración | F1.1-T7 y cierre F1.5/F1.6 matizados: administrador gestiona usuarios normales y consulta análisis; no gestiona otros administradores; no modifica roles/permisos/is_staff/is_superuser de otros usuarios; no se desactiva a sí mismo mediante admin ordinario |
| C8. Definición E2E | F1.6-T4 y cierre F1.6 precisan: E2E obligatoria con cliente de pruebas Django (funcional, reproducible sin Internet); prueba de navegador opcional; prueba externa real complementaria condicionada; Playwright no obligatorio |
| D1–D6 aprobadas | Todas las decisiones P03 incorporadas como APROBADAS; tablas de dependencias y bloqueos actualizadas (ya no son bloqueos de decisión) |
| Coherencia global | Revisadas fases, dependencias, decisiones, clasificación, modelos/FKs, hashes, pruebas, seguridad y cronograma en ambos documentos |

---

## 15. Archivos creados o modificados

| Archivo | Acción | Motivo |
|---------|--------|--------|
| `documentacion/PLAN_MAESTRO.md` | Actualizado a v1.4.0 | Incorporación aprobada de `sha256_npy_file` a D5; actualización de estado, asignación y referencias; historial conservado |
| `documentacion/PLAN_FASE_1.md` | Actualizado a v1.4.0 | Incorporación aprobada de `sha256_npy_file` a D5: definiciones, modelos, tareas, reglas de validación, criterios de aceptación, matriz de trazabilidad, riesgos, bloqueos, historial y confirmación de restricciones |
| `C:\Users\Francis\.opencode\plan\PLAN_MAESTRO.md` | Copia actualizada a v1.4.0 | Registro de trabajo idéntico por SHA-256 al documento del repositorio |
| `C:\Users\Francis\.opencode\plan\PLAN_FASE_1.md` | Copia actualizada a v1.4.0 | Registro de trabajo idéntico por SHA-256 al documento del repositorio |

---

## 16. Confirmación de restricciones

- ✅ Actualización v1.4.0 exclusivamente documental: no se implementó código ni se modificaron modelos, migraciones, base de datos, CNN V1, dataset o dependencias con motivo de esta actualización.
- ✅ No se realizaron commits ni push durante la actualización documental.
- ✅ `sha256_npy_file` queda incorporado a D5 por aprobación expresa del propietario y es requisito de planificación en `SenalProcesada` y `TENSOR_ENTRADA_CNN`; no se declara aplicado en código por esta actualización.
- ✅ No se introdujeron decisiones nuevas sin autorización; las propuestas y definiciones no aprobadas (`clasificacion_pendiente` y demás elementos de planificación, `ServicioAdquisicion`, `OrquestadorAdquisicion`, `verificar_archivos`, E2E simulada, ubicación propuesta del comando de flujo completo y definición StationXML) permanecen como propuestas o pendientes cuando corresponde.
- ✅ Las decisiones P03 D1–D6 se mantienen como **APROBADAS** según autorización del propietario: D1–D4 y D6 permanecen intactas; D5 conserva su alcance y se amplía únicamente con `sha256_npy_file` por aprobación expresa.
- ✅ Solo se modificaron los dos documentos de planificación (actualización v1.4.0) y sus copias de trabajo.
- ✅ Los informes internos (`INFORME_*`, `AUDITORIA_*`, `REVISION_*`, `INVESTIGACION_*`, `CONTRATO_ENTRADA.md`) se conservan exclusivamente en el equipo local y no se publican en GitHub.

---

## 17. Limitaciones documentadas de la Fase 1

La Fase 1 está completada técnicamente con las siguientes limitaciones, que deben mantenerse transparentes en cualquier publicación o continuación:

- **Paridad numérica con el entrenamiento histórico:** no se demostró paridad bit-a-bit con el entrenamiento original de CNN V1. No se dispone del script original de entrenamiento ni de los scores históricos individuales por segmento.
- **Precisión de la media temporal:** no se pudo determinar con evidencia documental la precisión numérica (float32 vs float64) utilizada históricamente para calcular la media temporal por segmento y canal durante el entrenamiento.
- **Paridad entre sistemas:** no se garantiza paridad bit-a-bit entre sistemas operativos, hardware y versiones diferentes de bibliotecas (TensorFlow, Keras, NumPy).
- **Equivalencia funcional:** la coincidencia de métricas y matrices de confusión con el informe de CNN V1 (`INFORME_FINAL_CNN_V1.md`) se obtuvo sobre el conjunto de prueba reconstruido (`split_alternativo`) y debe interpretarse como evidencia de equivalencia funcional en ese conjunto, nunca como demostración de identidad de todas las predicciones históricas.
- **`CONTRATO_ENTRADA.md`:** continúa siendo un borrador no aprobado (v0.2) y no debe utilizarse como base de implementación hasta aprobación expresa del propietario.
- **Bloqueos restantes:** la autorización para crear usuarios en producción, la aprobación de `CONTRATO_ENTRADA.md` y la verificación de dependencias `obspy`/`pytest-django` siguen pendientes.

---

## 18. Confirmación de restricciones

- ✅ Actualización v1.4.0 exclusivamente documental: no se implementó código ni se modificaron modelos, migraciones, base de datos, CNN V1, dataset o dependencias con motivo de esta actualización.
- ✅ No se realizaron commits ni push durante la actualización documental.
- ✅ `sha256_npy_file` queda incorporado a D5 por aprobación expresa del propietario y es requisito de planificación en `SenalProcesada` y `TENSOR_ENTRADA_CNN`; no se declara aplicado en código por esta actualización.
- ✅ No se introdujeron decisiones nuevas sin autorización; las propuestas y definiciones no aprobadas (`clasificacion_pendiente` y demás elementos de planificación, `ServicioAdquisicion`, `OrquestadorAdquisicion`, `verificar_archivos`, E2E simulada, ubicación propuesta del comando de flujo completo y definición StationXML) permanecen como propuestas o pendientes cuando corresponde.
- ✅ Las decisiones P03 D1–D6 se mantienen como **APROBADAS** según autorización del propietario: D1–D4 y D6 permanecen intactas; D5 conserva su alcance y se amplía únicamente con `sha256_npy_file` por aprobación expresa.
- ✅ Solo se modificaron los dos documentos de planificación (actualización v1.4.0) y sus copias de trabajo.

---
**Fin del plan detallado de Fase 1 v1.4.0 (actualización aprobada de D5: incorporación de `sha256_npy_file`) — Resto de la planificación pendiente de aprobación del usuario. No se inicia automáticamente el primer bloque de implementación.**
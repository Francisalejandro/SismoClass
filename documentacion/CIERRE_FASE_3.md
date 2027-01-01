# CIERRE TÉCNICO — FASE 3 — SISMODETECT

**Proyecto:** SismoDetect  
**Rama:** `main`  
**Fase:** 3 — Persistencia y gestión de datos  
**Estado:** Cerrada técnicamente  
**Commit publicado:** `a54e385a251fa919c03b7390791d4cc930b1963c`  
**Mensaje del commit:** `Base de datos de SismoDetect`  
**Repositorio:** https://github.com/Francisalejandro/SismoDetect  

---

## 1. Identificación de la fase

### 1.1 Nombre y objetivo general

**Fase 3 — Persistencia y gestión de datos de SismoDetect.**

El objetivo de esta fase es establecer la estructura de persistencia relacional del sistema mediante modelos Django, relaciones, restricciones de integridad, migraciones, servicios de auditoría y mecanismos de protección de los registros, garantizando la conservación coherente de la información de estaciones, adquisiciones, registros sísmicos, modelos de IA, análisis y operaciones del sistema.

Esta fase **no** incluye implementación de la CNN, adquisición y descarga de datos sísmicos, procesamiento de señales, interfaz web y vistas de análisis, funcionalidades de explicabilidad XAI, entrenamiento de modelos, ni integración completa de flujos entre aplicaciones.

### 1.2 Alcance

La fase cubre los siguientes bloques:

| Bloque | Componente | Aplicación |
|--------|------------|------------|
| 3.1 | `Estacion` | `apps.catalogo` |
| 3.2 | `IntentoAdquisicion` | `apps.adquisicion` |
| 3.3 | `ModeloIA` | `apps.analisis` |
| 3.4 | `RegistroSeismico` | `apps.analisis` |
| 3.5 | `Analisis` y `TensorEntradaCNN` | `apps.analisis` |
| 3.6 | `HistorialOperacion` y servicio de auditoría | `apps.cuentas` |

### 1.3 Relación con las fases anteriores

El Plan Maestro v1.4.0 define tres fases: Fase 0 (base técnica, cerrada), Fase 1 (recorrido funcional, completada técnicamente) y Fase 2 (explicabilidad XAI, diferida). **No existe documentación de una "Fase 3" como fase separada en el plan original.**

Los bloques 3.1–3.5 constituyen una **reorganización** de componentes originalmente planificados en la Fase 1 (subfases F1.2–F1.5): modelos de catálogo, adquisición, modelo de IA, registro sísmico, análisis y tensor de entrada. El bloque 3.6 (`HistorialOperacion`) constituye una **ampliación de alcance** no contemplada en el Plan Maestro original.

### 1.4 Justificación de la organización de los bloques

Los bloques se ordenan por dependencia de datos: `Estacion` es la base de identificación sísmica; `IntentoAdquisicion` representa los intentos de adquisición; `ModeloIA` define los modelos de inferencia; `RegistroSeismico` deriva de un intento exitoso; `Analisis` y `TensorEntradaCNN` representan el resultado de la inferencia y sus metadatos de entrada; `HistorialOperacion` aporta trazabilidad genérica sobre cualquier objeto del sistema.

---

## 2. Bloque 3.1 — `Estacion`

### 2.1 Modelo

`Estacion` representa una estación sísmica del catálogo. Identifica una estación por su red y código, conservando exactamente los valores originales sin normalización automática (sin `upper()`, `lower()` ni `strip()` silencioso en `save()`).

### 2.2 Campos

| Campo | Tipo | Nulo | Obligatorio | Valor por defecto |
|-------|------|------|-------------|-------------------|
| `id` | `BigAutoField` | No | Sí (PK) | — |
| `red` | `CharField(10)` | No | Sí | — |
| `codigo` | `CharField(50)` | No | Sí | — |
| `nombre` | `CharField(200)` | Sí | No | — |
| `latitud` | `DecimalField(9,6)` | Sí | No | — |
| `longitud` | `DecimalField(9,6)` | Sí | No | — |
| `elevacion` | `DecimalField(7,2)` | Sí | No | — |
| `activa` | `BooleanField` | No | Sí | `True` |
| `fecha_alta` | `DateTimeField(auto_now_add)` | No | Sí | — |
| `fecha_actualizacion` | `DateTimeField(auto_now=True)` | No | Sí | — |

### 2.3 Restricciones

| Nombre | Condición |
|--------|-----------|
| `catalogo_estacion_red_codigo_unique` | `UNIQUE (red, codigo)` |
| `catalogo_estacion_red_no_vacio` | `red <> ''` |
| `catalogo_estacion_codigo_no_vacio` | `codigo <> ''` |
| `catalogo_estacion_red_sin_espacios_exteriores` | `red = TRIM(red)` |
| `catalogo_estacion_codigo_sin_espacios_exteriores` | `codigo = TRIM(codigo)` |
| `catalogo_estacion_coordenadas_consistentes` | `latitud` y `longitud` ambas nulas o ambas dentro de rango válido |

### 2.4 Relaciones

`Estacion` es referenciada por `IntentoAdquisicion` mediante `ForeignKey` opcional con `on_delete=SET_NULL`.

### 2.5 Migración

`apps/catalogo/migrations/0001_initial.py`.

### 2.6 Pruebas

23 pruebas del Bloque 3.1, cubriendo validaciones en memoria, creación con base de datos y restricciones en PostgreSQL (coordenadas, campos no vacíos, unicidad, etc.).

---

## 3. Bloque 3.2 — `IntentoAdquisicion`

### 3.1 Propósito

Registra la persistencia de un intento de adquisición ejecutado a través de los servicios de adquisición. Conserva los identificadores originales de la solicitud sin normalización automática y una FK opcional a `catalogo.Estacion`.

### 3.2 Estados válidos

- `creado`
- `en_adquisicion`
- `adquirido`
- `rechazado`
- `fallido`

**Nota:** No existe un estado `cancelado` para `IntentoAdquisicion`.

### 3.3 Transiciones previstas

`creado` → `en_adquisicion` → `adquirido` | `rechazado` | `fallido`

### 3.4 Campos principales

| Campo | Tipo | Nulo |
|-------|------|------|
| `id` | `BigAutoField` | No |
| `red` | `CharField(10)` | No |
| `codigo` | `CharField(50)` | No |
| `canal` | `CharField(10)` | No |
| `ubicacion` | `CharField(10)` | No (default `"00"`) |
| `inicio_solicitado` | `DateTimeField` | No |
| `fin_solicitado` | `DateTimeField` | No |
| `estado` | `CharField(20)` | No |
| `etapa` | `CharField(30)` | Sí |
| `codigo_rechazo` | `CharField(50)` | Sí |
| `motivo_rechazo` | `TextField` | Sí |
| `ruta_archivo` | `CharField(500)` | Sí |
| `sha256_tensor` | `CharField(64)` | Sí |
| `sha256_npy` | `CharField(64)` | Sí |
| `tamano_bytes` | `BigIntegerField` | Sí |
| `creado_en` | `DateTimeField(auto_now_add)` | No |
| `actualizado_en` | `DateTimeField(auto_now=True)` | No |
| `estacion` | `FK catalogo.Estacion` | Sí (`SET_NULL`) |
| `usuario` | `FK cuentas.Usuario` | Sí (`SET_NULL`) |

### 3.5 Restricciones de integridad

- `adquisicion_intento_red_no_vacio`
- `adquisicion_intento_codigo_no_vacio`
- `adquisicion_intento_red_sin_espacios_exteriores`
- `adquisicion_intento_codigo_sin_espacios_exteriores`
- `adquisicion_intento_estado_valido`
- `adquisicion_intento_inicio_antes_fin`
- `adquisicion_intento_rechazo_coherente_estado`
- `adquisicion_intento_tamano_no_negativo`

### 3.6 Separación de intentos

Los rechazos y fallos permanecen exclusivamente en `IntentoAdquisicion`. Los registros sísmicos exitosos se derivan exclusivamente de intentos en estado `adquirido`.

### 3.7 Migraciones

- `apps/adquisicion/migrations/0001_initial.py`
- `apps/adquisicion/migrations/0002_remove_intentoadquisicion_adquisicion_intento_rechazo_coherente_estado_and_more.py`

### 3.8 Pruebas

57 pruebas del Bloque 3.2.

---

## 4. Bloque 3.3 — `ModeloIA`

### 4.1 Modelo

Registra los metadatos técnicos de un modelo de IA (nombre, versión, umbral, configuración, pesos y forma de entrada). Los datos técnicos se consideran inmutables a nivel de aplicación: una vez creado el registro, no deben modificarse sus campos técnicos.

### 4.2 Campos

| Campo | Tipo | Nulo | Obligatorio |
|-------|------|------|-------------|
| `id` | `BigAutoField` | No | Sí (PK) |
| `nombre` | `CharField(100)` | No | Sí |
| `version` | `CharField(50)` | No | Sí |
| `umbral` | `DecimalField(20,16)` | No | Sí |
| `configuracion` | `JSONField` | Sí | No |
| `pesos_hash` | `CharField(64)` | Sí | No |
| `pesos_ruta` | `CharField(500)` | Sí | No |
| `input_shape` | `CharField(50)` | Sí | No |
| `activo` | `BooleanField` | No | Sí |
| `creado_en` | `DateTimeField(auto_now_add)` | No | Sí |
| `actualizado_en` | `DateTimeField(auto_now=True)` | No | Sí |

### 4.3 Inmutabilidad

Los campos técnicos (`nombre`, `version`, `umbral`, `configuracion`, `pesos_hash`, `pesos_ruta`, `input_shape`) son inmutables tras la creación. El campo `activo` puede modificarse libremente.

La inmutabilidad se protege a nivel de aplicación mediante:
- `editable=False` en los campos técnicos (protección de formularios/admin).
- `ModeloIA.save()` rechaza cambios en campos técnicos de registros existentes.
- `ModeloIA.objects.update()` rechaza cambios en campos técnicos.
- `ModeloIA.objects.bulk_update()` rechaza cambios en campos técnicos.

Esta protección no cubre escrituras directas en la base de datos (SQL directo) ni triggers de PostgreSQL, que quedan fuera del alcance del ORM de Django.

### 4.4 Restricciones

- `analisis_modeloia_nombre_version_unique`: `UNIQUE (nombre, version)`

### 4.5 Migraciones

- `apps/analisis/migrations/0001_initial.py`
- `apps/analisis/migrations/0002_alter_modeloia_configuracion.py`

### 4.6 Pruebas

70 pruebas del Bloque 3.3.

**Nota:** 95 pruebas corresponde al acumulado de `ModeloIA` y `RegistroSeismico` (Bloques 3.3 y 3.4).

---

## 5. Bloque 3.4 — `RegistroSeismico`

### 5.1 Propósito

Registro de una adquisición sísmica exitosa y validada. Representa exclusivamente un intento de adquisición que ha sido completado con éxito: validación de MiniSEED, selección de ventana, generación de NPY y publicación atómica del archivo.

### 5.2 Relación con `IntentoAdquisicion`

Relación uno a uno obligatoria con `IntentoAdquisicion` mediante `ForeignKey` con `on_delete=PROTECT`. Un `RegistroSeismico` solo puede derivarse de un intento en estado `adquirido`.

### 5.3 Campos

| Campo | Tipo | Nulo |
|-------|------|------|
| `id` | `BigAutoField` | No |
| `intento_adquisicion` | `FK IntentoAdquisicion` | No |
| `inicio_ventana_ns` | `BigIntegerField` | No |
| `fin_ventana_ns` | `BigIntegerField` | No |
| `pico_ventana_ns` | `BigIntegerField` | No |
| `npts` | `PositiveIntegerField` | No |
| `fs` | `DecimalField(6,2)` | No |
| `canales_orden` | `JSONField` | No |
| `ruta_archivo` | `CharField(500)` | No |
| `sha256_tensor` | `CharField(64)` | No |
| `sha256_npy` | `CharField(64)` | No |
| `tamano_bytes` | `PositiveBigIntegerField` | No |
| `creado_en` | `DateTimeField(auto_now_add)` | No |
| `actualizado_en` | `DateTimeField(auto_now=True)` | No |

### 5.4 Restricciones

- `registroseismico_inicio_antes_pico`
- `registroseismico_pico_antes_fin`
- `registroseismico_npts_positivo`
- `registroseismico_fs_positivo`
- `registroseismico_sha256_tensor_valido`
- `registroseismico_sha256_npy_valido`
- `registroseismico_ruta_no_vacia`
- `registroseismico_ruta_no_nula`
- `registroseismico_tamano_no_negativo`
- `analisis_registroseismico_npts_check` (auto-generado por Django)
- `analisis_registroseismico_tamano_bytes_check` (auto-generado por Django)

### 5.5 Migración

`apps/analisis/migrations/0003_registroseismico.py`.

### 5.6 Pruebas

Incluidas en el acumulado de 95 pruebas de `ModeloIA` y `RegistroSeismico` (Bloques 3.3 y 3.4).

---

## 6. Bloque 3.5 — `Analisis` y `TensorEntradaCNN`

### 6.1 Modelo `Analisis`

Representa el resultado de una inferencia CNN V1 sobre un registro sísmico exitoso. Cada análisis está asociado a un `RegistroSeismico` y a un `ModeloIA`.

#### 6.1.1 Campos

| Campo | Tipo | Nulo | Obligatorio |
|-------|------|------|-------------|
| `id` | `BigAutoField` | No | Sí (PK) |
| `registro_seismico` | `FK RegistroSeismico` | No | Sí |
| `modelo_ia` | `FK ModeloIA` | No | Sí |
| `usuario` | `FK cuentas.Usuario` | Sí | No |
| `score` | `DecimalField(20,16)` | Sí | No |
| `umbral_usado` | `DecimalField(20,16)` | Sí | No |
| `clase` | `CharField(20)` | Sí | No |
| `estado` | `CharField(20)` | No | Sí |
| `resultado_json` | `JSONField` | Sí | No |
| `fecha` | `DateTimeField(auto_now_add)` | No | Sí |

#### 6.1.2 Estados

| Estado | Descripción |
|--------|-------------|
| `completado` | Resultado de inferencia completa |
| `fallido` | Resultado de inferencia fallida |
| `cancelado` | Análisis cancelado |

### 6.2 Reglas de estado y datos

| Estado | `score` | `umbral_usado` | `clase` |
|--------|---------|----------------|---------|
| `completado` | No NULL | No NULL | No NULL (`SISMO` o `RUIDO`) |
| `fallido` | NULL o valor | NULL o valor | NULL o valor |
| `cancelado` | NULL o valor | NULL o valor | NULL o valor |

Cuando `estado = 'completado'`, los tres campos (`score`, `umbral_usado`, `clase`) deben tener valor. Cuando `estado IN ('fallido', 'cancelado')`, los tres campos pueden ser NULL o contener información parcial.

### 6.3 Restricciones de `Analisis`

| Nombre | Condición |
|--------|-----------|
| `analisis_estado_valido` | `estado IN ('completado', 'fallido', 'cancelado')` |
| `analisis_score_rango` | `score IS NULL OR (score >= 0 AND score <= 1)` |
| `analisis_umbral_usado_rango` | `umbral_usado IS NULL OR (umbral_usado >= 0 AND umbral_usado <= 1)` |
| `analisis_clase_valida` | `clase IS NULL OR clase IN ('SISMO', 'RUIDO')` |
| `analisis_estado_coherente_resultado` | `estado <> 'completado' OR (score IS NOT NULL AND umbral_usado IS NOT NULL AND clase IS NOT NULL)` |

### 6.4 Modelo `TensorEntradaCNN`

Almacena los metadatos del tensor de entrada NPY utilizado en una inferencia específica. No duplica los bytes del archivo; solo almacena referencias y metadatos.

#### 6.4.1 Campos

| Campo | Tipo | Nulo | Obligatorio |
|-------|------|------|-------------|
| `id` | `BigAutoField` | No | Sí (PK) |
| `analisis` | `OneToOneField Analisis` | No | Sí |
| `ruta_archivo` | `CharField(500)` | No | Sí |
| `sha256_tensor` | `CharField(64)` | No | Sí |
| `sha256_npy` | `CharField(64)` | No | Sí |
| `forma` | `JSONField` | No | Sí |
| `dtype` | `CharField(20)` | No | Sí |
| `canales_orden` | `JSONField` | No | Sí |
| `creado_en` | `DateTimeField(auto_now_add)` | No | Sí |

### 6.5 Restricciones de `TensorEntradaCNN`

| Nombre | Condición |
|--------|-----------|
| `tensorentradacnn_sha256_tensor_valido` | `sha256_tensor ~ '^[0-9a-f]{64}$'` |
| `tensorentradacnn_sha256_npy_valido` | `sha256_npy ~ '^[0-9a-f]{64}$'` |
| `tensorentradacnn_ruta_no_vacia` | `ruta_archivo <> ''` |

### 6.6 Inmutabilidad

Todos los campos de ambos modelos son inmutables tras la creación, excepto `Analisis.usuario` (que permanece mutable y conserva `SET_NULL`).

La inmutabilidad se protege a nivel de aplicación mediante:
- `save()`: compara todos los campos inmutables contra la versión almacenada; si algún campo cambió, lanza `ValidationError`.
- `QuerySet.update()`: rechaza cualquier intento de modificar campos inmutables.
- `bulk_update()`: rechaza cambios en campos inmutables.

### 6.7 Migración

`apps/analisis/migrations/0004_analisis_tensorentradacnn.py`.

### 6.8 Pruebas

192 pruebas del Bloque 3.5 (acumulado de `Analisis` y `TensorEntradaCNN`).

---

## 7. Bloque 3.6 — `HistorialOperacion` y servicio de auditoría

### 7.1 Ubicación

- Modelo: `apps.cuentas.models.HistorialOperacion`
- Servicio: `apps.cuentas.services.auditoria`

### 7.2 Modelo `HistorialOperacion`

Registro de auditoría append-only de operaciones de negocio y administrativas. Relación genérica mediante `ContentType`, `object_id` y `GenericForeignKey`. No se añade `GenericRelation` a modelos de otros bloques.

#### 7.2.1 Campos

| Campo | Tipo | Nulo | Obligatorio |
|-------|------|------|-------------|
| `id` | `BigAutoField` | No | Sí (PK) |
| `content_type` | `FK ContentType` | No | Sí |
| `object_id` | `CharField(64)` | No | Sí |
| `objeto` | `GenericForeignKey` | — | — |
| `usuario` | `FK settings.AUTH_USER_MODEL` | Sí | No |
| `accion` | `CharField(50)` | No | Sí |
| `detalle` | `JSONField` | Sí | No |
| `fecha` | `DateTimeField(auto_now_add)` | No | Sí |

#### 7.2.2 Acciones permitidas

| Acción | Descripción |
|--------|-------------|
| `CREAR` | Alta de registro |
| `MODIFICAR` | Cambio de campos de negocio |
| `TRANSICION_ESTADO` | Cambio de estado aprobado |
| `RECHAZO` | Rechazo de operación de negocio |
| `DENEGADO` | Operación denegada por permisos |
| `INICIO_SESION` | Inicio de sesión |
| `CIERRE_SESION` | Cierre de sesión |

### 7.3 Inmutabilidad

Todos los campos de `HistorialOperacion` son inmutables tras la creación, incluido `usuario`. La protección se implementa mediante:
- `save()`: rechaza cambios en campos inmutables para registros existentes.
- `QuerySet.update()`: rechaza cambios en campos inmutables.
- `bulk_update()`: rechaza cambios en campos inmutables.
- `Model.delete()`: rechaza eliminaciones.
- `QuerySet.delete()`: rechaza eliminaciones.

La eliminación de un `Usuario` establece `Analisis.usuario = NULL` mediante la cascada `SET_NULL` sin que la protección de inmutabilidad lo impida, ya que la cascada se ejecuta a través del mecanismo interno de Django (`_base_manager`), no mediante `QuerySet.update()` sobreescrito.

### 7.4 Servicio de auditoría

Ubicación: `apps.cuentas.services.auditoria`.

#### 7.4.1 API pública

| Función | Descripción |
|---------|-------------|
| `registrar(*, objeto, accion, usuario=None, detalle=None)` | Registra una operación exitosa (E1) |
| `registrar_denegacion(*, objeto, accion="DENEGADO", usuario=None, detalle=None)` | Registra una denegación sensible (E2) |
| `registrar_rechazo(*, objeto, accion, usuario=None, detalle=None)` | Registra un rechazo de permisos sensibles (E2) |
| `registrar_autenticacion(*, accion, usuario=None, detalle=None)` | Registra login/logout (E4) |

#### 7.4.2 Estrategia transaccional

| Estrategia | Descripción |
|------------|-------------|
| **E1** | Operaciones exitosas: el registro se inserta en la misma transacción del llamante mediante el ORM de Django |
| **E2** | Denegaciones y rechazos: se insertan mediante conexión PostgreSQL independiente con autocommit, persistiendo aunque la transacción externa termine en rollback |
| **E3** | Fallo al registrar una denegación: la operación protegida permanece denegada; nunca se permite una operación porque falle el auditoría |
| **E4** | Autenticación: login/logout se registran mediante invocaciones explícitas, sin signals |

#### 7.4.3 Reglas de seguridad

- No almacenar contraseñas, tokens, credenciales ni valores crudos de `user_permissions`.
- Validación mediante allowlist por acción: solo se aceptan las claves expresamente permitidas para cada acción, con tipos, límites de longitud y estructuras definidas.
- Rechazo de claves desconocidas, tipos no permitidos, estructuras anidadas no autorizadas, listas, booleanos y objetos Python arbitrarios.
- No se utiliza `default=str` para aceptar objetos desconocidos.

### 7.5 Admin de solo lectura

`HistorialOperacion` está registrado en Django Admin con:
- `has_add_permission = False` para todos los roles.
- `has_change_permission = False` para todos los roles.
- `has_delete_permission = False` para todos los roles (incluido superusuario).
- `delete_selected` eliminado.
- `has_view_permission` solo para superusuarios y usuarios con `rol = ADMINISTRADOR`.
- Todos los campos en `readonly_fields`.

### 7.6 Migración

`apps/cuentas/migrations/0002_historialoperacion.py`.

### 7.7 Pruebas

117 pruebas del Bloque 3.6 (cuentas y auditoría), cubriendo validaciones en memoria, restricciones de base de datos, restricciones en PostgreSQL real, inmutabilidad, prohibición de borrado, SET_NULL al eliminar usuario, y persistencia E2 de denegaciones tras rollback.

---

## 8. Arquitectura resultante

```mermaid
erDiagram
    Estacion ||--o{ IntentoAdquisicion : "tiene muchos intentos"
    IntentoAdquisicion ||--|| RegistroSeismico : "deriva en (si exitoso)"
    IntentoAdquisicion }o--|| Usuario : "solicitado por"
    RegistroSeismico ||--|| Analisis : "da origen a"
    ModeloIA ||--|| Analisis : "utilizado en"
    Analisis ||--|| TensorEntradaCNN : "tiene un tensor"
    Usuario }o--|| Analisis : "solicita"
    Usuario }o--|| IntentoAdquisicion : "solicita"
    Usuario }o--|| HistorialOperacion : "ejecuta"
    Analisis }o--|| HistorialOperacion : "es auditado como"
    TensorEntradaCNN }o--|| HistorialOperacion : "es auditado como"
    RegistroSeismico }o--|| HistorialOperacion : "es auditado como"
    ModeloIA }o--|| HistorialOperacion : "es auditado como"
    Estacion }o--|| HistorialOperacion : "es auditado como"

    %% Relaciones genéricas de auditoría (no son FK directas en BD)
    %% HistorialOperacion usa ContentType + object_id (GenericForeignKey)
```

**Nota:** La relación genérica de `HistorialOperacion` se implementa mediante `ContentType` + `object_id` + `GenericForeignKey`, no mediante `ForeignKey` directa ni `GenericRelation` en los modelos auditados.

---

## 9. Migraciones y despliegue PostgreSQL

### 9.1 Base de datos

- Base de datos: `sismodetect`
- Servidor: PostgreSQL 18.7
- Usuario: `sismodetect_app`
- Host: `localhost`, Puerto: `5432`

### 9.2 Respaldo previo

Antes de aplicar las migraciones, se creó un respaldo completo en formato custom:

`backups/sismodetect_20261226_122937.backup` (32,833 bytes)

El respaldo se verificó mediante `pg_restore --list` y se conserva sin modificaciones.

### 9.3 Migraciones aplicadas

Ocho migraciones pendientes fueron aplicadas correctamente sobre `sismodetect`:

| Migración | Contenido |
|-----------|-----------|
| `catalogo.0001_initial` | Crea `Estacion` |
| `adquisicion.0001_initial` | Crea `IntentoAdquisicion` |
| `adquisicion.0002_...` | Elimina y recrea `adquisicion_intento_rechazo_coherente_estado`; añade `adquisicion_intento_tamano_no_negativo` |
| `analisis.0001_initial` | Crea `ModeloIA` |
| `analisis.0002_alter_modeloia_configuracion` | Altera `configuracion` (`editable=False`) |
| `analisis.0003_registroseismico` | Crea `RegistroSeismico` |
| `analisis.0004_analisis_tensorentradacnn` | Crea `Analisis` y `TensorEntradaCNN` + 8 restricciones |
| `cuentas.0002_historialoperacion` | Crea `HistorialOperacion` + 1 restricción + 2 índices |

**Total posterior: 27 migraciones aplicadas.** No quedan migraciones pendientes.

### 9.4 Tablas nuevas verificadas

| Tabla | Estado |
|-------|--------|
| `catalogo_estacion` | Presente |
| `adquisicion_intentoadquisicion` | Presente |
| `analisis_modeloia` | Presente |
| `analisis_registroseismico` | Presente |
| `analisis_analisis` | Presente |
| `analisis_tensorentradacnn` | Presente |
| `cuentas_historialoperacion` | Presente |

### 9.5 Comprobaciones

- `manage.py check`: sin problemas (0 silenced).
- `makemigrations --check --dry-run`: sin cambios pendientes.

### 9.6 Inventario de restricciones

| Tipo | Fase 3 | Preexistentes | Total |
|------|--------|---------------|-------|
| CHECK | 33 | 3 | 36 |
| UNIQUE | 4 | 7 | 11 |
| PK | 7 | 10 | 17 |
| FK | 9 | 9 | 18 |

Las 33 CHECK constraints de Fase 3 incluyen las dos restricciones auto-generadas por Django para campos `PositiveIntegerField`/`PositiveBigIntegerField` (`npts_check`, `tamano_bytes_check`).

La restricción `adquisicion_intento_rechazo_coherente_estado` se elimina y recrea en la migración `adquisicion.0002`; físicamente existe una sola instancia.

### 9.7 Nota sobre conservación de datos

Las ocho migraciones aplicadas son exclusivamente operaciones `CREATE MODEL` y `ADD CONSTRAINT` (con una `RemoveConstraint`+`AddConstraint` en `adquisicion.0002` que reemplaza una restricción por otra equivalente). Ninguna operación elimina, altera o borra datos existentes. Las tablas preexistentes (`auth_group`, `cuentas_usuario`, `django_admin_log`, etc.) conservan sus datos.

No existe una comparación histórica de conteos de registros antes y después del despliegue; por tanto, no se afirma conservación registro por registro de forma demostrada, aunque las operaciones de migración son de creación de esquema sin impacto sobre datos existentes.

---

## 10. Pruebas y auditorías

### 10.1 Pruebas por bloque

| Bloque | Modelo(s) | Cantidad | Tipo |
|--------|-----------|----------|------|
| 3.1 | `Estacion` | 23 | Memoria, BD, PostgreSQL |
| 3.2 | `IntentoAdquisicion` | 57 | Memoria, BD, PostgreSQL |
| 3.3 | `ModeloIA` | 70 | Memoria, BD, PostgreSQL |
| 3.3 + 3.4 | `ModeloIA` + `RegistroSeismico` | 95 | Acumulado |
| 3.5 | `Analisis` + `TensorEntradaCNN` | 192 | Acumulado |
| 3.6 | `HistorialOperacion` + servicio | 117 | Memoria, BD, PostgreSQL |

**Total de las dos verificaciones finales:** 309 pruebas (192 de análisis + 117 de cuentas/auditoría).

**Nota:** No se deben sumar todos los números anteriores como si fueran pruebas independientes. El total de 309 corresponde a los dos conjuntos acumulados finales ejecutados y verificados.

### 10.2 Auditoría final de cierre

La auditoría final de la Fase 3 no encontró hallazgos críticos ni importantes. Todas las comprobaciones de modelos, restricciones, relaciones e índices coinciden con el código de los modelos y las migraciones.

### 10.3 Auditoría post-despliegue

La auditoría post-despliegue verificó directamente en PostgreSQL:
- Conexión a `sismodetect` como `sismodetect_app` en PostgreSQL 18.7.
- 27 migraciones aplicadas, 0 pendientes.
- 7 tablas nuevas físicamente presentes.
- Columnas, tipos y nulabilidad coinciden con los modelos Django.
- Relaciones FK y políticas `on_delete` correctas.
- 30 CHECK constraints físicamente presentes (incluyendo `analisis_estado_coherente_resultado` y `cuentas_historialoperacion_accion_valida`).
- 2 índices explícitos de `HistorialOperacion` + 1 UniqueConstraint de `ModeloIA` + índices automáticos de FK.
- Inmutabilidad de modelos implementada en aplicación/ORM.
- Datos preexistentes conservados.

**No se encontraron hallazgos críticos ni importantes.**

---

## 11. Publicación en GitHub

### 11.1 Commit publicado

| Campo | Valor |
|-------|-------|
| Rama | `main` |
| Commit | `a54e385a251fa919c03b7390791d4cc930b1963c` |
| Mensaje | `Base de datos de SismoDetect` |
| Repositorio remoto | `https://github.com/Francisalejandro/SismoDetect.git` |

### 11.2 Archivos incluidos (43)

| Grupo | Cantidad | Descripción |
|-------|----------|-------------|
| Fase 3 | 20 | Modelos, pruebas, admin, migraciones, servicio de auditoría |
| Fase 2 | 23 | Servicios de adquisición, código CNN V1, pruebas de fase 2 |

**No se incluyeron:** documentación (`documentacion/`), respaldos (`backups/`), ni dependencias (`requirements/`).

---

## 12. Estado final y limitaciones

### 12.1 Completado

- Diseño aprobado de los seis bloques.
- Implementación de los modelos Django.
- Migraciones generadas y aplicadas en `sismodetect`.
- Pruebas y auditorías verificadas (sin hallazgos críticos ni importantes).
- Publicación de código y migraciones de las Fases 2 y 3 en GitHub.

### 12.2 No debe declararse completado sin evidencia

- Integración funcional completa de todos los modelos con los flujos reales del sistema.
- Integración de los puntos de autenticación con el servicio de auditoría.
- Flujos de adquisición y análisis de extremo a extremo utilizando la persistencia nueva.
- Cualquier funcionalidad futura no implementada.

El cierre técnico de la Fase 3 no equivale a certificar que toda la aplicación está integrada funcionalmente.

---

## 13. Declaración de cierre

La Fase 3 — Persistencia y gestión de datos de SismoDetect — queda **cerrada técnicamente** en su alcance de diseño, implementación de persistencia, despliegue estructural en PostgreSQL, validación mediante pruebas y auditorías, y publicación del código y migraciones de las Fases 2 y 3 en GitHub.

Las integraciones funcionales pendientes deben tratarse en los bloques o fases correspondientes, sin reabrir decisiones ya aprobadas salvo que aparezca una contradicción técnica demostrable.

---

## 14. Trabajo posterior

- Integración de vistas, URLs y templates para `HistorialOperacion` y los modelos de análisis en la interfaz web.
- Integración de los puntos de autenticación con `registrar_autenticacion` del servicio de auditoría.
- Flujos de adquisición y análisis de extremo a extremo utilizando la persistencia nueva.
- Posible ampliación del catálogo de acciones de auditoría (requiere nueva aprobación).

Estos elementos quedan pendientes para bloques o fases posteriores, sin reabrir decisiones ya aprobadas de la Fase 3.

---

*Documento generado exclusivamente a partir de inspección de código, migraciones, pruebas y informes de despliegue y auditoría del repositorio SismoDetect. No se modificó ningún archivo de código, configuración, migración ni base de datos durante la redacción de este documento.*
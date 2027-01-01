/* Propuesta C — selectores dependientes y validación de fechas.
 *
 * Proporciona:
 * 1. inicializarSelectoresDependientes: vincula red -> estación -> canal
 *    mediante peticiones AJAX a los endpoints del proyecto.
 * 2. inicializarValidacionFechas: valida que fecha_inicial <= fecha_final
 *    y que ninguna sea futura, en el lado del cliente. Soporta uno o dos
 *    pares de fechas.
 *
 * Toda la validación crítica se repite en el servidor (forms.py).
 */

(function () {
  "use strict";

  // ------------------------------------------------------------------
  // Utilidades DOM
  // ------------------------------------------------------------------

  function $(id) {
    return document.getElementById(id);
  }

  function limpiarSelect(select, textoPlaceholder, deshabilitar) {
    while (select.options.length > 0) {
      select.remove(0);
    }
    var opt = document.createElement("option");
    opt.value = "";
    opt.textContent = textoPlaceholder;
    select.appendChild(opt);
    select.value = "";
    select.disabled = Boolean(deshabilitar);
  }

  function mostrarSinOpciones(select, mensaje) {
    while (select.options.length > 0) {
      select.remove(0);
    }
    var opt = document.createElement("option");
    opt.value = "";
    opt.textContent = mensaje;
    opt.disabled = true;
    opt.selected = true;
    select.appendChild(opt);
    select.disabled = true;
  }

  function placeholderSelect(select, porDefecto) {
    return select.getAttribute("data-placeholder") || porDefecto;
  }

  function seleccionarValorSiExiste(select, valor) {
    if (!valor) {
      return false;
    }
    for (var i = 0; i < select.options.length; i++) {
      if (
        select.options[i].value === valor &&
        !select.options[i].disabled
      ) {
        select.value = valor;
        return true;
      }
    }
    return false;
  }

  function anadirOpcion(select, valor, texto) {
    var opt = document.createElement("option");
    opt.value = valor;
    opt.textContent = texto;
    select.appendChild(opt);
  }

  function mostrarMensajeError(input, mensaje) {
    // Eliminar mensaje previo si existe
    var contenedor = input.parentElement;
    var previo = contenedor.querySelector(".error-mensaje");
    if (previo) {
      previo.remove();
    }
    var span = document.createElement("span");
    span.className = "error-mensaje";
    span.style.color = "#c53030";
    span.style.fontSize = "0.85rem";
    span.style.marginTop = "4px";
    span.textContent = mensaje;
    contenedor.appendChild(span);
    input.setAttribute("aria-invalid", "true");
  }

  function limpiarMensajeError(input) {
    var contenedor = input.parentElement;
    var previo = contenedor.querySelector(".error-mensaje");
    if (previo) {
      previo.remove();
    }
    input.removeAttribute("aria-invalid");
  }

  // ------------------------------------------------------------------
  // Selectores dependientes: red -> estación -> canal
  // ------------------------------------------------------------------

  function cargarEstaciones(
    idRed,
    idCodigo,
    idCanal,
    urlEstaciones,
    urlCanales,
    conservarSeleccion
  ) {
    var redSelect = $(idRed);
    var codigoSelect = $(idCodigo);
    var canalSelect = $(idCanal);

    if (!redSelect || !codigoSelect || !canalSelect) {
      return;
    }

    var red = redSelect.value;
    var seleccionActual = conservarSeleccion ? codigoSelect.value : "";

    // Reiniciar selectores dependientes
    limpiarSelect(
      codigoSelect,
      placeholderSelect(codigoSelect, "Todas"),
      true
    );
    limpiarSelect(canalSelect, placeholderSelect(canalSelect, "Todas"), true);

    if (!red) {
      return;
    }

    fetch(urlEstaciones + "?red=" + encodeURIComponent(red), {
      credentials: "same-origin",
      headers: {
        "X-Requested-With": "XMLHttpRequest",
        Accept: "application/json",
      },
    })
      .then(function (respuesta) {
        if (!respuesta.ok) {
          throw new Error("Error al cargar estaciones");
        }
        return respuesta.json();
      })
      .then(function (datos) {
        var estaciones = datos.estaciones || [];
        if (estaciones.length === 0) {
          mostrarSinOpciones(
            codigoSelect,
            "Sin estaciones disponibles para esta red."
          );
          return;
        }
        estaciones.forEach(function (est) {
          anadirOpcion(codigoSelect, est.codigo, est.nombre || est.codigo);
        });
        codigoSelect.disabled = false;
        if (
          seleccionActual &&
          seleccionarValorSiExiste(codigoSelect, seleccionActual)
        ) {
          cargarCanales(
            idRed,
            idCodigo,
            idCanal,
            urlCanales,
            true
          );
        }
      })
      .catch(function (error) {
        console.error("Error cargando estaciones:", error);
        mostrarSinOpciones(
          codigoSelect,
          "No se pudieron cargar las estaciones."
        );
      });
  }

  function cargarCanales(
    idRed,
    idCodigo,
    idCanal,
    urlCanales,
    conservarSeleccion
  ) {
    var redSelect = $(idRed);
    var codigoSelect = $(idCodigo);
    var canalSelect = $(idCanal);

    if (!redSelect || !codigoSelect || !canalSelect) {
      return;
    }

    var red = redSelect.value;
    var codigo = codigoSelect.value;
    var seleccionActual = conservarSeleccion ? canalSelect.value : "";

    // Reiniciar selector de canal
    limpiarSelect(canalSelect, placeholderSelect(canalSelect, "Todas"), true);

    if (!red || !codigo) {
      return;
    }

    fetch(
      urlCanales + "?red=" + encodeURIComponent(red) + "&codigo=" + encodeURIComponent(codigo),
      {
        credentials: "same-origin",
        headers: {
          "X-Requested-With": "XMLHttpRequest",
          Accept: "application/json",
        },
      }
    )
      .then(function (respuesta) {
        if (!respuesta.ok) {
          throw new Error("Error al cargar canales");
        }
        return respuesta.json();
      })
      .then(function (datos) {
        var canales = datos.canales || [];
        if (canales.length === 0) {
          mostrarSinOpciones(
            canalSelect,
            "Sin canales disponibles para esta estación."
          );
          return;
        }
        canales.forEach(function (c) {
          anadirOpcion(canalSelect, c.canal, c.canal);
        });
        canalSelect.disabled = false;
        if (seleccionActual) {
          seleccionarValorSiExiste(canalSelect, seleccionActual);
        }
      })
      .catch(function (error) {
        console.error("Error cargando canales:", error);
        mostrarSinOpciones(
          canalSelect,
          "No se pudieron cargar los canales."
        );
      });
  }

  function inicializarSelectoresDependientes(
    idRed,
    idCodigo,
    idCanal,
    urlEstaciones,
    urlCanales
  ) {
    var redSelect = $(idRed);
    var codigoSelect = $(idCodigo);
    var canalSelect = $(idCanal);

    if (!redSelect || !codigoSelect || !canalSelect) {
      return;
    }

    // Cuando cambia la red, actualizar estaciones y limpiar canales
    redSelect.addEventListener("change", function () {
      cargarEstaciones(
        idRed,
        idCodigo,
        idCanal,
        urlEstaciones,
        urlCanales,
        false
      );
    });

    // Cuando cambia la estación, actualizar canales
    codigoSelect.addEventListener("change", function () {
      cargarCanales(idRed, idCodigo, idCanal, urlCanales, false);
    });

    // Cargar estaciones/canales iniciales si ya hay una red seleccionada
    // y el servidor no alcanzó a precargar las opciones dependientes.
    if (redSelect.value) {
      if (codigoSelect.options.length <= 1) {
        cargarEstaciones(
          idRed,
          idCodigo,
          idCanal,
          urlEstaciones,
          urlCanales,
          true
        );
      } else if (codigoSelect.value && canalSelect.options.length <= 1) {
        cargarCanales(idRed, idCodigo, idCanal, urlCanales, true);
      }
    }
  }

  // ------------------------------------------------------------------
  // Validación de fechas en el cliente
  // ------------------------------------------------------------------

  function validarRangoFechas(idDesde, idHasta, hoyStr) {
    var desde = $(idDesde);
    var hasta = $(idHasta);
    var valido = true;

    limpiarMensajeError(desde);
    limpiarMensajeError(hasta);

    if (desde.value && hasta.value && desde.value > hasta.value) {
      mostrarMensajeError(
        desde,
        "La fecha inicial no puede ser posterior a la fecha final."
      );
      valido = false;
    }

    if (desde.value && desde.value > hoyStr) {
      mostrarMensajeError(desde, "La fecha inicial no puede ser futura.");
      valido = false;
    }

    if (hasta.value && hasta.value > hoyStr) {
      mostrarMensajeError(hasta, "La fecha final no puede ser futura.");
      valido = false;
    }

    return valido;
  }

  function inicializarValidacionFechas(
    idFechaDesde1,
    idFechaHasta1,
    idFechaDesde2,
    idFechaHasta2
  ) {
    var desde1 = $(idFechaDesde1);
    var hasta1 = $(idFechaHasta1);
    var desde2 = idFechaDesde2 ? $(idFechaDesde2) : null;
    var hasta2 = idFechaHasta2 ? $(idFechaHasta2) : null;

    if (!desde1 || !hasta1) {
      return;
    }

    var hoy = new Date();
    hoy.setHours(0, 0, 0, 0);
    var hoyStr = hoy.toISOString().split("T")[0];

    // No permitir fechas futuras
    desde1.max = hoyStr;
    hasta1.max = hoyStr;
    if (desde2) {
      desde2.max = hoyStr;
    }
    if (hasta2) {
      hasta2.max = hoyStr;
    }

    function validar() {
      var valido = true;
      valido = validarRangoFechas(idFechaDesde1, idFechaHasta1, hoyStr) && valido;
      if (desde2 && hasta2) {
        valido =
          validarRangoFechas(idFechaDesde2, idFechaHasta2, hoyStr) && valido;
      }
      return valido;
    }

    [desde1, hasta1].forEach(function (el) {
      el.addEventListener("change", validar);
    });
    if (desde2) {
      desde2.addEventListener("change", validar);
    }
    if (hasta2) {
      hasta2.addEventListener("change", validar);
    }

    // Validar al enviar el formulario
    var form = desde1.closest("form");
    if (form) {
      form.addEventListener("submit", function (evento) {
        if (!validar()) {
          evento.preventDefault();
        }
      });
    }
  }

  // ------------------------------------------------------------------
  // Código de ubicación FDSN (estación + canal)
  // ------------------------------------------------------------------

  function cargarUbicaciones(
    idRed, idCodigo, idCanal, idUbicacion, idMensaje, urlUbicaciones
  ) {
    var redSelect = $(idRed);
    var codigoSelect = $(idCodigo);
    var canalSelect = $(idCanal);
    var ubicacionSelect = $(idUbicacion);
    var mensaje = $(idMensaje);

    if (!redSelect || !codigoSelect || !canalSelect || !ubicacionSelect) {
      return;
    }

    var red = redSelect.value;
    var codigo = codigoSelect.value;
    var canal = canalSelect ? canalSelect.value : "";

    while (ubicacionSelect.options.length > 0) {
      ubicacionSelect.remove(0);
    }
    if (mensaje) {
      mensaje.textContent = "";
    }
    ubicacionSelect.disabled = true;

    if (!red || !codigo) {
      return;
    }

    fetch(
      urlUbicaciones +
        "?red=" + encodeURIComponent(red) +
        "&codigo=" + encodeURIComponent(codigo) +
        "&canal=" + encodeURIComponent(canal),
      {
        credentials: "same-origin",
        headers: {
          "X-Requested-With": "XMLHttpRequest",
          Accept: "application/json",
        },
      }
    )
      .then(function (respuesta) {
        if (!respuesta.ok) {
          throw new Error("Error al cargar ubicaciones");
        }
        return respuesta.json();
      })
      .then(function (datos) {
        var locs = datos.ubicaciones || [];
        ubicacionSelect.disabled = false;
        if (locs.length === 0) {
          if (mensaje) {
            mensaje.textContent =
              "No hay códigos de ubicación disponibles para esta estación y canal.";
          }
          ubicacionSelect.disabled = true;
          return;
        }
        locs.forEach(function (loc) {
          anadirOpcion(ubicacionSelect, loc, loc);
        });
        if (locs.length === 1) {
          ubicacionSelect.value = locs[0];
        }
      })
      .catch(function (error) {
        console.error("Error cargando ubicaciones:", error);
        if (mensaje) {
          mensaje.textContent = "No se pudieron cargar los códigos de ubicación.";
        }
      });
  }

  function inicializarUbicacionFDSN(
    idRed, idCodigo, idCanal, idUbicacion, idMensaje, urlUbicaciones
  ) {
    var redSelect = $(idRed);
    var codigoSelect = $(idCodigo);
    var canalSelect = $(idCanal);
    var ubicacionSelect = $(idUbicacion);

    if (!redSelect || !codigoSelect || !canalSelect || !ubicacionSelect) {
      return;
    }

    codigoSelect.addEventListener("change", function () {
      cargarUbicaciones(
        idRed, idCodigo, idCanal, idUbicacion, idMensaje, urlUbicaciones
      );
    });

    canalSelect.addEventListener("change", function () {
      cargarUbicaciones(
        idRed, idCodigo, idCanal, idUbicacion, idMensaje, urlUbicaciones
      );
    });

    // Cargar ubicaciones iniciales si ya hay red y estación seleccionadas.
    if (redSelect.value && codigoSelect.value) {
      cargarUbicaciones(
        idRed, idCodigo, idCanal, idUbicacion, idMensaje, urlUbicaciones
      );
    }
  }

  // ------------------------------------------------------------------
  // Confirmación de fecha y hora (botón OK, sin ejecutar adquisición)
  // ------------------------------------------------------------------

  function inicializarConfirmacionFechas(
    idBtnOk, idInicio, idFin, idContenedor
  ) {
    var btn = $(idBtnOk);
    var inicio = $(idInicio);
    var fin = $(idFin);
    var contenedor = $(idContenedor);

    if (!btn || !inicio || !fin) {
      return;
    }

    var confirmado = false;

    function limpiarConfirmacion() {
      confirmado = false;
      if (contenedor) {
        contenedor.textContent = "";
        contenedor.className = "confirmacion-fechas";
      }
      btn.setAttribute("aria-pressed", "false");
    }

    function mostrarConfirmacion(mensaje, clase) {
      if (contenedor) {
        contenedor.textContent = mensaje;
        contenedor.className = "confirmacion-fechas " + (clase || "");
      }
      btn.setAttribute("aria-pressed", "true");
      confirmado = true;
    }

    function valoresValidos() {
      limpiarMensajeError(inicio);
      limpiarMensajeError(fin);
      var vInicio = inicio.value;
      var vFin = fin.value;
      if (!vInicio || !vFin) {
        mostrarMensajeError(inicio, "Ingrese ambas fechas y horas.");
        return false;
      }
      var dtInicio = new Date(vInicio);
      var dtFin = new Date(vFin);
      var ahora = new Date();
      if (isNaN(dtInicio.getTime()) || isNaN(dtFin.getTime())) {
        mostrarMensajeError(inicio, "Fecha u hora inválida.");
        return false;
      }
      if (dtInicio > dtFin) {
        mostrarMensajeError(inicio, "La fecha inicial debe ser anterior a la final.");
        return false;
      }
      if (dtInicio > ahora || dtFin > ahora) {
        mostrarMensajeError(fin, "Ninguna de las fechas puede ser futura.");
        return false;
      }
      return true;
    }

    btn.addEventListener("click", function () {
      if (valoresValidos()) {
        mostrarConfirmacion("Fechas y hora confirmadas", "ok");
      }
    });

    [inicio, fin].forEach(function (el) {
      el.addEventListener("change", limpiarConfirmacion);
      el.addEventListener("input", limpiarConfirmacion);
    });
  }

  // ------------------------------------------------------------------
  // Funciones existentes de ejecución de análisis
  // ------------------------------------------------------------------

  // ------------------------------------------------------------------
  // Ejecución de análisis por AJAX (reemplaza el envío síncrono
  // form.submit() que devolvía JSON crudo y navegaba fuera de la página).
  // ------------------------------------------------------------------

  function _obtenerTokenCsrf(form) {
    var input = form.querySelector('input[name="csrfmiddlewaretoken"]');
    return input ? input.value : "";
  }

  function _actualizarModeloGlobal(form) {
    var selector = document.getElementById("modelo_ia_global");
    if (selector) {
      var input = form.querySelector('input[name="modelo_ia_id"]');
      if (input) {
        input.value = selector.value;
      }
    }
  }

  function _resultadoContenedor(registroId, form) {
    var contenedor = document.getElementById("resultado-ejecutar-" + registroId);
    if (!contenedor) {
      contenedor = document.createElement("div");
      contenedor.id = "resultado-ejecutar-" + registroId;
      contenedor.className = "resultado-analisis";
      form.parentNode.insertBefore(contenedor, form.nextSibling);
    }
    return contenedor;
  }

  function _urlDetalleAnalisis(analisisId) {
    var base = document.getElementById("url-detalle-analisis-base");
    var plantilla = base ? base.value : "";
    if (!plantilla) {
      return "#";
    }
    return plantilla.replace(/\/0\//, "/" + analisisId + "/");
  }

  function _mostrarResultadoAnalisis(contenedor, exitoso, datos) {
    contenedor.innerHTML = "";
    contenedor.className = "resultado-analisis";

    var html = "";
    if (exitoso) {
      var clase = datos.clase || "—";
      var claseCss = clase === "SISMO" ? "c-tag.sismo" : "c-tag.ruido";
      html += '<div class="c-success">';
      html += '<h3>Análisis completado</h3>';
      html += '<p>La señal ha sido clasificada mediante CNN_V1.</p>';
      html += '<ul class="c-process">';
      html += '<li><strong>Identificador del análisis:</strong> ' + (datos.analisis_id || "—") + '</li>';
      html += '<li><strong>Clasificación:</strong> <span class="c-tag ' + claseCss + '">' + clase + '</span></li>';
      html += '<li><strong>Score:</strong> ' + (datos.score !== null && datos.score !== undefined ? datos.score : "—") + '</li>';
      html += '<li><strong>Estado:</strong> ' + (datos.estado || "—") + '</li>';
      html += '</ul>';
      html += '<div class="c-form-actions">';
      html += '<a href="' + _urlDetalleAnalisis(datos.analisis_id) + '" class="c-btn c-btn-primary c-btn-sm">Ver detalle del análisis</a>';
      html += '</div>';
      html += '</div>';
    } else if (datos.codigo_rechazo === "ANALISIS_YA_EXISTENTE") {
      // Ya existe un análisis para este registro: no es un fallo de ejecución,
      // es el resultado esperado de un reintento. Se recupera el análisis
      // existente y se ofrece abrir su ficha.
      html += '<div class="c-warning">';
      html += '<h3>Análisis ya existente</h3>';
      html += '<p>Este registro ya fue analizado previamente.</p>';
      html += '<ul class="c-process">';
      html += '<li><strong>Identificador del análisis:</strong> ' + (datos.analisis_id || "—") + '</li>';
      html += '<li><strong>Estado:</strong> ' + (datos.estado || "—") + '</li>';
      html += '<li><strong>Clasificación:</strong> ' + (datos.clase || "—") + '</li>';
      html += '</ul>';
      html += '<div class="c-form-actions">';
      html += '<a href="' + _urlDetalleAnalisis(datos.analisis_id) + '" class="c-btn c-btn-primary c-btn-sm">Ver ficha del análisis existente</a>';
      html += '</div>';
      html += '</div>';
    } else {
      html += '<div class="c-warning"><strong>El análisis no se pudo completar.</strong><br>' + (datos.error || "Error desconocido") + '</div>';
    }
    contenedor.innerHTML = html;
  }

  window.ejecutarAnalisisRegistro = async function (registroId) {
    var form = document.getElementById("form-ejecutar-" + registroId);
    if (!form) return;

    _actualizarModeloGlobal(form);

    var btn = form.querySelector('button[type="button"]');
    var contenedor = _resultadoContenedor(registroId, form);
    contenedor.innerHTML = "";

    // Bloqueo de doble clic: evitar envíos duplicados mientras hay una
    // petición en vuelo.
    if (form.dataset.ejecutando === "1") return;
    form.dataset.ejecutando = "1";

    if (btn) {
      btn.disabled = true;
      btn.textContent = "Ejecutando análisis...";
    }

    var datosForm = new FormData(form);

    fetch(form.action, {
      method: "POST",
      body: datosForm,
      headers: {
        "X-Requested-With": "XMLHttpRequest",
        "X-CSRFToken": _obtenerTokenCsrf(form),
        "Accept": "application/json",
      },
    })
      .then(function (respuesta) {
        // HTTP 409 significa que el análisis ya existe: no es un error de
        // ejecución, se devuelve el JSON para que la rama de datos lo procese
        // como "ya existente" (codigo_rechazo = "ANALISIS_YA_EXISTENTE").
        if (respuesta.status === 409) {
          return respuesta.json();
        }
        if (!respuesta.ok) {
          return respuesta.json().then(function (errorJson) {
            throw errorJson;
          });
        }
        return respuesta.json();
      })
      .then(function (datos) {
        if (datos.exitoso) {
          _mostrarResultadoAnalisis(contenedor, true, datos);
        } else {
          _mostrarResultadoAnalisis(contenedor, false, datos);
        }
      })
      .catch(function (error) {
        var mensaje = "Ocurrió un error inesperado al ejecutar el análisis.";
        if (error && error.error) {
          mensaje = error.error;
        }
        _mostrarResultadoAnalisis(contenedor, false, { error: mensaje });
      })
      .finally(function () {
        form.dataset.ejecutando = "0";
        if (btn) {
          btn.disabled = false;
          btn.textContent = "Ejecutar análisis";
        }
      });
  };

  window.ejecutarAnalisisSeleccionado = function () {
    // No hay mecanismo de selección de registros en la interfaz actual.
    // La ejecución de análisis se realiza individualmente por registro
    // mediante ejecutarAnalisisRegistro(registroId).
    // Esta función se mantiene como placeholder para futuras implementaciones
    // de selección masiva, pero no envía ningún formulario.
    return;
  };

  // ------------------------------------------------------------------
  // Consulta previa de disponibilidad IRIS/EarthScope
  // ------------------------------------------------------------------

  function inicializarConsultaPrevia(
    idBtn, idResultado, idRed, idCodigo, idCanal, idUbicacion,
    idInicio, idFin, urlConsultaPrevia
  ) {
    var btn = $(idBtn);
    var resultado = $(idResultado);
    var redSelect = $(idRed);
    var codigoSelect = $(idCodigo);
    var canalSelect = $(idCanal);
    var ubicacionSelect = $(idUbicacion);
    var inicioInput = $(idInicio);
    var finInput = $(idFin);

    if (!btn || !resultado) {
      return;
    }

    function limpiarResultado() {
      resultado.innerHTML = "";
      resultado.className = "consulta-previa-resultado";
    }

    function mostrarResultado(datos, clase) {
      limpiarResultado();
      resultado.className = "consulta-previa-resultado " + (clase || "");

      if (!datos || datos.disponible === false) {
        var html = "<h3>Sin datos disponibles</h3>";
        html += "<p>" + (datos && datos.motivo ? datos.motivo : "No se pudo consultar la disponibilidad.") + "</p>";
        if (datos && datos.tipo) {
          html += "<p class=\"micro\"><strong>Tipo:</strong> " + datos.tipo + "</p>";
        }
        resultado.innerHTML = html;
        return;
      }

      var html = "<h3>Disponibilidad confirmada</h3>";
      html += "<ul>";
      html += "<li><strong>Red:</strong> " + (datos.red || "—") + "</li>";
      html += "<li><strong>Estación:</strong> " + (datos.estacion || "—") + "</li>";
      html += "<li><strong>Canal:</strong> " + (datos.canal || "—") + "</li>";
      html += "<li><strong>Ubicación:</strong> " + (datos.ubicacion || "—") + "</li>";
      html += "<li><strong>Frecuencia de muestreo:</strong> " + (datos.frecuencia_muestreo !== null && datos.frecuencia_muestreo !== undefined ? datos.frecuencia_muestreo.toString() + " Hz" : "—") + "</li>";
      html += "<li><strong>Duración:</strong> " + (datos.duracion_segundos !== null && datos.duracion_segundos !== undefined ? datos.duracion_segundos.toString() + " s" : "—") + "</li>";
      html += "<li><strong>Muestras:</strong> " + (datos.cantidad_muestras !== null && datos.cantidad_muestras !== undefined ? datos.cantidad_muestras.toString() : "—") + "</li>";
      html += "<li><strong>Inicio (UTC):</strong> " + (datos.inicio_utc || "—") + "</li>";
      html += "<li><strong>Fin (UTC):</strong> " + (datos.fin_utc || "—") + "</li>";
      html += "<li><strong>Inicio datos (UTC):</strong> " + (datos.inicio_datos_utc || "—") + "</li>";
      html += "<li><strong>Fin datos (UTC):</strong> " + (datos.fin_datos_utc || "—") + "</li>";
      html += "<li><strong>Familia:</strong> " + (datos.familia || "—") + "</li>";
      html += "</ul>";

      if (datos.forma_onda_svg) {
        html += '<div class="forma-onda">';
        html += '<img src="' + datos.forma_onda_svg + '" alt="Forma de onda" style="max-width: 100%; height: auto; border: 1px solid var(--line); border-radius: 6px; background: #fff;">';
        html += "<p class=\"micro\">Visualización de la señal real recibida de IRIS/EarthScope.</p>";
        html += "</div>";
      }

      resultado.innerHTML = html;
    }

    function obtenerParametros() {
      var red = redSelect ? redSelect.value : "";
      var codigo = codigoSelect ? codigoSelect.value : "";
      var canal = canalSelect ? canalSelect.value : "";
      var ubicacion = ubicacionSelect ? ubicacionSelect.value : "00";
      var inicio = inicioInput ? inicioInput.value : "";
      var fin = finInput ? finInput.value : "";

      return {
        red: red,
        codigo: codigo,
        canal: canal,
        ubicacion: ubicacion,
        inicio_solicitado: inicio,
        fin_solicitado: fin,
      };
    }

    btn.addEventListener("click", function () {
      limpiarResultado();

      var params = obtenerParametros();
      if (!params.red || !params.codigo || !params.canal || !params.inicio_solicitado || !params.fin_solicitado) {
        mostrarResultado({
          disponible: false,
          tipo: "parametro_invalido",
          motivo: "Complete todos los campos: red, estación, canal, ubicación, fecha y hora inicial y final.",
        }, "error");
        return;
      }

      var query = "?red=" + encodeURIComponent(params.red) +
        "&codigo=" + encodeURIComponent(params.codigo) +
        "&canal=" + encodeURIComponent(params.canal) +
        "&ubicacion=" + encodeURIComponent(params.ubicacion) +
        "&inicio_solicitado=" + encodeURIComponent(params.inicio_solicitado) +
        "&fin_solicitado=" + encodeURIComponent(params.fin_solicitado);

      btn.disabled = true;
      btn.textContent = "Consultando...";
      resultado.innerHTML = '<p class="micro">Consultando IRIS/EarthScope...</p>';

      fetch(urlConsultaPrevia + query, {
        credentials: "same-origin",
        headers: {
          "X-Requested-With": "XMLHttpRequest",
          Accept: "application/json",
        },
      })
        .then(function (respuesta) {
          if (!respuesta.ok) {
            throw new Error("Error HTTP " + respuesta.status);
          }
          return respuesta.json();
        })
        .then(function (datos) {
          mostrarResultado(datos, datos.disponible ? "ok" : "error");
        })
        .catch(function (error) {
          console.error("Error en consulta previa:", error);
          mostrarResultado({
            disponible: false,
            tipo: "error_cliente",
            motivo: "No se pudo completar la consulta previa. Verifique los parámetros e intente nuevamente.",
          }, "error");
        })
        .finally(function () {
          btn.disabled = false;
          btn.textContent = "Consultar disponibilidad";
        });
    });
  }

  // Exportar funciones para uso en templates
  window.inicializarSelectoresDependientes = inicializarSelectoresDependientes;
  window.inicializarValidacionFechas = inicializarValidacionFechas;
  window.inicializarUbicacionFDSN = inicializarUbicacionFDSN;
  window.inicializarConfirmacionFechas = inicializarConfirmacionFechas;
  window.inicializarConsultaPrevia = inicializarConsultaPrevia;
})();

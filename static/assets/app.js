/* SismoClass — interacciones funcionales de la interfaz. */
(function () {
  "use strict";

  const header = document.querySelector(".c-header");
  const tabsToggle = document.querySelector(".c-tabs-toggle");
  if (header && tabsToggle) {
    tabsToggle.addEventListener("click", function () {
      const open = header.classList.toggle("nav-open");
      tabsToggle.setAttribute("aria-expanded", String(open));
      tabsToggle.textContent = open ? "Cerrar" : "Menú";
    });
  }

  const mapCanvas = document.querySelector(".c-map-canvas");
  if (mapCanvas) {
    const buttons = Array.from(document.querySelectorAll("[data-station]"));
    const fields = {
      name: document.getElementById("sel-name"),
      region: document.getElementById("sel-region"),
      red: document.getElementById("sel-red"),
      code: document.getElementById("sel-codigo"),
      coords: document.getElementById("sel-coords"),
      elevation: document.getElementById("sel-elevacion"),
      estado: document.getElementById("sel-estado"),
    };

    function selectStation(btn) {
      if (!btn) return;

      const stationId = btn.getAttribute("data-station");
      const red = btn.getAttribute("data-red") || "";
      const codigo = btn.getAttribute("data-codigo") || "";
      const nombre = btn.getAttribute("data-nombre") || "";
      const latitud = btn.getAttribute("data-latitud") || "";
      const longitud = btn.getAttribute("data-longitud") || "";
      const elevacion = btn.getAttribute("data-elevacion") || "—";
      const activa = btn.getAttribute("data-activa") || "Activa";

      buttons.forEach(function (b) {
        const on = b.getAttribute("data-station") === stationId;
        b.classList.toggle("is-selected", on);
        b.setAttribute("aria-pressed", String(on));
      });

      if (fields.name) fields.name.textContent = nombre;
      if (fields.region) fields.region.textContent = nombre;
      if (fields.red) fields.red.textContent = red;
      if (fields.code) fields.code.textContent = codigo;
      if (fields.coords) fields.coords.textContent = latitud + ", " + longitud;
      if (fields.elevation) fields.elevation.textContent = elevacion + " msnm";
      if (fields.estado) fields.estado.textContent = activa;
    }

    buttons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        selectStation(btn);
      });
    });

    // Seleccionar la primera estación si existen
    const firstBtn = buttons[0];
    if (firstBtn) {
      selectStation(firstBtn);
    }
  }

  // ------------------------------------------------------------------
  // Perfil: toggle de visibilidad de contraseña y formulario embebido
  // ------------------------------------------------------------------

  const btnTogglePassword = document.getElementById("btn-toggle-password");
  const formPassword = document.getElementById("form-cambiar-password");
  const btnCancelPassword = document.getElementById("btn-cancel-password");

  if (btnTogglePassword && formPassword) {
    btnTogglePassword.addEventListener("click", function () {
      const expanded = btnTogglePassword.getAttribute("aria-expanded") === "true";
      btnTogglePassword.setAttribute("aria-expanded", String(!expanded));
      formPassword.style.display = expanded ? "none" : "block";
      if (!expanded) {
        formPassword.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
  }

  if (btnCancelPassword && formPassword && btnTogglePassword) {
    btnCancelPassword.addEventListener("click", function () {
      formPassword.style.display = "none";
      btnTogglePassword.setAttribute("aria-expanded", "false");
    });
  }

  // Toggle mostrar/ocultar contraseña individualmente
  const togglePwButtons = document.querySelectorAll(".c-btn-toggle-pw");
  togglePwButtons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      const targetId = btn.getAttribute("data-target");
      const input = document.getElementById(targetId);
      if (!input) return;

      const showing = input.getAttribute("type") === "text";
      input.setAttribute("type", showing ? "password" : "text");
      btn.setAttribute("aria-label", showing ? "Ocultar contraseña" : "Mostrar contraseña");
      btn.textContent = showing ? "Ocultar" : "Mostrar";
    });
  });

  })();

"""Carga inicial idempotente de las estaciones verificadas de la red CW."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError
from django.db import connection

from apps.catalogo.carga import cargar_estaciones_verificadas
from apps.catalogo.metadatos_oficiales import (
    ESTACIONES_VERIFICADAS,
    FECHA_CONSULTA,
    URL_FDSN_CANALES,
    URL_FDSN_ESTACIONES,
)


class Command(BaseCommand):
    help = (
        "Incorpora al catálogo de desarrollo las cuatro estaciones CW "
        "verificadas en metadatos oficiales FDSN (CHIV, HLG, MARV, MASC). "
        "Es idempotente: evita duplicados por (red, codigo)."
    )

    def _verificar_conexion(self):
        """Comprueba explícitamente que la conexión sea PostgreSQL de desarrollo."""
        try:
            connection.ensure_connection()
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                cursor.fetchone()
        except Exception as exc:
            raise CommandError(
                "No se pudo establecer la conexión con la base de datos: "
                f"{exc}"
            ) from exc

        if connection.vendor != "postgresql":
            raise CommandError(
                "La carga solo está permitida sobre PostgreSQL de desarrollo. "
                f"Motor detectado: {connection.vendor}."
            )

        nombre = str(connection.settings_dict.get("NAME") or "")
        if not nombre or "test" in nombre.lower():
            raise CommandError(
                "La carga solo está permitida sobre la base de desarrollo. "
                f"Base detectada: {nombre!r}."
            )

        return {
            "motor": connection.vendor,
            "nombre": nombre,
            "usuario": connection.settings_dict.get("USER", ""),
            "host": connection.settings_dict.get("HOST", ""),
            "puerto": connection.settings_dict.get("PORT", ""),
        }

    def handle(self, *args, **options):
        info = self._verificar_conexion()
        self.stdout.write(
            "Conexión verificada: "
            f"{info['motor']} | base={info['nombre']} | "
            f"usuario={info['usuario']} | host={info['host']}:{info['puerto']}"
        )
        self.stdout.write(
            f"Metadatos oficiales consultados el {FECHA_CONSULTA}:"
        )
        self.stdout.write(f"  - Estaciones: {URL_FDSN_ESTACIONES}")
        self.stdout.write(f"  - Canales: {URL_FDSN_CANALES}")

        resultados = cargar_estaciones_verificadas()
        for red, codigo, accion in resultados:
            self.stdout.write(f"  {red} {codigo}: {accion}")

        total_verificadas = len(ESTACIONES_VERIFICADAS)
        creadas = sum(1 for _, _, accion in resultados if accion == "creada")
        actualizadas = sum(
            1 for _, _, accion in resultados if accion == "actualizada"
        )
        sin_cambios = sum(
            1 for _, _, accion in resultados if accion == "sin_cambios"
        )
        self.stdout.write(
            self.style.SUCCESS(
                f"Carga completada: {total_verificadas} estaciones verificadas "
                f"({creadas} creadas, {actualizadas} actualizadas, "
                f"{sin_cambios} sin cambios)."
            )
        )

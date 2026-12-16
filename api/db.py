"""Guarda en SQLite los datos introducidos y la predicción de cada consulta.

Se activa con GUARDAR_PREDICCIONES=true (por defecto) y el fichero se elige con DB_PATH.
No hay conexiones abiertas ni tareas en segundo plano: se abre una conexión por petición.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src.config import ROOT

ESQUEMA = """
CREATE TABLE IF NOT EXISTS predicciones (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    fecha         TEXT    NOT NULL,
    datos         TEXT    NOT NULL,   -- JSON con los datos del paciente
    probabilidad  REAL    NOT NULL,
    umbral        REAL    NOT NULL,
    prediccion    INTEGER NOT NULL,
    modelo        TEXT    NOT NULL
)
"""


def activado() -> bool:
    return os.getenv("GUARDAR_PREDICCIONES", "true").lower() in ("1", "true", "si", "yes")


def ruta_db() -> Path:
    ruta = Path(os.getenv("DB_PATH", ROOT / "data" / "predicciones.db"))
    return ruta if ruta.is_absolute() else ROOT / ruta


@contextmanager
def _conexion():
    ruta = ruta_db()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(ruta)
    try:
        con.execute(ESQUEMA)
        yield con
        con.commit()
    finally:
        con.close()


def guardar(datos: dict, probabilidad: float, umbral: float, prediccion: int, modelo: str) -> int:
    with _conexion() as con:
        cur = con.execute(
            "INSERT INTO predicciones (fecha, datos, probabilidad, umbral, prediccion, modelo) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), json.dumps(datos),
             probabilidad, umbral, prediccion, modelo),
        )
        return int(cur.lastrowid)


def ultimas(limite: int = 20) -> list[dict]:
    with _conexion() as con:
        con.row_factory = sqlite3.Row
        filas = con.execute("SELECT * FROM predicciones ORDER BY id DESC LIMIT ?", (limite,)).fetchall()
    return [{**dict(f), "datos": json.loads(f["datos"])} for f in filas]

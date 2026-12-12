"""Paquete del modelo: modelo + preprocesado + configuración.

Estructura de la carpeta:
    preprocesador.joblib   ColumnTransformer ajustado con train
    modelo.joblib          (scikit-learn)  o  modelo.keras  (Keras)
    config.json            nombre, tipo, umbral, columnas, métricas de validación...

Lo usan el entrenamiento (para guardar), la evaluación y la API (para cargar).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocesado import preparar_X


def guardar_paquete(carpeta, tipo: str, preprocesador, modelo, config: dict) -> Path:
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    for viejo in ("modelo.joblib", "modelo.keras"):
        (carpeta / viejo).unlink(missing_ok=True)
    joblib.dump(preprocesador, carpeta / "preprocesador.joblib")
    if tipo == "keras":
        modelo.save(carpeta / "modelo.keras")
    else:
        joblib.dump(modelo, carpeta / "modelo.joblib")
    config = {**config, "tipo": tipo}
    (carpeta / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False, default=str),
                                         encoding="utf-8")
    return carpeta


class Predictor:
    """Carga un paquete y predice a partir de un DataFrame con los datos de los pacientes."""

    def __init__(self, carpeta):
        carpeta = Path(carpeta)
        self.config = json.loads((carpeta / "config.json").read_text(encoding="utf-8"))
        self.umbral = float(self.config["umbral"])
        self.preprocesador = joblib.load(carpeta / "preprocesador.joblib")
        if self.config["tipo"] == "keras":
            import keras  # solo se carga TensorFlow si el modelo es una red

            self.modelo = keras.models.load_model(carpeta / "modelo.keras")
        else:
            self.modelo = joblib.load(carpeta / "modelo.joblib")

    def predecir_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = preparar_X(df, self.preprocesador)
        if self.config["tipo"] == "keras":
            return self.modelo.predict(X, verbose=0).ravel()
        return self.modelo.predict_proba(X)[:, 1]

    def predecir(self, df: pd.DataFrame) -> pd.DataFrame:
        proba = self.predecir_proba(df)
        return pd.DataFrame({"probabilidad": proba, "prediccion": (proba >= self.umbral).astype(int)})

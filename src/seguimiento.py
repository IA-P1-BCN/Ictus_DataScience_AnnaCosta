"""Registro de experimentos en MLflow.

Todos los runs registran los mismos parámetros generales y las mismas métricas
(METRICAS_RUN), para poder compararlos en la interfaz de MLflow.
"""
from __future__ import annotations

import os

import mlflow

from src.config import ROOT
from src.metricas import NOMBRES_METRICAS

EXPERIMENTO = "riesgo-ictus"

METRICAS_RUN = (
    [f"train_{m}" for m in NOMBRES_METRICAS]
    + [f"val_{m}" for m in NOMBRES_METRICAS]
    + ["umbral", "val_recall_umbral_05", "gap_auc_roc", "gap_recall"]
)


def configurar_mlflow(experimento: str = EXPERIMENTO) -> str:
    """Usa MLFLOW_TRACKING_URI si existe; si no, un SQLite en la raíz del repo."""
    uri = os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experimento) is None:
        mlflow.create_experiment(experimento, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(experimento)
    return uri


def registrar_run(nombre: str, params: dict, fila: dict, figuras=(), extra_metricas=(),
                  tags: dict | None = None, carpeta_artefactos=None) -> str:
    """Abre un run, registra parámetros, métricas, figuras y artefactos, y devuelve su id."""
    with mlflow.start_run(run_name=nombre) as run:
        mlflow.set_tags({"modelo": nombre, **(tags or {})})
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({m: float(fila[m]) for m in METRICAS_RUN})
        mlflow.log_metrics({m: float(fila[m]) for m in extra_metricas if m in fila})
        for figura in figuras:
            mlflow.log_artifact(str(figura), artifact_path="figuras")
        if carpeta_artefactos is not None:
            mlflow.log_artifacts(str(carpeta_artefactos), artifact_path="paquete_modelo")
        return run.info.run_id

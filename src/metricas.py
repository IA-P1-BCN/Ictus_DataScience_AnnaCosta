"""Métricas y elección del umbral de decisión.

Con un 5 % de positivos la accuracy no sirve: se mide siempre lo mismo en todos los
experimentos (recall, precisión, F1, AUC-ROC y AUC-PR de la clase 1).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import RECALL_OBJETIVO

NOMBRES_METRICAS = ["recall", "precision", "f1", "auc_roc", "auc_pr"]


def calcular_metricas(y_true, proba, umbral: float) -> dict[str, float]:
    """Métricas de la clase positiva con un umbral dado (AUC-ROC y AUC-PR no dependen del umbral)."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= umbral).astype(int)
    return {
        "recall": recall_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "auc_roc": roc_auc_score(y_true, proba),
        "auc_pr": average_precision_score(y_true, proba),
    }


def elegir_umbral(y_true, proba, recall_min: float = RECALL_OBJETIVO) -> float:
    """Umbral con la mayor precisión entre los que mantienen recall >= recall_min.

    Se calcula siempre sobre validación, nunca sobre test. Si hay empate en precisión
    se queda el umbral más alto (menos falsas alarmas).
    """
    precision, recall, umbrales = precision_recall_curve(y_true, proba)
    # precision_recall_curve devuelve un punto más que umbrales: se descarta el último
    precision, recall = precision[:-1], recall[:-1]
    validos = recall >= recall_min
    if not validos.any():
        return float(umbrales.min())
    mejor_precision = precision[validos].max()
    candidatos = umbrales[validos & np.isclose(precision, mejor_precision)]
    return float(candidatos.max())


def matriz_confusion(y_true, proba, umbral: float) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, (np.asarray(proba) >= umbral).astype(int),
                                      labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

import numpy as np
import pytest

from src.metricas import calcular_metricas, elegir_umbral, matriz_confusion
from src.modelos import pesos_clase, sobremuestrear

Y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 1])
PROBA = np.array([0.05, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.6, 0.7, 0.9])


def test_umbral_cumple_el_recall_minimo():
    umbral = elegir_umbral(Y, PROBA, recall_min=0.8)
    assert calcular_metricas(Y, PROBA, umbral)["recall"] >= 0.8


def test_umbral_es_el_mas_alto_posible_con_ese_recall():
    # Con recall >= 0.8 hay que capturar los 3 positivos: el corte más alto es 0.45
    assert elegir_umbral(Y, PROBA, recall_min=0.8) == pytest.approx(0.45)
    # Con recall >= 0.6 basta con dos positivos (0.7 y 0.9)
    assert elegir_umbral(Y, PROBA, recall_min=0.6) == pytest.approx(0.7)


def test_metricas_con_clasificador_perfecto():
    m = calcular_metricas([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)
    assert m == {"recall": 1.0, "precision": 1.0, "f1": 1.0, "auc_roc": 1.0, "auc_pr": 1.0}


def test_matriz_confusion():
    assert matriz_confusion(Y, PROBA, 0.45) == {"tn": 6, "fp": 1, "fn": 0, "tp": 3}


def test_pesos_clase_balanceados():
    y = np.array([0] * 95 + [1] * 5)
    pesos = pesos_clase(y)
    # la suma de pesos de cada clase queda igual
    assert 95 * pesos[0] == pytest.approx(5 * pesos[1])
    assert pesos_clase(y, factor=2)[1] == pytest.approx(2 * pesos[1])


def test_sobremuestreo_equilibra_y_no_toca_negativos():
    X = np.arange(100).reshape(-1, 1)
    y = np.array([0] * 90 + [1] * 10)
    X_s, y_s = sobremuestrear(X, y, proporcion=1.0)
    assert (y_s == 1).sum() == (y_s == 0).sum() == 90
    assert set(X_s[y_s == 1].ravel()) <= set(range(90, 100))

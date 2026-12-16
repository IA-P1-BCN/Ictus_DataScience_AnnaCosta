import numpy as np

from src.evaluar import calibrar_isotonica, calibrar_platt, intervalos_bootstrap
from src.metricas import NOMBRES_METRICAS, calcular_metricas

# 200 pacientes de juguete: 20 con ictus, que puntúan más alto de media
rng = np.random.default_rng(0)
Y = np.array([0] * 180 + [1] * 20)
PROBA = rng.uniform(0, 0.6, size=200) + Y * 0.3
UMBRAL = 0.5


def test_intervalos_bootstrap_estan_ordenados():
    intervalos = intervalos_bootstrap(Y, PROBA, UMBRAL, repeticiones=200)
    for metrica in NOMBRES_METRICAS:
        ic = intervalos[metrica]
        assert ic["ic_inferior"] <= ic["media"] <= ic["ic_superior"]


def test_intervalos_bootstrap_contienen_el_valor_medido():
    intervalos = intervalos_bootstrap(Y, PROBA, UMBRAL, repeticiones=200)
    medidas = calcular_metricas(Y, PROBA, UMBRAL)
    for metrica in NOMBRES_METRICAS:
        ic = intervalos[metrica]
        assert ic["ic_inferior"] <= medidas[metrica] <= ic["ic_superior"]


def test_intervalos_bootstrap_son_reproducibles():
    primera = intervalos_bootstrap(Y, PROBA, UMBRAL, repeticiones=100)
    segunda = intervalos_bootstrap(Y, PROBA, UMBRAL, repeticiones=100)
    assert primera == segunda


def test_platt_da_probabilidades_y_mantiene_el_orden():
    calibradas = calibrar_platt(Y, PROBA, PROBA)
    assert calibradas.min() >= 0
    assert calibradas.max() <= 1
    # Ordenando por la puntuación original, las calibradas nunca bajan
    orden = np.argsort(PROBA)
    assert np.all(np.diff(calibradas[orden]) >= 0)


def test_isotonica_da_probabilidades_y_no_baja():
    calibradas = calibrar_isotonica(Y, PROBA, PROBA)
    assert calibradas.min() >= 0
    assert calibradas.max() <= 1
    orden = np.argsort(PROBA)
    assert np.all(np.diff(calibradas[orden]) >= 0)

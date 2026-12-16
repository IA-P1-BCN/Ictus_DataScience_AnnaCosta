import numpy as np
import pytest

from src.modelos import crear_logreg
from src.paquete import Predictor, guardar_paquete
from src.preprocesado import cargar_datos, construir_preprocesador, dividir_datos, preparar_X, separar_xy

UMBRAL = 0.3


@pytest.fixture(scope="module")
def entrenado():
    """Regresión logística sencilla entrenada con el train real."""
    train, _, _ = dividir_datos(cargar_datos())
    X, y = separar_xy(train)
    preprocesador = construir_preprocesador().fit(X)
    modelo = crear_logreg().fit(preparar_X(X, preprocesador), y)
    return X, preprocesador, modelo


def test_paquete_guardado_predice_igual_que_el_modelo(entrenado, tmp_path):
    X, preprocesador, modelo = entrenado
    guardar_paquete(tmp_path, "sklearn", preprocesador, modelo, {"nombre": "prueba", "umbral": UMBRAL})

    predictor = Predictor(tmp_path)
    pacientes = X.head(20)
    esperado = modelo.predict_proba(preparar_X(pacientes, preprocesador))[:, 1]
    assert np.allclose(predictor.predecir_proba(pacientes), esperado)
    assert predictor.umbral == UMBRAL
    assert predictor.config["tipo"] == "sklearn"


def test_prediccion_respeta_el_umbral(entrenado, tmp_path):
    X, preprocesador, modelo = entrenado
    guardar_paquete(tmp_path, "sklearn", preprocesador, modelo, {"nombre": "prueba", "umbral": UMBRAL})

    resultado = Predictor(tmp_path).predecir(X.head(50))
    for _, fila in resultado.iterrows():
        if fila["probabilidad"] >= UMBRAL:
            assert fila["prediccion"] == 1
        else:
            assert fila["prediccion"] == 0

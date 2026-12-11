import numpy as np
import pandas as pd
import pytest

from src.preprocesado import (
    COLUMNAS,
    TARGET,
    cargar_datos,
    construir_preprocesador,
    dividir_datos,
    limpiar,
    preparar_X,
    separar_xy,
)

PACIENTE = {
    "gender": "Male",
    "age": 67.0,
    "hypertension": 0,
    "heart_disease": 1,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 228.69,
    "bmi": 36.6,
    "smoking_status": "formerly smoked",
}


@pytest.fixture(scope="module")
def datos():
    return cargar_datos()


@pytest.fixture(scope="module")
def preprocesador(datos):
    train, _, _ = dividir_datos(datos)
    X, _ = separar_xy(train)
    return construir_preprocesador().fit(X)


def test_cargar_datos_tiene_columnas_y_target(datos):
    assert set(COLUMNAS + [TARGET]).issubset(datos.columns)
    assert datos[TARGET].isin([0, 1]).all()


def test_division_es_estratificada_y_sin_solapes(datos):
    train, val, test = dividir_datos(datos)
    assert len(train) + len(val) + len(test) == len(datos)
    tasa = datos[TARGET].mean()
    for parte in (train, val, test):
        assert abs(parte[TARGET].mean() - tasa) < 0.005
    # 60 / 20 / 20
    assert abs(len(train) / len(datos) - 0.6) < 0.01


def test_division_es_reproducible(datos):
    a, _, _ = dividir_datos(datos)
    b, _, _ = dividir_datos(datos)
    pd.testing.assert_frame_equal(a, b)


def test_preparar_X_devuelve_matriz_numerica_sin_nulos(preprocesador):
    X = preparar_X(pd.DataFrame([PACIENTE]), preprocesador)
    assert X.shape == (1, 19)
    assert not np.isnan(X).any()


def test_categoria_desconocida_no_rompe(preprocesador):
    paciente = {**PACIENTE, "work_type": "Never_worked"}
    X = preparar_X(pd.DataFrame([paciente]), preprocesador)
    nombres = list(preprocesador.get_feature_names_out())
    columnas_work = [i for i, n in enumerate(nombres) if n.startswith("work_type_")]
    assert X[0, columnas_work].sum() == 0


def test_limpiar_falla_si_falta_una_columna():
    with pytest.raises(ValueError, match="Faltan columnas"):
        limpiar(pd.DataFrame([{k: v for k, v in PACIENTE.items() if k != "age"}]))


def test_limpiar_falla_con_valores_no_numericos():
    with pytest.raises(ValueError, match="nulos"):
        limpiar(pd.DataFrame([{**PACIENTE, "bmi": "alto"}]))

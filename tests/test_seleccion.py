import pandas as pd
import pytest

from src.train import elegir_modelo


def crear_tabla(filas: dict) -> pd.DataFrame:
    """Tabla de resultados de validación como la que monta train.py."""
    columnas = ["val_recall", "gap_auc_roc", "val_auc_pr", "complejidad"]
    return pd.DataFrame.from_dict(filas, orient="index", columns=columnas)


def test_elige_el_unico_que_cumple_la_regla():
    tabla = crear_tabla({
        "cumple": [0.85, 0.02, 0.20, 1],
        "poco_recall": [0.70, 0.01, 0.30, 1],
        "mucho_gap": [0.90, 0.10, 0.35, 3],
    })
    assert elegir_modelo(tabla) == "cumple"


def test_si_empatan_elige_el_mas_sencillo():
    # La red gana por menos de 0,01 de AUC-PR: se considera empate
    tabla = crear_tabla({
        "red": [0.82, 0.01, 0.250, 3],
        "logreg": [0.81, 0.01, 0.245, 1],
    })
    assert elegir_modelo(tabla) == "logreg"


def test_si_la_diferencia_es_clara_elige_el_mejor():
    tabla = crear_tabla({
        "red": [0.82, 0.01, 0.25, 3],
        "logreg": [0.81, 0.01, 0.20, 1],
    })
    assert elegir_modelo(tabla) == "red"


def test_falla_si_ninguno_cumple():
    tabla = crear_tabla({
        "poco_recall": [0.70, 0.01, 0.30, 1],
        "mucho_gap": [0.90, 0.10, 0.35, 3],
    })
    with pytest.raises(RuntimeError):
        elegir_modelo(tabla)

"""Entrena y compara los modelos.

Uso:  python -m src.train
"""
from __future__ import annotations

import warnings

import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import SEED
from src.metricas import NOMBRES_METRICAS, calcular_metricas, elegir_umbral
from src.modelos import crear_logreg, crear_random_forest
from src.preprocesado import cargar_datos, construir_preprocesador, dividir_datos, separar_xy

# La logística sin ponderar no predice ningún positivo con umbral 0,5 en la CV: es esperado
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

BASELINES = {
    "logreg": lambda: crear_logreg(class_weight=None),
    "logreg_balanced": lambda: crear_logreg(class_weight="balanced"),
    "random_forest_balanced": lambda: crear_random_forest(),
}


def validacion_cruzada(pipe, X, y, n_splits: int = 5) -> dict[str, float]:
    """Validación cruzada estratificada sobre train (umbral 0,5)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    res = cross_validate(pipe, X, y, cv=cv,
                         scoring=["recall", "precision", "f1", "roc_auc", "average_precision"])
    salida = {}
    for m in ["recall", "precision", "f1", "roc_auc", "average_precision"]:
        salida[f"cv_{m}_media"] = res[f"test_{m}"].mean()
        salida[f"cv_{m}_std"] = res[f"test_{m}"].std()
    return salida


def entrenar_baseline(nombre, train, val):
    X_train, y_train = separar_xy(train)
    X_val, y_val = separar_xy(val)
    pipe = Pipeline([("prep", construir_preprocesador()), ("modelo", BASELINES[nombre]())])
    cv = validacion_cruzada(pipe, X_train, y_train)
    pipe.fit(X_train, y_train)

    proba_train = pipe.predict_proba(X_train)[:, 1]
    proba_val = pipe.predict_proba(X_val)[:, 1]
    umbral = elegir_umbral(y_val, proba_val)
    fila = {"run": nombre, "umbral": umbral}
    for prefijo, y, p in [("train", y_train, proba_train), ("val", y_val, proba_val)]:
        for k, v in calcular_metricas(y, p, umbral).items():
            fila[f"{prefijo}_{k}"] = v
    fila["val_recall_umbral_05"] = calcular_metricas(y_val, proba_val, 0.5)["recall"]
    fila.update(cv)
    return pipe, fila


def main():
    datos = cargar_datos()
    train, val, _ = dividir_datos(datos)  # test no se toca aquí
    filas = [entrenar_baseline(nombre, train, val)[1] for nombre in BASELINES]
    tabla = pd.DataFrame(filas).set_index("run")
    cols = ["umbral", "val_recall_umbral_05"] + [f"val_{m}" for m in NOMBRES_METRICAS]
    print(tabla[cols].round(3).to_string())


if __name__ == "__main__":
    main()

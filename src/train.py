"""Entrena y compara los modelos.

Uso:  python -m src.train
"""
from __future__ import annotations

import json
import os
import tempfile
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import MAX_GAP, MODELOS_DIR, RECALL_OBJETIVO, REPORTS_DIR, SEED
from src.graficos import curvas_perdida
from src.paquete import guardar_paquete
from src.metricas import NOMBRES_METRICAS, calcular_metricas, elegir_umbral
from src.modelos import (crear_logreg, crear_random_forest, crear_red, entrenar_red,
                         pesos_clase, sobremuestrear)
from src.seguimiento import configurar_mlflow, registrar_run
from src.preprocesado import (COLUMNAS, cargar_datos, construir_preprocesador, dividir_datos,
                              separar_xy)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # menos ruido de TensorFlow en consola

# La logística sin ponderar no predice ningún positivo con umbral 0,5 en la CV: es esperado
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

BASELINES = {
    "logreg": lambda: crear_logreg(class_weight=None),
    "logreg_balanced": lambda: crear_logreg(class_weight="balanced"),
    "random_forest_balanced": lambda: crear_random_forest(),
}

# Configuraciones de la red neuronal que se comparan
# desbalance: "ninguno", "class_weight" (con factor extra para los positivos) o "sobremuestreo"
RED_BASE = dict(capas=(32, 16), dropout=0.0, l2=0.0, lr=1e-3, batch_size=64, epochs=200,
                paciencia=20, desbalance="ninguno", factor_pos=1.0)
REDES = {
    "red_simple": RED_BASE,
    "red_class_weight": {**RED_BASE, "desbalance": "class_weight"},
    "red_sobremuestreo": {**RED_BASE, "desbalance": "sobremuestreo"},
    # Sin early stopping ni regularización y con más neuronas: para ver el sobreajuste
    "red_sin_regularizar": {**RED_BASE, "capas": (128, 64), "epochs": 150, "paciencia": None,
                            "desbalance": "class_weight"},
    # Dropout + L2 + early stopping
    "red_regularizada": {**RED_BASE, "capas": (64, 32), "dropout": 0.3, "l2": 1e-3,
                         "desbalance": "class_weight"},
}



def red_optuna() -> dict | None:
    """Configuración de la mejor red encontrada por `python -m src.optimizar`, si existe."""
    ruta = REPORTS_DIR / "optuna_mejores_params.json"
    if not ruta.exists():
        return None
    p = json.loads(ruta.read_text(encoding="utf-8"))["params"]
    return {**RED_BASE, **p, "capas": tuple(p["capas"]), "desbalance": "class_weight"}


if red_optuna() is not None:
    REDES["red_optuna"] = red_optuna()

# Regla de selección (ver README): entre los modelos con recall de validación >= 0,80 y
# diferencia train-validación en AUC-ROC <= 5 puntos, el de mayor AUC-PR en validación.
# Si otro más sencillo queda a menos de TOLERANCIA_EMPATE, se elige el más sencillo.
TOLERANCIA_EMPATE = 0.01
COMPLEJIDAD = {"LogisticRegression": 1, "RandomForestClassifier": 2, "red_densa": 3}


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


def resumir(nombre, y_train, proba_train, y_val, proba_val) -> dict:
    """Las mismas métricas para todos los experimentos, con el umbral elegido en validación."""
    umbral = elegir_umbral(y_val, proba_val)
    fila = {"run": nombre, "umbral": umbral}
    for prefijo, y, p in [("train", y_train, proba_train), ("val", y_val, proba_val)]:
        for k, v in calcular_metricas(y, p, umbral).items():
            fila[f"{prefijo}_{k}"] = v
    fila["val_recall_umbral_05"] = calcular_metricas(y_val, proba_val, 0.5)["recall"]
    fila["gap_auc_roc"] = fila["train_auc_roc"] - fila["val_auc_roc"]
    fila["gap_recall"] = fila["train_recall"] - fila["val_recall"]
    return fila


def entrenar_baseline(nombre, train, val):
    X_train, y_train = separar_xy(train)
    X_val, y_val = separar_xy(val)
    pipe = Pipeline([("prep", construir_preprocesador()), ("modelo", BASELINES[nombre]())])
    cv = validacion_cruzada(pipe, X_train, y_train)
    pipe.fit(X_train, y_train)

    fila = resumir(nombre, y_train, pipe.predict_proba(X_train)[:, 1],
                   y_val, pipe.predict_proba(X_val)[:, 1])
    fila.update(cv)
    return pipe, fila


def entrenar_red_neuronal(nombre, cfg, train, val):
    X_train_df, y_train = separar_xy(train)
    X_val_df, y_val = separar_xy(val)
    prep = construir_preprocesador().fit(X_train_df)
    X_train, X_val = prep.transform(X_train_df), prep.transform(X_val_df)
    y_tr, y_va = y_train.to_numpy(), y_val.to_numpy()

    X_fit, y_fit, pesos = X_train, y_tr, None
    if cfg["desbalance"] == "class_weight":
        pesos = pesos_clase(y_tr, cfg["factor_pos"])
    elif cfg["desbalance"] == "sobremuestreo":
        X_fit, y_fit = sobremuestrear(X_train, y_tr)

    modelo = crear_red(X_train.shape[1], capas=cfg["capas"], dropout=cfg["dropout"],
                       l2=cfg["l2"], lr=cfg["lr"])
    historia = entrenar_red(modelo, X_fit, y_fit, X_val, y_va, epochs=cfg["epochs"],
                            batch_size=cfg["batch_size"], paciencia=cfg["paciencia"],
                            class_weight=pesos)

    proba_train = modelo.predict(X_train, verbose=0).ravel()
    proba_val = modelo.predict(X_val, verbose=0).ravel()
    fila = resumir(nombre, y_tr, proba_train, y_va, proba_val)
    fila["epocas"] = len(historia["loss"])
    fila["mejor_epoca"] = int(np.argmin(historia["val_loss"])) + 1
    fila["figura"] = curvas_perdida(historia, nombre)
    return (prep, modelo), fila, historia


def params_baseline(pipe) -> dict:
    modelo = pipe.named_steps["modelo"]
    claves = ["class_weight", "C", "max_iter", "n_estimators", "min_samples_leaf"]
    return {"tipo": "sklearn", "algoritmo": type(modelo).__name__,
            **{k: v for k, v in modelo.get_params().items() if k in claves}}


def params_red(cfg) -> dict:
    return {"tipo": "keras", "algoritmo": "red_densa", **cfg}


def elegir_modelo(tabla: pd.DataFrame) -> str:
    """Aplica la regla de selección sobre la tabla de resultados de validación."""
    tabla["cumple_regla"] = (tabla["val_recall"] >= RECALL_OBJETIVO) & (tabla["gap_auc_roc"].abs() <= MAX_GAP)
    candidatos = tabla[tabla["cumple_regla"]]
    if candidatos.empty:
        raise RuntimeError("Ningún modelo cumple la regla de selección")
    mejor = candidatos["val_auc_pr"].max()
    empatados = candidatos[candidatos["val_auc_pr"] >= mejor - TOLERANCIA_EMPATE]
    return empatados.sort_values(["complejidad", "val_auc_pr"], ascending=[True, False]).index[0]


def registrar_con_paquete(nombre, tipo, prep, modelo, params, fila, **kwargs) -> dict:
    """Registra el run en MLflow con su paquete (modelo + preprocesado + configuración)."""
    config = {
        "nombre": nombre,
        "umbral": fila["umbral"],
        "recall_objetivo": RECALL_OBJETIVO,
        "columnas": COLUMNAS,
        "params": params,
        "metricas_train": {k[6:]: fila[k] for k in fila if k.startswith("train_")},
        "metricas_validacion": {k[4:]: fila[k] for k in fila if k.startswith("val_")},
        "fecha_entrenamiento": datetime.now().isoformat(timespec="seconds"),
    }
    with tempfile.TemporaryDirectory() as tmp:
        guardar_paquete(tmp, tipo, prep, modelo, config)
        run_id = registrar_run(nombre, params, fila, carpeta_artefactos=tmp, **kwargs)
    config["mlflow_run_id"] = run_id
    return {"tipo": tipo, "prep": prep, "modelo": modelo, "config": config}


def main():
    print("MLflow:", configurar_mlflow())
    datos = cargar_datos()
    train, val, _ = dividir_datos(datos)  # test no se toca aquí

    filas, paquetes = [], {}
    for nombre in BASELINES:
        pipe, fila = entrenar_baseline(nombre, train, val)
        params = params_baseline(pipe)
        paquetes[nombre] = registrar_con_paquete(
            nombre, "sklearn", pipe.named_steps["prep"], pipe.named_steps["modelo"], params, fila,
            extra_metricas=[k for k in fila if k.startswith("cv_")], tags={"fase": "baseline"})
        filas.append({**fila, "algoritmo": params["algoritmo"]})

    for nombre, cfg in REDES.items():
        (prep, modelo), fila, _ = entrenar_red_neuronal(nombre, cfg, train, val)
        paquetes[nombre] = registrar_con_paquete(
            nombre, "keras", prep, modelo, params_red(cfg), fila, figuras=[fila["figura"]],
            extra_metricas=["epocas", "mejor_epoca"], tags={"fase": "red_neuronal"})
        filas.append({**fila, "algoritmo": "red_densa"})

    tabla = pd.DataFrame(filas).set_index("run")
    tabla["complejidad"] = tabla["algoritmo"].map(COMPLEJIDAD)
    elegido = elegir_modelo(tabla)
    tabla["seleccionado"] = tabla.index == elegido

    # Paquete del modelo final en modelos/ (es lo que carga la API)
    p = paquetes[elegido]
    guardar_paquete(MODELOS_DIR, p["tipo"], p["prep"], p["modelo"], p["config"])
    import mlflow
    mlflow.MlflowClient().set_tag(p["config"]["mlflow_run_id"], "seleccionado", "si")

    REPORTS_DIR.mkdir(exist_ok=True)
    tabla.drop(columns=["figura"], errors="ignore").round(4).to_csv(REPORTS_DIR / "experimentos.csv")

    cols = ["umbral", "val_recall_umbral_05"] + [f"val_{m}" for m in NOMBRES_METRICAS] + \
           ["gap_auc_roc", "cumple_regla"]
    print(tabla[cols].round(3).to_string())
    print(f"\nModelo elegido: {elegido} -> guardado en {MODELOS_DIR}")


if __name__ == "__main__":
    main()

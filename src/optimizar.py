"""Búsqueda de hiperparámetros de la red con Optuna.

Cada combinación se evalúa con validación cruzada estratificada (3 folds) **solo sobre train**:
validación queda libre para comparar la mejor red con el resto de modelos, y test no se toca.
Cada trial se registra en MLflow como run anidado dentro de "optuna_busqueda".

Uso:  python -m src.optimizar --trials 30
Después:  python -m src.train   (añade la red "red_optuna" con los mejores parámetros)
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.config import FIGURAS_DIR, REPORTS_DIR, SEED
from src.modelos import crear_red, entrenar_red, pesos_clase
from src.preprocesado import cargar_datos, construir_preprocesador, dividir_datos, separar_xy
from src.seguimiento import configurar_mlflow

warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

RUTA_MEJORES = REPORTS_DIR / "optuna_mejores_params.json"


def sugerir(trial: optuna.Trial) -> dict:
    """Espacio de búsqueda: arquitectura, regularización, optimizador y peso de los positivos."""
    n_capas = trial.suggest_int("n_capas", 1, 3)
    primera = trial.suggest_categorical("neuronas", [16, 32, 64, 128])
    return {
        "capas": tuple(max(primera // 2 ** i, 8) for i in range(n_capas)),  # embudo: 64 -> 32 -> 16
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "l2": trial.suggest_float("l2", 1e-5, 1e-2, log=True),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "factor_pos": trial.suggest_float("factor_pos", 0.5, 2.0),
    }


def objetivo(trial: optuna.Trial, X, y) -> float:
    import keras

    cfg = sugerir(trial)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    auc_pr, auc_roc, epocas = [], [], []
    with mlflow.start_run(run_name=f"trial_{trial.number:02d}", nested=True):
        mlflow.log_params({k: str(v) for k, v in cfg.items()})
        for paso, (i_tr, i_va) in enumerate(cv.split(X, y)):
            prep = construir_preprocesador().fit(X.iloc[i_tr])
            X_tr, X_va = prep.transform(X.iloc[i_tr]), prep.transform(X.iloc[i_va])
            y_tr, y_va = y[i_tr], y[i_va]
            modelo = crear_red(X_tr.shape[1], capas=cfg["capas"], dropout=cfg["dropout"],
                               l2=cfg["l2"], lr=cfg["lr"])
            hist = entrenar_red(modelo, X_tr, y_tr, X_va, y_va, epochs=200,
                                batch_size=cfg["batch_size"], paciencia=20,
                                class_weight=pesos_clase(y_tr, cfg["factor_pos"]))
            proba = modelo.predict(X_va, verbose=0).ravel()
            auc_pr.append(average_precision_score(y_va, proba))
            auc_roc.append(roc_auc_score(y_va, proba))
            epocas.append(len(hist["loss"]))
            keras.backend.clear_session()

            # Poda: si tras un fold va claramente peor que la mediana, se corta
            trial.report(float(np.mean(auc_pr)), paso)
            if trial.should_prune():
                mlflow.set_tag("estado", "podado")
                raise optuna.TrialPruned()

        mlflow.log_metrics({"cv_auc_pr": np.mean(auc_pr), "cv_auc_pr_std": np.std(auc_pr),
                            "cv_auc_roc": np.mean(auc_roc), "epocas_media": np.mean(epocas)})
    return float(np.mean(auc_pr))


def guardar_figuras(estudio: optuna.Study):
    FIGURAS_DIR.mkdir(parents=True, exist_ok=True)
    rutas = []
    ax = optuna.visualization.matplotlib.plot_optimization_history(estudio)
    ax.set_title("Optuna: AUC-PR (CV en train) por trial")
    rutas.append(FIGURAS_DIR / "optuna_historial.png")
    ax.figure.set_size_inches(8, 4)
    ax.figure.tight_layout()
    ax.figure.savefig(rutas[-1], dpi=110)
    plt.close(ax.figure)

    ax = optuna.visualization.matplotlib.plot_param_importances(estudio)
    ax.set_title("Optuna: importancia de cada hiperparámetro")
    rutas.append(FIGURAS_DIR / "optuna_importancia.png")
    ax.figure.set_size_inches(8, 4)
    ax.figure.tight_layout()
    ax.figure.savefig(rutas[-1], dpi=110)
    plt.close(ax.figure)
    return rutas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30)
    args = parser.parse_args()

    configurar_mlflow()
    train, _, _ = dividir_datos(cargar_datos())
    X, y = separar_xy(train)
    y = y.to_numpy()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    estudio = optuna.create_study(direction="maximize", study_name="red_ictus",
                                  sampler=optuna.samplers.TPESampler(seed=SEED),
                                  pruner=optuna.pruners.MedianPruner(n_startup_trials=8))
    with mlflow.start_run(run_name="optuna_busqueda") as padre:
        mlflow.set_tags({"fase": "optuna"})
        mlflow.log_params({"n_trials": args.trials, "objetivo": "AUC-PR media CV-3 en train"})
        estudio.optimize(lambda t: objetivo(t, X, y), n_trials=args.trials,
                         callbacks=[lambda e, t: print(f"trial {t.number:02d} {t.state.name:<8} "
                                                       f"{t.value if t.value is not None else '-'}")])
        mejor = estudio.best_trial
        cfg = sugerir(optuna.trial.FixedTrial(mejor.params))
        mlflow.log_metric("mejor_cv_auc_pr", mejor.value)
        mlflow.log_params({f"mejor_{k}": str(v) for k, v in cfg.items()})
        for ruta in guardar_figuras(estudio):
            mlflow.log_artifact(str(ruta), artifact_path="figuras")

    REPORTS_DIR.mkdir(exist_ok=True)
    salida = {"trial": mejor.number, "cv_auc_pr": mejor.value, "params": cfg,
              "mlflow_run_id": padre.info.run_id}
    RUTA_MEJORES.write_text(json.dumps(salida, indent=2), encoding="utf-8")
    print(f"\nMejor trial {mejor.number}: AUC-PR CV = {mejor.value:.3f}\n{cfg}")
    print(f"Guardado en {RUTA_MEJORES}")


if __name__ == "__main__":
    main()

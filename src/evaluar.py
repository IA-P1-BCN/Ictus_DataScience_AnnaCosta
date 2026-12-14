"""Evaluación final del modelo guardado en modelos/ sobre el conjunto de test.

El test se usa **una sola vez**, cuando el modelo y el umbral ya están elegidos con validación.
Nada de lo que sale de aquí se usa para volver a ajustar el modelo.

Uso:  python -m src.evaluar
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

from src.config import FIGURAS_DIR, MAX_GAP, MODELOS_DIR, REPORTS_DIR, SEED
from src.metricas import NOMBRES_METRICAS, calcular_metricas, matriz_confusion
from src.paquete import Predictor
from src.preprocesado import COLUMNAS, cargar_datos, dividir_datos, separar_xy
from src.seguimiento import configurar_mlflow


def importancia_permutacion(predictor, X: pd.DataFrame, y, repeticiones: int = 20) -> pd.DataFrame:
    """Cuánto cae el AUC-ROC al desordenar cada variable (sobre las columnas originales)."""
    rng = np.random.default_rng(SEED)
    base = roc_auc_score(y, predictor.predecir_proba(X))
    filas = []
    for col in COLUMNAS:
        caidas = []
        for _ in range(repeticiones):
            X_perm = X.copy()
            X_perm[col] = rng.permutation(X_perm[col].to_numpy())
            caidas.append(base - roc_auc_score(y, predictor.predecir_proba(X_perm)))
        filas.append({"variable": col, "caida_auc_media": np.mean(caidas), "caida_auc_std": np.std(caidas)})
    return pd.DataFrame(filas).sort_values("caida_auc_media", ascending=False).reset_index(drop=True)


def figura_matriz(y, proba, umbral, ruta):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(
        y, (proba >= umbral).astype(int), display_labels=["Sin ictus", "Ictus"],
        cmap="Reds", colorbar=False, ax=ax)
    ax.set_title(f"Matriz de confusión en test (umbral {umbral:.2f})")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def figura_curvas(y, proba, umbral, ruta):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    fpr, tpr, _ = roc_curve(y, proba)
    pred = proba >= umbral
    tpr_op = pred[y == 1].mean()
    fpr_op = pred[y == 0].mean()
    axes[0].plot(fpr, tpr, color="#c0392b", label=f"modelo (AUC = {roc_auc_score(y, proba):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="azar")
    axes[0].scatter([fpr_op], [tpr_op], color="k", zorder=3, label=f"umbral {umbral:.2f}")
    axes[0].set(xlabel="Tasa de falsos positivos", ylabel="Recall (tasa de verdaderos positivos)",
                title="Curva ROC (test)")
    axes[0].legend(loc="lower right")

    precision, recall, _ = precision_recall_curve(y, proba)
    prec_op = y[pred].mean() if pred.any() else 0
    axes[1].plot(recall, precision, color="#c0392b",
                 label=f"modelo (AUC-PR = {average_precision_score(y, proba):.3f})")
    axes[1].axhline(y.mean(), color="k", ls="--", lw=1, label=f"azar ({y.mean():.3f})")
    axes[1].scatter([tpr_op], [prec_op], color="k", zorder=3, label=f"umbral {umbral:.2f}")
    axes[1].set(xlabel="Recall", ylabel="Precisión", title="Curva precisión-recall (test)")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def figura_importancia(imp: pd.DataFrame, ruta):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    orden = imp.sort_values("caida_auc_media")
    ax.barh(orden["variable"], orden["caida_auc_media"], xerr=orden["caida_auc_std"], color="#34495e")
    ax.set_xlabel("Caída del AUC-ROC al permutar la variable")
    ax.set_title("Importancia de las variables (permutación en test)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def main():
    predictor = Predictor(MODELOS_DIR)
    umbral = predictor.umbral
    nombre = predictor.config["nombre"]
    print(f"Modelo: {nombre} · umbral {umbral:.3f} (elegido en validación)")

    train, val, test = dividir_datos(cargar_datos())
    tabla, probas = [], {}
    for conjunto, df in [("train", train), ("validacion", val), ("test", test)]:
        X, y = separar_xy(df)
        probas[conjunto] = (y.to_numpy(), predictor.predecir_proba(X))
        tabla.append({"conjunto": conjunto, **calcular_metricas(*probas[conjunto], umbral)})

    t = pd.DataFrame(tabla).set_index("conjunto")
    gap = (t.loc["train"] - t.loc["test"]).to_dict()
    alarmas = [m for m, v in gap.items() if abs(v) > MAX_GAP]
    y_test, p_test = probas["test"]

    FIGURAS_DIR.mkdir(parents=True, exist_ok=True)
    figura_matriz(y_test, p_test, umbral, FIGURAS_DIR / "matriz_confusion.png")
    figura_curvas(y_test, p_test, umbral, FIGURAS_DIR / "curvas_roc_pr.png")
    X_test, _ = separar_xy(test)
    imp = importancia_permutacion(predictor, X_test, y_test)
    figura_importancia(imp, FIGURAS_DIR / "importancia_variables.png")

    resultado = {
        "modelo": nombre,
        "umbral": umbral,
        "tabla": t.round(4).reset_index().to_dict(orient="records"),
        "gap_train_test": {k: round(v, 4) for k, v in gap.items()},
        "alarmas_gap_mayor_5_puntos": alarmas,
        "matriz_confusion_test": matriz_confusion(y_test, p_test, umbral),
        "importancia_variables": imp.round(4).to_dict(orient="records"),
        "n_test": int(len(y_test)),
        "positivos_test": int(y_test.sum()),
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "metricas_test.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")

    # Se registra también en MLflow, enlazado con el run del modelo elegido
    configurar_mlflow()
    with mlflow.start_run(run_name=f"evaluacion_test_{nombre}"):
        mlflow.set_tags({"fase": "evaluacion_test", "modelo": nombre,
                         "run_modelo": predictor.config.get("mlflow_run_id", "")})
        mlflow.log_param("umbral", umbral)
        mlflow.log_metrics({f"test_{m}": float(t.loc["test", m]) for m in NOMBRES_METRICAS})
        mlflow.log_metrics({f"gap_train_test_{m}": float(v) for m, v in gap.items()})
        for f in ["matriz_confusion.png", "curvas_roc_pr.png", "importancia_variables.png"]:
            mlflow.log_artifact(str(FIGURAS_DIR / f), artifact_path="figuras")
        mlflow.log_artifact(str(REPORTS_DIR / "metricas_test.json"))

    print(t.round(3).to_string())
    print("\nDiferencia train - test:", {k: round(v, 3) for k, v in gap.items()})
    print("Alarmas (> 5 puntos):", alarmas or "ninguna")
    print("Matriz de confusión (test):", resultado["matriz_confusion_test"])
    print("\nImportancia de variables:\n", imp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

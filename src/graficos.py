"""Gráficas que se guardan en reports/figuras."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # sin ventana: las figuras se guardan en disco
import matplotlib.pyplot as plt
import numpy as np

from src.config import FIGURAS_DIR


def curvas_perdida(historia: dict, nombre: str, carpeta=FIGURAS_DIR):
    """Pérdida y AUC-PR por época en train y validación; marca la mejor época."""
    carpeta.mkdir(parents=True, exist_ok=True)
    epocas = np.arange(1, len(historia["loss"]) + 1)
    mejor = int(np.argmin(historia["val_loss"])) + 1

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, metrica, titulo in [(axes[0], "loss", "Pérdida (binary cross-entropy)"),
                                (axes[1], "auc_pr", "AUC-PR")]:
        ax.plot(epocas, historia[metrica], label="train", color="#34495e")
        ax.plot(epocas, historia[f"val_{metrica}"], label="validación", color="#c0392b")
        ax.axvline(mejor, color="grey", ls="--", lw=1, label=f"mín. pérdida val. (época {mejor})")
        ax.set_xlabel("época")
        ax.set_title(titulo)
        ax.legend()
    fig.suptitle(nombre)
    fig.tight_layout()
    ruta = carpeta / f"curvas_perdida_{nombre}.png"
    fig.savefig(ruta, dpi=110)
    plt.close(fig)
    return ruta

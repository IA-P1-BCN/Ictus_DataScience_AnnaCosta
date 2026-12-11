"""Definición de los modelos que se comparan."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.config import SEED


def crear_logreg(class_weight=None, C: float = 1.0) -> LogisticRegression:
    return LogisticRegression(max_iter=1000, class_weight=class_weight, C=C, random_state=SEED)


def crear_random_forest(class_weight="balanced", min_samples_leaf: int = 20,
                        n_estimators: int = 300) -> RandomForestClassifier:
    # min_samples_leaf alto para que los árboles no memoricen los ~150 ictus de train
    return RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                                  class_weight=class_weight, n_jobs=-1, random_state=SEED)


# ---------------------------------------------------------------------------
# Red neuronal densa (Keras)
# ---------------------------------------------------------------------------

def crear_red(n_entradas: int, capas=(32, 16), dropout: float = 0.0, l2: float = 0.0,
              lr: float = 1e-3):
    """Red densa para clasificación binaria.

    - `capas`: neuronas de cada capa oculta (ReLU).
    - `dropout`: fracción de neuronas que se apagan en cada paso de entrenamiento.
    - `l2`: penalización L2 de los pesos (regularización).
    """
    import keras  # import local: la API solo carga TensorFlow si el modelo final es una red

    keras.utils.set_random_seed(SEED)
    regularizador = keras.regularizers.L2(l2) if l2 > 0 else None
    modelo = keras.Sequential([keras.Input(shape=(n_entradas,))])
    for neuronas in capas:
        modelo.add(keras.layers.Dense(neuronas, activation="relu",
                                      kernel_regularizer=regularizador))
        if dropout > 0:
            modelo.add(keras.layers.Dropout(dropout))
    modelo.add(keras.layers.Dense(1, activation="sigmoid"))
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc"), keras.metrics.AUC(curve="PR", name="auc_pr")],
    )
    return modelo


def pesos_clase(y, factor: float = 1.0) -> dict[int, float]:
    """Pesos 'balanced' (n / (2 · n_clase)); `factor` multiplica el peso de los positivos.

    Con un 5 % de ictus, cada positivo pesa ≈ 19 veces más que un negativo.
    """
    y = np.asarray(y)
    n, n_pos = len(y), int(y.sum())
    return {0: n / (2 * (n - n_pos)), 1: factor * n / (2 * n_pos)}


def sobremuestrear(X, y, proporcion: float = 1.0, seed: int = SEED):
    """Repite al azar pacientes con ictus hasta que haya `proporcion` positivos por cada negativo.

    Solo se aplica a train: validación y test conservan la proporción real.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    extra = rng.choice(pos, size=max(int(proporcion * len(neg)) - len(pos), 0), replace=True)
    idx = rng.permutation(np.concatenate([neg, pos, extra]))
    return X[idx], y[idx]


def entrenar_red(modelo, X_train, y_train, X_val, y_val, epochs: int = 200,
                 batch_size: int = 64, paciencia: int | None = 20, class_weight=None):
    """Entrena con EarlyStopping sobre la pérdida de validación.

    Si hay `class_weight`, la pérdida de validación se pondera igual que la de train
    para que las dos curvas sean comparables y el early stopping tenga sentido.
    Con `paciencia=None` se entrenan todas las épocas (para ver el sobreajuste).
    """
    import keras

    callbacks = []
    if paciencia is not None:
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=paciencia, restore_best_weights=True))
    validacion = (X_val, y_val)
    if class_weight is not None:
        validacion = (X_val, y_val, np.where(np.asarray(y_val) == 1, class_weight[1], class_weight[0]))
    historia = modelo.fit(
        X_train, y_train,
        validation_data=validacion,
        epochs=epochs, batch_size=batch_size, callbacks=callbacks,
        class_weight=class_weight, verbose=0,
    )
    return historia.history

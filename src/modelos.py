"""Definición de los modelos que se comparan."""
from __future__ import annotations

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


def entrenar_red(modelo, X_train, y_train, X_val, y_val, epochs: int = 200,
                 batch_size: int = 64, paciencia: int | None = 20):
    """Entrena con EarlyStopping sobre la pérdida de validación.

    Con `paciencia=None` se entrena todas las épocas (para ver el sobreajuste).
    """
    import keras

    callbacks = []
    if paciencia is not None:
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=paciencia, restore_best_weights=True))
    historia = modelo.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=batch_size, callbacks=callbacks, verbose=0,
    )
    return historia.history

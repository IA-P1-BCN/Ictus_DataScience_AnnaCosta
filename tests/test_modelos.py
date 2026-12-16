import numpy as np

from src.modelos import crear_red, entrenar_red, pesos_clase

# Datos de juguete: 100 pacientes con 4 variables, 10 con ictus
rng = np.random.default_rng(0)
X = rng.normal(size=(100, 4)).astype("float32")
Y = np.array([0] * 90 + [1] * 10)


def test_red_entrena_y_predice_probabilidades():
    modelo = crear_red(n_entradas=4, capas=(8,), dropout=0.2, l2=0.001)
    historia = entrenar_red(modelo, X, Y, X, Y, epochs=2, batch_size=32,
                            class_weight=pesos_clase(Y))
    # Se guarda la pérdida de train y de validación de cada época
    assert len(historia["loss"]) == 2
    assert len(historia["val_loss"]) == 2

    proba = modelo.predict(X, verbose=0).ravel()
    assert len(proba) == 100
    assert proba.min() >= 0
    assert proba.max() <= 1

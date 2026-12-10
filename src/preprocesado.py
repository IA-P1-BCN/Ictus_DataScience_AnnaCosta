"""Preprocesado del Stroke Dataset.

El mismo código lo usan el notebook, el entrenamiento y la API, para que un paciente
se transforme exactamente igual al entrenar que al predecir.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DATA_PATH, SEED, TEST_SIZE, VAL_SIZE

TARGET = "stroke"
NUMERICAS = ["age", "avg_glucose_level", "bmi"]
BINARIAS = ["hypertension", "heart_disease"]
CATEGORICAS = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
COLUMNAS = NUMERICAS + BINARIAS + CATEGORICAS

# Valores válidos de cada categórica (los que hay en el dataset)
CATEGORIAS = {
    "gender": ["Female", "Male"],
    "ever_married": ["No", "Yes"],
    "work_type": ["Govt_job", "Private", "Self-employed", "children"],
    "Residence_type": ["Rural", "Urban"],
    "smoking_status": ["Unknown", "formerly smoked", "never smoked", "smokes"],
}


def cargar_datos(ruta=DATA_PATH) -> pd.DataFrame:
    """Lee el CSV y lo devuelve limpio."""
    return limpiar(pd.read_csv(ruta))


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    """Comprueba las columnas y deja los tipos homogéneos.

    Lanza ValueError si falta alguna columna o hay nulos en las que se usan.
    """
    faltan = [c for c in COLUMNAS if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas: {faltan}")

    df = df.copy()
    for col in CATEGORICAS:
        df[col] = df[col].astype(str).str.strip()
    for col in NUMERICAS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in BINARIAS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    nulos = df[COLUMNAS].isna().sum()
    if nulos.any():
        raise ValueError(f"Hay valores nulos o no numéricos: {nulos[nulos > 0].to_dict()}")
    df[BINARIAS] = df[BINARIAS].astype(int)
    if TARGET in df.columns:
        df[TARGET] = df[TARGET].astype(int)
    return df


def construir_preprocesador() -> ColumnTransformer:
    """Escala las numéricas, deja las binarias y codifica las categóricas con one-hot."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAS),
            ("bin", "passthrough", BINARIAS),
            ("cat", OneHotEncoder(categories=[CATEGORIAS[c] for c in CATEGORICAS],
                                  handle_unknown="ignore", sparse_output=False), CATEGORICAS),
        ],
        verbose_feature_names_out=False,
    )


def separar_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[COLUMNAS], df[TARGET]


def preparar_X(df: pd.DataFrame, preprocesador: ColumnTransformer):
    """Recibe un DataFrame con los datos de los pacientes y devuelve X listo para el modelo.

    El preprocesador tiene que estar ya ajustado (con los datos de train).
    """
    return preprocesador.transform(limpiar(df)[COLUMNAS])


def dividir_datos(df: pd.DataFrame, seed: int = SEED):
    """División estratificada en train / validación / test (60 / 20 / 20).

    - train: ajustar el preprocesado y entrenar.
    - validación: elegir modelo, umbral y early stopping.
    - test: evaluación final, se mira una sola vez.
    """
    resto, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=seed)
    val_relativo = VAL_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(resto, test_size=val_relativo, stratify=resto[TARGET],
                                  random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)

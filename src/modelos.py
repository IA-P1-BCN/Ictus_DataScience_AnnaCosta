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

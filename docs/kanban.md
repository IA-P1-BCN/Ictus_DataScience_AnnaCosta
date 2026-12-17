# Tablero Kanban

El tablero vive en GitHub Projects (columnas *Backlog → To do → In progress → Review → Done*).
Este fichero es una copia del estado del tablero para tenerlo junto al código.

Cada tarjeta corresponde a una rama `feature/...` que se integra en `dev` con una merge;
`dev` se integra en `main` cuando un hito está terminado.

## Hito 1 · Repositorio, EDA y baseline

| Tarjeta | Rama | Estado |
|---|---|---|
| Crear repo, estructura y requirements | `main` | Done |
| Tablero Kanban | `dev` | Done |
| EDA: target, nulos, variables relacionadas | `feature/eda` | Done |
| Preprocesado reutilizable (`src/preprocesado.py`) | `feature/preprocesado` | Done |
| Split train / validación / test estratificado | `feature/preprocesado` | Done |
| Baseline: regresión logística + validación cruzada | `feature/baseline` | Done |

## Hito 2 · Red neuronal

| Tarjeta | Rama | Estado |
|---|---|---|
| Red densa con Keras | `feature/red-neuronal` | Done |
| Desbalance: `class_weight`, sobremuestreo, umbral | `feature/red-neuronal` | Done |
| Regularización: Dropout, L2, EarlyStopping, curvas de pérdida | `feature/red-neuronal` | Done |

## Hito 3 · MLflow

| Tarjeta | Rama | Estado |
|---|---|---|
| Registrar experimentos (parámetros, métricas fijas, paquete del modelo) | `feature/mlflow` | Done |
| Ajuste de hiperparámetros con Optuna | `feature/optuna` | Done |
| Regla de selección del modelo final | `feature/mlflow` | Done |

## Hito 4 · Modelo usable

| Tarjeta | Rama | Estado |
|---|---|---|
| Evaluación final en test (una sola vez) | `feature/evaluacion` | Done |
| API FastAPI: `/health` y `/predict` | `feature/api` | Done |
| Formulario web para la demo | `feature/api` | Done |
| Tests con pytest (preprocesado, métricas, endpoint) | `feature/tests` | Done |
| Dockerfile de la API | `feature/docker` | Done |
| Guardar entradas y predicciones en SQLite | `feature/bd-predicciones` | Done |

## Hito 5 · Entrega

| Tarjeta | Rama | Estado |
|---|---|---|
| README e informe de rendimiento | `feature/informe` | Done |
| Ensayar la demo | — | To do |
| Despliegue público (Render) | `main` | Done |

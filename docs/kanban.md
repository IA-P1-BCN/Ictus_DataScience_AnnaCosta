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
| EDA: target, nulos, variables relacionadas | `feature/eda` | In progress |
| Preprocesado reutilizable (`src/preprocesado.py`) | `feature/preprocesado` | To do |
| Split train / validación / test estratificado | `feature/preprocesado` | To do |
| Baseline: regresión logística + validación cruzada | `feature/baseline` | To do |

## Hito 2 · Red neuronal

| Tarjeta | Rama | Estado |
|---|---|---|
| Red densa con Keras | `feature/red-neuronal` | To do |
| Desbalance: `class_weight`, sobremuestreo, umbral | `feature/red-neuronal` | To do |
| Regularización: Dropout, L2, EarlyStopping, curvas de pérdida | `feature/red-neuronal` | To do |

## Hito 3 · MLflow

| Tarjeta | Rama | Estado |
|---|---|---|
| Registrar experimentos (parámetros, métricas fijas, paquete del modelo) | `feature/mlflow` | To do |
| Ajuste de hiperparámetros con Optuna | `feature/optuna` | To do |
| Regla de selección del modelo final | `feature/mlflow` | To do |

## Hito 4 · Modelo usable

| Tarjeta | Rama | Estado |
|---|---|---|
| Evaluación final en test (una sola vez) | `feature/evaluacion` | To do |
| API FastAPI: `/health` y `/predict` | `feature/api` | To do |
| Formulario web para la demo | `feature/api` | To do |
| Tests con pytest (preprocesado, métricas, endpoint) | `feature/tests` | To do |
| Dockerfile de la API | `feature/docker` | To do |
| Guardar entradas y predicciones en SQLite | `feature/bd-predicciones` | To do |

## Hito 5 · Entrega

| Tarjeta | Rama | Estado |
|---|---|---|
| README e informe de rendimiento | `feature/informe` | To do |
| Ensayar la demo | — | To do |
| Despliegue público (Render) | — | Backlog |

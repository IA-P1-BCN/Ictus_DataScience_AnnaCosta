# Riesgo de ictus: redes neuronales y MLOps

Prototipo para el hospital F5: recibe los datos de un paciente antes de la consulta y lo clasifica
según si su perfil se parece al de los pacientes que han sufrido un ictus.

> El dataset dice si cada paciente **tuvo** un ictus, no lo que le pasó después.
> Es un ejercicio de clasificación, no una predicción de riesgo futuro.

## Estructura

```
├── data/          # stroke_dataset.csv
├── notebooks/     # EDA y modelos
├── src/           # preprocesado, entrenamiento y evaluación
├── api/           # API con FastAPI
├── modelos/       # modelo, preprocesado y configuración
├── tests/
└── docs/          # tablero Kanban
```

## Puesta en marcha

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

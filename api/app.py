"""API del prototipo de riesgo de ictus.

Arranque local:  uvicorn api.app:app --reload
Documentación interactiva: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from api import db
from src.config import ROOT
from src.paquete import Predictor

STATIC = Path(__file__).parent / "static"
MODELO_DIR = Path(os.getenv("MODELO_DIR", ROOT / "modelos"))

log = logging.getLogger("api")

AVISO = ("Prototipo académico de clasificación. No es un diagnóstico ni una predicción de riesgo "
         "futuro: la decisión clínica corresponde al médico.")


class Paciente(BaseModel):
    """Datos del paciente, con los mismos nombres y valores que el dataset."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "gender": "Male", "age": 67, "hypertension": 0, "heart_disease": 1, "ever_married": "Yes",
        "work_type": "Private", "Residence_type": "Urban", "avg_glucose_level": 228.69,
        "bmi": 36.6, "smoking_status": "formerly smoked",
    }})

    gender: Literal["Male", "Female"]
    age: float = Field(ge=0, le=120, description="Edad en años")
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(ge=40, le=400, description="Glucosa media en sangre (mg/dL)")
    bmi: float = Field(ge=10, le=80, description="Índice de masa corporal")
    smoking_status: Literal["never smoked", "formerly smoked", "smokes", "Unknown"]


class Prediccion(BaseModel):
    probabilidad: float = Field(description="Salida del modelo entre 0 y 1")
    umbral: float = Field(description="Umbral elegido en validación")
    prediccion: Literal[0, 1]
    clasificacion: Literal["riesgo alto", "riesgo bajo"]
    modelo: str
    aviso: str
    id_registro: int | None = Field(default=None, description="Id en la base de datos, si se guarda")


estado: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # El modelo se carga una vez al arrancar, no en cada petición
    estado["predictor"] = Predictor(MODELO_DIR)
    yield
    estado.clear()


app = FastAPI(title="Riesgo de ictus · Hospital F5", version="1.0.0", lifespan=lifespan,
              description="Clasifica a un paciente según si su perfil se parece al de los pacientes "
                          "que han sufrido un ictus. " + AVISO)


@app.get("/health")
def health():
    """Comprobación de vida: no carga nada ni consulta ninguna base de datos."""
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def inicio():
    return FileResponse(STATIC / "index.html")


@app.get("/modelo")
def info_modelo():
    """Qué modelo está cargado, con qué umbral y sus métricas de validación."""
    cfg = estado["predictor"].config
    return {k: cfg.get(k) for k in ["nombre", "tipo", "umbral", "recall_objetivo",
                                     "metricas_validacion", "fecha_entrenamiento"]}


@app.post("/predict", response_model=Prediccion)
def predict(paciente: Paciente):
    predictor: Predictor = estado["predictor"]
    try:
        resultado = predictor.predecir(pd.DataFrame([paciente.model_dump()])).iloc[0]
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    pred = int(resultado["prediccion"])
    salida = Prediccion(
        probabilidad=round(float(resultado["probabilidad"]), 4),
        umbral=round(predictor.umbral, 4),
        prediccion=pred,
        clasificacion="riesgo alto" if pred == 1 else "riesgo bajo",
        modelo=predictor.config["nombre"],
        aviso=AVISO,
    )
    if db.activado():
        try:
            salida.id_registro = db.guardar(paciente.model_dump(), salida.probabilidad, salida.umbral,
                                            salida.prediccion, salida.modelo)
        except Exception:  # un fallo al guardar no debe impedir devolver la predicción
            log.exception("No se pudo guardar la predicción")
    return salida


@app.get("/predicciones")
def predicciones(limite: int = Query(20, ge=1, le=500)):
    """Últimas consultas guardadas (datos introducidos y predicción)."""
    if not db.activado():
        raise HTTPException(status_code=404, detail="El guardado de predicciones está desactivado")
    return db.ultimas(limite)

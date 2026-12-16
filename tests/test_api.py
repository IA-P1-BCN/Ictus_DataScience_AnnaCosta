import pytest
from fastapi.testclient import TestClient

from api.app import app

PACIENTE = {
    "gender": "Male",
    "age": 67,
    "hypertension": 0,
    "heart_disease": 1,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 228.69,
    "bmi": 36.6,
    "smoking_status": "formerly smoked",
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    # Base de datos temporal: los tests no escriben en data/predicciones.db
    mp = pytest.MonkeyPatch()
    mp.setenv("GUARDAR_PREDICCIONES", "true")
    mp.setenv("DB_PATH", str(tmp_path_factory.mktemp("db") / "test.db"))
    with TestClient(app) as c:  # el `with` ejecuta el arranque (carga del modelo)
        yield c
    mp.undo()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_devuelve_probabilidad_y_clase(client):
    r = client.post("/predict", json=PACIENTE)
    assert r.status_code == 200
    cuerpo = r.json()
    assert 0 <= cuerpo["probabilidad"] <= 1
    assert cuerpo["prediccion"] in (0, 1)
    assert cuerpo["prediccion"] == int(cuerpo["probabilidad"] >= cuerpo["umbral"])
    assert cuerpo["clasificacion"] in ("riesgo alto", "riesgo bajo")


def test_paciente_mayor_con_factores_puntua_mas_que_un_nino(client):
    nino = {**PACIENTE, "age": 8, "heart_disease": 0, "ever_married": "No", "work_type": "children",
            "avg_glucose_level": 85, "bmi": 18, "smoking_status": "Unknown"}
    p_mayor = client.post("/predict", json=PACIENTE).json()["probabilidad"]
    p_nino = client.post("/predict", json=nino).json()["probabilidad"]
    assert p_mayor > p_nino


@pytest.mark.parametrize("cambio", [
    {"age": -3},
    {"bmi": 200},
    {"gender": "Otro"},
    {"hypertension": 2},
    {"smoking_status": "a veces"},
])
def test_predict_rechaza_datos_invalidos(client, cambio):
    r = client.post("/predict", json={**PACIENTE, **cambio})
    assert r.status_code == 422


def test_predict_rechaza_si_falta_un_campo(client):
    incompleto = {k: v for k, v in PACIENTE.items() if k != "age"}
    assert client.post("/predict", json=incompleto).status_code == 422


def test_info_modelo(client):
    r = client.get("/modelo")
    assert r.status_code == 200
    assert 0 < r.json()["umbral"] < 1


def test_formulario_web(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Riesgo de ictus" in r.text


def test_predict_se_guarda_en_la_base_de_datos(client):
    r = client.post("/predict", json=PACIENTE)
    id_registro = r.json()["id_registro"]
    assert id_registro is not None
    ultimas = client.get("/predicciones", params={"limite": 5}).json()
    assert ultimas[0]["id"] == id_registro
    assert ultimas[0]["datos"] == PACIENTE
    assert ultimas[0]["probabilidad"] == r.json()["probabilidad"]


def test_sin_guardado_no_hay_registro(client, monkeypatch):
    monkeypatch.setenv("GUARDAR_PREDICCIONES", "false")
    assert client.post("/predict", json=PACIENTE).json()["id_registro"] is None
    assert client.get("/predicciones").status_code == 404

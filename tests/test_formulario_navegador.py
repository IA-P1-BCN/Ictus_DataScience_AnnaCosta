import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from playwright.sync_api import expect

PUERTO = 8766
URL = f"http://127.0.0.1:{PUERTO}"
RAIZ = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def servidor(tmp_path_factory):
    # Arrancamos la API de verdad en otro proceso, porque el navegador necesita una URL real
    entorno = os.environ.copy()
    carpeta_db = tmp_path_factory.mktemp("db")
    entorno["DB_PATH"] = str(carpeta_db / "test.db")

    proceso = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.app:app", "--port", str(PUERTO)],
        cwd=RAIZ,
        env=entorno,
    )

    # Cargar el modelo tarda unos segundos
    lista = False
    for intento in range(60):
        try:
            respuesta = httpx.get(URL + "/health")
            if respuesta.status_code == 200:
                lista = True
                break
        except httpx.ConnectError:
            pass
        time.sleep(1)

    if not lista:
        proceso.terminate()
        pytest.fail("La API no ha arrancado")

    yield URL

    proceso.terminate()
    proceso.wait()


def test_paciente_con_riesgo_alto(servidor, page):
    page.goto(servidor)
    resultado = page.locator("#resultado")
    boton = page.get_by_role("button", name="Clasificar paciente")

    boton.click()

    expect(resultado).to_contain_text("Riesgo alto")


def test_paciente_con_riesgo_bajo(servidor, page):
    page.goto(servidor)
    resultado = page.locator("#resultado")
    boton = page.get_by_role("button", name="Clasificar paciente")

    page.locator("[name=age]").fill("34")
    page.locator("[name=avg_glucose_level]").fill("85")
    page.locator("[name=bmi]").fill("22")
    page.locator("[name=gender]").select_option(label="Mujer")
    page.locator("[name=heart_disease]").select_option(label="No")
    page.locator("[name=smoking_status]").select_option(label="Nunca ha fumado")
    boton.click()

    expect(resultado).to_contain_text("Riesgo bajo")


def test_edad_negativa_no_se_envia(servidor, page):
    page.goto(servidor)
    resultado = page.locator("#resultado")
    boton = page.get_by_role("button", name="Clasificar paciente")

    page.locator("[name=age]").fill("-5")
    boton.click()

    # El propio navegador no deja enviar el formulario porque la edad tiene mínimo 0
    expect(resultado).not_to_contain_text("Informe de clasificación")

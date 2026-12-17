# Riesgo de ictus: redes neuronales y MLOps

Prototipo para el hospital F5: recibe los datos de un paciente antes de la consulta y lo clasifica
según si su perfil se parece al de los pacientes que han sufrido un ictus. Incluye el informe de
rendimiento del modelo.

> **Aviso.** El dataset dice si cada paciente **tuvo** un ictus, no lo que le pasó después.
> Esto es un ejercicio de clasificación: demostrar un riesgo futuro necesitaría otros datos
> (seguimiento en el tiempo) y otra validación (clínica y prospectiva).

## Índice

1. [Resumen](#resumen)
2. [Estructura del repositorio](#estructura-del-repositorio)
3. [Puesta en marcha](#puesta-en-marcha)
4. [Datos y EDA](#datos-y-eda)
5. [Metodología](#metodología)
6. [Experimentos (MLflow)](#experimentos-mlflow)
7. [Regla de selección del modelo final](#regla-de-selección-del-modelo-final)
8. [Informe de rendimiento](#informe-de-rendimiento)
9. [API y demo](#api-y-demo)
10. [Tests](#tests)
11. [Docker y despliegue](#docker-y-despliegue)
12. [Limitaciones y siguientes pasos](#limitaciones-y-siguientes-pasos)
13. [Organización del trabajo](#organización-del-trabajo)

## Resumen

| | |
|---|---|
| **Modelo final** | Red densa de Keras (64 → 32, Dropout 0,3, L2 0,001, `class_weight`, EarlyStopping) |
| **Umbral** | 0,534, elegido en validación para detectar al menos el 80 % de los ictus |
| **Test (997 pacientes, 50 ictus)** | **Recall 0,80** · precisión 0,142 · F1 0,242 · AUC-ROC 0,837 · AUC-PR 0,182 |
| **Qué significa** | Detecta 40 de los 50 ictus. De cada 7 pacientes que marca, 1 tuvo un ictus (la tasa base es 1 de cada 20) |
| **Diferencia train − test** | Ninguna métrica pasa de 5 puntos (la mayor: AUC-PR, 3,4 puntos) |
| **Variable que más pesa** | Edad, con mucha diferencia; luego cardiopatía, hipertensión y tabaco |

Niveles entregados: 🟢 esencial completo · 🟡 medio completo (Optuna, validación cruzada del
baseline, pytest) · 🟠 avanzado: Dockerfile, guardado de predicciones en SQLite y despliegue
público en Render.

**Demo en línea:** https://ictus-api-anna-costa.onrender.com (formulario) ·
[/docs](https://ictus-api-anna-costa.onrender.com/docs) (API). Si nadie lo ha usado en los
últimos 15 minutos, la primera carga tarda cerca de un minuto mientras el servicio arranca.

## Estructura del repositorio

```text
├── data/
│   └── stroke_dataset.csv        # 4981 pacientes (290 KB, se sube a Git)
├── notebooks/
│   └── 01_eda_y_modelos.ipynb    # EDA, baseline y comparación de modelos
├── src/
│   ├── config.py                 # rutas, semilla, recall objetivo
│   ├── preprocesado.py           # limpieza, ColumnTransformer y split train/val/test
│   ├── metricas.py               # métricas comunes y elección del umbral
│   ├── modelos.py                # logística, random forest y red densa de Keras
│   ├── train.py                  # entrena, registra en MLflow y elige el modelo final
│   ├── optimizar.py              # búsqueda de hiperparámetros con Optuna
│   ├── evaluar.py                # evaluación final en test (una sola vez)
│   ├── paquete.py                # guardar / cargar el paquete del modelo
│   ├── seguimiento.py            # utilidades de MLflow
│   └── graficos.py               # curvas de pérdida
├── api/
│   ├── app.py                    # FastAPI: /health, /predict, /modelo, /predicciones
│   ├── db.py                     # SQLite con las entradas y predicciones
│   └── static/index.html         # formulario web para la demo
├── modelos/                      # paquete del modelo final: modelo + preprocesado + config.json
├── reports/
│   ├── experimentos.csv          # resultados de todos los runs (export de MLflow)
│   ├── metricas_test.json        # informe final en test
│   ├── optuna_mejores_params.json
│   └── figuras/
├── tests/                        # pytest: preprocesado, métricas y API
├── docs/kanban.md                # copia del tablero Kanban
├── Dockerfile
├── requirements.txt              # entorno completo (entrenamiento + API + notebook)
├── requirements-api.txt          # solo lo necesario para servir el modelo
├── .env.example
└── README.md
```

## Puesta en marcha

Requiere Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium        # navegador para los tests del formulario
cp .env.example .env               # opcional: los valores por defecto ya funcionan
```

El modelo final ya está en `modelos/`, así que la API funciona nada más clonar:

```bash
uvicorn api.app:app --reload       # http://127.0.0.1:8000
```

Para reproducir todo el flujo, en este orden:

```bash
python -m src.optimizar --trials 40   # búsqueda de hiperparámetros (≈ 20 min en CPU)
python -m src.train                   # todos los experimentos + selección del modelo final
python -m src.evaluar                 # evaluación final en test (una sola vez)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
pytest
```

La semilla es fija (`SEED = 42` en `src/config.py`), así que el split es siempre el mismo.
Las redes pueden variar en el tercer decimal entre máquinas por el redondeo de TensorFlow.
`mlflow.db` y `mlruns/` no se suben a Git: se regeneran con los comandos anteriores, y
`reports/experimentos.csv` guarda una copia de los resultados.

## Datos y EDA

[Stroke Dataset](https://drive.google.com/drive/folders/1zIB19zr1TDA-iGN_KaxxA5owywWEL3Z2)
(columnas descritas en [Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)):
4981 pacientes, 10 variables y el target `stroke`. El EDA completo está en
[notebooks/01_eda_y_modelos.ipynb](notebooks/01_eda_y_modelos.ipynb).

**Target.** 248 ictus (4,98 %). Un modelo que diga siempre «no» acierta el 95 % y no detecta a nadie.

![Distribución del target](reports/figuras/eda_target.png)

**Nulos.** No hay nulos explícitos ni duplicados (esta versión del dataset ya viene limpia).
El nulo está escondido en `smoking_status = Unknown` (30 % de los pacientes, sobre todo niños):
se deja como una categoría más porque «no se sabe» también es información.

**Variables más relacionadas con el ictus.**

| Variable | Sin ictus | Con ictus |
|---|---|---|
| Edad (mediana) | 43 años | 71 años |
| Tasa de ictus con / sin hipertensión | 4,0 % | 13,8 % |
| Tasa de ictus con / sin cardiopatía | 4,3 % | 17,1 % |
| Glucosa media (mediana) | 91 mg/dL | 105 mg/dL |

La tasa pasa del 0,4 % en menores de 40 años al 18 % en mayores de 70. `ever_married` y
`work_type = children` también aparecen relacionadas, pero porque van de la mano de la edad.
Sexo, residencia e IMC apenas cambian la tasa.

![Variables numéricas](reports/figuras/eda_numericas.png)
![Tasa de ictus por categoría](reports/figuras/eda_categoricas.png)

## Metodología

### División de los datos

Split **estratificado 60 / 20 / 20** con semilla fija (`src/preprocesado.py`):

| Conjunto | Pacientes | Ictus | Para qué se usa |
|---|---|---|---|
| train | 2988 | 149 | ajustar el preprocesado y entrenar; validación cruzada; Optuna |
| validación | 996 | 49 | elegir modelo, umbral y época (early stopping) |
| test | 997 | 50 | evaluación final, **una sola vez** |

### Preprocesado

Un único `ColumnTransformer` que comparten el entrenamiento y la API:
`StandardScaler` para `age`, `avg_glucose_level` y `bmi`; las binarias tal cual; `OneHotEncoder`
con las categorías fijadas para las categóricas (`handle_unknown="ignore"`: un valor nuevo no
rompe la API). Se ajusta **solo con train**. `limpiar()` valida columnas y tipos antes de transformar.

### Desbalance: cómo se trata y por qué

Se probaron las tres técnicas del enunciado:

1. **`class_weight`** (`n / (2 · n_clase)`): cada ictus pesa ≈ 10 y cada no-ictus ≈ 0,53 en la
   pérdida. Es la opción elegida: no inventa datos y no cambia la distribución de validación.
   En la red, la pérdida de validación se pondera igual que la de train para que las curvas
   sean comparables.
2. **Sobremuestreo** (repetir ictus de train hasta igualar las clases): la red memoriza los
   ~150 ictus repetidos. AUC-ROC de 0,94 en train y 0,79 en validación (15,7 puntos de diferencia).
3. **Ajuste del umbral**: se aplica **siempre**, encima de lo anterior. Con umbral 0,5, la
   logística y la red sin ponderar no detectan ningún ictus (recall 0). El umbral se elige en
   validación con `elegir_umbral()`: **el umbral más alto que mantiene recall ≥ 0,80** (es decir,
   el de mayor precisión entre los que detectan al menos 8 de cada 10 ictus).

¿Por qué recall ≥ 0,80? Es la métrica que pide el hospital: un ictus no detectado cuesta mucho más
que una falsa alarma, que solo implica que el médico revise al paciente con más atención. El 0,80
es un compromiso: cuanto más recall se exige, más baja el umbral y más falsas alarmas salen
(se ve en la curva precisión-recall del informe).

### Control del sobreajuste

- **EarlyStopping** sobre la pérdida de validación (paciencia 20, `restore_best_weights=True`).
- **Dropout** y **L2** en las capas ocultas.
- **Random forest** con `min_samples_leaf=20` para que los árboles no memoricen.
- En cada experimento se registra la diferencia train − validación de AUC-ROC (`gap_auc_roc`),
  que forma parte de la regla de selección.

La red sin regularizar (128 → 64, sin early stopping, 150 épocas) muestra lo que pasa sin control:
la pérdida de validación es mínima en la época 2 y después se dispara, mientras train llega a
AUC-PR 0,97. La red regularizada se para en la época 26 y se queda con los pesos de la época 6.

![Red sin regularizar](reports/figuras/curvas_perdida_red_sin_regularizar.png)
![Red regularizada](reports/figuras/curvas_perdida_red_regularizada.png)

### Ajuste de hiperparámetros (Optuna)

`src/optimizar.py`: 40 trials con TPE y poda por mediana. El objetivo es la **AUC-PR media en
validación cruzada de 3 folds sobre train** (así validación queda libre para comparar la red de
Optuna con el resto, en igualdad de condiciones). Espacio de búsqueda: número de capas (1-3),
neuronas de la primera capa (16-128, en embudo), dropout (0-0,5), L2 (1e-5 - 1e-2), learning rate
(1e-4 - 1e-2), batch size (32/64/128) y peso extra de los positivos (×0,5 - ×2). Cada trial es un
run anidado en MLflow.

Mejor trial (21): red pequeña y muy regularizada, 16 → 8, dropout 0,43, L2 0,007, lr 3,5e-4,
batch 128, peso de positivos ×1,26. AUC-PR en CV: 0,212.

![Historial de Optuna](reports/figuras/optuna_historial.png)

## Experimentos (MLflow)

`python -m src.train` registra **9 experimentos** en el experimento `riesgo-ictus` de MLflow, más
la búsqueda de Optuna (1 run padre + 40 anidados) y la evaluación en test. Cada run guarda:

- **Parámetros**: tipo, algoritmo, arquitectura, regularización, desbalance, learning rate...
- **Métricas, siempre las mismas**: `train_` y `val_` × {recall, precisión, F1, AUC-ROC, AUC-PR}
  con el umbral elegido, más `umbral`, `val_recall_umbral_05`, `gap_auc_roc` y `gap_recall`.
  Los baselines añaden las métricas de validación cruzada (`cv_*`) y las redes, sus épocas.
- **Paquete del modelo** (`paquete_modelo/`): `modelo.keras` o `modelo.joblib`,
  `preprocesador.joblib` y `config.json` (umbral, columnas, parámetros y métricas).
- Las **curvas de pérdida** de las redes.

Resultados en **validación** (umbral elegido con la regla de recall ≥ 0,80):

| Experimento | Recall (umbral 0,5) | Recall | Precisión | F1 | AUC-ROC | AUC-PR | Train − val AUC-ROC | ¿Cumple la regla? |
|---|---|---|---|---|---|---|---|---|
| `logreg` (baseline) | 0,000 | 0,837 | 0,154 | 0,260 | 0,841 | 0,218 | 0,6 | sí |
| `logreg_balanced` (baseline) | 0,837 | 0,816 | **0,161** | **0,269** | **0,840** | 0,218 | 0,7 | sí |
| `random_forest_balanced` | 0,796 | 0,816 | 0,147 | 0,249 | 0,832 | 0,208 | 8,7 | no (sobreajuste) |
| `red_simple` | 0,000 | 0,837 | 0,134 | 0,231 | 0,823 | 0,207 | 4,3 | sí |
| `red_class_weight` | 0,796 | 0,816 | 0,132 | 0,228 | 0,825 | 0,222 | 3,8 | sí |
| `red_sobremuestreo` | 0,490 | 0,837 | 0,120 | 0,209 | 0,786 | 0,256 | 15,7 | no (sobreajuste) |
| `red_sin_regularizar` | 0,224 | 0,837 | 0,084 | 0,152 | 0,724 | 0,122 | 27,4 | no (sobreajuste) |
| **`red_regularizada`** ✅ | 0,857 | 0,816 | 0,139 | 0,237 | 0,833 | **0,242** | 1,9 | **sí: elegida** |
| `red_optuna` | 0,878 | 0,837 | 0,152 | 0,258 | 0,833 | 0,223 | 2,4 | sí |

Validación cruzada del baseline (5 folds estratificados sobre train, umbral 0,5):

| Modelo | Recall | Precisión | F1 | AUC-ROC | AUC-PR |
|---|---|---|---|---|---|
| `logreg` | 0,000 ± 0,000 | 0,000 ± 0,000 | 0,000 ± 0,000 | 0,835 ± 0,008 | 0,202 ± 0,026 |
| `logreg_balanced` | 0,765 ± 0,050 | 0,130 ± 0,007 | 0,223 ± 0,012 | 0,834 ± 0,008 | 0,204 ± 0,026 |
| `random_forest_balanced` | 0,785 ± 0,065 | 0,138 ± 0,009 | 0,234 ± 0,015 | 0,826 ± 0,016 | 0,182 ± 0,027 |

Lo que enseña la tabla:

- **El umbral 0,5 no sirve** con un 5 % de positivos: sin ponderar, recall 0. Ponderar o mover el
  umbral arregla el recall; el AUC (la capacidad de ordenar pacientes) no cambia.
- **Red frente a baseline**: con datos tabulares, 10 variables y 150 ictus en train, la red no
  supera con claridad a la regresión logística. La red regularizada tiene algo más de AUC-PR,
  y la logística, algo más de precisión en el punto de corte. Las diferencias son de 1-2 pacientes
  sobre 49 ictus de validación (la desviación típica del AUC-PR entre folds es ±0,026).
- **La regularización es lo que más mejora a la red**: de 27 puntos de sobreajuste sin control a 2.
- **Optuna** encontró una configuración más pequeña y regularizada que se comporta como
  `red_regularizada` (mismo AUC-ROC). En validación no la supera en AUC-PR.

## Regla de selección del modelo final

Fijada antes de mirar el test e implementada en `elegir_modelo()` (`src/train.py`):

1. **Umbral**: el más alto que da recall ≥ 0,80 en validación.
2. **Filtro**: solo los modelos con recall de validación ≥ 0,80 **y** diferencia train − validación
   de AUC-ROC ≤ 5 puntos (sin sobreajuste).
3. **Criterio**: el de mayor **AUC-PR en validación**. Se usa AUC-PR porque resume la precisión en
   todos los niveles de recall y depende menos de dónde caiga exactamente el corte (con 49 ictus
   en validación, la precisión en el punto de corte cambia mucho con un solo paciente).
4. **Desempate**: si un modelo más sencillo (logística < random forest < red) queda a menos de
   0,01 de AUC-PR, se elige el más sencillo.

Resultado: se descartan `random_forest_balanced`, `red_sobremuestreo` y `red_sin_regularizar` por
sobreajuste. Gana `red_regularizada` (AUC-PR 0,242), con más de 0,01 de ventaja sobre la
siguiente (`red_optuna`, 0,223), así que no se aplica el desempate. El run elegido lleva la
etiqueta `seleccionado = si` en MLflow, y su paquete se copia a `modelos/`.

## Informe de rendimiento

Modelo `red_regularizada`, umbral 0,534. El test se evaluó **una sola vez**
(`python -m src.evaluar`, resultados en [reports/metricas_test.json](reports/metricas_test.json)).

| Conjunto | Recall | Precisión | F1 | AUC-ROC | AUC-PR |
|---|---|---|---|---|---|
| train | 0,819 | 0,139 | 0,237 | 0,853 | 0,216 |
| validación | 0,816 | 0,139 | 0,237 | 0,833 | 0,242 |
| **test** | **0,800** | **0,142** | **0,242** | **0,837** | **0,182** |
| diferencia train − test (puntos) | 1,9 | −0,4 | −0,5 | 1,6 | 3,4 |

**Sobreajuste.** Ninguna diferencia train − test supera los 5 puntos, así que no hay señal de alarma.
La mayor es la del AUC-PR (3,4 puntos). Con solo 50 ictus en test, el AUC-PR es la métrica más
inestable (±0,026 entre folds en validación cruzada), y la diferencia está dentro de ese ruido.
El recall de test (0,80) cumple el objetivo con el umbral fijado en validación.

### Matriz de confusión (test)

![Matriz de confusión](reports/figuras/matriz_confusion.png)

| | Predicho: sin ictus | Predicho: ictus |
|---|---|---|
| **Real: sin ictus** | 706 | 241 (falsas alarmas) |
| **Real: ictus** | 10 (no detectados) | 40 |

De 997 pacientes, el modelo marca a 281 como riesgo alto. Entre ellos están 40 de los 50 ictus;
los otros 241 son falsas alarmas. Para el hospital: si se revisa con más atención al 28 % de los
pacientes que marca el modelo, se encuentra al 80 % de los ictus. Es un filtro de cribado, no un diagnóstico.

### Curvas ROC y precisión-recall (test)

![Curvas ROC y PR](reports/figuras/curvas_roc_pr.png)

El punto negro es el umbral elegido. La línea discontinua de la curva PR es lo que daría el azar
(0,05): en el punto de trabajo el modelo multiplica la precisión por ≈ 2,8.

### Qué variables pesan más

Importancia por permutación en test: cuánto cae el AUC-ROC al desordenar cada variable
(20 repeticiones, sobre las columnas originales).

![Importancia de las variables](reports/figuras/importancia_variables.png)

| Variable | Caída del AUC-ROC |
|---|---|
| `age` | 0,292 ± 0,044 |
| `smoking_status` | 0,003 ± 0,004 |
| `heart_disease` | 0,003 ± 0,002 |
| `hypertension` | 0,003 ± 0,002 |
| resto | ≤ 0,001 (dentro del ruido) |

La **edad** concentra casi toda la capacidad predictiva, como ya anticipaba el EDA. Hipertensión y
cardiopatía aportan algo por encima del ruido. Glucosa e IMC, que en el EDA mostraban relación,
aportan poco una vez que el modelo conoce la edad (están correlacionadas con ella).
`ever_married` y `Residence_type` tienen caídas negativas pequeñas: no aportan.

> La salida del modelo es una **puntuación**, no una probabilidad calibrada: `class_weight`
> desplaza las salidas hacia arriba. Por eso la API muestra la puntuación junto al umbral y la
> decisión se toma comparando con ese umbral.

## API y demo

```bash
uvicorn api.app:app --reload
```

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/` | formulario web para introducir los datos del paciente |
| GET | `/health` | `{"status": "ok"}`: no carga nada ni consulta la base de datos |
| POST | `/predict` | clasifica a un paciente |
| GET | `/modelo` | modelo cargado, umbral y métricas de validación |
| GET | `/predicciones?limite=20` | últimas consultas guardadas en SQLite |
| GET | `/docs` | documentación interactiva (Swagger) |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Male", "age": 67, "hypertension": 0, "heart_disease": 1,
  "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
  "avg_glucose_level": 228.69, "bmi": 36.6, "smoking_status": "formerly smoked"}'
```

```json
{"probabilidad": 0.8461, "umbral": 0.5336, "prediccion": 1, "clasificacion": "riesgo alto",
 "modelo": "red_regularizada", "aviso": "Prototipo académico...", "id_registro": 1}
```

Pydantic valida los datos: categorías cerradas, binarias 0/1 y rangos (edad 0-120, glucosa
40-400, IMC 10-80). Si algo no cuadra, devuelve 422. El modelo se carga una vez al arrancar.

**Base de datos.** Con `GUARDAR_PREDICCIONES=true` (por defecto), cada consulta se guarda en SQLite
(`DB_PATH`, por defecto `data/predicciones.db`, fuera de Git) con fecha, datos introducidos, puntuación,
umbral, predicción y modelo. Se abre una conexión por petición: no hay pools ni tareas en segundo plano.

**Guion de la demo.**
1. Abrir `http://127.0.0.1:8000` y clasificar el ejemplo que viene relleno (67 años, cardiopatía,
   glucosa alta): riesgo alto.
2. Cambiar a 8 años, trabajo «Menor», no casado, sin cardiopatía, glucosa 85, IMC 18 y tabaco
   «Desconocido»: riesgo bajo (puntuación ≈ 0,01).
3. Volver a 67 años, sin cardiopatía ni hipertensión y con glucosa normal (95): sigue saliendo
   riesgo alto (≈ 0,57) solo por la edad. Con 45 años y lo demás igual, pasa a riesgo bajo (≈ 0,32).
   Es lo que muestra la importancia de variables.
4. Enseñar `/docs`, `/predicciones` y la interfaz de MLflow (`mlflow ui`) con los runs y el seleccionado.

## Tests

```bash
pytest
```

41 tests en `tests/`:

- `test_preprocesado.py`: columnas, división estratificada y reproducible, X sin nulos, categoría
  desconocida, errores con columnas que faltan o valores no numéricos.
- `test_metricas.py`: la regla del umbral, métricas, matriz de confusión, pesos de clase y sobremuestreo.
- `test_modelos.py`: la red se entrena y devuelve probabilidades.
- `test_seleccion.py`: la regla de selección elige el único modelo que la cumple, el más sencillo si
  empatan (menos de 0,01 de AUC-PR), el mejor si la diferencia es clara, y falla si no la cumple ninguno.
- `test_evaluar.py`: los intervalos bootstrap están ordenados, contienen el valor medido y son
  reproducibles; la calibración de Platt mantiene el orden y la isotónica no lo invierte.
- `test_paquete.py`: el paquete guardado predice igual que el modelo y la predicción respeta el umbral.
- `test_api.py`: `/health`, `/predict` (respuesta coherente con el umbral; un paciente mayor con
  factores de riesgo puntúa más que un niño), 422 con datos inválidos o incompletos, `/modelo`,
  formulario y guardado en una base de datos temporal.
- `test_formulario_navegador.py`: con Playwright, el formulario en un navegador real da riesgo alto y
  riesgo bajo con dos pacientes de ejemplo, y no deja enviar una edad negativa.

## Docker y despliegue

```bash
docker build -t riesgo-ictus-api .
docker run --rm -p 8000:8000 riesgo-ictus-api
```

La imagen usa `requirements-api.txt` (sin MLflow, Optuna ni Jupyter), corre con un usuario sin
privilegios y escucha en `$PORT` (8000 por defecto).

**Despliegue en Render.** La API está publicada en https://ictus-api-anna-costa.onrender.com
(Web Service desde la URL pública del repositorio, entorno Docker, plan gratuito, región Frankfurt).
Render no se entera de los push al repo: para publicar cambios hay que pulsar
*Manual Deploy → Deploy latest commit*. El plan gratuito duerme el servicio tras 15 minutos sin tráfico y lo despierta con
la siguiente petición (la primera puede tardar cerca de un minuto mientras arranca y carga TensorFlow). **Es intencionado**:
no se deben configurar pings periódicos ni monitores externos para mantenerlo despierto, porque
agotarían las horas gratuitas del mes. El health check es `/health`, que no toca la base de datos.
En Render el disco es efímero: el SQLite se pierde al reiniciar. Para conservar las predicciones
habría que usar una base de datos externa que escale a cero.

## Limitaciones y siguientes pasos

- **Pocos positivos**: 49 ictus en validación y 50 en test. Las métricas tienen bastante
  incertidumbre (un paciente cambia el recall en 2 puntos). Para medirla, `src/evaluar.py` calcula
  intervalos de confianza del 95 % por bootstrap sobre el test (1000 remuestreos, sin cambiar el
  modelo ni el umbral): recall 0,80 [0,68 – 0,91], precisión 0,14 [0,10 – 0,18],
  AUC-ROC 0,84 [0,79 – 0,88] y AUC-PR 0,19 [0,12 – 0,27]. Una validación cruzada anidada
  reentrenando la red queda como siguiente paso.
- **No es riesgo futuro**: el dataset es transversal (¿tuvo un ictus?), no longitudinal.
- **Precisión baja** (≈ 14 %) en el punto de trabajo: el modelo sirve como cribado para priorizar, no para diagnosticar.
- **Variables limitadas**: faltan factores clínicos clave (fibrilación auricular, colesterol,
  tensión arterial medida, antecedentes familiares). La edad domina el modelo.
- **Calibración**: la API sigue devolviendo una puntuación, no una probabilidad calibrada.
  `src/evaluar.py` prueba la calibración de Platt e isotónica: se ajustan y se elige su umbral en
  validación, y en test solo se informa (en `reports/metricas_test.json`). Con el umbral elegido el
  recall en test es 0,80 (Platt) y 0,86 (isotónica), con la misma precisión (≈ 14 %). El modelo
  servido no cambia: usar la versión calibrada habría que decidirlo con validación, no con este test.
- **`red_optuna` llegó al tope de 200 épocas** sin que saltara el early stopping (mejor época: 197,
  con lr 3,5e-4). Con más épocas podría mejorar. Queda como siguiente experimento, siempre comparado
  en validación y sin volver a usar este test.
- Guardar las predicciones de Render en una base de datos externa (p. ej. Neon) que escale a cero.

## Organización del trabajo

- **Ramas**: `main` (versión estable) ← `dev` (integración) ← una rama `feature/...` por tarjeta
  del tablero (`eda`, `preprocesado`, `baseline`, `red-neuronal`, `mlflow`, `optuna`, `evaluacion`,
  `api`, `tests`, `docker`, `bd-predicciones`, `informe`). Cada rama se integra en `dev` con una
  merge (`--no-ff`) y `dev` pasa a `main` al cerrar cada hito.
- **Tablero Kanban**: GitHub Projects. Hay una copia del estado en [docs/kanban.md](docs/kanban.md).

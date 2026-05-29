import os
import joblib
import pandas as pd

from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor

from utils.features import crear_features

# ======================================================
# CONFIG
# ======================================================

DATA_PATH = "data/microcreditos_raw.csv"

ARTIFACTS_DIR = "artifacts"

MODEL_PATH = os.path.join(
    ARTIFACTS_DIR,
    "modelos.pkl"
)

FORECAST_PATH = os.path.join(
    ARTIFACTS_DIR,
    "forecast.csv"
)

HORIZON = 4

# ======================================================
# CREAR DIRECTORIO
# ======================================================

os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# ======================================================
# CARGAR DATA
# ======================================================

print("Cargando datos...")

df = pd.read_csv(DATA_PATH)

df["fecha"] = pd.to_datetime(df["fecha"])

# ======================================================
# FEATURES
# ======================================================

df = crear_features(df)

df = df.dropna().copy()

# ======================================================
# VARIABLES
# ======================================================

FEATURES = [
    "year",
    "month",
    "lag_1",
    "lag_2",
]

TARGET = "tasa_promedio_ponderado"

# ======================================================
# ENTRENAR MODELOS
# ======================================================

modelos = {}

bancos = df["banco"].unique()

for banco in bancos:

    print(f"Entrenando: {banco}")

    sub = df[df["banco"] == banco].copy()

    X = sub[FEATURES]
    y = sub[TARGET]

    # MODELO
    model = LGBMRegressor(
        n_estimators=100,
        learning_rate=0.05,
        random_state=42
    )

    model.fit(X, y)

    modelos[banco] = model

# ======================================================
# GUARDAR MODELOS
# ======================================================

joblib.dump(modelos, MODEL_PATH)

print("Modelos guardados.")

# ======================================================
# PRONÓSTICOS
# ======================================================

pronosticos = []

for banco in bancos:

    model = modelos[banco]

    sub = df[df["banco"] == banco].copy()

    ultimo = sub.sort_values("fecha").iloc[-1]

    lag_1 = ultimo["tasa_promedio_ponderado"]
    lag_2 = sub.sort_values("fecha").iloc[-2]["tasa_promedio_ponderado"]

    fecha_actual = ultimo["fecha"]

    for h in range(1, HORIZON + 1):

        fecha_futura = fecha_actual + pd.DateOffset(months=h)

        X_pred = pd.DataFrame({
            "year": [fecha_futura.year],
            "month": [fecha_futura.month],
            "lag_1": [lag_1],
            "lag_2": [lag_2],
        })

        pred = model.predict(X_pred)[0]

        pronosticos.append({
            "banco": banco,
            "fecha": fecha_futura,
            "forecast": pred,
            "horizonte": h
        })

        lag_2 = lag_1
        lag_1 = pred

# ======================================================
# DATAFRAME FORECAST
# ======================================================

df_forecast = pd.DataFrame(pronosticos)

df_forecast.to_csv(
    FORECAST_PATH,
    index=False
)

print("Forecast guardado.")

print(df_forecast.head())
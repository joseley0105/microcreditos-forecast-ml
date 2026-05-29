import pandas as pd
import joblib

from utils.api import cargar_datos
from utils.features import crear_features


modelos = joblib.load(
    "artifacts/modelos.pkl"
)

configs = joblib.load(
    "artifacts/configs.pkl"
)


def pronosticar(banco):

    df = cargar_datos()

    df = crear_features(df)

    df = df[df["banco"] == banco]

    df = df.dropna()

    modelo = modelos[banco]

    FEATURES = configs[banco]["features"]

    ultimos = df.iloc[-1:]

    pred = modelo.predict(
        ultimos[FEATURES]
    )[0]

    fechas = pd.date_range(
        df["fecha"].max() + pd.offsets.MonthBegin(1),
        periods=4,
        freq="MS"
    )

    forecast = pd.DataFrame({
        "fecha": fechas.strftime("%Y-%m"),
        "pronostico": [pred] * 4
    })

    return df, forecast
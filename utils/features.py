import pandas as pd


def crear_features(df):
    df = df.copy()

    df["year"] = df["fecha"].dt.year
    df["month"] = df["fecha"].dt.month

    df["lag_1"] = (
        df.groupby("banco")["tasa_promedio_ponderado"]
        .shift(1)
    )

    df["lag_2"] = (
        df.groupby("banco")["tasa_promedio_ponderado"]
        .shift(2)
    )

    return df
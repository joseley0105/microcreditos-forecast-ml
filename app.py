import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# ======================================================
# CONFIG
# ======================================================

st.set_page_config(
    page_title="Forecast Microcrédito",
    layout="wide"
)

# ======================================================
# TITULO
# ======================================================

st.title("Forecast de tasas de microcrédito")

st.markdown(
    """
    Dashboard de pronóstico ML para entidades de microfinanzas.
    """
)

# ======================================================
# CARGAR DATOS
# ======================================================

df_hist = pd.read_csv(
    "data/microcreditos_raw.csv"
)

df_forecast = pd.read_csv(
    "artifacts/forecast.csv"
)

df_metricas = pd.read_csv(
    "data/informe_ml_4bancos.csv"
)

# ======================================================
# AJUSTE FORECAST
# ======================================================

if "forecast_horizonte" in df_forecast.columns:

    df_forecast.rename(
        columns={
            "forecast_horizonte": "forecast"
        },
        inplace=True
    )

# ======================================================
# FECHAS
# ======================================================

df_hist["fecha"] = pd.to_datetime(
    df_hist["fecha"]
)

df_forecast["fecha"] = pd.to_datetime(
    df_forecast["fecha"]
)

# ======================================================
# LIMPIAR HISTORICO
# ======================================================

hist_clean = (
    df_hist
    .groupby(
        ["banco", "fecha"]
    )["tasa_promedio_ponderado"]
    .mean()
    .reset_index()
)

# ======================================================
# TABLA COMPARATIVA
# ======================================================


st.subheader("📊 Comparación de tasas proyectadas")

tabla_comp = (
    df_forecast
    .pivot(
        index="fecha",
        columns="banco",
        values="forecast"
    )
)

tabla_comp.index = (
    pd.to_datetime(tabla_comp.index)
    .strftime("%Y-%m")
)

# Redondear definitivamente
tabla_comp = tabla_comp.astype(float).round(2)

# Banco con menor tasa promedio
banco_mas_barato = (
    tabla_comp.mean()
    .idxmin()
)

# Resaltar menor tasa por fila
def highlight_min(s):
    minimo = s.min()
    return [
        "background-color: #DFF5E1; font-weight: bold"
        if v == minimo
        else ""
        for v in s
    ]

st.dataframe(
    tabla_comp.style
    .format("{:.2f}")   # <- fuerza 2 decimales
    .apply(highlight_min, axis=1),
    use_container_width=True
)

st.success(
    f"🏆 Entidad con menor tasa promedio proyectada: {banco_mas_barato}"
    
)


# ======================================================
# BANCOS
# ======================================================

bancos = sorted(
    hist_clean["banco"].unique()
)

banco = st.selectbox(
    "Seleccione banco",
    bancos
)

# ======================================================
# FILTRAR
# ======================================================

hist = (
    hist_clean[
        hist_clean["banco"] == banco
    ]
    .sort_values("fecha")
)

forecast = (
    df_forecast[
        df_forecast["banco"] == banco
    ]
    .sort_values("fecha")
)

metricas = (
    df_metricas[
        df_metricas["banco"] == banco
    ]
)

# ======================================================
# METRICAS KPI
# ======================================================

st.subheader(
    "Métricas del modelo"
)

if not metricas.empty:

    row = metricas.iloc[0]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Modelo",
        row["modelo"]
    )

    col2.metric(
        "MAE (pp)",
        round(
            row["MAE_pp"],
            3
        )
    )

    col3.metric(
        "MASE",
        round(
            row["MASE"],
            3
        )
    )

    mase_naive = row.get(
        "MASE_naive_ref",
        None
    )

    if pd.notnull(mase_naive):

        mejora = round(
            100 *
            (
                1 -
                row["MASE"] /
                mase_naive
            ),
            2
        )

        col4.metric(
            "Mejora vs naive",
            f"{mejora}%"
        )

# ======================================================
# GRAFICA
# ======================================================

st.subheader(
    "Serie histórica y forecast"
)

fig, ax = plt.subplots(
    figsize=(14, 6)
)

ax.plot(
    hist["fecha"],
    hist["tasa_promedio_ponderado"],
    marker="o",
    linewidth=2,
    label="Histórico"
)

ax.plot(
    forecast["fecha"],
    forecast["forecast"],
    marker="o",
    linestyle="--",
    linewidth=3,
    label="Forecast"
)

ax.set_title(
    f"{banco}",
    fontsize=18
)

ax.set_xlabel(
    "Fecha"
)

ax.set_ylabel(
    "Tasa (%)"
)

ax.grid(
    True,
    alpha=0.3
)

ax.legend()

st.pyplot(fig)

# ======================================================
# TABLA FORECAST
# ======================================================

st.subheader(
    "Pronósticos futuros"
)

forecast_show = forecast.copy()

forecast_show["fecha"] = (
    forecast_show["fecha"]
    .dt.strftime("%Y-%m")
)

forecast_show = forecast_show.rename(
    columns={
        "forecast": "tasa_pronosticada"
    }
)

st.dataframe(
    forecast_show[
        [
            "fecha",
            "tasa_pronosticada"
        ]
    ],
    use_container_width=True
)

# ======================================================
# TABLA METRICAS
# ======================================================

st.subheader(
    "Resumen técnico"
)

if not metricas.empty:

    st.dataframe(
        metricas,
        use_container_width=True
    )
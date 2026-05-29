# Pronóstico ML — Tasas de microcrédito (4 bancos)

Estudio de pronóstico de la **tasa de interés efectiva** en microcrédito productivo para Bancamía, Banco Mundo Mujer, Banco W y Mibanco. Los datos provienen de [datos.gov.co](https://www.datos.gov.co/); el análisis se desarrolla en Jupyter con validación walk-forward y modelos Ridge / LightGBM.

---

## Archivos del proyecto

| Archivo / carpeta | Descripción |
|-------------------|-------------|
| `ML_Forecast_4Bancos.ipynb` | Notebook con el flujo completo del estudio. |
| `requirements.txt` | Dependencias de Python. |
| `.env.example` | Plantilla para el token de la API (copiar como `.env`). |
| `data/` | Datos descargados y tablas de salida (CSV). |

---

## Requisitos

- Python 3.10 o 3.11
- Conexión a internet (primera descarga)
- Token `X-App-Token` de datos.gov.co

---

## Instalación y ejecución

### 1. Entorno virtual

**Windows (PowerShell):**

```powershell
cd "ruta\a\Alexanders"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
cd ruta/a/Alexanders
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Token de la API

```powershell
copy .env.example .env
```

Edite `.env` y asigne su token:

```env
DATOS_GOV_TOKEN=su_token_aqui
```

No comparta ni suba `.env` a repositorios públicos.

### 3. Kernel de Jupyter (recomendado)

```powershell
.\.venv\Scripts\Activate.ps1
python -m ipykernel install --user --name alexanders-forecast --display-name "Python (alexanders-forecast)"
```

### 4. Correr el notebook

1. Abra `ML_Forecast_4Bancos.ipynb`.
2. Elija el kernel **Python (alexanders-forecast)** o el intérprete de `.venv`.
3. Ejecute todas las celdas (**Run All**).

Alternativa por terminal:

```powershell
jupyter notebook ML_Forecast_4Bancos.ipynb
```

**Tiempos aproximados:** 15–40 min la primera vez (descarga + ajuste de modelos); 5–15 min si ya existe `data/microcreditos_raw.csv`.

**Comprobación:** en la celda de datos debe verse `Filas: 704 | meses: 30 | n_creditos: OK`.

---

## Salidas en `data/`

| Archivo | Contenido |
|---------|-----------|
| `microcreditos_raw.csv` | Serie mensual por banco y rango de monto. |
| `comparacion_ml_4bancos_elegidos.csv` | Modelo seleccionado por banco. |
| `comparacion_ml_4bancos_todos.csv` | Comparación de candidatos. |
| `informe_ml_4bancos.csv` | Resumen (MAE, MASE, vs. naive). |
| `pronostico_ml_4bancos_4m.csv` | Pronóstico a 4 meses. |

---

## Qué hace el notebook y para qué sirve

### Propósito

El notebook responde si es posible **anticipar la tasa agregada cuatro meses adelante** por entidad, con un error menor que una regla simple (mantener la última tasa observada). Está orientado a un trabajo de grado en analítica: prioriza métricas interpretables (MASE, error en puntos porcentuales) y validación en el tiempo, no una partición aleatoria de train/test.

### Datos y filtros

- Fuente: API datos.gov.co (microcrédito, persona natural, crédito productivo popular urbano, deudor nuevo).
- Tasa ponderada por número de créditos por banco, mes y rango de monto (hasta 6 SMLMV).
- Ventana disponible: unos 30 meses (2023–2026).

### Estructura por secciones

| Sección | Contenido |
|---------|-----------|
| 1. Configuración | Librerías, bancos, horizonte (4 meses), parámetros de validación. |
| 2. Descarga | Consulta a la API; guarda caché local. Si falta volumen de créditos, vuelve a descargar. |
| 3. Panel | Variables explicativas (lags, medias, participación por rango, etc.). |
| 4. Métricas | Walk-forward, MASE, MASE compuesta (40% volátil / 60% reciente), MAE en pp. |
| 5. Modelos | Prueba Naive, Ridge y LightGBM; elige granularidad y tipo de target por banco. |
| 6. Informe | Tabla resumen para el documento del trabajo. |
| 7. Gráficos | Real vs. predicho en validación. |
| 8. Pronóstico | Escenario a cuatro meses desde el último dato. |
| 9. Exportar | Guarda los CSV en `data/`. |

Entre bloques de código hay texto en markdown con la lectura de los resultados (calidad de datos, modelos elegidos, limitaciones).

### Criterios de selección del modelo

- Métrica principal: **MASE compuesta** (combina error en periodo volátil y reciente).
- Comparación obligatoria con benchmark **naive** por banco.
- **R²** solo cuando la variación de la tasa lo permite; en series muy estables (p. ej. Banco Mundo Mujer) se reportan MASE y MAE.

### Limitaciones a mencionar en el informe

- Historial corto: pocos puntos en la ventana volátil del walk-forward.
- No incorpora variables macroeconómicas ni cambios normativos.
- Los pronósticos son escenarios del modelo, no proyección oficial de la entidad.

---

## Problemas frecuentes

| Problema | Qué hacer |
|----------|-----------|
| Falta `DATOS_GOV_TOKEN` | Crear `.env` desde `.env.example`. |
| `n_creditos: NO` | Borrar `data/microcreditos_raw.csv` y ejecutar de nuevo la sección 2. |
| Kernel no aparece | Registrar el kernel (paso 3) o seleccionar manualmente `python` de `.venv`. |
| Error con NumPy / LightGBM | Usar Python 3.10–3.11 y reinstalar dependencias. |
| Sección 5 lenta | Normal: evalúa varias combinaciones de modelos; dejar terminar la ejecución. |

---

## Referencias

- Hyndman, R. J., & Athanasopoulos, G. — *Forecasting: Principles and Practice*.
- Ke, G. et al. — LightGBM (2017).
- datos.gov.co — conjunto de microcrédito y documentación de la API.

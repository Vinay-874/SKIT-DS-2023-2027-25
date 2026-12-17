import os
import json
from pathlib import Path

import streamlit as st
import requests
import pandas as pd
import numpy as np

# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

API_URL = os.getenv(
    "SOLAR_API_URL",
    "http://127.0.0.1:8001"
).rstrip("/")

REPORT_DIR = (
    ROOT / "reports" / "model_training" / "random_forest"
)

METRICS_PATH = REPORT_DIR / "metrics.json"
PREDICTIONS_PATH = REPORT_DIR / "test_predictions.csv"
TEST_DATA_PATH = ROOT / "reports" / "data_splitting" / "test.csv"

FEATURE_MAP = {
    "GHI": "ghi",
    "DNI": "dni",
    "DHI": "dhi",
    "Temperature": "temperature",
    "Relative Humidity": "humidity",
    "Pressure": "pressure",
    "Wind Speed": "wind_speed",
    "Solar Zenith Angle": "solar_zenith_angle",
}

st.set_page_config(
    page_title="Solar Power Forecasting",
    page_icon="\u2600",
    layout="wide",
)

# --------------------------------------------------
# Dashboard styling
# --------------------------------------------------

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 12px;
    padding: 15px;
}
</style>
""", unsafe_allow_html=True)

st.title("Solar Power Forecasting System")

st.caption(
    "Machine Learning Based Solar Irradiance Forecasting"
)

# --------------------------------------------------
# Backend status
# --------------------------------------------------

def check_backend():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError):
        return {}

health = check_backend()

backend_ready = (
    health.get("status") == "healthy"
    and health.get("sequence_model_loaded")
    and health.get("scaler_loaded")
)

if backend_ready:
    st.success("Backend connected | Model and scaler loaded")
else:
    st.warning("Backend unavailable or model not ready")

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.header("System Information")

st.sidebar.write("Backend: FastAPI")
st.sidebar.write("Frontend: Streamlit")
st.sidebar.write("Model: Random Forest")
st.sidebar.write("Sequence length: 24")
st.sidebar.write("Input features: 8")
st.sidebar.write("Total model inputs: 192")
st.sidebar.write("Forecast horizon: 1 hour (configured)")
st.sidebar.code(API_URL)

st.sidebar.divider()

st.sidebar.info(
    "LSTM and GRU are planned model options. "
    "Only Random Forest is currently integrated."
)

# --------------------------------------------------
# Dashboard tabs
# --------------------------------------------------

forecast_tab, performance_tab, analysis_tab = st.tabs([
    "Generate Forecast",
    "Model Performance",
    "Actual vs Predicted"
])

# --------------------------------------------------
# Prediction helper
# --------------------------------------------------

def generate_prediction(endpoint, payload):
    try:
        with st.spinner("Generating forecast..."):
            response = requests.post(
                f"{API_URL}/{endpoint}",
                json=payload,
                timeout=60,
            )

        if not response.ok:
            st.error(
                f"API error ({response.status_code}): "
                f"{response.text}"
            )
            return

        result = response.json()
        prediction = result.get("prediction")

        if prediction is None:
            st.error("No prediction returned by API.")
            return

        st.success("Forecast generated successfully")

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Solar Irradiance",
            f"{prediction:.2f} W/m\u00b2"
        )

        col2.metric(
            "Prediction Status",
            "Success"
        )

        if endpoint == "predict-sequence":
            st.write("Model: Random Forest")
            st.write("Historical observations: 24")
            st.write(
                "Scaling applied:",
                result.get("scaling_applied", False)
            )

        chart_data = pd.DataFrame({
            "Measurement": ["Predicted GHI"],
            "GHI": [prediction]
        })

        st.bar_chart(
            chart_data,
            x="Measurement",
            y="GHI"
        )

    except (requests.RequestException, ValueError) as e:
        st.error(f"Backend request failed: {e}")

# --------------------------------------------------
# Forecast tab
# --------------------------------------------------

with forecast_tab:

    st.header("Solar Irradiance Forecast")

    mode = st.radio(
        "Select prediction method",
        [
            "Historical Sequence - Random Forest",
            "Manual Input - Legacy Model"
        ]
    )

    if mode == "Historical Sequence - Random Forest":

        st.info(
            "The Random Forest model requires 24 consecutive "
            "historical observations at 30-minute intervals."
        )

        source = st.radio(
            "Select data source",
            ["Use existing test dataset", "Upload CSV"]
        )

        df = None

        if source == "Use existing test dataset":

            if TEST_DATA_PATH.exists():
                df = pd.read_csv(TEST_DATA_PATH)
            else:
                st.error("Test dataset not found.")

        else:
            uploaded_file = st.file_uploader(
                "Upload historical solar data",
                type=["csv"]
            )

            st.caption(
                "CSV must contain Timestamp and the eight "
                "required weather and solar features."
            )

            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file)
                except Exception as e:
                    st.error(f"Invalid CSV: {e}")

        if df is not None:

            if (
                "Humidity" in df.columns
                and "Relative Humidity" not in df.columns
            ):
                df = df.rename(
                    columns={"Humidity": "Relative Humidity"}
                )

            required = ["Timestamp"] + list(FEATURE_MAP)

            missing = [
                col for col in required
                if col not in df.columns
            ]

            if missing:
                st.error(f"Missing columns: {missing}")

            elif len(df) < 24:
                st.error("At least 24 observations are required.")

            else:

                start = st.number_input(
                    "Starting row",
                    min_value=0,
                    max_value=len(df) - 24,
                    value=0,
                    step=1
                )

                window = df.iloc[
                    int(start):int(start) + 24
                ].copy()

                timestamps = pd.to_datetime(
                    window["Timestamp"],
                    errors="coerce",
                    utc=True
                )

                valid_time = (
                    timestamps.notna().all()
                    and timestamps.diff().iloc[1:].eq(
                        pd.Timedelta(minutes=30)
                    ).all()
                )

                numeric = window[
                    list(FEATURE_MAP)
                ].apply(pd.to_numeric, errors="coerce")

                valid_values = np.isfinite(
                    numeric.to_numpy()
                ).all()

                st.subheader("Selected Historical Observations")

                st.dataframe(
                    window[required],
                    use_container_width=True
                )

                st.write(
                    "Start time:",
                    window.iloc[0]["Timestamp"]
                )

                st.write(
                    "End time:",
                    window.iloc[-1]["Timestamp"]
                )

                if not valid_time:
                    st.error(
                        "Observations must have consecutive "
                        "30-minute timestamps."
                    )

                if not valid_values:
                    st.error("Missing or invalid numeric values.")

                if st.button(
                    "Generate Sequence Forecast",
                    type="primary",
                    disabled=not (
                        backend_ready
                        and valid_time
                        and valid_values
                    )
                ):

                    history = []

                    for _, row in numeric.iterrows():

                        observation = {
                            api_name: float(row[column])
                            for column, api_name
                            in FEATURE_MAP.items()
                        }

                        history.append(observation)

                    generate_prediction(
                        "predict-sequence",
                        {"history": history}
                    )

    else:

        st.warning(
            "This is the legacy single-observation model. "
            "Its preprocessing and accuracy require "
            "separate verification."
        )

        with st.form("manual_prediction"):

            col1, col2 = st.columns(2)

            with col1:

                ghi = st.number_input(
                    "GHI", min_value=0.0, value=500.0
                )

                dni = st.number_input(
                    "DNI", min_value=0.0, value=400.0
                )

                dhi = st.number_input(
                    "DHI", min_value=0.0, value=100.0
                )

                temperature = st.number_input(
                    "Temperature (C)", value=30.0
                )

            with col2:

                humidity = st.number_input(
                    "Humidity (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=50.0
                )

                pressure = st.number_input(
                    "Pressure (hPa)",
                    min_value=0.1,
                    value=1013.0
                )

                wind_speed = st.number_input(
                    "Wind Speed (m/s)",
                    min_value=0.0,
                    value=5.0
                )

                zenith = st.number_input(
                    "Solar Zenith Angle",
                    min_value=0.0,
                    max_value=180.0,
                    value=45.0
                )

            submitted = st.form_submit_button(
                "Generate Manual Forecast",
                disabled=not health.get("model_loaded", False)
            )

        if submitted:

            payload = {
                "ghi": ghi,
                "dni": dni,
                "dhi": dhi,
                "temperature": temperature,
                "humidity": humidity,
                "pressure": pressure,
                "wind_speed": wind_speed,
                "solar_zenith_angle": zenith
            }

            generate_prediction("predict", payload)

# --------------------------------------------------
# Model performance tab
# --------------------------------------------------

with performance_tab:

    st.header("Random Forest Model Performance")

    if METRICS_PATH.exists():

        with open(METRICS_PATH, encoding="utf-8") as file:
            metrics = json.load(file)

        test = metrics["test_metrics"]
        validation = metrics["validation_metrics"]

        col1, col2, col3 = st.columns(3)

        col1.metric("R2 Score", f"{test['R2']:.4f}")

        col2.metric(
            "MAE",
            f"{test['MAE']:.2f} W/m\u00b2"
        )

        col3.metric(
            "RMSE",
            f"{test['RMSE']:.2f} W/m\u00b2"
        )

        st.subheader("Dataset Information")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Training Samples",
            metrics["training_samples"]
        )

        c2.metric(
            "Validation Samples",
            metrics["validation_samples"]
        )

        c3.metric(
            "Testing Samples",
            metrics["test_samples"]
        )

        comparison = pd.DataFrame({
            "Metric": ["MAE", "RMSE", "R2"],
            "Validation": [
                validation["MAE"],
                validation["RMSE"],
                validation["R2"]
            ],
            "Testing": [
                test["MAE"],
                test["RMSE"],
                test["R2"]
            ]
        })

        st.subheader("Validation vs Testing")

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            comparison.iloc[:2],
            x="Metric",
            y=["Validation", "Testing"]
        )

        st.caption(
            "MAE and RMSE are measured in W/m\u00b2. "
            "R2 is dimensionless and is not percentage accuracy."
        )

        st.caption(
            "Metrics are from the saved offline evaluation "
            "and include nighttime observations."
        )

        st.write(
            "Training time:",
            metrics["training_time_seconds"],
            "seconds"
        )

    else:
        st.warning("Model performance file not found.")

# --------------------------------------------------
# Actual vs predicted tab
# --------------------------------------------------

with analysis_tab:

    st.header("Actual vs Predicted Solar Irradiance")

    if PREDICTIONS_PATH.exists():

        predictions = pd.read_csv(PREDICTIONS_PATH)

        predictions["Timestamp"] = pd.to_datetime(
            predictions["Timestamp"],
            utc=True
        )

        predictions = predictions.sort_values("Timestamp")

        st.caption(
            "Saved offline test predictions. Timestamps "
            "represent the end of each input window."
        )

        number = st.slider(
            "Number of observations to display",
            min_value=1,
            max_value=len(predictions),
            value=min(100, len(predictions))
        )

        selected = predictions.head(number)

        st.line_chart(
            selected.set_index("Timestamp")[
                ["Actual_GHI", "Predicted_GHI"]
            ]
        )

        selected = selected.copy()

        selected["Absolute_Error"] = (
            selected["Actual_GHI"]
            - selected["Predicted_GHI"]
        ).abs()

        st.subheader("Prediction Comparison")

        st.dataframe(
            selected,
            use_container_width=True
        )

        st.download_button(
            "Download Prediction Report",
            data=selected.to_csv(index=False),
            file_name="solar_prediction_report.csv",
            mime="text/csv"
        )

    else:
        st.warning("Test predictions file not found.")

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Solar Power Forecasting System | "
    "Random Forest | FastAPI | Streamlit"
)
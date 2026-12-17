from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

app = FastAPI(
    title="Solar Power Forecasting API",
    description="Backend API for the solar power forecasting project",
    version="1.2.0",
)

# File paths
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent.parent

MODEL_PATH = APP_DIR / "solar_model.joblib"
SEQUENCE_MODEL_PATH = APP_DIR / "random_forest_model.joblib"

SCALER_PATH = (
    PROJECT_ROOT / "reports" / "scaled_data"
    / "feature_scaler.joblib"
)

# Load models and scaler
model = joblib.load(MODEL_PATH)
sequence_model = joblib.load(SEQUENCE_MODEL_PATH)
feature_scaler = joblib.load(SCALER_PATH)

FEATURE_NAMES = [
    "GHI",
    "DNI",
    "DHI",
    "Temperature",
    "Humidity",
    "Pressure",
    "Wind Speed",
    "Solar Zenith Angle",
]

SEQUENCE_LENGTH = 24
FEATURES_PER_OBSERVATION = 8
EXPECTED_SEQUENCE_FEATURES = 192

# Validate models and scaler
if model.n_features_in_ != 8:
    raise RuntimeError("Existing model must accept 8 features.")

if sequence_model.n_features_in_ != 192:
    raise RuntimeError("Sequence model must accept 192 features.")

if feature_scaler.n_features_in_ != 8:
    raise RuntimeError("Scaler must accept 8 features.")

if list(feature_scaler.feature_names_in_) != FEATURE_NAMES:
    raise RuntimeError("Scaler feature order does not match API.")


# Input validation
class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ghi: float = Field(ge=0, allow_inf_nan=False)
    dni: float = Field(ge=0, allow_inf_nan=False)
    dhi: float = Field(ge=0, allow_inf_nan=False)
    temperature: float = Field(allow_inf_nan=False)
    humidity: float = Field(ge=0, le=100, allow_inf_nan=False)
    pressure: float = Field(gt=0, allow_inf_nan=False)
    wind_speed: float = Field(ge=0, allow_inf_nan=False)
    solar_zenith_angle: float = Field(
        ge=0, le=180, allow_inf_nan=False
    )


class HistoryObservation(PredictionInput):
    pass


class SequencePredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    history: list[HistoryObservation] = Field(
        min_length=SEQUENCE_LENGTH,
        max_length=SEQUENCE_LENGTH,
    )


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Solar Power Forecasting API is running",
        "status": "success",
    }


# Health endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "solar-forecasting-api",
        "model_loaded": model is not None,
        "sequence_model_loaded": sequence_model is not None,
        "scaler_loaded": feature_scaler is not None,
    }


# Single observation prediction
@app.post("/predict")
def predict(data: PredictionInput):
    try:
        features = np.array(
            [[
                data.ghi,
                data.dni,
                data.dhi,
                data.temperature,
                data.humidity,
                data.pressure,
                data.wind_speed,
                data.solar_zenith_angle,
            ]],
            dtype=float,
        )

        prediction = float(model.predict(features)[0])

        if not np.isfinite(prediction):
            raise HTTPException(
                status_code=500,
                detail="Model returned an invalid prediction.",
            )

        return {
            "status": "success",
            "prediction": prediction,
            "unit": "W/m\u00b2",
            "features_used": FEATURE_NAMES,
        }

    except HTTPException:
        raise

    except Exception as e:
        print("Prediction error:", e)
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check server logs.",
        )


# Sequence prediction with feature scaling
@app.post("/predict-sequence")
def predict_sequence(data: SequencePredictionInput):
    try:
        features = np.array(
            [
                [
                    obs.ghi,
                    obs.dni,
                    obs.dhi,
                    obs.temperature,
                    obs.humidity,
                    obs.pressure,
                    obs.wind_speed,
                    obs.solar_zenith_angle,
                ]
                for obs in data.history
            ],
            dtype=float,
        )

        if features.shape != (24, 8):
            raise HTTPException(
                status_code=422,
                detail="Exactly 24 observations with 8 features are required.",
            )

        # Convert raw observations into a DataFrame
        feature_df = pd.DataFrame(
            features,
            columns=FEATURE_NAMES,
        )

        # Apply the saved training scaler
        scaled_features = feature_scaler.transform(feature_df)

        # Reshape scaled observations into 192 features
        model_input = scaled_features.reshape(
            1, EXPECTED_SEQUENCE_FEATURES
        )

        # Generate prediction
        prediction = float(
            sequence_model.predict(model_input)[0]
        )

        if not np.isfinite(prediction):
            raise HTTPException(
                status_code=500,
                detail="Sequence model returned an invalid prediction.",
            )

        return {
            "status": "success",
            "prediction": prediction,
            "unit": "W/m\u00b2",
            "history_observations": SEQUENCE_LENGTH,
            "features_per_observation": FEATURES_PER_OBSERVATION,
            "scaling_applied": True,
            "forecast_horizon": "1 hour ahead",
        }

    except HTTPException:
        raise

    except Exception as e:
        print("Sequence prediction error:", e)
        raise HTTPException(
            status_code=500,
            detail="Sequence prediction failed. Check server logs.",
        )
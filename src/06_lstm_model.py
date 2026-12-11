

import os
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


# ---------------- CONFIGURATION ----------------

DATA_PATH = Path("data/processed/nsrdb_cleaned_base.csv")

# Change this only if your dataset uses another target name.
TARGET_COL = "GHI"

WINDOW_SIZE = 24
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

EPOCHS = 50
BATCH_SIZE = 32
RANDOM_SEED = 42

OUTPUT_DIR = Path("reports/lstm_model")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------- REPRODUCIBILITY ----------------

os.environ["PYTHONHASHSEED"] = str(RANDOM_SEED)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ---------------- LOAD DATASET ----------------

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    df.columns = df.columns.astype(str).str.strip()

    print("\nDataset loaded successfully!")
    print("Dataset shape:", df.shape)
    print("Available columns:", df.columns.tolist())

    # Case-insensitive target column matching
    column_map = {
        col.lower(): col for col in df.columns
    }

    if TARGET_COL.lower() in column_map:
        target = column_map[TARGET_COL.lower()]
    else:
        candidates = [
            "ghi", "solar_power", "power",
            "generation", "ac_power"
        ]

        target = next(
            (column_map[c] for c in candidates if c in column_map),
            None
        )

        if target is None:
            raise ValueError(
                "Solar target column not found. "
                "Check available columns and update TARGET_COL."
            )

    # Select numeric features
    data = df.select_dtypes(
        include=[np.number]
    ).copy()

    if target not in data.columns:
        data[target] = pd.to_numeric(
            df[target], errors="coerce"
        )

    data = data.replace(
        [np.inf, -np.inf], np.nan
    )

    data = data.ffill().dropna()

    if len(data) <= WINDOW_SIZE + 20:
        raise ValueError("Insufficient data for LSTM training.")

    print("Target column:", target)
    print("Cleaned dataset shape:", data.shape)

    return data, target


# ---------------- CREATE SEQUENCES ----------------

def create_sequences(X, y, window_size, start, end):

    X_seq = []
    y_seq = []

    for i in range(max(start, window_size), end):

        X_seq.append(
            X[i - window_size:i]
        )

        y_seq.append(y[i])

    return (
        np.asarray(X_seq, dtype=np.float32),
        np.asarray(y_seq, dtype=np.float32)
    )


# ---------------- BUILD LSTM ARCHITECTURE ----------------

def build_lstm_model(window_size, n_features):

    model = Sequential([

        Input(shape=(window_size, n_features)),

        # First LSTM layer
        LSTM(
            64,
            return_sequences=True
        ),

        Dropout(0.20),

        # Second LSTM layer
        LSTM(
            32,
            return_sequences=False
        ),

        Dropout(0.20),

        # Dense layers
        Dense(16, activation="relu"),

        Dense(1)

    ])

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="mse",

        metrics=["mae"]

    )

    return model


# ---------------- TRAINING PIPELINE ----------------

def main():

    data, target_col = load_dataset()

    feature_columns = data.columns.tolist()

    X_raw = data[feature_columns].values

    y_raw = data[target_col].values.reshape(-1, 1)

    total_rows = len(data)

    train_end = int(total_rows * TRAIN_RATIO)

    val_end = int(
        total_rows * (TRAIN_RATIO + VAL_RATIO)
    )

    # Fit scalers only on training data
    feature_scaler = MinMaxScaler()

    target_scaler = MinMaxScaler()

    feature_scaler.fit(X_raw[:train_end])

    target_scaler.fit(y_raw[:train_end])

    X_scaled = feature_scaler.transform(X_raw)

    y_scaled = target_scaler.transform(
        y_raw
    ).ravel()

    # Create chronological sequences
    X_train, y_train = create_sequences(
        X_scaled, y_scaled,
        WINDOW_SIZE, 0, train_end
    )

    X_val, y_val = create_sequences(
        X_scaled, y_scaled,
        WINDOW_SIZE, train_end, val_end
    )

    X_test, y_test = create_sequences(
        X_scaled, y_scaled,
        WINDOW_SIZE, val_end, total_rows
    )

    print("\nSEQUENCE DATA SHAPES")

    print("Training:", X_train.shape)

    print("Validation:", X_val.shape)

    print("Testing:", X_test.shape)

    if min(len(X_train), len(X_val), len(X_test)) == 0:
        raise ValueError("One data split has no sequences.")

    # Build model
    model = build_lstm_model(
        WINDOW_SIZE,
        len(feature_columns)
    )

    print("\nLSTM MODEL ARCHITECTURE")

    model.summary()

    # Training callbacks
    callbacks = [

        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=0.000001
        )

    ]

    # Train model
    print("\nSTARTING LSTM TRAINING...")

    history = model.fit(

        X_train,
        y_train,

        validation_data=(X_val, y_val),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        callbacks=callbacks,

        shuffle=False,

        verbose=1

    )

    # ---------------- MODEL EVALUATION ----------------

    predictions_scaled = model.predict(
        X_test,
        verbose=0
    )

    actual = target_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).ravel()

    predicted = target_scaler.inverse_transform(
        predictions_scaled
    ).ravel()

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(
        actual, predicted
    )

    print("\nLSTM TEST RESULTS")

    print("MAE:", round(mae, 4))

    print("RMSE:", round(rmse, 4))

    print("R2 Score:", round(r2, 4))

    # ---------------- SAVE MODEL ----------------

    model.save(
        OUTPUT_DIR / "solar_lstm_model.keras"
    )

    joblib.dump(
        feature_scaler,
        OUTPUT_DIR / "feature_scaler.pkl"
    )

    joblib.dump(
        target_scaler,
        OUTPUT_DIR / "target_scaler.pkl"
    )

    # Save metrics
    metrics = {

        "model": "Stacked LSTM",

        "window_size": WINDOW_SIZE,

        "features": feature_columns,

        "target": target_col,

        "MAE": float(mae),

        "RMSE": float(rmse),

        "R2_Score": float(r2)

    }

    with open(
        OUTPUT_DIR / "lstm_metrics.json",
        "w"
    ) as f:

        json.dump(metrics, f, indent=4)

    # Save predictions
    pd.DataFrame({

        "Actual": actual,

        "Predicted": predicted

    }).to_csv(
        OUTPUT_DIR / "lstm_predictions.csv",
        index=False
    )

    # ---------------- TRAINING LOSS GRAPH ----------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title("LSTM Training and Validation Loss")

    plt.xlabel("Epochs")

    plt.ylabel("MSE Loss")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "lstm_training_loss.png",
        dpi=200
    )

    plt.close()

    # ---------------- ACTUAL VS PREDICTED GRAPH ----------------

    plt.figure(figsize=(12, 5))

    plt.plot(
        actual,
        label="Actual Solar Output"
    )

    plt.plot(
        predicted,
        label="Predicted Solar Output"
    )

    plt.title("Actual vs Predicted Solar Output")

    plt.xlabel("Test Time Steps")

    plt.ylabel(target_col)

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "lstm_actual_vs_predicted.png",
        dpi=200
    )

    plt.close()

    print("\nTASK COMPLETED SUCCESSFULLY!")

    print("All outputs saved in:", OUTPUT_DIR)


# ---------------- MAIN ----------------

if __name__ == "__main__":

    main()
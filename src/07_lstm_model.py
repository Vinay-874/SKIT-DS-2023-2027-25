import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Configuration
DATA_PATH = "data/solar_data.csv"
TARGET_COLUMN = "GHI"
TIME_STEPS = 24
EPOCHS = 50
BATCH_SIZE = 32

OUTPUT_DIR = "reports/lstm_model"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load dataset
from pathlib import Path

# Automatically locate CSV files inside data folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FOLDER = PROJECT_ROOT / "data"

csv_files = list(DATA_FOLDER.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        "No CSV dataset found inside the data folder!"
    )

print("\nAvailable datasets:")
for i, file in enumerate(csv_files):
    print(i, file)

# Select the first dataset temporarily
DATA_PATH = csv_files[0]

print("\nLoading dataset:", DATA_PATH)

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# Clean data
df = df.select_dtypes(include=[np.number])
df = df.replace([np.inf, -np.inf], np.nan)
df = df.interpolate().dropna()

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        f"Target '{TARGET_COLUMN}' not found. "
        f"Available columns: {list(df.columns)}"
    )

# Use chronological train-test split
values = df.values
split = int(len(values) * 0.80)

if split <= TIME_STEPS or len(values) - split <= TIME_STEPS:
    raise ValueError("Dataset is too small for the selected time steps.")

# Fit scaler only on training data
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(values[:split])
test_scaled = scaler.transform(values[split:])

target_index = list(df.columns).index(TARGET_COLUMN)

# Create sequences
def create_sequences(data, time_steps, target_index):
    X, y = [], []

    for i in range(time_steps, len(data)):
        X.append(data[i-time_steps:i])
        y.append(data[i, target_index])

    return np.array(X), np.array(y)

X_train, y_train = create_sequences(
    train_scaled, TIME_STEPS, target_index
)

# Include previous training observations as test context
test_context = np.vstack([
    train_scaled[-TIME_STEPS:],
    test_scaled
])

X_test, y_test = create_sequences(
    test_context, TIME_STEPS, target_index
)

# Build LSTM architecture
model = Sequential([
    tf.keras.Input(shape=(TIME_STEPS, X_train.shape[2])),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model.summary()

# Early stopping
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=7,
    restore_best_weights=True
)

# Train model
history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    shuffle=False,
    verbose=1
)

# Predict
pred_scaled = model.predict(X_test).reshape(-1)

# Convert predictions back to original scale
target_scaler = MinMaxScaler()
target_scaler.min_ = scaler.min_[target_index:target_index+1]
target_scaler.scale_ = scaler.scale_[target_index:target_index+1]
target_scaler.data_min_ = scaler.data_min_[target_index:target_index+1]
target_scaler.data_max_ = scaler.data_max_[target_index:target_index+1]
target_scaler.data_range_ = scaler.data_range_[target_index:target_index+1]
target_scaler.n_features_in_ = 1

y_actual = target_scaler.inverse_transform(
    y_test.reshape(-1, 1)
).flatten()

y_pred = target_scaler.inverse_transform(
    pred_scaled.reshape(-1, 1)
).flatten()

# Evaluation metrics
mae = mean_absolute_error(y_actual, y_pred)
rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
r2 = r2_score(y_actual, y_pred)

print("\nLSTM MODEL PERFORMANCE")
print("----------------------")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save model and scaler
model.save(os.path.join(OUTPUT_DIR, "lstm_model.keras"))
joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.pkl"))

# Save predictions
pd.DataFrame({
    "Actual": y_actual,
    "Predicted": y_pred
}).to_csv(
    os.path.join(OUTPUT_DIR, "predictions.csv"),
    index=False
)

# Plot training loss
plt.figure(figsize=(10, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("LSTM Training Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_loss.png"))
plt.close()

# Actual vs predicted
plt.figure(figsize=(10, 5))
plt.plot(y_actual, label="Actual")
plt.plot(y_pred, label="Predicted")
plt.title("Actual vs Predicted GHI")
plt.xlabel("Time")
plt.ylabel("GHI")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"))
plt.close()

print("\nLSTM training completed successfully!")
print("Results saved in:", OUTPUT_DIR)
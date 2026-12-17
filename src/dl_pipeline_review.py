from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# --- Configuration ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "nsrdb_cleaned_base.csv"
TIMESTAMP_COL = "Timestamp"
TARGET_COL = "Target_GHI_NextHour"
SEQ_LEN = 24
HORIZON = 1
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15



def build_sliding_windows(
    X_scaled: np.ndarray,
    y: np.ndarray,
    seq_len: int,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Create (samples, seq_len, features) windows and aligned targets without future leakage."""
    xs, ys = [], []
    limit = len(X_scaled) - seq_len - horizon + 1
    for i in range(max(0, limit)):
        window_x = X_scaled[i : i + seq_len]
        target_y = y[i + seq_len + horizon - 1]
        xs.append(window_x)
        ys.append(target_y)
    if not xs:
        return (
            np.empty((0, seq_len, X_scaled.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH.resolve()}")

    df = pd.read_csv(DATA_PATH)
    if TIMESTAMP_COL and TIMESTAMP_COL in df.columns:
        df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL])
        df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)

    if TARGET_COL not in df.columns:
        raise KeyError(f"Target column '{TARGET_COL}' missing. Available: {list(df.columns)}")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c != TARGET_COL]
    if not feature_cols:
        raise ValueError("No numeric feature columns found besides the target.")

    X_raw = df[feature_cols].to_numpy(dtype=np.float32)
    y_raw = df[TARGET_COL].to_numpy(dtype=np.float32)

    n_rows = len(df)
    train_end = int(n_rows * TRAIN_RATIO)
    val_end = int(n_rows * (TRAIN_RATIO + VAL_RATIO))

    # Chronological split BEFORE fitting scaler (prevents validation/test leakage)
    X_train_raw, y_train_raw = X_raw[:train_end], y_raw[:train_end]
    X_val_raw, y_val_raw = X_raw[train_end:val_end], y_raw[train_end:val_end]
    X_test_raw, y_test_raw = X_raw[val_end:], y_raw[val_end:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    X_train_seq, y_train_seq = build_sliding_windows(X_train_scaled, y_train_raw, SEQ_LEN, HORIZON)
    X_val_seq, y_val_seq = build_sliding_windows(X_val_scaled, y_val_raw, SEQ_LEN, HORIZON)
    X_test_seq, y_test_seq = build_sliding_windows(X_test_scaled, y_test_raw, SEQ_LEN, HORIZON)

    checks = {
        "rows_loaded": int(n_rows),
        "feature_count": int(len(feature_cols)),
        "seq_len": int(SEQ_LEN),
        "horizon": int(HORIZON),
        "scaler_mean_finite": bool(np.isfinite(scaler.mean_).all()),
        "scaler_scale_non_zero": bool((scaler.scale_ > 0).all()),
        "no_nan_in_train_seq": bool(np.isnan(X_train_seq).sum() == 0 and np.isnan(y_train_seq).sum() == 0),
        "no_nan_in_val_seq": bool(np.isnan(X_val_seq).sum() == 0 and np.isnan(y_val_seq).sum() == 0),
        "no_nan_in_test_seq": bool(np.isnan(X_test_seq).sum() == 0 and np.isnan(y_test_seq).sum() == 0),
        "X_train_seq_shape": list(X_train_seq.shape),
        "y_train_seq_shape": list(y_train_seq.shape),
        "X_val_seq_shape": list(X_val_seq.shape),
        "y_val_seq_shape": list(y_val_seq.shape),
        "X_test_seq_shape": list(X_test_seq.shape),
        "y_test_seq_shape": list(y_test_seq.shape),
        "expected_lstm_input_shape": [None, SEQ_LEN, len(feature_cols)],
    }

    print("=== Deep Learning Pipeline Review ===")
    for k, v in checks.items():
        print(f"{k}: {v}")

    


if __name__ == "__main__":
    main()
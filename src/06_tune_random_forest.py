"""
Member 2 - User Story 6: ML & Tune Random Forest Model.

Loads the existing chronological train/validation/test splits from
reports/data_splitting/, constructs leak-free 24-timestep sequence windows
matching the baseline pipeline in reports/model_training/random_forest/metrics.json,
tunes a RandomForestRegressor via TimeSeriesSplit(n_splits=5) and
RandomizedSearchCV(n_jobs=-1, random_state=42), compares against baseline metrics
(MAE, RMSE, R2), and saves:
  - reports/model_training/random_forest/rf_tuning_results.csv
  - models/rf_tuned.joblib
  - reports/figures/rf_tuning/actual_vs_predicted.png
  - reports/figures/rf_tuning/top_15_feature_importance.png
"""

from pathlib import Path
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit


# ---------------------------------------------------------------------------
# Project configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = PROJECT_ROOT / "reports" / "data_splitting"
BASELINE_METRICS_PATH = (
    PROJECT_ROOT / "reports" / "model_training" / "random_forest" / "metrics.json"
)
RESULTS_CSV_PATH = (
    PROJECT_ROOT
    / "reports"
    / "model_training"
    / "random_forest"
    / "rf_tuning_results.csv"
)
MODEL_OUTPUT_PATH = PROJECT_ROOT / "models" / "rf_tuned.joblib"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "rf_tuning"

TIME_COLUMN = "Timestamp"
TARGET_COLUMN = "Target_GHI_NextHour"
WINDOW_SIZE = 24
RANDOM_STATE = 42
N_SPLITS = 5
N_ITER = 20

# Match the exact 8 meteorological/solar features used in the baseline pipeline
# (reports/model_training/random_forest/metrics.json -> 24 x 8 = 192 features).
FEATURE_COLUMNS = [
    "GHI",
    "DNI",
    "DHI",
    "Temperature",
    "Relative Humidity",
    "Pressure",
    "Wind Speed",
    "Solar Zenith Angle",
]

FEATURE_DISPLAY_NAMES = {
    "Relative Humidity": "Humidity",
}


# ---------------------------------------------------------------------------
# Data loading & windowing
# ---------------------------------------------------------------------------
def load_split(split_name: str) -> pd.DataFrame:
    path = SPLIT_DIR / f"{split_name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")

    df = pd.read_csv(path)
    required = [TIME_COLUMN, TARGET_COLUMN] + FEATURE_COLUMNS
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {split_name}.csv: {missing}")

    df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN], utc=True, errors="raise")
    df = df.sort_values(TIME_COLUMN).reset_index(drop=True)

    if not df[TIME_COLUMN].is_monotonic_increasing:
        raise ValueError(f"Timestamps in {split_name}.csv are not monotonic increasing.")

    return df


def build_feature_names(window_size: int = WINDOW_SIZE) -> list[str]:
    names = []
    for lag in range(window_size - 1, -1, -1):
        suffix = "t0" if lag == 0 else f"t-{lag}"
        for col in FEATURE_COLUMNS:
            display = FEATURE_DISPLAY_NAMES.get(col, col)
            names.append(f"{display}_{suffix}")
    return names


def create_windowed_features(
    df: pd.DataFrame,
    imputation_medians: pd.Series,
    window_size: int = WINDOW_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create flattened (n_samples, window_size * n_features) windows inside a single split."""
    X_raw = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    X_raw = X_raw.replace([np.inf, -np.inf], np.nan).fillna(imputation_medians)
    y_raw = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").to_numpy(dtype=np.float64)

    X_arr = X_raw.to_numpy(dtype=np.float32)
    if not np.isfinite(X_arr).all() or not np.isfinite(y_raw).all():
        raise ValueError("Non-finite values detected after imputation.")

    if window_size >= len(X_arr):
        raise ValueError("window_size must be smaller than the split length.")

    n_samples = len(X_arr) - window_size + 1
    X_seq = np.empty((n_samples, window_size * X_arr.shape[1]), dtype=np.float32)
    y_seq = np.empty(n_samples, dtype=np.float64)

    for idx in range(n_samples):
        X_seq[idx] = X_arr[idx : idx + window_size].reshape(-1)
        y_seq[idx] = y_raw[idx + window_size - 1]

    timestamps = df[TIME_COLUMN].iloc[window_size - 1 :].to_numpy()
    return X_seq, y_seq, timestamps


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def load_baseline_metrics() -> dict:
    if not BASELINE_METRICS_PATH.exists():
        raise FileNotFoundError(f"Baseline metrics not found: {BASELINE_METRICS_PATH}")
    with open(BASELINE_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_actual_vs_predicted(
    timestamps: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict[str, float],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [1.2, 1.0]})

    # Top panel: first 7 days (336 half-hour samples) of test predictions
    slice_len = min(336, len(y_true))
    ts_slice = pd.to_datetime(timestamps[:slice_len])

    axes[0].plot(ts_slice, y_true[:slice_len], label="Actual GHI", color="#1f77b4", linewidth=1.6)
    axes[0].plot(
        ts_slice,
        y_pred[:slice_len],
        label="Predicted GHI (Tuned RF)",
        color="#ff7f0e",
        linewidth=1.4,
        linestyle="--",
    )
    axes[0].set_title(
        "Tuned Random Forest - Actual vs. Predicted GHI (First 7 Days of Test Set)",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel("Timestamp (UTC)")
    axes[0].set_ylabel("GHI (W/m²)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    # Bottom panel: full test set scatter plot
    axes[1].scatter(y_true, y_pred, alpha=0.35, s=14, color="#2ca02c", edgecolors="none")
    max_val = max(float(np.max(y_true)), float(np.max(y_pred)))
    axes[1].plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Ideal (y = x)")
    axes[1].set_title(
        "Full Test Set Parity Plot (Actual vs. Predicted GHI)",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_xlabel("Actual GHI (W/m²)")
    axes[1].set_ylabel("Predicted GHI (W/m²)")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, alpha=0.3)

    metrics_text = (
        f"MAE:  {metrics['MAE']:.4f} W/m²\n"
        f"RMSE: {metrics['RMSE']:.4f} W/m²\n"
        f"R²:   {metrics['R2']:.4f}"
    )
    axes[1].text(
        0.98,
        0.06,
        metrics_text,
        transform=axes[1].transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_top_feature_importance(
    importances: np.ndarray,
    feature_names: list[str],
    output_path: Path,
    top_n: int = 15,
) -> pd.DataFrame:
    importance_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    plot_df = importance_df.iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(plot_df["Feature"], plot_df["Importance"], color="#1f77b4", edgecolor="#165a8a")
    ax.set_title(
        f"Tuned Random Forest - Top {top_n} Feature Importances",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Mean Decrease in Impurity (Importance)")
    ax.set_ylabel("Feature (Lag)")
    ax.grid(True, axis="x", alpha=0.3)

    max_imp = float(plot_df["Importance"].max())
    for bar, val in zip(bars, plot_df["Importance"]):
        ax.text(
            val + max_imp * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=8.5,
        )

    ax.set_xlim(0, max_imp * 1.15)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return importance_df


# ---------------------------------------------------------------------------
# Main tuning pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 65)
    print("MEMBER 2 - USER STORY 6: RANDOM FOREST HYPERPARAMETER TUNING")
    print("=" * 65)

    # 1. Load chronological splits and validate zero temporal overlap
    train_df = load_split("train")
    val_df = load_split("validation")
    test_df = load_split("test")

    if not (
        train_df[TIME_COLUMN].max() < val_df[TIME_COLUMN].min()
        and val_df[TIME_COLUMN].max() < test_df[TIME_COLUMN].min()
    ):
        raise ValueError("Temporal overlap detected across train/validation/test splits.")

    print("\nLoaded chronological splits from reports/data_splitting/:")
    print(f"  Train:      {train_df.shape} ({train_df[TIME_COLUMN].min()} -> {train_df[TIME_COLUMN].max()})")
    print(f"  Validation: {val_df.shape} ({val_df[TIME_COLUMN].min()} -> {val_df[TIME_COLUMN].max()})")
    print(f"  Test:       {test_df.shape} ({test_df[TIME_COLUMN].min()} -> {test_df[TIME_COLUMN].max()})")

    # Fit imputation medians on training split only
    train_medians = (
        train_df[FEATURE_COLUMNS]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .median()
        .fillna(0.0)
    )

    X_train, y_train, _ = create_windowed_features(train_df, train_medians, WINDOW_SIZE)
    X_val, y_val, _ = create_windowed_features(val_df, train_medians, WINDOW_SIZE)
    X_test, y_test, test_timestamps = create_windowed_features(test_df, train_medians, WINDOW_SIZE)
    feature_names = build_feature_names(WINDOW_SIZE)

    print(f"\nConstructed {WINDOW_SIZE}-step sequence windows ({len(feature_names)} features):")
    print(f"  X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"  X_val={X_val.shape},   y_val={y_val.shape}")
    print(f"  X_test={X_test.shape},  y_test={y_test.shape}")

    # 2. Tune RandomForestRegressor with TimeSeriesSplit(n_splits=5) + RandomizedSearchCV
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)

    # Verify strict chronological ordering across CV folds
    train_ts = train_df[TIME_COLUMN].iloc[WINDOW_SIZE - 1 :].reset_index(drop=True)
    for fold, (tr_idx, va_idx) in enumerate(tscv.split(X_train), start=1):
        if train_ts.iloc[tr_idx].max() >= train_ts.iloc[va_idx].min():
            raise ValueError(f"Temporal overlap detected in TimeSeriesSplit fold {fold}.")

    param_distributions = {
        "n_estimators": [100, 150, 200, 300, 400],
        "max_depth": [10, 15, 20, 25, 30, None],
        "min_samples_split": [2, 4, 6, 10],
        "min_samples_leaf": [1, 2, 3, 4, 6],
        "max_features": [0.25, 0.4, 0.5, 0.7, 1.0, "sqrt", "log2"],
        "bootstrap": [True],
    }

    # Use n_jobs=1 on the inner estimator to avoid CPU oversubscription while
    # RandomizedSearchCV parallelizes across folds/candidates with n_jobs=-1.
    base_estimator = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1)

    search = RandomizedSearchCV(
        estimator=base_estimator,
        param_distributions=param_distributions,
        n_iter=N_ITER,
        scoring="neg_root_mean_squared_error",
        cv=tscv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
        verbose=1,
        return_train_score=False,
    )

    print(
        f"\nRunning RandomizedSearchCV (n_iter={N_ITER}, cv=TimeSeriesSplit({N_SPLITS}), "
        f"n_jobs=-1, random_state={RANDOM_STATE})..."
    )
    start_time = time.time()
    search.fit(X_train, y_train)
    tuning_seconds = time.time() - start_time

    best_model: RandomForestRegressor = search.best_estimator_
    best_params = search.best_params_
    best_cv_rmse = float(-search.best_score_)

    print(f"\nTuning completed in {tuning_seconds:.2f}s")
    print(f"Best CV RMSE (TimeSeriesSplit-{N_SPLITS}): {best_cv_rmse:.4f}")
    print("Best hyperparameters:")
    for key, val in sorted(best_params.items()):
        print(f"  {key}: {val}")

    # 3. Evaluate on validation and test splits & compare with baseline metrics.json
    val_preds = best_model.predict(X_val)
    test_preds = best_model.predict(X_test)

    tuned_val_metrics = compute_metrics(y_val, val_preds)
    tuned_test_metrics = compute_metrics(y_test, test_preds)

    baseline = load_baseline_metrics()
    baseline_val = baseline["validation_metrics"]
    baseline_test = baseline["test_metrics"]
    baseline_time = baseline.get("training_time_seconds")
    baseline_params = baseline.get("parameters", {})

    rows = []
    for split_name, b_metrics, t_metrics in [
        ("validation", baseline_val, tuned_val_metrics),
        ("test", baseline_test, tuned_test_metrics),
    ]:
        rows.append({
            "Model": "Baseline RandomForest",
            "Split": split_name,
            "MAE": b_metrics["MAE"],
            "RMSE": b_metrics["RMSE"],
            "R2": b_metrics["R2"],
            "Delta_MAE": 0.0,
            "Delta_RMSE": 0.0,
            "Delta_R2": 0.0,
            "CV_RMSE": np.nan,
            "Time_Seconds": baseline_time,
            "Parameters": json.dumps({
                k: baseline_params.get(k)
                for k in sorted(param_distributions.keys())
                if k in baseline_params
            }),
        })
        rows.append({
            "Model": "Tuned RandomForest",
            "Split": split_name,
            "MAE": t_metrics["MAE"],
            "RMSE": t_metrics["RMSE"],
            "R2": t_metrics["R2"],
            "Delta_MAE": t_metrics["MAE"] - b_metrics["MAE"],
            "Delta_RMSE": t_metrics["RMSE"] - b_metrics["RMSE"],
            "Delta_R2": t_metrics["R2"] - b_metrics["R2"],
            "CV_RMSE": best_cv_rmse,
            "Time_Seconds": round(tuning_seconds, 2),
            "Parameters": json.dumps(best_params, sort_keys=True),
        })

    results_df = pd.DataFrame(rows)

    print("\n" + "=" * 65)
    print("BASELINE VS. TUNED RANDOM FOREST METRICS")
    print("=" * 65)
    print(
        results_df[["Model", "Split", "MAE", "RMSE", "R2", "Delta_MAE", "Delta_RMSE", "Delta_R2"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    # 4. Save comparison CSV, best model, and diagnostic plots
    RESULTS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_CSV_PATH, index=False)

    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_OUTPUT_PATH)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    avp_path = FIGURES_DIR / "actual_vs_predicted.png"
    fi_path = FIGURES_DIR / "top_15_feature_importance.png"

    plot_actual_vs_predicted(test_timestamps, y_test, test_preds, tuned_test_metrics, avp_path)
    top_features_df = plot_top_feature_importance(
        best_model.feature_importances_, feature_names, fi_path, top_n=15
    )

    print("\nTop 15 Feature Importances:")
    print(top_features_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nSaved artifacts:")
    print(f"  Comparison table:   {RESULTS_CSV_PATH}")
    print(f"  Tuned model:        {MODEL_OUTPUT_PATH}")
    print(f"  Actual vs Pred:     {avp_path}")
    print(f"  Feature Importance: {fi_path}")
    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()

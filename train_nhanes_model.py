
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "nhanes_phq9_model_data.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "PHQ9_Score"

NUMERIC_FEATURES = ["RIDAGEYR", "INDFMPIR"]
CATEGORICAL_FEATURES = [
    "RIAGENDR",
    "RIDRETH3",
    "DMDEDUC2",
    "DMDMARTZ",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def make_one_hot_encoder():
    # Supports both newer and older scikit-learn versions.
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=True
        )


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required = FEATURES + [TARGET]
    missing_columns = [c for c in required if c not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # SEQN is deliberately excluded because it is an identifier.
    X = df[FEATURES].copy()
    y = df[TARGET].astype(float)

    # Reserve test data that models won't train on.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder()),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    models = {
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=150,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.05,
            random_state=42,
        ),
    }

    # Predicting the training-set average is our baseline.
    baseline_value = float(y_train.mean())
    baseline_predictions = np.full(
        len(y_test), baseline_value
    )
    baseline_mae = mean_absolute_error(
        y_test, baseline_predictions
    )

    print("Dataset rows:", len(df))
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Input features:", FEATURES)
    print(f"\nMean-only baseline MAE: {baseline_mae:.3f}")
    print("\nModel comparison (lower MAE/RMSE is better):")

    results = []
    fitted_models = {}

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })
        fitted_models[name] = pipeline

        print(
            f"{name}: MAE={mae:.3f}, "
            f"RMSE={rmse:.3f}, R2={r2:.3f}"
        )

    results.sort(key=lambda item: item["MAE"])

    print("\nSorted results:")
    for result in results:
        print(
            f"{result['Model']}: "
            f"MAE={result['MAE']:.3f}, "
            f"RMSE={result['RMSE']:.3f}, "
            f"R2={result['R2']:.3f}"
        )

    best = results[0]
    print("\nLowest test MAE:", best["Model"])
    print(f"Baseline MAE: {baseline_mae:.3f}")
    print(f"Best model MAE: {best['MAE']:.3f}")

    # Save separately; never overwrite the existing model.
    if best["MAE"] < baseline_mae:
        output_path = MODEL_DIR / "nhanes_phq9_model.joblib"
        joblib.dump({
            "pipeline": fitted_models[best["Model"]],
            "model_name": best["Model"],
            "target": TARGET,
            "features": FEATURES,
            "test_mae": best["MAE"],
            "test_rmse": best["RMSE"],
            "test_r2": best["R2"],
            "baseline_mae": baseline_mae,
            "dataset": "NHANES DPQ_L + DEMO_L",
        }, output_path)
        print("\nModel bundle saved to:", output_path)
    else:
        print(
            "\nNo model beat the mean-only baseline. "
            "Nothing was saved as a recommended model."
        )
        print(
            "This is a valid result: demographic data alone "
            "may not predict PHQ-9 scores accurately."
        )


if __name__ == "__main__":
    main()

from pathlib import Path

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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.linear_model import Ridge


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "anxiety_depression_data.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "mental_health_model_v2.joblib"

TARGET = "Depression_Score"

# Exclude Medication_Use and Substance_Use for now because
# a large proportion of their values are missing.
FEATURES = [
    "Age",
    "Gender",
    "Education_Level",
    "Employment_Status",
    "Sleep_Hours",
    "Physical_Activity_Hrs",
    "Social_Support_Score",
    "Anxiety_Score",
    "Stress_Level",
    "Family_History_Mental_Illness",
    "Chronic_Illnesses",
    "Therapy",
    "Meditation",
    "Financial_Stress",
    "Work_Stress",
    "Self_Esteem_Score",
    "Life_Satisfaction_Score",
    "Loneliness_Score",
]

CATEGORICAL = [
    "Gender",
    "Education_Level",
    "Employment_Status",
]

NUMERICAL = [
    col for col in FEATURES if col not in CATEGORICAL
]


def make_one_hot_encoder():
    # Supports both newer and older scikit-learn versions.
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,
        )


def make_pipeline(regressor):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", make_one_hot_encoder()),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERICAL),
        ("categorical", categorical_pipeline, CATEGORICAL),
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", regressor),
    ])


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required = FEATURES + [TARGET]
    missing_columns = [
        col for col in required if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[required].copy()
    df[TARGET] = pd.to_numeric(
        df[TARGET], errors="coerce"
    )
    df = df.dropna(subset=[TARGET])

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            random_state=42,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=150,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=42,
        ),
        "SVR": SVR(kernel="rbf"),
        "Ridge Regression": Ridge(),
    }

    results = []
    fitted_models = {}

    print(f"Dataset rows: {len(df)}")
    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")
    print(f"Features used: {len(FEATURES)}")
    print("\nTraining and evaluating models...\n")

    for name, regressor in models.items():
        pipeline = make_pipeline(regressor)
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )
        r2 = r2_score(y_test, predictions)

        results.append({
            "model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

        fitted_models[name] = pipeline

        print(
            f"{name}: "
            f"MAE={mae:.3f}, "
            f"RMSE={rmse:.3f}, "
            f"R2={r2:.3f}"
        )

    results.sort(key=lambda row: row["MAE"])
    best = results[0]
    best_pipeline = fitted_models[best["model"]]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_bundle = {
        "model": best_pipeline,
        "features": FEATURES,
        "target": TARGET,
        "metrics": best,
        "dataset_type": "external_dataset_experimental",
    }

    joblib.dump(model_bundle, MODEL_PATH)

    print("\n--- MODEL COMPARISON ---")
    print(pd.DataFrame(results).to_string(
        index=False,
        formatters={
            "MAE": "{:.3f}".format,
            "RMSE": "{:.3f}".format,
            "R2": "{:.3f}".format,
        },
    ))

    print(f"\nSelected by lowest MAE: {best['model']}")
    print(f"Saved new model to: {MODEL_PATH}")
    print("\nExisting model file was not replaced.")


if __name__ == "__main__":
    main()
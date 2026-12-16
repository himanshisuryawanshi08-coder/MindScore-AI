

from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).resolve().parent

# Existing demo model
MODEL_PATH = BASE_DIR / "model" / "mental_health_model.joblib"

# New NHANES model
NHANES_MODEL_PATH = BASE_DIR / "model" / "nhanes_phq9_model.joblib"


# --------------------------------------------------
# LOAD BOTH MODELS
# --------------------------------------------------

saved_model = (
    joblib.load(MODEL_PATH)
    if MODEL_PATH.exists()
    else None
)

nhanes_model = (
    joblib.load(NHANES_MODEL_PATH)
    if NHANES_MODEL_PATH.exists()
    else None
)


# --------------------------------------------------
# EXISTING ASSESSMENT FEATURES
# --------------------------------------------------

FEATURES = [
    "age",
    "academic",
    "study",
    "sleep",
    "activity",
    "social",
    "stress",
    "satisfaction",
    "mood",
]


LABELS = {
    "stress": "Stress level",
    "sleep": "Sleep quality",
    "mood": "Recent mood",
    "academic": "Academic pressure",
    "social": "Social interaction",
    "activity": "Physical activity",
    "satisfaction": "Study/work satisfaction",
}


# --------------------------------------------------
# HOME ROUTE
# --------------------------------------------------

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "MindScore AI backend is running",
        "status": "success",
        "available_endpoints": [
            "/api/health",
            "/api/predict",
            "/api/predict-nhanes",
        ],
    })


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model_trained": saved_model is not None,
        "nhanes_model_loaded": nhanes_model is not None,
    })


# --------------------------------------------------
# EXISTING MODEL PREDICTION
# DO NOT CHANGE THE EXISTING FRONTEND INPUTS
# --------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def predict():

    if saved_model is None:
        return jsonify({
            "error": "Existing model not found. Train the model first."
        }), 503

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Please submit valid JSON data."
        }), 400

    missing = [key for key in FEATURES if key not in data]

    if missing:
        return jsonify({
            "error": "Missing fields: " + ", ".join(missing)
        }), 400

    try:
        values = {
            key: float(data[key])
            for key in FEATURES
        }
    except (TypeError, ValueError):
        return jsonify({
            "error": "All answers must be valid numbers."
        }), 400

    # Validate age
    if not 13 <= values["age"] <= 100:
        return jsonify({
            "error": "Age must be between 13 and 100."
        }), 400

    # Academic pressure: 0, 1, or 2
    if values["academic"] not in (0, 1, 2):
        return jsonify({
            "error": "Invalid academic pressure."
        }), 400

    # Study/work hours: 0 to 24
    if not 0 <= values["study"] <= 24:
        return jsonify({
            "error": "Study/work hours must be between 0 and 24."
        }), 400

    # Remaining questionnaire values
    for key in [
        "sleep",
        "activity",
        "social",
        "stress",
        "satisfaction",
        "mood",
    ]:
        if values[key] not in (0, 1, 2):
            return jsonify({
                "error": f"Invalid value for {key}."
            }), 400

    # Preserve the original feature order
    row = pd.DataFrame(
        [[values[key] for key in FEATURES]],
        columns=FEATURES,
    )

    try:
        score = float(
            saved_model["model"].predict(row)[0]
        )
    except Exception:
        app.logger.exception("Existing model prediction failed")
        return jsonify({
            "error": "Prediction failed. Please try again."
        }), 500

    score = round(
        max(0.0, min(100.0, score)),
        1,
    )

    # Demo score bands, not clinical categories
    if score >= 75:
        category = "Higher predicted score"
    elif score >= 55:
        category = "Mid-range predicted score"
    elif score >= 35:
        category = "Lower predicted score"
    else:
        category = "Very low predicted score"

    return jsonify({
        "score": score,
        "category": category,
        "model_type": "Random Forest regression",
        "dataset_type": saved_model.get(
            "dataset_type",
            "Simulated demonstration data",
        ),
        "notice": (
            "Experimental output from simulated training data. "
            "Not a validated mental health assessment or diagnosis."
        ),
    })


# --------------------------------------------------
# NEW NHANES MODEL PREDICTION
# Separate endpoint; uses its own trained features
# --------------------------------------------------

@app.route("/api/predict-nhanes", methods=["POST"])
def predict_nhanes():

    if nhanes_model is None:
        return jsonify({
            "error": (
                "NHANES model not found. "
                "Check backend/model/nhanes_phq9_model.joblib."
            )
        }), 503

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Please submit valid JSON data."
        }), 400

    features = nhanes_model["features"]

    missing = [
        key for key in features
        if key not in data
    ]

    if missing:
        return jsonify({
            "error": "Missing fields: " + ", ".join(missing)
        }), 400

    try:
        values = {
            key: float(data[key])
            for key in features
        }
    except (TypeError, ValueError):
        return jsonify({
            "error": "All fields must contain valid numbers."
        }), 400

    # Basic input validation
    if not 18 <= values["RIDAGEYR"] <= 120:
        return jsonify({
            "error": "Age must be between 18 and 120."
        }), 400

    if not 0 <= values["INDFMPIR"] <= 10:
        return jsonify({
            "error": "Income-to-poverty ratio must be between 0 and 10."
        }), 400

    if values["RIAGENDR"] not in (1, 2):
        return jsonify({
            "error": "RIAGENDR must be 1 or 2, as coded in NHANES."
        }), 400

    # The other categorical codes must also match
    # the categories used in the training dataset.
    categorical_codes = {
        "RIDRETH3": {1, 2, 3, 4, 6, 7},
        "DMDEDUC2": {1, 2, 3, 4, 5, 7, 9},
        "DMDMARTZ": {1, 2, 3, 77, 99},
    }

    for key, allowed in categorical_codes.items():
        if key in values and values[key] not in allowed:
            return jsonify({
                "error": f"Invalid NHANES code for {key}."
            }), 400

    row = pd.DataFrame(
        [values],
        columns=features,
    )

    try:
        prediction = float(
            nhanes_model["pipeline"].predict(row)[0]
        )
    except Exception:
        app.logger.exception("NHANES prediction failed")
        return jsonify({
            "error": (
                "NHANES prediction failed. "
                "Check the submitted feature values."
            )
        }), 500

    # PHQ-9 total score has a theoretical range of 0–27.
    prediction = round(
        max(0.0, min(27.0, prediction)),
        1,
    )

    return jsonify({
        "predicted_score": prediction,
        "score_range": "0–27",
        "model_name": nhanes_model["model_name"],
        "test_mae": round(
            float(nhanes_model["test_mae"]),
            3,
        ),
        "dataset": "CDC NHANES 2021–2022",
        "status": "experimental",
        "notice": (
            "This is an experimental prediction based on US survey "
            "demographic data. It is not a PHQ-9 questionnaire result, "
            "a diagnosis, or a validated individual assessment."
        ),
    })


# --------------------------------------------------
# START SERVER
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        debug=True,
        port=5000,
    )
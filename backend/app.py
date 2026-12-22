import os
from pathlib import Path
import logging

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def get_allowed_origins():
    """Read comma-separated ALLOWED_ORIGINS env var, falling back to local Vite dev origins."""
    raw_origins = os.environ.get("ALLOWED_ORIGINS", "").strip()
    if not raw_origins:
        return DEFAULT_ALLOWED_ORIGINS
    origins = [
        origin.strip().rstrip("/")
        for origin in raw_origins.split(",")
        if origin.strip()
    ]
    return origins or DEFAULT_ALLOWED_ORIGINS


ALLOWED_ORIGINS = get_allowed_origins()
CORS(
    app,
    resources={r"/*": {"origins": ALLOWED_ORIGINS}},
    methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.pkl"
FEATURES_PATH = MODELS_DIR / "features.pkl"

# Maps React form camelCase keys to the exact column names expected by the ML pipeline
FRONTEND_TO_MODEL_KEYS = {
    "driverAge": "Driver_Age",
    "driverExperience": "Driver_Experience",
    "speedLimit": "Speed_Limit",
    "numberOfVehicles": "Number_of_Vehicles",
    "alcoholConsumption": "Driver_Alcohol",
    "weather": "Weather",
    "roadType": "Road_Type",
    "timeOfDay": "Time_of_Day",
    "roadCondition": "Road_Condition",
    "vehicleType": "Vehicle_Type",
    "roadLightCondition": "Road_Light_Condition",
    "accidentSeverity": "Accident_Severity",
}

# Numeric bounds aligned with the React frontend validation rules
NUMERIC_BOUNDS = {
    "Driver_Age": (16, 100),
    "Driver_Experience": (0, 80),
    "Speed_Limit": (10, 200),
    "Number_of_Vehicles": (1, 6),
}

DEFAULT_TARGET_LABELS = {
    0: "Accident Unlikely",
    1: "Accident Likely",
}


def load_artifacts():
    """Load the trained sklearn pipeline and feature metadata from disk."""
    try:
        loaded_model = joblib.load(MODEL_PATH)
        loaded_features = joblib.load(FEATURES_PATH)
        logger.info("Loaded model from %s", MODEL_PATH)
        logger.info("Loaded feature metadata from %s", FEATURES_PATH)
        return loaded_model, loaded_features, None
    except FileNotFoundError as exc:
        msg = f"Required model file not found: {exc.filename}"
        logger.error(msg)
        return None, None, msg
    except Exception as exc:
        msg = f"Failed to load model artifacts: {exc}"
        logger.exception(msg)
        return None, None, msg


model, features_metadata, model_load_error = load_artifacts()


def normalize_payload(raw_payload: dict) -> dict:
    """Accept either exact model column names or React form camelCase field names."""
    normalized = {}
    for key, value in raw_payload.items():
        target_key = FRONTEND_TO_MODEL_KEYS.get(key, key)
        normalized[target_key] = value
    return normalized


def parse_number_of_vehicles(value):
    """Convert vehicle count inputs (including '6+' from the React dropdown) to int."""
    if isinstance(value, bool):
        raise ValueError("must be a whole number between 1 and 6.")
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned == "6+":
            return 6
        if cleaned == "":
            raise ValueError("is required.")
        num = float(cleaned)
    elif isinstance(value, (int, float)):
        num = float(value)
    else:
        raise ValueError("must be a whole number between 1 and 6.")

    if not num.is_integer():
        raise ValueError("must be a whole number between 1 and 6.")
    return int(num)


def validate_and_build_dataframe(raw_payload: dict):
    """Validate incoming JSON input and return (DataFrame, errors_dict)."""
    normalized = normalize_payload(raw_payload)
    errors = {}
    processed = {}

    feature_names = features_metadata["feature_names"]
    numeric_features = features_metadata["numeric_features"]
    categorical_features = features_metadata["categorical_features"]
    allowed_categories = features_metadata["categories"]

    # Validate numeric fields
    for col in numeric_features:
        if col not in normalized or normalized[col] is None:
            errors[col] = f"{col} is required."
            continue

        raw_value = normalized[col]
        try:
            if col == "Number_of_Vehicles":
                num_value = parse_number_of_vehicles(raw_value)
            else:
                if isinstance(raw_value, bool):
                    raise ValueError("must be a valid number.")
                if isinstance(raw_value, str) and raw_value.strip() == "":
                    raise ValueError("is required.")
                num_value = float(raw_value)
        except ValueError as exc:
            errors[col] = f"{col} {exc}"
            continue

        min_val, max_val = NUMERIC_BOUNDS.get(col, (None, None))
        if min_val is not None and num_value < min_val:
            errors[col] = f"{col} must be between {min_val} and {max_val}."
        elif max_val is not None and num_value > max_val:
            errors[col] = f"{col} must be between {min_val} and {max_val}."
        else:
            processed[col] = int(num_value) if float(num_value).is_integer() else num_value

    # Cross-field check matching React form validation
    if "Driver_Age" in processed and "Driver_Experience" in processed:
        if processed["Driver_Experience"] > processed["Driver_Age"]:
            errors["Driver_Experience"] = (
                "Driver_Experience cannot exceed Driver_Age."
            )

    # Validate categorical fields against categories learned during training
    for col in categorical_features:
        if col not in normalized or normalized[col] is None:
            errors[col] = f"{col} is required."
            continue

        value = str(normalized[col]).strip()
        if value == "":
            errors[col] = f"{col} is required."
            continue

        valid_options = allowed_categories.get(col, [])
        if valid_options and value not in valid_options:
            errors[col] = f"Invalid value '{value}' for {col}. Allowed: {valid_options}"
            continue

        processed[col] = value

    if errors:
        return None, errors

    input_df = pd.DataFrame([processed], columns=feature_names)
    return input_df, {}


@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "service": "Traffic Accident Prediction System API",
        "status": "ok" if model is not None else "error",
        "model_loaded": model is not None,
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
        },
    }), 200 if model is not None else 500


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "ok" if model is not None else "error",
        "message": "Traffic Accident Prediction System backend is running",
        "model_loaded": model is not None,
    }), 200 if model is not None else 500


@app.route("/predict", methods=["POST"])
def predict():
    if model is None or features_metadata is None:
        return jsonify({
            "error": "Model is not available on the server.",
            "details": model_load_error,
        }), 500

    if not request.is_json:
        return jsonify({
            "error": "Request body must be valid JSON with Content-Type: application/json."
        }), 400

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({
            "error": "Request JSON body must be an object containing the input fields."
        }), 400

    input_df, errors = validate_and_build_dataframe(payload)
    if errors:
        return jsonify({
            "error": "Input validation failed.",
            "details": errors,
        }), 400

    try:
        pred_class = int(model.predict(input_df)[0])
        proba_array = model.predict_proba(input_df)[0]

        prob_unlikely = float(proba_array[0])
        prob_likely = float(proba_array[1])

        target_labels = features_metadata.get("target_labels", DEFAULT_TARGET_LABELS)
        label = target_labels.get(pred_class, DEFAULT_TARGET_LABELS.get(pred_class, str(pred_class)))

        return jsonify({
            "prediction": pred_class,
            "label": label,
            "probability": round(prob_likely, 4),
            "probability_percent": round(prob_likely * 100, 2),
            "probabilities": {
                "accident_unlikely": round(prob_unlikely, 4),
                "accident_likely": round(prob_likely, 4),
            },
            "note": "Educational prediction based on synthetic data, not a real-world risk assessment.",
        }), 200
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        return jsonify({
            "error": "An error occurred while generating the prediction."
        }), 500


@app.errorhandler(404)
def handle_not_found(_error):
    return jsonify({"error": "Endpoint not found."}), 404


@app.errorhandler(405)
def handle_method_not_allowed(_error):
    return jsonify({"error": "HTTP method not allowed for this endpoint."}), 405


@app.errorhandler(500)
def handle_internal_error(_error):
    return jsonify({"error": "Internal server error."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)

"""Train a Logistic Regression pipeline for the Traffic Accident Prediction System.

NOTE: This script trains on synthetic educational data stored in
backend/data/traffic_accident_dataset.csv. Evaluation metrics reflect performance
on that synthetic dataset only and are NOT evidence of real-world accident
prediction accuracy.
"""

from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "traffic_accident_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.pkl"
FEATURES_PATH = MODELS_DIR / "features.pkl"

TARGET_COLUMN = "Accident"

NUMERIC_FEATURES = [
    "Driver_Age",
    "Driver_Experience",
    "Speed_Limit",
    "Number_of_Vehicles",
]

CATEGORICAL_FEATURES = [
    "Driver_Alcohol",
    "Weather",
    "Road_Type",
    "Time_of_Day",
    "Road_Condition",
    "Vehicle_Type",
    "Road_Light_Condition",
    "Accident_Severity",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET_LABELS = {
    0: "Accident Unlikely",
    1: "Accident Likely",
}


def load_and_validate_dataset(path: Path) -> pd.DataFrame:
    """Load the CSV dataset and validate schema, types, nulls, and target classes."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    expected_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    actual_columns = set(df.columns)
    missing_columns = sorted(expected_columns - actual_columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    if TARGET_COLUMN in FEATURE_COLUMNS:
        raise ValueError("Target column 'Accident' must not be included in features.")

    # Check missing values across required columns
    null_counts = df[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum()
    total_nulls = int(null_counts.sum())
    if total_nulls > 0:
        bad_cols = null_counts[null_counts > 0].to_dict()
        raise ValueError(f"Dataset contains missing values: {bad_cols}")

    # Validate numeric feature columns can be coerced cleanly
    for col in NUMERIC_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Numeric feature '{col}' has non-numeric dtype: {df[col].dtype}")

    # Validate categorical feature columns contain string/object categories
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip()
        if (df[col] == "").any():
            raise ValueError(f"Categorical feature '{col}' contains empty string values.")

    # Validate binary target column (0 and 1)
    if not pd.api.types.is_numeric_dtype(df[TARGET_COLUMN]):
        raise TypeError(
            f"Target column '{TARGET_COLUMN}' must be numeric, got {df[TARGET_COLUMN].dtype}"
        )

    unique_targets = sorted(df[TARGET_COLUMN].unique().tolist())
    if unique_targets != [0, 1]:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' must contain exactly [0, 1], got {unique_targets}"
        )

    return df


def build_pipeline() -> Pipeline:
    """Create the sklearn preprocessing + Logistic Regression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    return pipeline


def train_and_evaluate(df: pd.DataFrame):
    """Split dataset 70/30 stratified, train pipeline, and compute test metrics."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=[TARGET_LABELS[0], TARGET_LABELS[1]],
            digits=4,
            zero_division=0,
        ),
    }

    return pipeline, metrics


def save_artifacts(pipeline: Pipeline, df: pd.DataFrame) -> dict:
    """Save the trained pipeline and feature schema metadata."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    features_metadata = {
        "feature_names": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_types": {
            col: ("numeric" if col in NUMERIC_FEATURES else "categorical")
            for col in FEATURE_COLUMNS
        },
        "categories": {
            col: sorted(df[col].unique().tolist())
            for col in CATEGORICAL_FEATURES
        },
        "numeric_ranges": {
            col: {"min": int(df[col].min()), "max": int(df[col].max())}
            for col in NUMERIC_FEATURES
        },
        "target_column": TARGET_COLUMN,
        "target_labels": TARGET_LABELS,
    }

    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(features_metadata, FEATURES_PATH)

    return features_metadata


def verify_frontend_compatibility() -> None:
    """Verify reloaded artifacts accept the exact default values from the React form."""
    loaded_model = joblib.load(MODEL_PATH)
    loaded_features = joblib.load(FEATURES_PATH)

    sample_input = pd.DataFrame(
        [
            {
                "Driver_Age": 25,
                "Driver_Experience": 5,
                "Speed_Limit": 100,
                "Number_of_Vehicles": 1,
                "Driver_Alcohol": "Alcohol Consumed",
                "Weather": "Rainy",
                "Road_Type": "Expressway",
                "Time_of_Day": "Afternoon",
                "Road_Condition": "Wet",
                "Vehicle_Type": "Truck",
                "Road_Light_Condition": "Low Light",
                "Accident_Severity": "Moderate",
            }
        ],
        columns=loaded_features["feature_names"],
    )

    # Confirm every categorical sample value exists in saved metadata
    for col in loaded_features["categorical_features"]:
        val = sample_input.at[0, col]
        if val not in loaded_features["categories"][col]:
            raise ValueError(
                f"Frontend default value '{val}' for '{col}' not found in training categories: "
                f"{loaded_features['categories'][col]}"
            )

    pred = int(loaded_model.predict(sample_input)[0])
    proba = loaded_model.predict_proba(sample_input)[0]
    print("\n=== Saved Artifact Compatibility Check ===")
    print(f"Loaded model: {MODEL_PATH}")
    print(f"Loaded features metadata: {FEATURES_PATH}")
    print(
        f"React default form compatibility OK "
        f"(sample output class={pred}, probabilities=[0: {proba[0]:.4f}, 1: {proba[1]:.4f}])"
    )


def main() -> None:
    try:
        df = load_and_validate_dataset(DATA_PATH)
        print("=== Dataset Summary ===")
        print(f"Path: {DATA_PATH}")
        print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
        print(f"Target column: {TARGET_COLUMN}")
        print(f"Numeric features ({len(NUMERIC_FEATURES)}): {NUMERIC_FEATURES}")
        print(f"Categorical features ({len(CATEGORICAL_FEATURES)}): {CATEGORICAL_FEATURES}")
        print("Target class counts:")
        for label, count in df[TARGET_COLUMN].value_counts().sort_index().items():
            print(f"  {label} ({TARGET_LABELS[label]}): {count}")

        pipeline, metrics = train_and_evaluate(df)

        print("\n=== Model Evaluation (Synthetic Test Set - 30% Split) ===")
        print(f"Training rows: {metrics['train_rows']}")
        print(f"Testing rows:  {metrics['test_rows']}")
        print(f"Accuracy:      {metrics['accuracy']:.4f}")
        print(f"Precision:     {metrics['precision']:.4f}")
        print(f"Recall:        {metrics['recall']:.4f}")
        print(f"F1-score:      {metrics['f1']:.4f}")
        print("\nConfusion Matrix (rows=actual [0, 1], cols=predicted [0, 1]):")
        print(metrics["confusion_matrix"])
        print("\nClassification Report:")
        print(metrics["classification_report"])

        save_artifacts(pipeline, df)
        verify_frontend_compatibility()
    except Exception as exc:
        print(f"ERROR: Training failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

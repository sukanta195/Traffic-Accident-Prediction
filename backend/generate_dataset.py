"""Generate a synthetic educational dataset for the Traffic Accident Prediction System.

NOTE: All records are synthetically generated using probabilistic rules and random
noise for educational and software development purposes. This file does NOT contain
real-world observed accident records and must not be used for real-world risk claims.
"""

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
TARGET_ROWS = 10_000
BATCH_SIZE = 12_500

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / "data" / "traffic_accident_dataset.csv"

FEATURE_COLUMNS = [
    "Driver_Age",
    "Driver_Experience",
    "Speed_Limit",
    "Number_of_Vehicles",
    "Driver_Alcohol",
    "Weather",
    "Road_Type",
    "Time_of_Day",
    "Road_Condition",
    "Vehicle_Type",
    "Road_Light_Condition",
    "Accident_Severity",
]

ALL_COLUMNS = FEATURE_COLUMNS + ["Accident"]

# Categories aligned with the frontend form options
WEATHER_OPTIONS = ["Clear", "Rainy", "Foggy", "Snowy", "Windy", "Stormy"]
WEATHER_PROBS = [0.42, 0.22, 0.10, 0.08, 0.11, 0.07]

ROAD_TYPE_OPTIONS = [
    "Expressway",
    "Highway",
    "City Road",
    "Rural Road",
    "Residential Street",
]
ROAD_TYPE_PROBS = [0.16, 0.26, 0.28, 0.16, 0.14]

TIME_OPTIONS = ["Morning", "Afternoon", "Evening", "Night"]
TIME_PROBS = [0.26, 0.28, 0.24, 0.22]

ROAD_CONDITION_OPTIONS = [
    "Dry",
    "Wet",
    "Icy",
    "Slippery",
    "Damaged",
    "Under Construction",
]

VEHICLE_TYPE_OPTIONS = ["Car", "Motorcycle", "Truck", "Bus", "Van", "Bicycle"]
VEHICLE_TYPE_PROBS = [0.44, 0.18, 0.14, 0.08, 0.11, 0.05]

LIGHT_OPTIONS = [
    "Daylight",
    "Low Light",
    "Dark with Streetlights",
    "Dark without Streetlights",
]

SEVERITY_OPTIONS = ["Minor", "Moderate", "Severe", "Fatal"]
SEVERITY_PROBS = [0.40, 0.34, 0.18, 0.08]

# Realistic conditional distributions for correlated context features
WEATHER_TO_ROAD_CONDITION = {
    "Clear": [0.76, 0.04, 0.01, 0.03, 0.09, 0.07],
    "Rainy": [0.06, 0.56, 0.02, 0.22, 0.08, 0.06],
    "Foggy": [0.36, 0.30, 0.06, 0.14, 0.08, 0.06],
    "Snowy": [0.04, 0.14, 0.48, 0.24, 0.06, 0.04],
    "Windy": [0.56, 0.12, 0.03, 0.09, 0.11, 0.09],
    "Stormy": [0.03, 0.46, 0.06, 0.31, 0.09, 0.05],
}

TIME_TO_LIGHT = {
    "Morning": [0.68, 0.24, 0.06, 0.02],
    "Afternoon": [0.84, 0.13, 0.02, 0.01],
    "Evening": [0.16, 0.44, 0.30, 0.10],
    "Night": [0.02, 0.12, 0.50, 0.36],
}

ROAD_TYPE_TO_SPEED = {
    "Expressway": ([80, 90, 100, 110, 120], [0.10, 0.16, 0.28, 0.26, 0.20]),
    "Highway": ([60, 70, 80, 90, 100, 110], [0.06, 0.12, 0.24, 0.26, 0.22, 0.10]),
    "City Road": ([30, 40, 50, 60], [0.18, 0.30, 0.34, 0.18]),
    "Rural Road": ([40, 50, 60, 70, 80], [0.12, 0.20, 0.28, 0.24, 0.16]),
    "Residential Street": ([20, 30, 40, 50], [0.22, 0.38, 0.28, 0.12]),
}

# Log-odds risk contributions used to generate a noisy probabilistic target
RISK_WEATHER = {
    "Clear": -0.35,
    "Windy": 0.08,
    "Rainy": 0.45,
    "Foggy": 0.60,
    "Snowy": 0.72,
    "Stormy": 0.85,
}
RISK_ROAD_TYPE = {
    "Residential Street": -0.25,
    "City Road": 0.00,
    "Rural Road": 0.18,
    "Highway": 0.28,
    "Expressway": 0.34,
}
RISK_TIME = {
    "Morning": -0.10,
    "Afternoon": -0.15,
    "Evening": 0.20,
    "Night": 0.42,
}
RISK_ROAD_CONDITION = {
    "Dry": -0.35,
    "Under Construction": 0.28,
    "Damaged": 0.35,
    "Wet": 0.38,
    "Slippery": 0.62,
    "Icy": 0.75,
}
RISK_VEHICLE = {
    "Van": 0.02,
    "Car": 0.00,
    "Bus": 0.10,
    "Truck": 0.25,
    "Bicycle": 0.30,
    "Motorcycle": 0.48,
}
RISK_LIGHT = {
    "Daylight": -0.28,
    "Low Light": 0.22,
    "Dark with Streetlights": 0.32,
    "Dark without Streetlights": 0.72,
}
RISK_SEVERITY = {
    "Minor": -0.25,
    "Moderate": 0.08,
    "Severe": 0.35,
    "Fatal": 0.55,
}


def generate_batch(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Generate a single batch of realistic synthetic traffic records."""
    # Driver age between 16 and 80 (skewed toward typical working-age drivers)
    driver_age = np.clip(
        np.round(rng.normal(loc=38, scale=13, size=n)), 16, 80
    ).astype(int)

    # Driver experience is bounded realistically by age - 16
    max_exp = np.maximum(0, driver_age - 16)
    exp_ratio = rng.beta(a=1.8, b=1.6, size=n)
    driver_experience = np.round(max_exp * exp_ratio).astype(int)

    # Alcohol involvement (synthetic prevalence ~16%)
    driver_alcohol = rng.choice(
        ["No Alcohol", "Alcohol Consumed"], size=n, p=[0.84, 0.16]
    )

    # Number of vehicles involved (1 to 6)
    number_of_vehicles = rng.choice(
        [1, 2, 3, 4, 5, 6],
        size=n,
        p=[0.26, 0.36, 0.19, 0.10, 0.05, 0.04],
    )

    weather = rng.choice(WEATHER_OPTIONS, size=n, p=WEATHER_PROBS)
    road_type = rng.choice(ROAD_TYPE_OPTIONS, size=n, p=ROAD_TYPE_PROBS)
    time_of_day = rng.choice(TIME_OPTIONS, size=n, p=TIME_PROBS)
    vehicle_type = rng.choice(VEHICLE_TYPE_OPTIONS, size=n, p=VEHICLE_TYPE_PROBS)
    accident_severity = rng.choice(SEVERITY_OPTIONS, size=n, p=SEVERITY_PROBS)

    # Correlated road condition based on weather
    road_condition = np.empty(n, dtype=object)
    for w_cat, probs in WEATHER_TO_ROAD_CONDITION.items():
        mask = weather == w_cat
        count = int(mask.sum())
        if count:
            road_condition[mask] = rng.choice(
                ROAD_CONDITION_OPTIONS, size=count, p=probs
            )

    # Correlated road lighting based on time of day
    road_light = np.empty(n, dtype=object)
    for t_cat, probs in TIME_TO_LIGHT.items():
        mask = time_of_day == t_cat
        count = int(mask.sum())
        if count:
            road_light[mask] = rng.choice(LIGHT_OPTIONS, size=count, p=probs)

    # Correlated speed limit based on road type
    speed_limit = np.empty(n, dtype=int)
    for r_cat, (speeds, probs) in ROAD_TYPE_TO_SPEED.items():
        mask = road_type == r_cat
        count = int(mask.sum())
        if count:
            speed_limit[mask] = rng.choice(speeds, size=count, p=probs)

    # Compute probabilistic log-odds for Accident (0/1) with substantial random noise
    # so the outcome is realistic and NOT deterministically predictable.
    young_driver_risk = np.where(driver_age < 24, 0.42, 0.0)
    senior_driver_risk = np.where(driver_age > 65, 0.25, 0.0)
    low_exp_risk = np.where(driver_experience < 3, 0.48, np.where(driver_experience < 6, 0.16, -0.15))
    speed_risk = (speed_limit - 65.0) / 30.0 * 0.52
    vehicle_count_risk = (number_of_vehicles - 2.0) * 0.24
    alcohol_risk = np.where(driver_alcohol == "Alcohol Consumed", 1.15, -0.18)

    map_risk = lambda arr, table: np.array([table[val] for val in arr], dtype=float)

    noise = rng.normal(loc=0.0, scale=1.15, size=n)

    logit = (
        -1.05
        + young_driver_risk
        + senior_driver_risk
        + low_exp_risk
        + speed_risk
        + vehicle_count_risk
        + alcohol_risk
        + map_risk(weather, RISK_WEATHER)
        + map_risk(road_type, RISK_ROAD_TYPE)
        + map_risk(time_of_day, RISK_TIME)
        + map_risk(road_condition, RISK_ROAD_CONDITION)
        + map_risk(vehicle_type, RISK_VEHICLE)
        + map_risk(road_light, RISK_LIGHT)
        + map_risk(accident_severity, RISK_SEVERITY)
        + noise
    )

    probability = 1.0 / (1.0 + np.exp(-logit))
    accident = rng.binomial(n=1, p=probability)

    return pd.DataFrame(
        {
            "Driver_Age": driver_age,
            "Driver_Experience": driver_experience,
            "Speed_Limit": speed_limit,
            "Number_of_Vehicles": number_of_vehicles,
            "Driver_Alcohol": driver_alcohol,
            "Weather": weather,
            "Road_Type": road_type,
            "Time_of_Day": time_of_day,
            "Road_Condition": road_condition,
            "Vehicle_Type": vehicle_type,
            "Road_Light_Condition": road_light,
            "Accident_Severity": accident_severity,
            "Accident": accident.astype(int),
        },
        columns=ALL_COLUMNS,
    )


def generate_dataset(target_rows: int = TARGET_ROWS, seed: int = SEED) -> pd.DataFrame:
    """Generate exactly target_rows unique records using a fixed seed."""
    rng = np.random.default_rng(seed)
    frames = []
    combined = pd.DataFrame(columns=ALL_COLUMNS)

    while len(combined) < target_rows:
        batch = generate_batch(rng, BATCH_SIZE)
        frames.append(batch)
        combined = pd.concat([combined, batch], ignore_index=True)
        # Drop duplicates on feature columns so every record has unique inputs
        combined = combined.drop_duplicates(subset=FEATURE_COLUMNS, keep="first")

    dataset = combined.iloc[:target_rows].reset_index(drop=True)
    return dataset


def validate_dataset(df: pd.DataFrame) -> None:
    """Run basic validation checks and print a clear summary."""
    missing_total = int(df.isna().sum().sum())
    exact_duplicates = int(df.duplicated().sum())
    feature_duplicates = int(df.duplicated(subset=FEATURE_COLUMNS).sum())
    class_counts = df["Accident"].value_counts().sort_index()
    class_pcts = (class_counts / len(df) * 100).round(2)

    print("=== Synthetic Dataset Validation Report ===")
    print(f"Saved to: {OUTPUT_PATH}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    print(f"Missing values (total): {missing_total}")
    print(f"Duplicate rows (all columns): {exact_duplicates}")
    print(f"Duplicate rows (feature columns): {feature_duplicates}")
    print("Accident class distribution:")
    for label in [0, 1]:
        count = int(class_counts.get(label, 0))
        pct = float(class_pcts.get(label, 0.0))
        meaning = "Accident Unlikely" if label == 0 else "Accident Likely"
        print(f"  {label} ({meaning}): {count} ({pct}%)")

    if len(class_counts) < 2:
        raise ValueError("Dataset must contain both target classes (0 and 1).")
    if missing_total > 0:
        raise ValueError("Dataset contains unexpected missing values.")
    if exact_duplicates > 0:
        raise ValueError("Dataset contains duplicate rows.")

    print("\nFirst 5 records:")
    print(df.head(5).to_string(index=False))


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(target_rows=TARGET_ROWS, seed=SEED)
    df.to_csv(OUTPUT_PATH, index=False)
    validate_dataset(df)


if __name__ == "__main__":
    main()

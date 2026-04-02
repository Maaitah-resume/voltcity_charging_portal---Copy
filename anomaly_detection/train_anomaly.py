import os
import pandas as pd
import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import IsolationForest


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "ev_charging_dataset_Final(in).csv")
SAVED_MODELS_DIR = os.path.join(PROJECT_ROOT, "saved_models")
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)


def main():
    # -----------------------
    # Load data
    # -----------------------
    df = pd.read_csv(DATA_PATH)

    FEATURES = [
        "Energy Consumed (kWh)",
        "Charging Time Difference (minutes)",
        "Charger Type",
        "Time of Day",
        "Day of Week",
        "User Type",
    ]

    CATEGORICAL = [
        "Charger Type",
        "Time of Day",
        "Day of Week",
        "User Type",
    ]

    # -----------------------
    # FIX: Force categorical to numeric
    # -----------------------
    CATEGORICAL_MAPS = {
        "Charger Type": {
            "Level 1": 0,
            "Level 2": 1,
            "DC Fast": 2,
        },
        "Time of Day": {
            "Morning": 0,
            "Afternoon": 1,
            "Evening": 2,
            "Night": 3,
        },
        "Day of Week": {
            "Monday": 0,
            "Tuesday": 1,
            "Wednesday": 2,
            "Thursday": 3,
            "Friday": 4,
            "Saturday": 5,
            "Sunday": 6,
        },
        "User Type": {
            "Casual Driver": 0,
            "Frequent Driver": 1,
            "Fleet": 2,
        },
    }

    for col, mapping in CATEGORICAL_MAPS.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)

    # -----------------------
    # Feature selection
    # -----------------------
    features = [f for f in FEATURES if f in df.columns]
    categorical = [c for c in CATEGORICAL if c in features]
    numeric = [f for f in features if f not in categorical]

    X = df[features].copy()

    # -----------------------
    # Preprocessing pipeline
    # -----------------------
    transformers = []

    if numeric:
        transformers.append(
            ("num", StandardScaler(), numeric)
        )

    if categorical:
        try:
            transformers.append(
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)
            )
        except TypeError:
            transformers.append(
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse=False), categorical)
            )

    preprocessor = ColumnTransformer(
        transformers,
        remainder="drop"
    )

    # -----------------------
    # Isolation Forest
    # -----------------------
    clf = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("clf", clf),
    ])

    # -----------------------
    # Train
    # -----------------------
    print("Fitting anomaly detection pipeline on", X.shape, "rows")
    pipeline.fit(X)

    # -----------------------
    # Threshold
    # -----------------------
    scores = pipeline.decision_function(X)
    threshold = float(np.percentile(scores, 5))
    

    # -----------------------
    # Save artifact
    # -----------------------
    artifact = {
        "pipeline": pipeline,
        "threshold": threshold,
    }

    out_path = os.path.join(SAVED_MODELS_DIR, "anomaly_pipeline.pkl")
    joblib.dump(artifact, out_path)

    print("Saved anomaly pipeline to:", out_path)
    print("Anomaly threshold (5th percentile):", threshold)


if __name__ == "__main__":
    main()

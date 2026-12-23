from pathlib import Path
import json
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

# Update the right-hand values if your Kaggle CSV uses different headers
COL_MAP = {
    "latitude": "Latitude",
    "longitude": "Longitude",
    "road_type": "Road_Type",
    "weather": "Weather_Conditions",
    "lighting": "Light_Conditions",
    "speed_limit": "Speed_Limit",
    "severity": "Accident_Severity",
}

# Normalized lowercase severity text -> 0 (Slight), 1 (Serious), 2 (Fatal)
SEVERITY_MAP = {
    "minor": 0,
    "slight": 0,
    "low": 0,
    "moderate": 1,
    "serious": 1,
    "severe": 1,
    "medium": 1,
    "major": 2,
    "fatal": 2,
    "high": 2,
}

CLASS_NAMES = ["Slight", "Serious", "Fatal"]
CAT_FEATURES = ["road_type", "weather", "lighting"]
NUM_FEATURES = ["speed_limit"]
FEATURES = CAT_FEATURES + NUM_FEATURES

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
CLEAN_CSV = DATA_DIR / "cleaned_crashes.csv"


def load_and_clean() -> pd.DataFrame:
    csv_files = [p for p in DATA_DIR.glob("*.csv") if p.name != CLEAN_CSV.name]
    if not csv_files:
        print("Error: No raw CSV found inside data/. Place the Kaggle CSV there first.")
        sys.exit(1)

    raw_path = csv_files[0]
    print(f"Loading: {raw_path}")
    df = pd.read_csv(raw_path)

    missing_cols = [col for col in COL_MAP.values() if col not in df.columns]
    if missing_cols:
        print(f"Error: Update COL_MAP. Missing columns: {missing_cols}")
        print(f"Columns found in CSV: {df.columns.tolist()}")
        sys.exit(1)

    df = df[list(COL_MAP.values())].rename(columns={v: k for k, v in COL_MAP.items()})

    sev_raw = df["severity"].astype(str).str.strip().str.lower()
    df["severity_id"] = sev_raw.map(SEVERITY_MAP)

    unmapped = sorted(sev_raw[df["severity_id"].isna()].unique().tolist())
    if unmapped:
        print(f"Warning: Unmapped severity values dropped (check SEVERITY_MAP): {unmapped}")

    for col in ["latitude", "longitude", "speed_limit"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in CAT_FEATURES:
        df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

    before = len(df)
    df = df.dropna(subset=["latitude", "longitude", "severity_id"]).copy()
    df["severity"] = df["severity_id"].astype(int)

    # Keep coordinates inside India's approximate bounding box
    in_india = df["latitude"].between(6, 38) & df["longitude"].between(68, 98)
    dropped_geo = int((~in_india).sum())
    df = df[in_india].copy()

    print(
        f"Rows kept: {len(df)} (dropped {before - len(df)} missing/invalid, "
        f"{dropped_geo} out-of-bounds GPS)"
    )
    counts = df["severity"].value_counts().sort_index()
    print("Class distribution:", {CLASS_NAMES[k]: int(v) for k, v in counts.items()})

    if df["severity"].nunique() != 3:
        print("Error: Expected all 3 classes (Slight, Serious, Fatal). Check SEVERITY_MAP.")
        sys.exit(1)

    clean_df = (
        df[["latitude", "longitude", *FEATURES, "severity"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    clean_df.to_csv(CLEAN_CSV, index=False)
    print(f"Saved normalized dataset -> {CLEAN_CSV}")
    return clean_df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                CAT_FEATURES,
            ),
            (
                "num",
                SimpleImputer(strategy="median"),
                NUM_FEATURES,
            ),
        ]
    )


def evaluate(name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    preds = model.predict(X_test)
    return {
        "name": name,
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
        "confusion_matrix": confusion_matrix(y_test, preds, labels=[0, 1, 2]).tolist(),
        "report": classification_report(
            y_test,
            preds,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        ),
    }


def main() -> None:
    df = load_and_clean()
    X, y = df[FEATURES], df["severity"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    rf_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    xgb_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    print("\nTraining Random Forest...")
    rf_pipe.fit(X_train, y_train)
    rf_metrics = evaluate("Random Forest", rf_pipe, X_test, y_test)

    print("Training XGBoost (balanced sample weights)...")
    xgb_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    xgb_pipe.fit(X_train, y_train, model__sample_weight=xgb_weights)
    xgb_metrics = evaluate("XGBoost", xgb_pipe, X_test, y_test)

    best_pipe, best_metrics = max(
        [(rf_pipe, rf_metrics), (xgb_pipe, xgb_metrics)],
        key=lambda item: item[1]["macro_f1"],
    )

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(best_pipe, MODELS_DIR / "severity_model.joblib")

    metadata = {
        "winner": best_metrics["name"],
        "features": FEATURES,
        "classes": CLASS_NAMES,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "categories": {
            col: sorted(df[col].dropna().astype(str).unique().tolist())
            for col in CAT_FEATURES
        },
        "speed_limit": {
            "min": float(df["speed_limit"].min()),
            "median": float(df["speed_limit"].median()),
            "max": float(df["speed_limit"].max()),
        },
        "models": {
            "Random Forest": rf_metrics,
            "XGBoost": xgb_metrics,
        },
    }

    (MODELS_DIR / "metrics.json").write_text(json.dumps(metadata, indent=2))

    print("\n--- Benchmark Results (Test Set) ---")
    for m in (rf_metrics, xgb_metrics):
        print(f"{m['name']:<15} Accuracy: {m['accuracy']:.4f} | Macro-F1: {m['macro_f1']:.4f}")
    print(f"\nWinner saved -> models/severity_model.joblib ({best_metrics['name']})")
    print("Metrics saved -> models/metrics.json")


if __name__ == "__main__":
    main()

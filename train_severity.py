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

COL_MAP = {
    "latitude": "latitude",
    "longitude": "longitude",
    "city": "city",
    "state": "state",
    "road_type": "road_type",
    "weather": "weather",
    "traffic_signal": "traffic_signal",
    "traffic_density": "traffic_density",
    "lanes": "lanes",
    "visibility": "visibility",
    "temperature": "temperature",
    "hour": "hour",
    "is_peak_hour": "is_peak_hour",
    "severity": "accident_severity",
}

# Normalized lowercase severity text -> canonical rank (0=Slight, 1=Serious, 2=Fatal)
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

CANONICAL_NAMES = {
    0: "Slight",
    1: "Serious",
    2: "Fatal",
}

CAT_FEATURES = ["road_type", "weather", "traffic_signal", "traffic_density"]
NUM_FEATURES = ["lanes", "visibility", "temperature", "hour", "is_peak_hour"]
META_COLS = ["latitude", "longitude", "city", "state"]
FEATURES = CAT_FEATURES + NUM_FEATURES

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
CLEAN_CSV = DATA_DIR / "cleaned_crashes.csv"


def load_and_clean() -> tuple[pd.DataFrame, list[str], list[int]]:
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
        sys.exit(1)

    df = df[list(COL_MAP.values())].rename(columns={v: k for k, v in COL_MAP.items()})

    sev_raw = df["severity"].astype(str).str.strip().str.lower()
    df["severity_rank"] = sev_raw.map(SEVERITY_MAP)

    unmapped = sorted(sev_raw[df["severity_rank"].isna()].unique().tolist())
    if unmapped:
        print(f"Warning: Unmapped severity values dropped (check SEVERITY_MAP): {unmapped}")

    for col in ["latitude", "longitude", *NUM_FEATURES]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in [*CAT_FEATURES, "city", "state"]:
        df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

    before = len(df)
    df = df.dropna(subset=["latitude", "longitude", "severity_rank"]).copy()

    in_india = df["latitude"].between(6, 38) & df["longitude"].between(68, 98)
    dropped_geo = int((~in_india).sum())
    df = df[in_india].copy()

    present_ranks = sorted(df["severity_rank"].unique().astype(int).tolist())
    if len(present_ranks) < 2:
        print(f"Error: Need at least 2 severity classes, found {present_ranks}.")
        sys.exit(1)

    rank_to_idx = {rank: idx for idx, rank in enumerate(present_ranks)}
    class_names = [CANONICAL_NAMES.get(rank, f"Class_{rank}") for rank in present_ranks]
    labels_idx = list(range(len(present_ranks)))

    df["severity"] = df["severity_rank"].astype(int).map(rank_to_idx)

    print(
        f"Rows kept: {len(df)} (dropped {before - len(df)} missing/invalid, "
        f"{dropped_geo} out-of-bounds GPS)"
    )
    counts = df["severity"].value_counts().sort_index()
    print("Class distribution:", {class_names[k]: int(v) for k, v in counts.items()})

    clean_df = (
        df[[*META_COLS, *FEATURES, "severity"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    clean_df.to_csv(CLEAN_CSV, index=False)
    print(f"Saved normalized dataset -> {CLEAN_CSV}")
    return clean_df, class_names, labels_idx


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


def evaluate(
    name: str,
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    class_names: list[str],
    labels_idx: list[int],
) -> dict:
    preds = model.predict(X_test)
    return {
        "name": name,
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
        "confusion_matrix": confusion_matrix(y_test, preds, labels=labels_idx).tolist(),
        "report": classification_report(
            y_test,
            preds,
            labels=labels_idx,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
    }


def main() -> None:
    df, class_names, labels_idx = load_and_clean()
    X, y = df[FEATURES], df["severity"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    n_classes = len(class_names)
    is_binary = n_classes == 2

    rf_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    xgb_kwargs = {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "objective": "binary:logistic" if is_binary else "multi:softprob",
        "eval_metric": "logloss" if is_binary else "mlogloss",
        "random_state": 42,
        "n_jobs": -1,
    }
    if not is_binary:
        xgb_kwargs["num_class"] = n_classes

    xgb_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", XGBClassifier(**xgb_kwargs)),
    ])

    print("\nTraining Random Forest...")
    rf_pipe.fit(X_train, y_train)
    rf_metrics = evaluate("Random Forest", rf_pipe, X_test, y_test, class_names, labels_idx)

    print("Training XGBoost (balanced sample weights)...")
    xgb_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    xgb_pipe.fit(X_train, y_train, model__sample_weight=xgb_weights)
    xgb_metrics = evaluate("XGBoost", xgb_pipe, X_test, y_test, class_names, labels_idx)

    best_pipe, best_metrics = max(
        [(rf_pipe, rf_metrics), (xgb_pipe, xgb_metrics)],
        key=lambda item: item[1]["macro_f1"],
    )

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(best_pipe, MODELS_DIR / "severity_model.joblib")

    numeric_bounds = {
        col: {
            "min": float(df[col].min()),
            "median": float(df[col].median()),
            "max": float(df[col].max()),
        }
        for col in NUM_FEATURES
    }

    metadata = {
        "winner": best_metrics["name"],
        "task_type": "binary" if is_binary else "multiclass",
        "features": FEATURES,
        "meta_cols": META_COLS,
        "classes": class_names,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "categories": {
            col: sorted(df[col].dropna().astype(str).unique().tolist())
            for col in CAT_FEATURES
        },
        "numeric_bounds": numeric_bounds,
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

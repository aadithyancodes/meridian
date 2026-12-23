from pathlib import Path
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.cluster import DBSCAN

DATA_CSV = Path("data/cleaned_crashes.csv")
MODEL_PATH = Path("models/severity_model.joblib")
METRICS_PATH = Path("models/metrics.json")
DB_PATH = Path("meridian.db")
XAI_OUT = Path("models/hotspot_drivers.json")

EARTH_RADIUS_KM = 6371.0
EPS_KM = 2.0
MIN_SAMPLES = 8
OVERPASS_URL = "https://overpass-api.de/api/interpreter"


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS hotspots (
            cluster_id INTEGER PRIMARY KEY,
            city TEXT,
            state TEXT,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            crash_count INTEGER NOT NULL,
            fatal_count INTEGER NOT NULL,
            fatal_rate REAL NOT NULL,
            priority_score REAL NOT NULL,
            top_drivers TEXT,
            road_tags TEXT
        );

        CREATE TABLE IF NOT EXISTS weather_forecasts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cluster_id INTEGER NOT NULL,
            fetched_at TEXT NOT NULL,
            temperature_c REAL,
            precipitation_mm REAL,
            wind_kmh REAL,
            severe_risk REAL NOT NULL,
            FOREIGN KEY (cluster_id) REFERENCES hotspots(cluster_id)
        );

        CREATE TABLE IF NOT EXISTS patrol_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cluster_id INTEGER NOT NULL,
            sent_at TEXT NOT NULL,
            channel TEXT NOT NULL,
            severe_risk REAL NOT NULL,
            message TEXT NOT NULL,
            status TEXT NOT NULL
        );
        """
    )
    conn.commit()


def fetch_osm_road_tags(lat: float, lon: float, radius_m: int = 250) -> str:
    query = (
        f"[out:json][timeout:6];"
        f"(way(around:{radius_m},{lat},{lon})[highway];);"
        f"out tags 10;"
    )
    try:
        resp = requests.post(OVERPASS_URL, data={"data": query}, timeout=8)
        resp.raise_for_status()
        elements = resp.json().get("elements", [])
        highways = sorted({el.get("tags", {}).get("highway", "") for el in elements if el.get("tags")})
        highways = [h for h in highways if h]
        return ", ".join(highways[:4]) if highways else "untagged"
    except Exception:
        return "offline_fallback"


def compute_shap_drivers(pipeline, X: pd.DataFrame, top_k: int = 4) -> tuple[list[str], dict]:
    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    X_trans = prep.transform(X)
    feature_names = prep.get_feature_names_out()

    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_trans)
        if isinstance(shap_vals, list):
            # Binary/multiclass list -> take highest-severity class slice
            vals = np.abs(shap_vals[-1])
        elif getattr(shap_vals, "ndim", 0) == 3:
            vals = np.abs(shap_vals[:, :, -1])
        else:
            vals = np.abs(shap_vals)

        global_imp = vals.mean(axis=0)
        order = np.argsort(global_imp)[::-1]
        global_top = [
            {"feature": str(feature_names[i]), "importance": round(float(global_imp[i]), 5)}
            for i in order[:10]
        ]
        per_row_scores = vals
        method = "shap_tree_explainer"
    except Exception as exc:
        importances = getattr(model, "feature_importances_", np.ones(len(feature_names)))
        order = np.argsort(importances)[::-1]
        global_top = [
            {"feature": str(feature_names[i]), "importance": round(float(importances[i]), 5)}
            for i in order[:10]
        ]
        per_row_scores = np.tile(importances, (len(X), 1))
        method = f"fallback_importance ({type(exc).__name__})"

    return method, {"method": method, "global_top": global_top, "per_row": per_row_scores, "names": feature_names}


def main() -> None:
    if not DATA_CSV.exists() or not MODEL_PATH.exists():
        raise FileNotFoundError("Run train_severity.py first so cleaned_crashes.csv and severity_model.joblib exist.")

    df = pd.read_csv(DATA_CSV)
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    features = metrics.get("features", [
        "road_type", "weather", "traffic_signal", "traffic_density",
        "lanes", "visibility", "temperature", "hour", "is_peak_hour",
    ])
    classes = metrics.get("classes", ["Slight", "Fatal"])
    fatal_idx = len(classes) - 1

    coords_rad = np.radians(df[["latitude", "longitude"]].to_numpy())
    eps_rad = EPS_KM / EARTH_RADIUS_KM

    clustering = DBSCAN(eps=eps_rad, min_samples=MIN_SAMPLES, metric="haversine", n_jobs=-1)
    df["cluster"] = clustering.fit_predict(coords_rad)

    clustered = df[df["cluster"] != -1].copy()
    print(f"DBSCAN found {clustered['cluster'].nunique()} hotspots ({len(clustered)}/{len(df)} crashes clustered)")

    pipeline = joblib.load(MODEL_PATH)
    method, xai = compute_shap_drivers(pipeline, df[features])
    print(f"XAI attribution method: {method}")

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    conn.execute("DELETE FROM hotspots")

    rows_to_insert = []
    cluster_summaries = []

    for cid, grp in clustered.groupby("cluster"):
        lat = float(grp["latitude"].mean())
        lon = float(grp["longitude"].mean())
        crash_count = int(len(grp))
        fatal_count = int((grp["severity"] == fatal_idx).sum())
        fatal_rate = round(fatal_count / crash_count, 4)
        priority_score = round(float(np.log1p(crash_count) * (0.4 + 0.6 * fatal_rate)), 4)

        city = grp["city"].mode().iloc[0] if "city" in grp and not grp["city"].dropna().empty else "Unknown"
        state = grp["state"].mode().iloc[0] if "state" in grp and not grp["state"].dropna().empty else "Unknown"

        row_means = xai["per_row"][grp.index].mean(axis=0)
        top_idx = np.argsort(row_means)[::-1][:3]
        top_drivers = [str(xai["names"][i]).split("__")[-1] for i in top_idx]

        road_tags = fetch_osm_road_tags(lat, lon) if cid < 25 else "skipped_for_speed"

        rows_to_insert.append((
            int(cid), str(city), str(state), lat, lon,
            crash_count, fatal_count, fatal_rate, priority_score,
            json.dumps(top_drivers), road_tags,
        ))
        cluster_summaries.append({
            "cluster_id": int(cid),
            "city": str(city),
            "crashes": crash_count,
            "fatal_rate": fatal_rate,
            "priority_score": priority_score,
            "top_drivers": top_drivers,
        })

    conn.executemany(
        """
        INSERT INTO hotspots (
            cluster_id, city, state, latitude, longitude,
            crash_count, fatal_count, fatal_rate, priority_score,
            top_drivers, road_tags
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows_to_insert,
    )
    conn.commit()
    conn.close()

    XAI_OUT.parent.mkdir(exist_ok=True)
    XAI_OUT.write_text(json.dumps({
        "method": xai["method"],
        "global_top": xai["global_top"],
        "top_hotspots": sorted(cluster_summaries, key=lambda r: r["priority_score"], reverse=True)[:15],
    }, indent=2))

    print(f"Saved {len(rows_to_insert)} hotspots -> {DB_PATH}")
    print(f"Saved XAI summary -> {XAI_OUT}")


if __name__ == "__main__":
    main()

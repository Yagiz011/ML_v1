"""Elektrikli araç menzil tahmini - yerel web arayüzü.

Çalıştırma (proje klasöründen):
    python web_app/app.py
Sonra tarayıcıda: http://127.0.0.1:5000

Araba veritabanı (en yakın araba için):
    Varsayılan: data/original_Data.csv. Başka dosya için web_app/data/ klasörüne isimli araba dosyasını koy (.csv, .xlsx veya .db/.sqlite).
    Gerekli sütunlar: brand + model (veya name), top_speed_kmh, battery_capacity_kWh,
    torque_nm, acceleration_0_100_s, range_km. Diğer sütunlar (segment, drivetrain,
    car_body_type, source_url ...) varsa sayfada gösterilir.
    İstersen yolu CAR_DB ortam değişkeniyle de verebilirsin.
"""
from pathlib import Path
import math
import os
import sqlite3
import warnings

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

warnings.filterwarnings("ignore", category=UserWarning)  # sklearn sürüm uyarılarını gizle

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
ML_DIR = ROOT / "ML"
DB_DIR = APP_DIR / "data"

MODELS = {
    "KNN": joblib.load(ML_DIR / "model_knn.pkl"),
    "Linear": joblib.load(ML_DIR / "model_linear.pkl"),
    "Gradient Boosting": joblib.load(ML_DIR / "model_gb.pkl"),
    "Random Forest": joblib.load(ML_DIR / "model_rF.pkl"),
}

# alan adı -> (etiket, birim, min, max)  (new_car_pred.ipynb ile aynı aralıklar)
FIELDS = {
    "top_speed_kmh": ("Top speed", "km/h", 125, 325),
    "battery_capacity_kWh": ("Battery capacity", "kWh", 21.3, 118),
    "torque_nm": ("Torque", "Nm", 113, 1350),
    "acceleration_0_100_s": ("0-100 km/h", "s", 2.2, 19.1),
}
FEATURES = list(MODELS["Random Forest"].feature_names_in_)
TARGET = "range_km"
EXTRA_COLS = ["segment", "car_body_type", "drivetrain", "seats",
              "efficiency_wh_per_km", "fast_charging_power_kw_dc", "source_url"]


# ---------------------------------------------------------------- car database
def _read_any(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv":
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(path, sep=None, engine="python", encoding=enc)
            except UnicodeDecodeError:
                continue
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext in (".db", ".sqlite", ".sqlite3"):
        with sqlite3.connect(path) as con:
            tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            for t in tables:
                df = pd.read_sql_query(f'SELECT * FROM "{t}"', con)
                if TARGET in [c.lower() for c in df.columns]:
                    return df
    raise ValueError(f"Unsupported or unreadable file: {path.name}")


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    canon = {c.lower(): c for c in FEATURES + [TARGET] + EXTRA_COLS + ["brand", "model", "name"]}
    df = df.rename(columns=lambda c: canon.get(str(c).strip().lower().replace(" ", "_"), c))
    if "brand" in df and "model" in df:
        df["name"] = (df["brand"].fillna("").astype(str).str.strip() + " "
                      + df["model"].fillna("").astype(str).str.strip()).str.strip()
    elif "name" not in df and "model" in df:
        df["name"] = df["model"].astype(str)
    for c in FEATURES + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=[TARGET, "battery_capacity_kWh"]).reset_index(drop=True)


def load_cars():
    """İsimli DB varsa onu, yoksa isimsiz data.csv'yi yükler. (df, kaynak_adı, isimli_mi)"""
    candidates = [Path(os.environ["CAR_DB"])] if os.environ.get("CAR_DB") else []
    if DB_DIR.exists():
        candidates += sorted(p for p in DB_DIR.iterdir()
                             if p.suffix.lower() in (".csv", ".xlsx", ".xls", ".db", ".sqlite", ".sqlite3"))
    candidates.append(ROOT / "data" / "original_Data.csv")  # projedeki orijinal (isimli) veri
    for path in candidates:
        if not path.exists():
            continue
        try:
            df = _normalize(_read_any(path))
            if all(c in df for c in FEATURES) and "name" in df:
                df = df.drop_duplicates(subset=["name"] + FEATURES).reset_index(drop=True)
                return df, path.name, True
        except Exception as exc:  # bozuk dosya siteyi düşürmesin
            print(f"[car db] skipped {path.name}: {exc}")
    df = _normalize(pd.read_csv(ROOT / "data" / "data.csv")).drop_duplicates().reset_index(drop=True)
    return df, "data/data.csv", False


CARS, DB_SOURCE, HAS_NAMES = load_cars()
_X = CARS[FEATURES].to_numpy(dtype=float)
_MEAN, _STD = np.nanmean(_X, axis=0), np.nanstd(_X, axis=0)
_Z = (_X - _MEAN) / _STD
print(f"[car db] {len(CARS)} cars from {DB_SOURCE} (names: {HAS_NAMES})")


def _clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    return v


def nearest_cars(car: dict, k: int = 3):
    q = (np.array([car[f] for f in FEATURES]) - _MEAN) / _STD
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dist = np.sqrt(np.nanmean((_Z - q) ** 2, axis=1))  # eksik tork vs. atlanır
    order = np.argsort(np.nan_to_num(dist, nan=np.inf))[:k]
    out = []
    for i in order:
        row = CARS.iloc[i]
        item = {
            "index": int(i),
            "name": row.get("name") if HAS_NAMES else None,
            "match": round(100 * math.exp(-float(dist[i])), 1),
            "specs": {f: _clean(row[f]) for f in FEATURES},
            "range_km": _clean(row[TARGET]),
            "extra": {c: _clean(row[c]) for c in EXTRA_COLS if c in CARS},
        }
        url = item["extra"].get("source_url")
        if not (isinstance(url, str) and url.startswith(("http://", "https://"))):
            item["extra"].pop("source_url", None)
        out.append(item)
    return out


# ---------------------------------------------------------------- web
app = Flask(__name__)


@app.get("/")
def index():
    points = [[_clean(b), _clean(r), (n if HAS_NAMES else None)]
              for b, r, n in zip(CARS["battery_capacity_kWh"], CARS[TARGET],
                                 CARS["name"] if HAS_NAMES else [None] * len(CARS))]
    return render_template("index.html", fields=FIELDS, points=points,
                           db_source=DB_SOURCE, has_names=HAS_NAMES, n_cars=len(CARS))


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    car, errors = {}, {}
    for key, (label, unit, low, high) in FIELDS.items():
        raw = str(data.get(key, "")).replace(",", ".").strip()
        try:
            value = float(raw)
        except ValueError:
            errors[key] = {"code": "nan"}
            continue
        if not low <= value <= high:
            errors[key] = {"code": "range", "low": low, "high": high, "unit": unit}
            continue
        car[key] = value

    if errors:
        return jsonify({"errors": errors}), 400

    df = pd.DataFrame([car])[FEATURES]
    predictions = {name: round(float(m.predict(df)[0])) for name, m in MODELS.items()}
    average = round(sum(predictions.values()) / len(predictions))
    percentile = round(100 * float((CARS[TARGET] < average).mean()))
    return jsonify({
        "predictions": predictions,
        "average": average,
        "percentile": percentile,
        "nearest": nearest_cars(car),
        "has_names": HAS_NAMES,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

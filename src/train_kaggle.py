import os
import json
import re
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor

RAW_PATH = "data/Bengaluru_House_Data.csv"


def convert_sqft_to_num(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    # range like "1100 - 1200"
    if "-" in x and re.match(r"^\s*[\d.]+\s*-\s*[\d.]+\s*$", x):
        a, b = x.split("-")
        try:
            return (float(a) + float(b)) / 2
        except ValueError:
            return np.nan
    # unit conversions
    unit_markers = {
        "Sq. Meter": 10.7639,
        "Sq. Meteres": 10.7639,
        "Sq. Meters": 10.7639,
        "Sq. Yards": 9.0,
        "Sq. Yard": 9.0,
        "Perch": 272.25,
        "Acres": 43560.0,
        "Acre": 43560.0,
        "Cents": 435.6,
        "Cent": 435.6,
        "Guntha": 1089.0,
        "Grounds": 2400.1,
        "Sq. Feet": 1.0,
    }
    for marker, factor in unit_markers.items():
        if marker.lower() in x.lower():
            num = re.findall(r"[\d.]+", x)
            if num:
                try:
                    return float(num[0]) * factor
                except ValueError:
                    return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def parse_bhk(size):
    if pd.isna(size):
        return np.nan
    m = re.search(r"(\d+)", str(size))
    return float(m.group(1)) if m else np.nan


def clean_data(raw):
    df = raw.copy()
    df = df.drop(columns=[c for c in ["society"] if c in df.columns])

    df["total_sqft"] = df["total_sqft"].apply(convert_sqft_to_num)
    df["bhk"] = df["size"].apply(parse_bhk)
    df = df.drop(columns=["size"])

    df["bath"] = pd.to_numeric(df["bath"], errors="coerce")
    df["balcony"] = pd.to_numeric(df["balcony"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # availability -> binary
    df["is_ready_to_move"] = (df["availability"].astype(str).str.strip().str.lower() == "ready to move").astype(int)
    df = df.drop(columns=["availability"])

    df["location"] = df["location"].astype(str).str.strip()
    df["area_type"] = df["area_type"].astype(str).str.strip()
    # fix known data-entry glitches in area_type
    df["area_type"] = (
        df["area_type"]
        .str.replace("Ar-ea", "Area", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    df = df.dropna(subset=["total_sqft", "bhk", "price", "location", "area_type"])

    # bath/balcony imputation
    df["bath"] = df["bath"].fillna(df["bhk"])  # reasonable default
    df["balcony"] = df["balcony"].fillna(0)

    # basic sanity filters
    df = df[(df["total_sqft"] >= 300) & (df["bhk"] >= 1) & (df["bhk"] <= 10)]
    df = df[df["bath"] <= df["bhk"] + 2]
    df = df[df["price"] > 0]

    # target price is in lakhs
    df["price_per_sqft"] = (df["price"] * 100000.0) / df["total_sqft"]

    # global outlier removal on price_per_sqft (robust IQR)
    q1 = df["price_per_sqft"].quantile(0.01)
    q3 = df["price_per_sqft"].quantile(0.99)
    df = df[(df["price_per_sqft"] >= q1) & (df["price_per_sqft"] <= q3)].copy()

    # remove outliers per location using mean +/- std of price_per_sqft
    keep_idx = []
    for loc, group in df.groupby("location"):
        if len(group) <= 4:
            keep_idx.extend(group.index.tolist())
            continue
        mu = group["price_per_sqft"].mean()
        sd = group["price_per_sqft"].std()
        if not np.isfinite(sd) or sd == 0:
            keep_idx.extend(group.index.tolist())
            continue
        mask = (group["price_per_sqft"] >= mu - sd) & (group["price_per_sqft"] <= mu + sd)
        keep_idx.extend(group[mask].index.tolist())
    df = df.loc[keep_idx].copy()

    # group rare locations into 'other'
    counts = df["location"].value_counts()
    rare = counts[counts < 10].index
    df.loc[df["location"].isin(rare), "location"] = "other"

    df = df.drop(columns=["price_per_sqft"])
    df = df.reset_index(drop=True)
    return df


def evaluate(name, pipe, Xtr, Xte, ytr, yte):
    pipe.fit(Xtr, ytr)
    preds = pipe.predict(Xte)
    return {
        "model": name,
        "MAE (lakh)": mean_absolute_error(yte, preds),
        "RMSE (lakh)": float(np.sqrt(mean_squared_error(yte, preds))),
        "R2": r2_score(yte, preds),
        "estimator": pipe,
    }


def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"Missing {RAW_PATH}. Download the Kaggle Bengaluru House Price CSV first.")

    raw = pd.read_csv(RAW_PATH)
    print("Raw shape:", raw.shape)
    print("Columns:", list(raw.columns))

    df = clean_data(raw)
    print("\nClean shape:", df.shape)
    print("Distinct locations:", df["location"].nunique(),
          "| share 'other':", round((df["location"] == "other").mean() * 100, 1), "%")
    print("\nPreview:")
    print(df.head().to_string(index=False))
    print("\nPrice (lakhs) describe:")
    print(df["price"].describe().to_string())

    target = "price"
    numeric_features = ["total_sqft", "bhk", "bath", "balcony", "is_ready_to_move"]
    categorical_features = ["location", "area_type"]

    X = df[numeric_features + categorical_features]
    y = df[target]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("scaler", StandardScaler())]), numeric_features),
            ("cat", Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = [
        ("Linear Regression", LinearRegression()),
        ("Ridge Regression", Ridge(alpha=1.0, random_state=42)),
        ("Lasso Regression", Lasso(alpha=0.001, random_state=42, max_iter=20000)),
        ("Random Forest Regressor", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
    ]

    results, fitted = [], {}
    for name, est in candidates:
        pipe = Pipeline([("preprocessor", preprocessor), ("model", est)])
        res = evaluate(name, pipe, X_train, X_test, y_train, y_test)
        fitted[name] = res.pop("estimator")
        results.append(res)

    results_df = pd.DataFrame(results).sort_values(by="MAE (lakh)")
    print("\n=== Model Comparison (Bengaluru Kaggle Data) — lower MAE better ===")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_model = fitted[best_name]
    best_mae = float(results_df.iloc[0]["MAE (lakh)"])

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_model.joblib")

    artifacts = {
        "dataset": "Bengaluru House Price Data (Kaggle)",
        "best_model_name": best_name,
        "best_mae_lakh": best_mae,
        "target_unit": "lakh",
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "feature_options": {
            "location": sorted(df["location"].unique().tolist()),
            "area_type": sorted(df["area_type"].unique().tolist()),
        },
        "ranges": {
            "total_sqft": [int(df["total_sqft"].min()), int(df["total_sqft"].max())],
            "bhk": [int(df["bhk"].min()), int(df["bhk"].max())],
            "bath": [int(df["bath"].min()), int(df["bath"].max())],
            "balcony": [int(df["balcony"].min()), int(df["balcony"].max())],
        },
        "model_table": results_df.to_dict(orient="records"),
    }
    with open("models/artifacts.json", "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    print(f"\nBest model: {best_name}  | MAE = {best_mae:.2f} lakhs")
    print("Saved models/best_model.joblib and models/artifacts.json")


if __name__ == "__main__":
    main()

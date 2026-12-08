import json
import os
import re
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RAW_PATH = DATA_DIR / "Bengaluru_House_Data.csv"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
ARTIFACTS_PATH = MODELS_DIR / "artifacts.json"
DATA_URL = (
    "https://raw.githubusercontent.com/raushankumar620/"
    "Bengaluru-House-price-Predction/main/Bengaluru_House_Data.csv"
)


def convert_sqft_to_num(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    if "-" in x and re.match(r"^\s*[\d.]+\s*-\s*[\d.]+\s*$", x):
        a, b = x.split("-")
        try:
            return (float(a) + float(b)) / 2
        except ValueError:
            return np.nan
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
    df["is_ready_to_move"] = (
        df["availability"].astype(str).str.strip().str.lower() == "ready to move"
    ).astype(int)
    df = df.drop(columns=["availability"])
    df["location"] = df["location"].astype(str).str.strip()
    df["area_type"] = df["area_type"].astype(str).str.strip()
    df["area_type"] = (
        df["area_type"]
        .str.replace("Ar-ea", "Area", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    df = df.dropna(subset=["total_sqft", "bhk", "price", "location", "area_type"])
    df["bath"] = df["bath"].fillna(df["bhk"])
    df["balcony"] = df["balcony"].fillna(0)
    df = df[(df["total_sqft"] >= 300) & (df["bhk"] >= 1) & (df["bhk"] <= 10)]
    df = df[df["bath"] <= df["bhk"] + 2]
    df = df[df["price"] > 0]
    df["price_per_sqft"] = (df["price"] * 100000.0) / df["total_sqft"]
    q1 = df["price_per_sqft"].quantile(0.01)
    q3 = df["price_per_sqft"].quantile(0.99)
    df = df[(df["price_per_sqft"] >= q1) & (df["price_per_sqft"] <= q3)].copy()
    keep_idx = []
    for _, group in df.groupby("location"):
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
    counts = df["location"].value_counts()
    rare = counts[counts < 10].index
    df.loc[df["location"].isin(rare), "location"] = "other"
    df = df.drop(columns=["price_per_sqft"]).reset_index(drop=True)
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


def ensure_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_PATH.exists():
        with st.spinner("Downloading Bengaluru housing dataset..."):
            urlretrieve(DATA_URL, RAW_PATH)
    return RAW_PATH


def train_and_save():
    ensure_data()
    raw = pd.read_csv(RAW_PATH)
    df = clean_data(raw)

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
        ("Random Forest Regressor", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
    ]

    results, fitted = [], {}
    for name, est in candidates:
        pipe = Pipeline([("preprocessor", preprocessor), ("model", est)])
        res = evaluate(name, pipe, X_train, X_test, y_train, y_test)
        fitted[name] = res.pop("estimator")
        results.append(res)

    results_df = pd.DataFrame(results).sort_values(by="MAE (lakh)")
    best_name = str(results_df.iloc[0]["model"])
    best_model = fitted[best_name]
    best_mae = float(results_df.iloc[0]["MAE (lakh)"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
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
    with open(ARTIFACTS_PATH, "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)
    return best_model, artifacts


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    if MODEL_PATH.exists() and ARTIFACTS_PATH.exists():
        model = joblib.load(MODEL_PATH)
        with open(ARTIFACTS_PATH, "r", encoding="utf-8") as f:
            artifacts = json.load(f)
        return model, artifacts
    return train_and_save()


def format_inr_from_lakh(amount_lakh: float) -> str:
    rupees = float(amount_lakh) * 100000.0
    if rupees >= 10000000:
        return f"Rs. {rupees / 10000000:.2f} Cr"
    return f"Rs. {rupees / 100000:.2f} Lakhs"


def main():
    st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")
    st.title("House Price Prediction - Bengaluru")
    st.write("Pick a location, set the property details, and get an instant estimate with a realistic range.")

    try:
        model, artifacts = load_artifacts()
    except Exception as e:
        st.error(f"Could not load or train the model: {e}")
        st.stop()

    locations = artifacts["feature_options"]["location"]
    area_types = artifacts["feature_options"]["area_type"]
    ranges = artifacts["ranges"]
    mae_lakh = float(artifacts["best_mae_lakh"])
    best_model_name = artifacts.get("best_model_name", "Model")

    st.caption(f"Best model: **{best_model_name}**  |  Typical error (MAE): **{format_inr_from_lakh(mae_lakh)}**")

    with st.form("pred_form"):
        col1, col2 = st.columns(2)
        with col1:
            location = st.selectbox("Location", options=locations)
            area_type = st.selectbox("Area Type", options=area_types)
            total_sqft = st.slider(
                "Total Area (sq. ft.)",
                min_value=int(ranges["total_sqft"][0]),
                max_value=int(ranges["total_sqft"][1]),
                value=1200,
                step=50,
            )
        with col2:
            bhk = st.slider("Bedrooms (BHK)", min_value=int(ranges["bhk"][0]), max_value=int(ranges["bhk"][1]), value=2)
            bath = st.slider("Bathrooms", min_value=int(ranges["bath"][0]), max_value=int(ranges["bath"][1]), value=2)
            balcony = st.slider("Balcony", min_value=int(ranges["balcony"][0]), max_value=int(ranges["balcony"][1]), value=1)
            is_ready = st.checkbox("Ready to move", value=True)
        submitted = st.form_submit_button("Estimate Price")

    if submitted:
        X_new = pd.DataFrame(
            [
                {
                    "total_sqft": float(total_sqft),
                    "bhk": float(bhk),
                    "bath": float(bath),
                    "balcony": float(balcony),
                    "is_ready_to_move": int(is_ready),
                    "location": location,
                    "area_type": area_type,
                }
            ]
        )
        pred_lakh = float(model.predict(X_new)[0])
        low = max(0.0, pred_lakh - mae_lakh)
        high = pred_lakh + mae_lakh
        st.subheader("Estimated Price")
        st.metric(label="Predicted Price", value=format_inr_from_lakh(pred_lakh))
        st.success(f"Realistic range (+/- MAE): **{format_inr_from_lakh(low)} - {format_inr_from_lakh(high)}**")

    with st.expander("Model comparison (from training)"):
        table = artifacts.get("model_table", [])
        if table:
            st.dataframe(pd.DataFrame(table), use_container_width=True)

    st.caption("Data: Bengaluru House Price Data (Kaggle). Model trains automatically on first run if artifacts are missing.")


if __name__ == "__main__":
    main()

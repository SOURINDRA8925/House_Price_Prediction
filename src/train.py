import os
import json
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


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    return {"model": name, "MAE": mae, "RMSE": rmse, "R2": r2, "estimator": model}


def main():
    data_path = "data/housing.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Run src/generate_data.py first.")

    df = pd.read_csv(data_path)

    target = "price"
    X = df.drop(columns=[target])
    y = df[target]

    numeric_features = ["area", "bedrooms", "bathrooms", "balcony", "age_of_property", "parking"]
    categorical_features = ["location", "furnishing_status"]

    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = [
        ("Linear Regression", LinearRegression()),
        ("Ridge Regression", Ridge(alpha=1.0, random_state=42)),
        ("Lasso Regression", Lasso(alpha=0.001, random_state=42, max_iter=10000)),
        ("Random Forest Regressor", RandomForestRegressor(n_estimators=250, random_state=42)),
    ]

    results = []
    fitted = {}
    for name, est in candidates:
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", est)])
        res = evaluate_model(name, pipe, X_train, X_test, y_train, y_test)
        fitted[name] = res.pop("estimator")
        results.append(res)

    results_df = pd.DataFrame(results).sort_values(by="MAE")
    print("\n=== Model Comparison (lower MAE better) ===")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_model = fitted[best_name]
    best_mae = float(results_df.iloc[0]["MAE"])

    os.makedirs("models", exist_ok=True)
    model_path = "models/best_model.joblib"
    joblib.dump(best_model, model_path)

    artifacts = {
        "best_model_name": best_name,
        "best_mae": best_mae,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "locations": sorted(df["location"].unique().tolist()),
        "furnishing_status_options": sorted(df["furnishing_status"].unique().tolist()),
    }
    with open("models/artifacts.json", "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    print(f"\nBest model: {best_name}")
    print(f"Saved model to: {model_path}")
    print("Saved artifacts to: models/artifacts.json")


if __name__ == "__main__":
    main()

import os
import numpy as np
import pandas as pd

np.random.seed(42)


def generate_synthetic_housing_data(n_samples: int = 1200, save_path: str = "data/housing.csv") -> pd.DataFrame:
    locations = ["Mumbai", "Pune", "Bangalore", "Delhi", "Hyderabad"]
    location_base_price = {
        "Mumbai": 18000,
        "Delhi": 15000,
        "Bangalore": 14000,
        "Hyderabad": 9000,
        "Pune": 8500,
    }

    furnishing_levels = ["Unfurnished", "Semi-Furnished", "Furnished"]
    furnishing_multiplier = {"Unfurnished": 0.92, "Semi-Furnished": 1.0, "Furnished": 1.12}

    data = []
    for _ in range(n_samples):
        location = np.random.choice(locations)
        area = int(np.random.normal(1100, 450))
        area = max(300, min(area, 4500))

        bedrooms = int(np.clip(round(area / 350 + np.random.uniform(-0.5, 0.8)), 1, 6))

        bathrooms = int(np.clip(bedrooms + np.random.choice([0, 0, 1], p=[0.55, 0.25, 0.20]), 1, 6))
        balcony = int(np.random.choice([0, 1, 2, 3], p=[0.20, 0.35, 0.30, 0.15]))
        age_of_property = int(np.clip(np.random.normal(8, 6), 0, 40))
        furnishing_status = np.random.choice(furnishing_levels, p=[0.35, 0.45, 0.20])
        parking = int(np.random.choice([0, 1, 2], p=[0.25, 0.55, 0.20]))

        base = location_base_price[location]
        price = (
            area * base
            + bedrooms * 180000
            + bathrooms * 120000
            + balcony * 80000
            + parking * 150000
            - age_of_property * 35000
        )
        price *= furnishing_multiplier[furnishing_status]
        price *= np.random.uniform(0.88, 1.15)
        price = max(800000, int(price))

        data.append(
            {
                "area": area,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "balcony": balcony,
                "age_of_property": age_of_property,
                "furnishing_status": furnishing_status,
                "parking": parking,
                "location": location,
                "price": price,
            }
        )

    df = pd.DataFrame(data)

    # Inject a few unrealistic outliers, then remove them using price_per_sqft logic
    outlier_idx = np.random.choice(df.index, size=12, replace=False)
    df.loc[outlier_idx[:6], "price"] = (df.loc[outlier_idx[:6], "price"] * 4).astype(int)
    df.loc[outlier_idx[6:], "area"] = 350
    df.loc[outlier_idx[6:], "price"] = (df.loc[outlier_idx[6:], "price"] * 0.15).astype(int)

    df["price_per_sqft"] = (df["price"] / df["area"]).round(2)

    # Remove outliers: keep within IQR bounds on price_per_sqft
    q1 = df["price_per_sqft"].quantile(0.25)
    q3 = df["price_per_sqft"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df = df[(df["price_per_sqft"] >= lower) & (df["price_per_sqft"] <= upper)].copy()
    df = df.drop(columns=["price_per_sqft"])

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Saved dataset to: {save_path} | shape={df.shape}")
    return df


if __name__ == "__main__":
    generate_synthetic_housing_data()

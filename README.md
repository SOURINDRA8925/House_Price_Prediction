# House Price Prediction — Bengaluru (Kaggle) + Model Comparison + Streamlit

Uses the **Bengaluru House Price Data** (Kaggle) — the best public fit for this project
(area, bedrooms/BHK, location, bathrooms, balcony, price in ₹ Lakhs).

## Setup (Windows PowerShell)
```powershell
cd D:\ML_PROJECT\H_P_P
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 1) Get the dataset
`data/Bengaluru_House_Data.csv` is already downloaded. To re-download:
```powershell
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/raushankumar620/Bengaluru-House-price-Predction/main/Bengaluru_House_Data.csv" -OutFile "data/Bengaluru_House_Data.csv"
```

## 2) Train + compare models
```powershell
python src/train_kaggle.py
```
Pipeline:
- `total_sqft` cleaned (ranges like `1100 - 1200`, units like Sq. Meter/Yard/Perch/Acre)
- `size` → `bhk`; `availability` → `is_ready_to_move`
- `bath` / `balcony` imputed
- Outliers removed via global IQR + per-location mean±std on `price_per_sqft`
- Rare locations grouped into `other`
- Compares Linear, Ridge, Lasso, Random Forest (one-hot + scaling)

Saves `models/best_model.joblib` and `models/artifacts.json`.

## 3) Run the Streamlit app
```powershell
streamlit run app.py
```

## Notes
- Target is `price` in **lakhs** (₹ Lakhs / Cr shown in the app).
- The app shows a range as `predicted ± MAE` from `artifacts.json`.
- An older synthetic-data script (`src/generate_data.py`, `src/train.py`) is kept as a fallback.

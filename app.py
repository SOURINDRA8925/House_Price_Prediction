import json
import joblib
import pandas as pd
import streamlit as st


@st.cache_resource
def load_artifacts():
    model = joblib.load("models/best_model.joblib")
    with open("models/artifacts.json", "r", encoding="utf-8") as f:
        artifacts = json.load(f)
    return model, artifacts


def format_inr_from_lakh(amount_lakh: float) -> str:
    rupees = float(amount_lakh) * 100000.0
    if rupees >= 10000000:
        return f"₹{rupees/10000000:.2f} Cr"
    return f"₹{rupees/100000:.2f} Lakhs"


def main():
    st.set_page_config(page_title="House Price Predictor", layout="centered")
    st.title("🏠 House Price Prediction — Bengaluru (Kaggle)")
    st.write("Pick a location, set the property details, and get an instant estimate with a realistic range.")

    try:
        model, artifacts = load_artifacts()
    except Exception:
        st.error("Model artifacts not found. Run `python src/train_kaggle.py` first.")
        st.stop()

    locations = artifacts["feature_options"]["location"]
    area_types = artifacts["feature_options"]["area_type"]
    ranges = artifacts["ranges"]
    mae_lakh = float(artifacts["best_mae_lakh"])
    best_model_name = artifacts.get("best_model_name", "Model")

    st.caption(
        f"Best model: **{best_model_name}**  |  Typical error (MAE): **{format_inr_from_lakh(mae_lakh)}**"
    )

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
        st.success(
            f"Realistic range (± MAE): **{format_inr_from_lakh(low)} – {format_inr_from_lakh(high)}**"
        )

    with st.expander("Model comparison (from training)"):
        table = artifacts.get("model_table", [])
        if table:
            st.dataframe(pd.DataFrame(table), use_container_width=True)


if __name__ == "__main__":
    main()

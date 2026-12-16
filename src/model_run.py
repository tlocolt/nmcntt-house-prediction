from pathlib import Path
import joblib
import streamlit as st
from function import MODEL_PATH, FEATURES
# MODEL_PATH = Path(__file__).parent / "model.joblib"

st.title("House Price Predictor")

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train.py` first.")
    st.stop()

saved = joblib.load(MODEL_PATH)
model = saved["model"]


with st.form("house"):
    stats = [st.number_input(name, value=None, min_value=0.0) for name in FEATURES]
    submitted = st.form_submit_button("Predict price")

if submitted:
    if any(value is None for value in stats):
        st.warning("Please fill in every field.")
    else:
        price = model.predict([stats])[0]
        st.success(f"Predicted price: {price:,.0f}")

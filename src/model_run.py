    import joblib
    import pandas as pd
    import streamlit as st
    from function import FEATURES, MODEL_PATH
    LABELS = {
        "transaction_date": "Transaction date (decimal year)",
        "house_age": "House age (years)",
        "mrt_distance": "Distance to MRT station (m)",
        "stores_number": "Number of convenience stores",
        "latitude": "Latitude",
        "longitude": "Longitude",
    }
    st.title("House price prediction")
    if not MODEL_PATH.exists():
        st.error("Model file not found. Run train.py and push model/model.joblib.")
        st.stop()
    saved = joblib.load(MODEL_PATH)
    STEPS = {
        "transaction_date": 0.083,  
        "house_age": 0.1,
        "mrt_distance": 50.0,
        "stores_number": 1.0,
        "latitude": 0.001,
        "longitude": 0.001,
    }
    house = {}
    for name in FEATURES:
        house[name] = st.number_input(
            LABELS[name],
            value=float(saved["medians"][name]),
            step=STEPS[name],
            format="%.5f" if name in ("latitude", "longitude") else "%.3f",
        )
    if st.button("Predict"):
        errors = []
        for name in FEATURES:
            low, high = saved["ranges"][name]
            if not low <= house[name] <= high:
                errors.append(
                    f"{LABELS[name]} must be from {low:.7g} to {high:.7g}.")
        if not house["stores_number"].is_integer():
            errors.append("Number of convenience stores must be a whole number.")
        if errors:
            for message in errors:
                st.error(message)
        else:
            price = saved["model"].predict(pd.DataFrame([house])[FEATURES])[0]
            st.success(f"Predicted price: {price:.2f} (price per unit area)")

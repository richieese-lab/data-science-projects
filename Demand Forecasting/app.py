import streamlit as st
import pandas as pd
import numpy as np
import pickle
import xgboost as xgb

@st.cache_resource
def load_artifacts():
    model = xgb.XGBRegressor()
    model.load_model("models/xgboost_demand_model.json")

    with open("models/label_encoder.pkl", "rb") as f:
        encoders = pickle.load(f)

    return model, encoders

model, label_encoders = load_artifacts()

st.title("Demand Forecasting Application")
st.divider()

st.header("Input Features")
price=st.number_input("Price", min_value=0.0, value=50.0)
discount=st.number_input("Discount %", min_value=0.0, max_value=100.0, value=10.0)
inventory_level=st.number_input("Inventory Level", min_value=0.0, value=100.0)
promotion=st.selectbox("Promotion", [0,1])
competitor_pricing=st.number_input("Competitor Pricing", min_value=0.0, value=50.0)

category=st.selectbox(
    "Category", 
    label_encoders["Category"].classes_.tolist()
)

input_data=pd.DataFrame({
    "Price":[price],
    "Discount":[discount],
    "Inventory Level":[inventory_level],
    "Promotion":[promotion],
    "Competitor Pricing":[competitor_pricing],
    "Category":[category]
})

for col, encoder in label_encoders.items():
    if col in input_data.columns:
        input_data[col]=encoder.transform(input_data[col])

st.divider()

if st.button("Predict Demand"):
    prediction=model.predict(input_data)
    st.success(f"Predicted Demand: {int(prediction[0])} Units")
import streamlit as st
import pandas as pd
import pickle

# Load model
with open("diamond_knn.pkl", "rb") as f:
    model = pickle.load(f)

# Load preprocessor
with open("preprocessor.pkl", "rb") as f:
    preprocessor = pickle.load(f)

st.title("💎 Diamond Price Prediction App")

# Inputs
carat = st.number_input("Carat", min_value=0.1, step=0.01)
cut = st.selectbox("Cut", ["Fair", "Good", "Very Good", "Premium", "Ideal"])
color = st.selectbox("Color", ["D", "E", "F", "G", "H", "I", "J"])
clarity = st.selectbox("Clarity", ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"])
depth = st.number_input("Depth", min_value=0.0)
table = st.number_input("Table", min_value=0.0)
x = st.number_input("X dimension", min_value=0.0)
y = st.number_input("Y dimension", min_value=0.0)
z = st.number_input("Z dimension", min_value=0.0)

if st.button("Predict Price"):

    input_df = pd.DataFrame({
        "carat": [carat],
        "cut": [cut],
        "color": [color],
        "clarity": [clarity],
        "depth": [depth],
        "table": [table],
        "x": [x],
        "y": [y],
        "z": [z]
    })

    # Transform using preprocessor
    input_transformed = preprocessor.transform(input_df)

    # Predict
    prediction = model.predict(input_transformed)

    st.success(f"💰 Predicted Price: ${prediction[0]:,.2f}")
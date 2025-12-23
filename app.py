#!/usr/bin/env python
# coding: utf-8

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# ==============================
# Load Best Model (LSTM Example)
# ==============================
@st.cache_resource
def load_models():
    model = load_model("models/oil_lstm.keras")
    scaler_y = joblib.load("models/scaler_y.pkl")
    return model, scaler_y

model, scaler_y = load_models()

# ==============================
# Streamlit App
# ==============================
st.title("🛢️ Oil Price Prediction ")

uploaded_file = st.file_uploader("📂 Upload Oil Price Data (CSV)", type=["csv"])

if uploaded_file is not None:
    # ==============================
    # Data Preprocessing
    # ==============================
    df = pd.read_csv(uploaded_file)

    # Parse Date safely
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date'])
    df = df.sort_values('Date')
    df = df.set_index('Date')

    # Only keep Close if available
    if 'Close' not in df.columns:
        st.error("❌ CSV must contain a 'Close' column")
        st.stop()

    st.write("### 📊 Uploaded Data Preview", df.head())

    # ==============================
    # User selects forecast start date
    # ==============================
    start_date = st.date_input("📅 Select a start date for forecast", value=df.index[-1])
    if pd.to_datetime(start_date) < df.index.min():
        st.warning("⚠️ Start date is before data range. Using last available date instead.")
        start_date = df.index[-1]

    # ==============================
    # Prepare Data for LSTM
    # ==============================
    def create_sequences(values, timesteps=30):
        Xs = []
        for i in range(len(values) - timesteps):
            Xs.append(values[i:(i+timesteps)])
        return np.array(Xs)

    # Use Close column only
    values = df[['Close']].values
    timesteps = 30

    if len(values) < timesteps:
        st.error("❌ Not enough data for prediction (need at least 30 days).")
        st.stop()

    last_seq = values[-timesteps:].reshape(1, timesteps, 1)

    # ==============================
    # Forecast Next 30 Days
    # ==============================
    predictions = []
    for _ in range(30):
        y_pred_scaled = model.predict(last_seq, verbose=0)
        y_pred = scaler_y.inverse_transform(y_pred_scaled).flatten()[0]
        predictions.append(y_pred)

        # update sequence
        new_step = np.array(y_pred).reshape(1, 1, 1)
        last_seq = np.append(last_seq[:, 1:, :], new_step, axis=1)

    # Create forecast DataFrame
    future_dates = pd.date_range(start=pd.to_datetime(start_date) + pd.Timedelta(days=1), periods=30)
    pred_df = pd.DataFrame({"Date": future_dates, "Predicted Close": predictions})

    # ==============================
    # Show Results
    # ==============================
    st.write("### 🔮 Next 30 Days Forecast")
    st.dataframe(pred_df)

    st.download_button(
        label="⬇️ Download Predictions as CSV",
        data=pred_df.to_csv(index=False),
        file_name="oil_predictions_30days.csv",
        mime="text/csv"
    )

    # Plot Actual + Prediction
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['Close'], label="Actual Close")
    plt.plot(pred_df['Date'], pred_df['Predicted Close'], label="Predicted Close (30d)", color='orange')
    plt.legend()
    plt.title("Oil Price Forecast")
    st.pyplot(plt)

    # ==============================
    # Extra Visualization (Returns & MA)
    # ==============================
    df['Daily Return (%)'] = df['Close'].pct_change() * 100
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA50'] = df['Close'].rolling(window=50).mean()

    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['Close'], label="Close Price")
    plt.plot(df.index, df['MA10'], label="MA10")
    plt.plot(df.index, df['MA50'], label="MA50")
    plt.legend()
    plt.title("Close Price with Moving Averages")
    st.pyplot(plt)

    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['Daily Return (%)'], label="Daily Returns", color='green')
    plt.title("Daily Return (%)")
    st.pyplot(plt)

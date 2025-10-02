# app.py

import streamlit as st
import pandas as pd
import joblib
from prophet.plot import plot_plotly

st.title("📈 Prophet Forecast & Classification")

# Load forecast data
forecast = pd.read_csv("forecast.csv")

# Display forecast table
st.subheader("Forecasted Values")
st.dataframe(forecast[['ds', 'yhat', 'Category']])

# Filter by category
category = st.selectbox("Filter by Category", ['All', 'Low', 'Medium', 'High'])
if category != 'All':
    filtered = forecast[forecast['Category'] == category]
else:
    filtered = forecast

st.write(f"Showing {len(filtered)} records:")
st.dataframe(filtered[['ds', 'yhat', 'Category']])

import streamlit as st
import pandas as pd

st.title("Automated Data Cleaning and EDA Tool")

st.write("Welcome to our Data Analysis Application!")

st.info("Upload a CSV dataset to begin.")

uploaded_file = st.file_uploader(
    "Choose your CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Rows", df.shape[0])

    with col2:
        st.metric("Total Columns", df.shape[1])

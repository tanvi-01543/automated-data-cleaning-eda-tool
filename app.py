

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Automated Data Cleaning and EDA Tool",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# 2. APPLICATION TITLE
# ==========================================

st.title("📊 Automated Data Cleaning and EDA Tool")

st.write(
    "Upload your dataset to automatically analyze, "
    "explore, visualize and clean your data."
)

st.sidebar.title("Navigation")
st.sidebar.info(
    "Upload a CSV dataset to start your analysis."
)

# ==========================================
# 3. FILE UPLOADER
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.warning("The uploaded dataset is empty.")
            st.stop()

        st.success("Dataset uploaded successfully!")

        # ==========================================
        # 4. DATASET OVERVIEW
        # ==========================================

        st.header("1. Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Rows", df.shape[0])

        with col2:
            st.metric("Total Columns", df.shape[1])

        with col3:
            st.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(),
            use_container_width=True
        )

        # ==========================================
        # 5. MISSING VALUE ANALYSIS
        # ==========================================

        st.header("2. Missing Value Analysis")

        missing_data = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": (
                df.isnull().mean().values * 100
            ).round(2)
        })

        st.dataframe(
            missing_data,
            use_container_width=True
        )

        # ==========================================
        # 6. DUPLICATE DETECTION
        # ==========================================

        st.header("3. Duplicate Detection")

        duplicate_count = df.duplicated().sum()

        st.metric(
            "Duplicate Rows",
            int(duplicate_count)
        )

        if duplicate_count > 0:

            st.warning("Duplicate records found!")

            st.dataframe(
                df[df.duplicated(keep=False)],
                use_container_width=True
            )

        else:
            st.success("No duplicate records found!")

        # ==========================================
        # 7. STATISTICAL SUMMARY
        # ==========================================

        st.header("4. Statistical Summary")

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

        # ==========================================
        # 8. AUTOMATIC DATA CLEANING
        # ==========================================

        st.header("5. Automatic Data Cleaning")

        st.write(
            "Select the cleaning methods you want to apply."
        )

        remove_duplicates = st.checkbox(
            "Remove duplicate rows",
            value=True
        )

        cleaning_method = st.selectbox(
            "Select missing value handling method",
            ["Mean", "Median", "Mode", "Drop rows"]
        )

        if st.button("Clean Dataset"):

            cleaned_df = df.copy()

            # Remove duplicate rows
            if remove_duplicates:

                cleaned_df = cleaned_df.drop_duplicates()

            # Mean imputation
            if cleaning_method == "Mean":

                for col in cleaned_df.select_dtypes(
                    include=np.number
                ).columns:

                    if cleaned_df[col].notna().any():

                        cleaned_df[col] = cleaned_df[col].fillna(
                            cleaned_df[col].mean()
                        )

            # Median imputation
            elif cleaning_method == "Median":

                for col in cleaned_df.select_dtypes(
                    include=np.number
                ).columns:

                    if cleaned_df[col].notna().any():

                        cleaned_df[col] = cleaned_df[col].fillna(
                            cleaned_df[col].median()
                        )

            # Mode imputation
            elif cleaning_method == "Mode":

                for col in cleaned_df.columns:

                    if cleaned_df[col].isnull().any():

                        modes = cleaned_df[col].mode()

                        if not modes.empty:

                            cleaned_df[col] = cleaned_df[col].fillna(
                                modes.iloc[0]
                            )

            # Drop rows containing missing values
            elif cleaning_method == "Drop rows":

                cleaned_df = cleaned_df.dropna()

            st.success("Dataset cleaned successfully!")

            st.subheader("Cleaned Dataset Preview")

            st.dataframe(
                cleaned_df,
                use_container_width=True
            )

            # Cleaning results
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Original Rows",
                    len(df)
                )

            with col2:
                st.metric(
                    "Cleaned Rows",
                    len(cleaned_df)
                )

            with col3:
                st.metric(
                    "Remaining Missing Values",
                    int(cleaned_df.isnull().sum().sum())
                )

            # Download cleaned dataset
            csv = cleaned_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Cleaned CSV",
                data=csv,
                file_name="cleaned_dataset.csv",
                mime="text/csv"
            )

        # ==========================================
        # 9. EXPLORATORY DATA ANALYSIS
        # ==========================================

        st.header("6. Exploratory Data Analysis")

        numerical_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numerical_columns:

            # --------------------------------------
            # 9A. HISTOGRAM
            # --------------------------------------

            st.subheader("A. Histogram - Data Distribution")

            selected_column = st.selectbox(
                "Select a numerical column for Histogram",
                numerical_columns,
                key="histogram_column"
            )

            fig, ax = plt.subplots(figsize=(9, 4))

            sns.histplot(
                df[selected_column].dropna(),
                kde=True,
                ax=ax
            )

            ax.set_title(
                f"Distribution of {selected_column}"
            )

            ax.set_xlabel(selected_column)
            ax.set_ylabel("Frequency")

            st.pyplot(fig)
            plt.close(fig)

            # --------------------------------------
            # 9B. BOXPLOT
            # --------------------------------------

            st.subheader("B. Boxplot - Outlier Detection")

            box_column = st.selectbox(
                "Select a numerical column for Boxplot",
                numerical_columns,
                key="boxplot_column"
            )

            fig, ax = plt.subplots(figsize=(9, 4))

            sns.boxplot(
                x=df[box_column].dropna(),
                ax=ax
            )

            ax.set_title(
                f"Boxplot of {box_column}"
            )

            ax.set_xlabel(box_column)

            st.pyplot(fig)
            plt.close(fig)

        else:

            st.info(
                "No numerical columns available for visualizations."
            )

    except Exception as e:

        st.error(f"An error occurred: {e}")

else:

    st.info("Please upload a CSV file to begin.")

    st.write(
        "Your dataset analysis will appear here."
    )

# ==========================================
# END OF APPLICATION
# ==========================================


import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import io
import hashlib
from datetime import datetime
from pandas.api.types import is_numeric_dtype

# PDF report libraries
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from xml.sax.saxutils import escape


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Automated Data Cleaning & EDA Tool",
    page_icon="📊",
    layout="wide"
)

# =========================================================
# PROFESSIONAL DASHBOARD DESIGN
# =========================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #F5F7FB;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Main headings */
h1 {
    color: #172B4D !important;
    font-weight: 750 !important;
}

h2 {
    color: #203B64 !important;
    font-weight: 700 !important;
}

h3 {
    color: #29466F !important;
    font-weight: 650 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #172B4D;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

/* Sidebar divider */
section[data-testid="stSidebar"] hr {
    border-color: #526581;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E3E9F2;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(23, 43, 77, 0.05);
}

/* Metric labels */
div[data-testid="stMetricLabel"] {
    color: #64748B;
    font-weight: 600;
}

/* Metric values */
div[data-testid="stMetricValue"] {
    color: #172B4D;
    font-weight: 750;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1rem;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #1D4ED8;
    color: white;
    border: none;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #E3E9F2;
    border-radius: 10px;
}

/* Expanders */
div[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #E3E9F2;
    border-radius: 10px;
}

/* Input fields */
.stSelectbox,
.stTextInput,
.stNumberInput {
    border-radius: 8px;
}

/* Information messages */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Horizontal dividers */
hr {
    border-color: #DCE4EF;
}

</style>
""", unsafe_allow_html=True)


# Professional Dashboard Header

st.markdown("""
<div style="
    background: linear-gradient(90deg, #172B4D, #2563EB);
    padding: 28px;
    border-radius: 14px;
    margin-bottom: 25px;
">
    <h1 style="color: white; margin: 0; font-size: 32px;">
        📊 Automated Data Cleaning & EDA Tool
    </h1>
    <p style="color: #E0E7FF; font-size: 16px; margin-top: 10px;">
        Analyze • Clean • Visualize • Generate Reports
    </p>
</div>
""", unsafe_allow_html=True)



# =========================================================
# 2. HELPER FUNCTIONS
# =========================================================

def read_uploaded_file(uploaded_file):
    """Read CSV or Excel files safely."""

    file_bytes = uploaded_file.getvalue()

    if uploaded_file.name.lower().endswith(".csv"):
        try:
            return pd.read_csv(io.BytesIO(file_bytes))
        except UnicodeDecodeError:
            return pd.read_csv(
                io.BytesIO(file_bytes),
                encoding="latin-1"
            )

    elif uploaded_file.name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(file_bytes))

    else:
        raise ValueError("Please upload a CSV or Excel file.")


def get_quality_score(dataframe):
    """
    Project-defined score based on missing cells
    and exact duplicate rows.
    """

    total_cells = dataframe.shape[0] * dataframe.shape[1]

    if total_cells == 0:
        return 100.0

    missing_rate = (
        dataframe.isnull().sum().sum() / total_cells
    )

    if len(dataframe) == 0:
        duplicate_rate = 0
    else:
        duplicate_rate = (
            dataframe.duplicated().sum() / len(dataframe)
        )

    score = 100 * (1 - missing_rate) * (1 - duplicate_rate)

    return max(0, min(100, score))



def detect_duplicate_columns(df):
    """Return a DataFrame listing columns with identical values."""
    records = []
    columns = list(df.columns)

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            try:
                if df.iloc[:, i].equals(df.iloc[:, j]):
                    records.append({
                        "Duplicate Column": str(columns[j]),
                        "Matches Column": str(columns[i])
                    })
            except Exception:
                continue

    return pd.DataFrame(records, columns=["Duplicate Column", "Matches Column"])


def detect_constant_columns(df):
    """Return columns containing zero or one distinct non-null value."""
    records = []
    for position, column in enumerate(df.columns):
        series = df.iloc[:, position]
        unique_count = int(series.nunique(dropna=True))
        if unique_count <= 1:
            records.append({
                "Column": str(column),
                "Unique Values": unique_count,
                "Non-Missing Values": int(series.notna().sum())
            })
    return pd.DataFrame(records, columns=["Column", "Unique Values", "Non-Missing Values"])


def detect_outliers_all(df):
    """Detect potential numerical outliers with the 1.5*IQR rule."""
    records = []
    numeric_df = df.select_dtypes(include=np.number)

    for column in numeric_df.columns:
        values = pd.to_numeric(numeric_df[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if values.empty:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())

        records.append({
            "Column": str(column),
            "Outliers": count,
            "Lower Bound": round(float(lower), 4),
            "Upper Bound": round(float(upper), 4),
            "Values Checked": int(values.size)
        })

    return pd.DataFrame(
        records,
        columns=["Column", "Outliers", "Lower Bound", "Upper Bound", "Values Checked"]
    )


def detect_high_cardinality(df, unique_ratio_threshold=0.5, min_unique=20):
    """Flag text/category columns with many distinct values."""
    records = []
    categorical = df.select_dtypes(include=["object", "category", "string"])

    for column in categorical.columns:
        series = categorical[column].dropna()
        unique_count = int(series.nunique())
        total_count = int(series.size)
        ratio = unique_count / total_count if total_count else 0

        if unique_count >= min_unique and ratio >= unique_ratio_threshold:
            records.append({
                "Column": str(column),
                "Unique Values": unique_count,
                "Non-Missing Values": total_count,
                "Unique Ratio (%)": round(ratio * 100, 2)
            })

    return pd.DataFrame(
        records,
        columns=["Column", "Unique Values", "Non-Missing Values", "Unique Ratio (%)"]
    )


def analyze_missing_percentage(df):
    """Summarize missing cells by column, including columns with no missing values."""
    result = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Missing Values": df.isna().sum().values,
        "Missing Percentage": (df.isna().mean().values * 100).round(2),
        "Non-Missing Values": df.notna().sum().values
    })
    return result.sort_values(
        ["Missing Percentage", "Column"], ascending=[False, True]
    ).reset_index(drop=True)


def detect_possible_data_type_issues(df):
    """
    Flag object columns that appear to contain numeric or date values.
    These are suggestions only; the app does not convert data automatically.
    """
    records = []

    for column in df.columns:
        series = df[column]
        if not (pd.api.types.is_object_dtype(series) or
                pd.api.types.is_string_dtype(series)):
            continue

        non_missing = series.dropna().astype(str).str.strip()
        non_missing = non_missing[non_missing.ne("")]
        if len(non_missing) < 2:
            continue

        numeric_parsed = pd.to_numeric(non_missing, errors="coerce")
        numeric_ratio = float(numeric_parsed.notna().mean())
        date_parsed = pd.to_datetime(non_missing, errors="coerce")
        date_ratio = float(date_parsed.notna().mean())

        if numeric_ratio >= 0.8:
            records.append({
                "Column": str(column),
                "Current Data Type": str(series.dtype),
                "Possible Type": "Numerical",
                "Parsable Values (%)": round(numeric_ratio * 100, 2),
                "Recommendation": "Review and consider converting to numeric"
            })
        elif date_ratio >= 0.8:
            records.append({
                "Column": str(column),
                "Current Data Type": str(series.dtype),
                "Possible Type": "Date/Time",
                "Parsable Values (%)": round(date_ratio * 100, 2),
                "Recommendation": "Review and consider converting to datetime"
            })

    return pd.DataFrame(
        records,
        columns=["Column", "Current Data Type", "Possible Type",
                 "Parsable Values (%)", "Recommendation"]
    )


def generate_business_insights(original_df, cleaned_df):
    """Generate automatic observations from the uploaded dataset."""

    insights = []

    # 1. Dataset size
    insights.append(
        f"The dataset contains {len(original_df):,} rows "
        f"and {len(original_df.columns):,} columns."
    )

    # 2. Missing values
    missing = original_df.isnull().sum()
    missing = missing[missing > 0]

    if not missing.empty:
        for column, count in missing.items():
            percentage = (count / len(original_df)) * 100
            insights.append(
                f"'{column}' has {count:,} missing values "
                f"({percentage:.2f}%)."
            )
    else:
        insights.append("No missing values were found.")

    # 3. Duplicate rows
    duplicates = int(original_df.duplicated().sum())

    if duplicates > 0:
        insights.append(
            f"The dataset contains {duplicates:,} duplicate rows."
        )
    else:
        insights.append("No duplicate rows were found.")

    # 4. Numerical column insights
    numeric_columns = cleaned_df.select_dtypes(
        include=np.number
    ).columns

    for column in numeric_columns:
        values = cleaned_df[column].dropna()

        if values.empty:
            continue

        mean_value = values.mean()
        median_value = values.median()

        insights.append(
            f"'{column}' has an average of {mean_value:.2f} "
            f"and a median of {median_value:.2f}."
        )

        # IQR outlier detection
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outlier_count = int(
            ((values < lower) | (values > upper)).sum()
        )

        if outlier_count > 0:
            insights.append(
                f"'{column}' contains {outlier_count:,} "
                f"potential outliers using the IQR method."
            )

    # 5. Categorical column insights
    categorical_columns = cleaned_df.select_dtypes(
        include=["object", "category", "string"]
    ).columns

    for column in categorical_columns:
        values = cleaned_df[column].dropna()

        if values.empty:
            continue

        top_value = values.mode()

        if not top_value.empty:
            frequency = int((values == top_value.iloc[0]).sum())
            percentage = frequency / len(values) * 100

            insights.append(
                f"In '{column}', the most frequent value is "
                f"'{top_value.iloc[0]}' "
                f"({frequency:,} records, {percentage:.2f}%)."
            )

    # 6. Correlation insights
    if len(numeric_columns) >= 2:
        correlation = cleaned_df[numeric_columns].corr()

        for i in range(len(correlation.columns)):
            for j in range(i + 1, len(correlation.columns)):
                col1 = correlation.columns[i]
                col2 = correlation.columns[j]
                corr_value = correlation.iloc[i, j]

                if pd.notna(corr_value) and abs(corr_value) >= 0.7:
                    strength = (
                        "strong positive"
                        if corr_value > 0
                        else "strong negative"
                    )

                    insights.append(
                        f"'{col1}' and '{col2}' have a "
                        f"{strength} correlation "
                        f"({corr_value:.2f})."
                    )

    return insights

def generate_data_quality_recommendations(original_df, cleaned_df):

    recommendations = []

    # 1. Missing values
    missing = original_df.isnull().sum()
    missing = missing[missing > 0]

    if len(missing) > 0:
        for column, count in missing.items():
            percentage = (count / len(original_df)) * 100

            if pd.api.types.is_numeric_dtype(original_df[column]):
                suggestion = "Consider filling with median or mean."
            else:
                suggestion = "Consider filling with mode or 'Unknown'."

            recommendations.append({
                "Issue": "Missing Values",
                "Column": column,
                "Details": f"{count} missing values ({percentage:.2f}%)",
                "Recommendation": suggestion
            })

    # 2. Duplicate rows
    duplicate_count = original_df.duplicated().sum()

    if duplicate_count > 0:
        recommendations.append({
            "Issue": "Duplicate Rows",
            "Column": "Entire Dataset",
            "Details": f"{duplicate_count} duplicate rows found",
            "Recommendation": "Review and remove duplicate records."
        })

    # 3. Constant columns
    for column in cleaned_df.columns:
        if cleaned_df[column].nunique(dropna=False) <= 1:
            recommendations.append({
                "Issue": "Constant Column",
                "Column": column,
                "Details": "Column contains only one unique value.",
                "Recommendation": "Consider removing this column."
            })

    # 4. Outliers using IQR
    numeric_columns = cleaned_df.select_dtypes(
        include=np.number
    ).columns

    for column in numeric_columns:

        series = cleaned_df[column].dropna()

        if len(series) < 4:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outlier_count = (
            (series < lower) | (series > upper)
        ).sum()

        if outlier_count > 0:
            recommendations.append({
                "Issue": "Potential Outliers",
                "Column": column,
                "Details": f"{outlier_count} possible outliers found",
                "Recommendation": "Investigate extreme values before removing them."
            })

    # 5. Final result
    if not recommendations:
        recommendations.append({
            "Issue": "No Major Issues",
            "Column": "-",
            "Details": "No issues detected by these checks.",
            "Recommendation": "Continue with analysis and validate business rules."
        })

    return pd.DataFrame(recommendations)

def create_pdf_report(original_df, cleaned_df, cleaning_log, recommendations_df):
    """Generate a downloadable PDF cleaning report."""

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=35,
        leftMargin=35,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    elements = []

    elements.append(
        Paragraph(
            "Automated Data Cleaning & EDA Report",
            styles["Title"]
        )
    )

    elements.append(Spacer(1, 12))

    elements.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 15))

    elements.append(
        Paragraph("1. Dataset Overview", styles["Heading2"])
    )

    overview = [
        ["Metric", "Original Dataset", "Cleaned Dataset"],
        ["Rows", str(len(original_df)), str(len(cleaned_df))],
        [
            "Columns",
            str(len(original_df.columns)),
            str(len(cleaned_df.columns))
        ],
        [
            "Missing Values",
            str(int(original_df.isnull().sum().sum())),
            str(int(cleaned_df.isnull().sum().sum()))
        ],
        [
            "Duplicate Rows",
            str(int(original_df.duplicated().sum())),
            str(int(cleaned_df.duplicated().sum()))
        ],
        [
            "Data Quality Score",
            f"{get_quality_score(original_df):.2f}/100",
            f"{get_quality_score(cleaned_df):.2f}/100"
        ]
    ]

    overview_table = Table(
        overview,
        colWidths=[2.1 * inch, 1.7 * inch, 1.7 * inch]
    )

    overview_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B5E")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ])
    )

    elements.append(overview_table)
    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph("2. Missing Values by Column", styles["Heading2"])
    )

    missing_data = [
        ["Column", "Original Missing", "Remaining Missing"]
    ]

    for column in original_df.columns:
        original_missing = int(original_df[column].isnull().sum())

        remaining_missing = (
            int(cleaned_df[column].isnull().sum())
            if column in cleaned_df.columns else "Column removed"
        )

        missing_data.append([
            Paragraph(escape(str(column)), styles["BodyText"]),
            str(original_missing),
            str(remaining_missing)
        ])

    missing_table = Table(
        missing_data,
        colWidths=[3 * inch, 1.2 * inch, 1.5 * inch],
        repeatRows=1
    )

    missing_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B5E")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ])
    )

    elements.append(missing_table)
    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph("3. Cleaning Activity Log", styles["Heading2"])
    )

    if cleaning_log:
        log_data = [
            ["Date & Time", "Column", "Method", "Values Filled", "Rows Removed"]
        ]

        for item in cleaning_log:
            log_data.append([
                Paragraph(escape(str(item.get("Date & Time", "-"))), styles["BodyText"]),
                Paragraph(escape(str(item["Column"])), styles["BodyText"]),
                Paragraph(escape(str(item["Method"])), styles["BodyText"]),
                str(item["Values Filled"]),
                str(item["Rows Removed"])
            ])

        log_table = Table(
            log_data,
            colWidths=[1.3 * inch, 1.2 * inch, 1.3 * inch, 0.9 * inch, 1.0 * inch],
            repeatRows=1
        )

        log_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B5E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
            ])
        )

        elements.append(log_table)

    else:
        elements.append(
            Paragraph("No cleaning operations have been recorded.", styles["Normal"])
        )

    elements.append(Spacer(1, 20))

    elements.append(Spacer(1, 20))

    # 4. Data Quality Recommendations
    elements.append(
        Paragraph(
            "4. Data Quality Recommendations",
            styles["Heading2"]
        )
    )

    if not recommendations_df.empty:

        recommendation_data = [[
            "Issue",
            "Column",
            "Details",
            "Recommendation"
        ]]

        for _, row in recommendations_df.iterrows():
            recommendation_data.append([
                Paragraph(escape(str(row["Issue"])), styles["BodyText"]),
                Paragraph(escape(str(row["Column"])), styles["BodyText"]),
                Paragraph(escape(str(row["Details"])), styles["BodyText"]),
                Paragraph(
                    escape(str(row["Recommendation"])),
                    styles["BodyText"]
                )
            ])

        recommendation_table = Table(
            recommendation_data,
            colWidths=[
                1.0 * inch,
                1.0 * inch,
                1.5 * inch,
                2.0 * inch
            ],
            repeatRows=1
        )

        recommendation_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0),
                 colors.HexColor("#263B5E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("FONTSIZE", (0, 0), (-1, -1), 8)
            ])
        )

        elements.append(recommendation_table)

    else:
        elements.append(
            Paragraph(
                "No recommendations available.",
                styles["Normal"]
            )
        )

    elements.append(Spacer(1, 20))


    elements.append(
        Paragraph("5. Statistical Summary", styles["Heading2"])
    )

    numeric_data = cleaned_df.select_dtypes(include=np.number)

    if not numeric_data.empty:
        summary = numeric_data.describe().round(2)

        summary_data = [["Statistic"] + [
            str(col)[:18] for col in summary.columns[:5]
        ]]

        for index, row in summary.head(8).iterrows():
            summary_data.append(
                [str(index)] + [
                    str(value) for value in row.iloc[:5].values
                ]
            )

        summary_table = Table(summary_data, repeatRows=1)

        summary_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B5E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("FONTSIZE", (0, 0), (-1, -1), 8)
            ])
        )

        elements.append(summary_table)

    document.build(elements)

    buffer.seek(0)
    return buffer.getvalue()


# =========================================================
# 3. FILE UPLOAD
# =========================================================

uploaded_file = st.file_uploader(
    "Upload your dataset",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is None:

    st.info("Please upload a CSV or Excel file to get started.")

    st.markdown("""
    ### Features of this application

    - Dataset overview and data quality analysis
    - Automatic and individual column-wise cleaning
    - Missing value and duplicate detection
    - Outlier detection
    - Exploratory Data Analysis (EDA)
    - Interactive charts
    - Cleaned dataset downloads
    - PDF cleaning report
    """)

    st.stop()


# =========================================================
# 4. LOAD DATASET AND SESSION STATE
# =========================================================

file_bytes = uploaded_file.getvalue()

file_signature = hashlib.md5(file_bytes).hexdigest()

try:
    df = read_uploaded_file(uploaded_file)

except Exception as error:
    st.error(f"Unable to read the uploaded file: {error}")
    st.stop()


if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()


if len(df.columns) == 0:
    st.error("The uploaded file does not contain any columns.")
    st.stop()


# Reset cleaned data when a new file is uploaded
if st.session_state.get("file_signature") != file_signature:

    st.session_state["file_signature"] = file_signature
    st.session_state["cleaned_df"] = df.copy()
    st.session_state["cleaning_log"] = []


original_df = df.copy()

if "cleaned_df" not in st.session_state:
    st.session_state["cleaned_df"] = original_df.copy()

if "cleaning_log" not in st.session_state:
    st.session_state["cleaning_log"] = []

cleaned_df = st.session_state["cleaned_df"]


# =========================================================
# 5. SIDEBAR
# =========================================================


st.sidebar.markdown("""
<div style="text-align: center; padding: 15px 5px;">
    <h2 style="color: white;">📊 Data Analytics</h2>
    <p style="color: #CBD5E1; font-size: 13px;">
        Cleaning & EDA Dashboard
    </p>
</div>
<hr>
""", unsafe_allow_html=True)

st.sidebar.markdown("### 📌 PROJECT WORKFLOW")

st.sidebar.markdown("""
- 📁 Dataset Upload
- 📊 Dataset Overview
- 🔍 Data Quality Analysis
- 🧹 Missing Value Treatment
- ♻️ Duplicate Treatment
- 📉 Outlier Detection
- 📈 Statistical Summary
- 📊 Data Visualization
- 🔗 Correlation Analysis
- 💡 Business Insights
- 📄 Download Reports
""")


st.sidebar.divider()

st.sidebar.write("**Uploaded File:**")
st.sidebar.write(uploaded_file.name)

st.sidebar.write("**File Size:**")
st.sidebar.write(f"{len(file_bytes) / 1024:.2f} KB")



# =========================================================
# 6. DATASET OVERVIEW
# =========================================================

# =========================================================
# 6. DATASET OVERVIEW
# =========================================================
st.markdown("""
<div style="margin-top: 25px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">📊 Dataset Overview</h2>
    <p style="color: #64748B;">
        Get a quick snapshot of your uploaded dataset.
    </p>
</div>
""", unsafe_allow_html=True)
st.header("1. Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Rows", f"{len(original_df):,}")
col2.metric("Total Columns", f"{len(original_df.columns):,}")
col3.metric(
    "Missing Values",
    f"{int(original_df.isnull().sum().sum()):,}"
)
col4.metric(
    "Duplicate Rows",
    f"{int(original_df.duplicated().sum()):,}"
)

col5, col6 = st.columns(2)

col5.metric(
    "Memory Usage",
    f"{original_df.memory_usage(deep=True).sum() / 1024:.2f} KB"
)

col6.metric(
    "File Size",
    f"{len(file_bytes) / (1024 * 1024):.2f} MB"
)

with st.expander("Preview Original Dataset"):
    st.dataframe(original_df.head(20), use_container_width=True)

with st.expander("View Complete Original Dataset"):
    st.dataframe(original_df, use_container_width=True)

st.sidebar.divider()
st.sidebar.subheader("Dataset Controls")

if st.sidebar.button(
    "🔄 Reset to Original Dataset",
    use_container_width=True
):
    st.session_state["cleaned_df"] = original_df.copy()
    st.session_state["cleaning_log"] = []

    st.sidebar.success("Dataset reset successfully!")
    st.rerun()
# =========================================================
# 7. COLUMN INFORMATION
# =========================================================

st.header(" Column Information")

column_info = pd.DataFrame({
    "Column": original_df.columns,
    "Data Type": original_df.dtypes.astype(str).values,
    "Non-Null Values": original_df.notnull().sum().values,
    "Missing Values": original_df.isnull().sum().values,
    "Unique Values": original_df.nunique().values
})

st.dataframe(column_info, use_container_width=True)


# =========================================================
# 8. DATA QUALITY ANALYSIS
# =========================================================

# =========================================================
# 8. ADVANCED DATA QUALITY CHECKS
# =========================================================

st.header(" Advanced Data Quality Checks")

st.write(
    "Automatically identify potential data quality problems "
    "in your uploaded dataset."
)

# Run analysis on original dataset
duplicate_columns = detect_duplicate_columns(original_df)
constant_columns = detect_constant_columns(original_df)
outlier_results = detect_outliers_all(original_df)
high_cardinality = detect_high_cardinality(original_df)
missing_analysis = analyze_missing_percentage(original_df)
datatype_issues = detect_possible_data_type_issues(original_df)

# Summary metrics
c1, c2, c3, c4 = st.columns(4)

c1.metric("Duplicate Columns", len(duplicate_columns))
c2.metric("Constant Columns", len(constant_columns))
c3.metric(
    "Columns with Outliers",
    int((outlier_results["Outliers"] > 0).sum())
    if not outlier_results.empty else 0
)
c4.metric("High Cardinality", len(high_cardinality))

st.divider()

# 1. Duplicate columns
st.subheader("1. Duplicate Column Detection")

if duplicate_columns.empty:
    st.success("No identical columns detected.")
else:
    st.warning("Identical columns were detected.")
    st.dataframe(
        duplicate_columns,
        use_container_width=True
    )

# 2. Constant columns
st.subheader("2. Constant Column Detection")

if constant_columns.empty:
    st.success("No constant columns detected.")
else:
    st.warning("Some columns contain only one unique value.")
    st.dataframe(
        constant_columns,
        use_container_width=True
    )

# 3. Outlier analysis
st.subheader(" Outlier Analysis - All Numerical Columns")

if outlier_results.empty:
    st.info("Not enough numerical data for outlier analysis.")
else:
    st.dataframe(
        outlier_results,
        use_container_width=True
    )

    fig = px.bar(
        outlier_results,
        x="Column",
        y="Outliers",
        title="Outliers Across Numerical Columns",
        text="Outliers"
    )

    st.plotly_chart(fig, use_container_width=True)

# 4. High cardinality
st.subheader("4. High Cardinality Detection")

if high_cardinality.empty:
    st.success("No high-cardinality categorical columns detected.")
else:
    st.warning("High-cardinality columns detected.")
    st.dataframe(
        high_cardinality,
        use_container_width=True
    )

# 5. Missing percentage
st.subheader("5. Missing Percentage Analysis")

st.dataframe(
    missing_analysis,
    use_container_width=True
)

# 6. Data type issues
st.subheader(" Possible Data Type Issues")

if datatype_issues.empty:
    st.success("No obvious numeric or date type issues detected.")
else:
    st.warning("Some columns may have incorrect data types.")
    st.dataframe(
        datatype_issues,
        use_container_width=True
    )

st.caption(
    "These are automated checks, not guaranteed corrections. "
    "Always review the recommendations before modifying data."
)
st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">🔍 Data Quality Analysis</h2>
    <p style="color: #64748B;">
        Evaluate missing values, duplicates and overall dataset health.
    </p>
</div>
""", unsafe_allow_html=True)


original_score = get_quality_score(original_df)
cleaned_score = get_quality_score(cleaned_df)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Original Data Quality Score",
        f"{original_score:.2f}/100"
    )
    st.progress(int(round(original_score)))

with col2:
    st.metric(
        "Cleaned Data Quality Score",
        f"{cleaned_score:.2f}/100",
        delta=f"{cleaned_score - original_score:.2f} points"
    )
    st.progress(int(round(cleaned_score)))

st.caption(
    "This project-defined score considers only missing-cell rate "
    "and exact duplicate-row rate. It does not measure data accuracy, "
    "consistency, validity or outlier severity."
)

quality_details = pd.DataFrame({
    "Metric": [
        "Missing Values",
        "Duplicate Rows"
    ],
    "Original Dataset": [
        int(original_df.isnull().sum().sum()),
        int(original_df.duplicated().sum())
    ],
    "Cleaned Dataset": [
        int(cleaned_df.isnull().sum().sum()),
        int(cleaned_df.duplicated().sum())
    ]
})

st.dataframe(quality_details, use_container_width=True)


# =========================================================
# 9. MISSING VALUE ANALYSIS
# =========================================================


st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">🧹 Missing Value Analysis</h2>
    <p style="color: #64748B;">
        Identify missing data, understand its distribution and choose suitable
        treatment methods for numerical and categorical columns.
    </p>
</div>
""", unsafe_allow_html=True)


missing_data = pd.DataFrame({
    "Column": original_df.columns,
    "Missing Values": original_df.isnull().sum().values,
    "Missing Percentage": (
        original_df.isnull().mean().values * 100
    ).round(2)
})

missing_data = missing_data[
    missing_data["Missing Values"] > 0
].sort_values("Missing Values", ascending=False)

if missing_data.empty:
    st.success("No missing values found in the original dataset.")

else:
    st.dataframe(missing_data, use_container_width=True)

    fig = px.bar(
        missing_data,
        x="Column",
        y="Missing Values",
        color="Missing Values",
        title="Missing Values by Column",
        text="Missing Values"
    )

    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# 10. COLUMN-WISE MISSING VALUE TREATMENT
# =========================================================

st.header(" Column-wise Missing Value Treatment")

st.write(
    "Choose a different missing-value treatment for each column. "
    "Columns without missing values will be skipped automatically."
)

st.info(
    "Numerical columns support Mean, Median and Mode. "
    "Categorical columns support Mode and Unknown."
)

column_settings = {}

for column in cleaned_df.columns:

    missing_count = int(cleaned_df[column].isnull().sum())

    if is_numeric_dtype(cleaned_df[column]):
        data_type = "Numerical"

        methods = [
            "Do Nothing",
            "Mean",
            "Median",
            "Mode",
            "Fill with 0",
            "Custom Value",
            "Drop Rows with Missing Values"
        ]

    else:
        data_type = "Categorical / Other"

        methods = [
            "Do Nothing",
            "Mode",
            "Fill with Unknown",
            "Custom Value",
            "Drop Rows with Missing Values"
        ]

    with st.expander(
        f"{column} | {data_type} | Missing: {missing_count}"
    ):

        method = st.selectbox(
            f"Choose treatment for {column}",
            methods,
            key=f"method_{file_signature}_{column}"
        )

        custom_value = None

        if method == "Custom Value":
            custom_value = st.text_input(
                f"Enter replacement value for {column}",
                key=f"custom_{file_signature}_{column}"
            )

        column_settings[column] = {
            "method": method,
            "custom_value": custom_value
        }


remove_duplicates = st.checkbox(
    "Also remove exact duplicate rows when applying cleaning",
    value=False
)


if st.button(
    "Apply Missing Value Cleaning",
    type="primary",
    use_container_width=True
):

    cleaned_df = st.session_state["cleaned_df"].copy()

    new_log = []

    for column, settings in column_settings.items():

        if column not in cleaned_df.columns:
            continue

        method = settings["method"]
        missing_before = int(cleaned_df[column].isnull().sum())

        if missing_before == 0:
            continue

        if method == "Do Nothing":
            continue

        rows_before = len(cleaned_df)
        values_filled = 0
        rows_removed = 0

        if method == "Drop Rows with Missing Values":

            cleaned_df = cleaned_df.dropna(subset=[column])
            rows_removed = rows_before - len(cleaned_df)

        else:

            if method == "Mean":
                replacement = cleaned_df[column].mean()

            elif method == "Median":
                replacement = cleaned_df[column].median()

            elif method == "Mode":

                modes = cleaned_df[column].mode(dropna=True)

                if modes.empty:
                    st.warning(
                        f"Skipped {column}: no mode could be calculated."
                    )
                    continue

                replacement = modes.iloc[0]

            elif method == "Fill with 0":
                replacement = 0

            elif method == "Fill with Unknown":
                # Convert categorical columns to object first
                # so that "Unknown" can be added safely.
                cleaned_df[column] = cleaned_df[column].astype("object")
                replacement = "Unknown"

            elif method == "Custom Value":

                custom_value = settings["custom_value"]

                if custom_value is None or custom_value.strip() == "":
                    st.warning(
                        f"Skipped {column}: enter a custom value first."
                    )
                    continue

                if is_numeric_dtype(cleaned_df[column]):

                    try:
                        replacement = float(custom_value)
                    except ValueError:
                        st.warning(
                            f"Skipped {column}: enter a valid number."
                        )
                        continue

                else:
                    cleaned_df[column] = cleaned_df[column].astype("object")
                    replacement = custom_value

            else:
                continue

            if pd.isna(replacement):
                st.warning(
                    f"Skipped {column}: replacement value could not be calculated."
                )
                continue

            values_filled = int(cleaned_df[column].isnull().sum())

            cleaned_df[column] = cleaned_df[column].fillna(replacement)

        new_log.append({
            "Date & Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            "Column": column,
            "Method": method,
            "Values Filled": values_filled,
            "Rows Removed": rows_removed
        })

    if remove_duplicates:

        before_duplicates = len(cleaned_df)

        cleaned_df = cleaned_df.drop_duplicates()

        duplicate_rows_removed = before_duplicates - len(cleaned_df)

        if duplicate_rows_removed > 0:
            new_log.append({
                "Date & Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                "Column": "Entire Dataset",
                "Method": "Remove Duplicates",
                "Values Filled": 0,
                "Rows Removed": duplicate_rows_removed
            })

    st.session_state["cleaned_df"] = cleaned_df
    st.session_state["cleaning_log"] = (
        st.session_state["cleaning_log"] + new_log
    )

    st.success("Cleaning process completed successfully!")

    if new_log:
        st.subheader("Cleaning Activity Log")
        st.dataframe(
            pd.DataFrame(new_log),
            use_container_width=True
        )
    else:
        st.info("No cleaning changes were made.")

    st.metric(
        "Remaining Missing Values",
        int(cleaned_df.isnull().sum().sum())
    )

    st.metric(
        "Remaining Duplicate Rows",
        int(cleaned_df.duplicated().sum())
    )

    st.subheader("Updated Cleaned Dataset")
    st.dataframe(cleaned_df, use_container_width=True)


# Refresh cleaned dataset after cleaning
cleaned_df = st.session_state["cleaned_df"]


# =========================================================
# 11. DUPLICATE ANALYSIS
# =========================================================


st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">♻️ Duplicate Data Analysis</h2>
    <p style="color: #64748B;">
        Identify repeated records and monitor duplicate removal
        to maintain a clean and reliable dataset.
    </p>
</div>
""", unsafe_allow_html=True)


duplicate_count = int(cleaned_df.duplicated().sum())

col1, col2 = st.columns(2)

col1.metric(
    "Duplicate Rows in Original",
    int(original_df.duplicated().sum())
)

col2.metric(
    "Duplicate Rows in Cleaned Data",
    duplicate_count
)

if duplicate_count > 0:

    st.warning("Duplicate records are present in the cleaned dataset.")

    with st.expander("View Duplicate Records"):
        st.dataframe(
            cleaned_df[cleaned_df.duplicated(keep=False)],
            use_container_width=True
        )

else:
    st.success("No duplicate rows in the cleaned dataset.")


# =========================================================
# 12. OUTLIER DETECTION USING IQR
# =========================================================


st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">📉 Outlier Detection & Analysis</h2>
    <p style="color: #64748B;">
        Detect unusual values in numerical columns using statistical
        techniques and understand their impact on your dataset.
    </p>
</div>
""", unsafe_allow_html=True)


numeric_columns = cleaned_df.select_dtypes(
    include=np.number
).columns.tolist()

if numeric_columns:

    outlier_column = st.selectbox(
        "Select a numerical column",
        numeric_columns,
        key="outlier_column"
    )

    values = cleaned_df[outlier_column].dropna()

    if len(values) > 0:

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        outliers = values[
            (values < lower_limit) |
            (values > upper_limit)
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric("Lower Limit", f"{lower_limit:.2f}")
        col2.metric("Upper Limit", f"{upper_limit:.2f}")
        col3.metric("Outliers Found", len(outliers))

        fig = px.box(
            cleaned_df,
            y=outlier_column,
            title=f"Outlier Analysis: {outlier_column}"
        )

        st.plotly_chart(fig, use_container_width=True)

        if len(outliers) > 0:
            st.write("Detected Outlier Values")
            st.dataframe(
                outliers.to_frame(name="Outlier Value"),
                use_container_width=True
            )
        else:
            st.success("No outliers detected.")

        st.caption(
            "Outliers are flagged for investigation, not automatically "
            "removed. An unusual value may be a valid observation."
        )

    else:
        st.info("This column has no valid numerical values.")

else:
    st.info("No numerical columns available for outlier detection.")


# =========================================================
# 13. STATISTICAL SUMMARY
# =========================================================


st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">📊 Statistical Summary</h2>
    <p style="color: #64748B;">
        Explore key statistical measures such as mean, median, standard
        deviation, minimum and maximum values.
    </p>
</div>
""", unsafe_allow_html=True)


st.dataframe(
    cleaned_df.describe(include="all").T,
    use_container_width=True
)


# =========================================================
# 14. DATA VISUALIZATION
# =========================================================


st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">📈 Exploratory Data Analysis</h2>
    <p style="color: #64748B;">
        Discover patterns, trends and relationships in your dataset
        through interactive charts and visual exploration.
    </p>
</div>
""", unsafe_allow_html=True)


numeric_columns = cleaned_df.select_dtypes(
    include=np.number
).columns.tolist()

categorical_columns = cleaned_df.select_dtypes(
    include=["object", "category", "string", "bool"]
).columns.tolist()


# Histogram
st.subheader("Numerical Column Distribution")

if numeric_columns:

    histogram_column = st.selectbox(
        "Choose a column for Histogram",
        numeric_columns,
        key="histogram_column"
    )

    fig = px.histogram(
        cleaned_df,
        x=histogram_column,
        nbins=30,
        title=f"Distribution of {histogram_column}",
        marginal="box"
    )

    st.plotly_chart(fig, use_container_width=True)

else:
    st.info("No numerical columns available.")


# Boxplot
st.subheader("Boxplot Analysis")

if numeric_columns:

    box_column = st.selectbox(
        "Choose a column for Boxplot",
        numeric_columns,
        key="box_column"
    )

    fig = px.box(
        cleaned_df,
        y=box_column,
        title=f"Boxplot of {box_column}"
    )

    st.plotly_chart(fig, use_container_width=True)


# Categorical analysis
st.subheader("Categorical Column Analysis")

if categorical_columns:

    category_column = st.selectbox(
        "Choose a categorical column",
        categorical_columns,
        key="category_column"
    )

    category_counts = (
        cleaned_df[category_column]
        .astype("string")
        .fillna("Missing")
        .value_counts()
        .reset_index()
    )

    category_counts.columns = ["Category", "Count"]

    st.dataframe(category_counts, use_container_width=True)

    fig = px.bar(
        category_counts.head(20),
        x="Category",
        y="Count",
        title=f"Category Distribution: {category_column}",
        text="Count"
    )

    st.plotly_chart(fig, use_container_width=True)

else:
    st.info("No categorical columns available.")


# =========================================================
# 15. CORRELATION ANALYSIS
# =========================================================


st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">🔗 Correlation Analysis</h2>
    <p style="color: #64748B;">
        Understand relationships between numerical variables using
        correlation coefficients and interactive heatmaps.
    </p>
</div>
""", unsafe_allow_html=True)


if len(numeric_columns) >= 2:

    correlation = cleaned_df[numeric_columns].corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Correlation Heatmap"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.write("Correlation Values")
    st.dataframe(correlation.round(2), use_container_width=True)

else:
    st.info(
        "At least two numerical columns are required "
        "for correlation analysis."
    )


# =========================================================
# AUTOMATIC BUSINESS INSIGHTS
# =========================================================


st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">💡 Automatic Business Insights</h2>
    <p style="color: #64748B;">
        Discover meaningful patterns, important observations and
        actionable insights generated automatically from your data.
    </p>
</div>
""", unsafe_allow_html=True)


st.write(
    "Automatically generated observations based on your dataset."
)

business_insights = generate_business_insights(
    original_df,
    cleaned_df
)

if business_insights:

    st.subheader("Key Findings")

    for index, insight in enumerate(business_insights, start=1):
        st.info(f"**Insight {index}:** {insight}")

    # Download insights
    insights_df = pd.DataFrame({
        "Insight": business_insights
    })

    insights_csv = insights_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Business Insights",
        data=insights_csv,
        file_name="business_insights.csv",
        mime="text/csv"
    )

else:
    st.info("No insights could be generated.")

# =========================================================
# 16. AUTOMATIC DATA QUALITY RECOMMENDATIONS
# =========================================================

st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">🛠️ Data Quality Recommendations</h2>
    <p style="color: #64748B;">
        Get automated suggestions to improve dataset quality,
        reliability and consistency.
    </p>
</div>
""", unsafe_allow_html=True)
st.write(
    "The application analyzes your dataset and suggests "
    "ways to improve data quality."
)

recommendations_df = generate_data_quality_recommendations(
    original_df,
    cleaned_df
)

if not recommendations_df.empty:

    st.dataframe(
        recommendations_df,
        use_container_width=True,
        hide_index=True
    )

    # Download recommendations
    recommendations_csv = recommendations_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Recommendations CSV",
        data=recommendations_csv,
        file_name="data_quality_recommendations.csv",
        mime="text/csv"
    )

else:
    st.success("No recommendations available.")

# =========================================================
# 16. DOWNLOAD CLEANED DATASET
# =========================================================

st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">📥 Download Cleaned Dataset</h2>
    <p style="color: #64748B;">
        Export your cleaned dataset in convenient formats
        for further analysis and reporting.
    </p>
</div>
""", unsafe_allow_html=True)

st.write("Download the latest cleaned dataset.")

csv_data = cleaned_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇️ Download Cleaned CSV",
    data=csv_data,
    file_name="cleaned_dataset.csv",
    mime="text/csv",
    use_container_width=True
)


# Excel download
excel_buffer = io.BytesIO()

with pd.ExcelWriter(
    excel_buffer,
    engine="openpyxl"
) as writer:

    cleaned_df.to_excel(
        writer,
        index=False,
        sheet_name="Cleaned Data"
    )

excel_data = excel_buffer.getvalue()

st.download_button(
    label="⬇️ Download Cleaned Excel",
    data=excel_data,
    file_name="cleaned_dataset.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    use_container_width=True
)


# =========================================================
# 17. DOWNLOAD CLEANING LOG
# =========================================================

st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">📋 Cleaning Activity Log</h2>
    <p style="color: #64748B;">
        Track all cleaning operations, including the methods applied,
        values filled and rows removed.
    </p>
</div>
""", unsafe_allow_html=True)

cleaning_log = st.session_state["cleaning_log"]

if cleaning_log:

    log_df = pd.DataFrame(cleaning_log)

    st.dataframe(log_df, use_container_width=True)

    log_csv = log_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Cleaning Log",
        data=log_csv,
        file_name="cleaning_log.csv",
        mime="text/csv"
    )

else:
    st.info("No cleaning activities have been recorded yet.")


# =========================================================
# 18. PDF REPORT
# =========================================================

st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">📄 Automated PDF Report</h2>
    <p style="color: #64748B;">
        Generate and download a detailed PDF report of your
        dataset analysis and cleaning activities.
    </p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Generate a report containing dataset information, "
    "data quality scores, missing-value details, "
    "cleaning activities and statistical summary."
)

try:

    pdf_data = create_pdf_report(
    original_df,
    cleaned_df,
    cleaning_log,
    recommendations_df
)

    st.download_button(
        label="⬇️ Download PDF Report",
        data=pdf_data,
        file_name="automated_eda_report.pdf",
        mime="application/pdf",
        use_container_width=True
    )

except Exception as error:

    st.error(f"Unable to generate PDF report: {error}")


# =========================================================
# 19. FINAL SUMMARY
# =========================================================

st.divider()

st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">🏁 Final Dataset Summary</h2>
    <p style="color: #64748B;">
        Review your final dataset statistics and overall data quality
        after completing the cleaning process.
    </p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Final Rows", f"{len(cleaned_df):,}")
col2.metric("Final Columns", f"{len(cleaned_df.columns):,}")
col3.metric(
    "Missing Values",
    int(cleaned_df.isnull().sum().sum())
)
col4.metric(
    "Quality Score",
    f"{get_quality_score(cleaned_df):.2f}/100"
)

st.success(
    "Your dataset analysis and cleaning session is complete!"
)

st.markdown("""
<hr style="margin-top: 40px;">

<div style="text-align: center; padding: 15px;">
    <h4 style="color: #172B4D;">
        📊 Automated Data Cleaning & EDA Tool
    </h4>
    <p style="color: #64748B; font-size: 13px;">
        Built with Python | Streamlit | Pandas | NumPy | Plotly
    </p>
    <p style="color: #94A3B8; font-size: 12px;">
        Data Cleaning • Exploratory Data Analysis • Automated Reporting
    </p>
</div>
""", unsafe_allow_html=True)



st.markdown("""
<div style="margin-top: 30px; margin-bottom: 15px;">
    <h2 style="color: #172B4D;">🛠️ Data Quality Recommendations</h2>
    <p style="color: #64748B;">
        Get automated suggestions to improve dataset quality,
        reliability and consistency.
    </p>
</div>
""", unsafe_allow_html=True)

st.caption(
    "Note: This application uses Pandas and processes uploaded datasets "
    "in memory. Large files may require additional memory."
)



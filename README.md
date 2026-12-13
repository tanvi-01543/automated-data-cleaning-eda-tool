# Automated Data Cleaning & EDA Tool

An interactive Python-based web application built using Streamlit that automates data cleaning, exploratory data analysis (EDA), data quality checks, visualization, and business insight generation.

## Project Overview

The Automated Data Cleaning & EDA Tool helps users analyze CSV datasets, identify data quality issues, clean datasets, explore patterns, and generate meaningful business insights.

The application simplifies the initial stages of data analysis by bringing multiple data analysis operations into one interactive platform.

## Key Features

### 1. Dataset Upload and Preview
- Upload CSV datasets.
- Preview uploaded data.
- Display dataset dimensions.
- Identify numerical and categorical columns.

### 2. Data Quality Analysis
- Detect missing values.
- Identify duplicate records.
- Perform advanced data quality checks.
- Generate data quality summaries.

### 3. Automated Data Cleaning
- Handle missing numerical values.
- Handle missing categorical values.
- Remove duplicate records.
- Track data cleaning operations.
- Maintain a cleaning history.

### 4. Exploratory Data Analysis (EDA)
- Generate statistical summaries.
- Analyze numerical columns.
- Explore categorical variables.
- Generate correlation heatmaps.
- Identify outliers.
- Create interactive visualizations.

### 5. Automatic Business Insights
- Generate meaningful observations.
- Identify important data patterns.
- Provide data-driven recommendations.

### 6. PDF Report Generation
- Generate downloadable PDF reports.
- Include statistical summaries.
- Include data analysis results.
- Present business insights.
- Maintain a structured report layout.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application development |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Plotly | Interactive visualizations |
| ReportLab | PDF report generation |

## Project Workflow

1. Upload CSV dataset.
2. Preview and understand the data.
3. Perform data quality checks.
4. Identify missing values and duplicates.
5. Clean the dataset.
6. Perform exploratory data analysis.
7. Generate interactive visualizations.
8. Generate automatic business insights.
9. Export the analysis report as PDF.

## Installation and Setup

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the project folder

```bash
cd YOUR_PROJECT_FOLDER
```

### Step 3: Install required libraries

```bash
pip install streamlit pandas numpy plotly reportlab
```

### Step 4: Run the application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## Project Structure

```text
Automated-Data-Cleaning-EDA/
│
├── app.py
├── README.md
├── requirements.txt
└── screenshots/
```

## Testing

The application has been tested with different dataset types:

- Numerical datasets.
- Categorical datasets.
- Mixed numerical and categorical datasets.
- Larger CSV datasets.

Testing covers data cleaning, EDA, visualizations, business insights, and PDF report generation.

## Future Enhancements

- Excel file upload support.
- More advanced outlier treatment methods.
- Additional statistical analysis.
- Machine learning-based recommendations.
- Improved application performance.
- More interactive dashboards.

## Author

Developed as a Python Data Analytics project.

## License

This project is available for educational and learning purposes.
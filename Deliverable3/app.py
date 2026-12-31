
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# -------------------------------------------------
# 1. Page configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Pakistan Job Salary Predictor",
    page_icon="💼",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "final_salary_prediction_model.pkl"
DATA_PATH = BASE_DIR / "data" / "paksalary-salarise.csv"


# -------------------------------------------------
# 2. Load model and dataset safely
# -------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


st.title("🇵🇰 Pakistan Job Market Analysis")
st.subheader("Monthly Salary Prediction System")
st.write(
    "Select a job role and city to estimate the monthly salary "
    "using a trained Machine Learning model."
)

try:
    if not MODEL_PATH.exists():
        st.error("Model file is missing. Please check the models folder.")
        st.stop()

    if not DATA_PATH.exists():
        st.error("Dataset file is missing. Please check the data folder.")
        st.stop()

    model = load_model()
    data = load_data()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# -------------------------------------------------
# 3. Validate dataset
# -------------------------------------------------
required_columns = {"job", "city", "median_monthly_pkr"}

if not required_columns.issubset(data.columns):
    st.error("Dataset is missing required columns.")
    st.stop()

data = data.dropna(subset=["job", "city", "median_monthly_pkr"])

if data.empty:
    st.error("No valid salary records are available.")
    st.stop()

jobs = sorted(data["job"].astype(str).unique().tolist())
cities = sorted(data["city"].astype(str).unique().tolist())


# -------------------------------------------------
# 4. Navigation
# -------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    ["Salary Prediction", "Market Insights", "About & Limitations"]
)


# -------------------------------------------------
# 5. Salary prediction
# -------------------------------------------------
with tab1:
    st.header("Predict Your Monthly Salary")

    with st.form("prediction_form"):
        selected_job = st.selectbox(
            "Select Job Role",
            options=jobs,
            index=None,
            placeholder="Choose a job role"
        )

        selected_city = st.selectbox(
            "Select City",
            options=cities,
            index=None,
            placeholder="Choose a city"
        )

        submitted = st.form_submit_button("Predict Salary")

    if submitted:
        if not selected_job or not selected_city:
            st.warning("Please select both a job role and a city.")

        else:
            try:
                input_data = pd.DataFrame({
                    "job": [selected_job],
                    "city": [selected_city]
                })

                prediction = float(model.predict(input_data)[0])

                if pd.isna(prediction) or prediction <= 0:
                    st.error("The model returned an invalid prediction.")
                else:
                    st.success("Salary prediction generated successfully!")

                    st.metric(
                        label="Estimated Monthly Salary",
                        value=f"PKR {prediction:,.0f}"
                    )

                    st.caption(
                        "This is an estimated value, not a guaranteed salary."
                    )

            except Exception as error:
                st.error(f"Prediction could not be generated: {error}")


# -------------------------------------------------
# 6. Market insights and charts
# -------------------------------------------------
with tab2:
    st.header("Pakistan Salary Market Insights")

    col1, col2, col3 = st.columns(3)

    col1.metric("Salary Records", len(data))
    col2.metric("Job Roles", data["job"].nunique())
    col3.metric("Locations", data["city"].nunique())

    st.subheader("Median Monthly Salary by Job Role")

    job_summary = (
        data.groupby("job", as_index=False)["median_monthly_pkr"]
        .median()
        .sort_values("median_monthly_pkr", ascending=False)
    )

    fig_jobs = px.bar(
        job_summary,
        x="median_monthly_pkr",
        y="job",
        orientation="h",
        labels={
            "median_monthly_pkr": "Monthly Salary (PKR)",
            "job": "Job Role"
        },
        title="Median Salary Comparison by Job"
    )

    fig_jobs.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_jobs, use_container_width=True)

    st.subheader("Median Monthly Salary by Location")

    city_data = data[data["city"].str.lower() != "pakistan"]

    if not city_data.empty:
        city_summary = (
            city_data.groupby("city", as_index=False)["median_monthly_pkr"]
            .median()
            .sort_values("median_monthly_pkr", ascending=False)
        )

        fig_cities = px.bar(
            city_summary,
            x="city",
            y="median_monthly_pkr",
            labels={
                "city": "City",
                "median_monthly_pkr": "Monthly Salary (PKR)"
            },
            title="Median Salary Comparison by City"
        )

        st.plotly_chart(fig_cities, use_container_width=True)
    else:
        st.info("City-wise salary data is not available.")

    st.caption(
        "Charts are based on the available salary records in the dataset."
    )


# -------------------------------------------------
# 7. About project and limitations
# -------------------------------------------------
with tab3:
    st.header("About This Project")

    st.write(
        "This application uses a Random Forest machine learning pipeline "
        "to estimate monthly salaries based on job role and location."
    )

    st.subheader("Data Source")
    st.write(
        "The salary dataset was obtained from PakSalary. "
        "It contains aggregated salary information for different "
        "job roles and locations."
    )

    st.subheader("Model Information")
    st.write(
        "- Algorithm: Random Forest Regressor\n"
        "- Input features: Job Role and City\n"
        "- Target: Median Monthly Salary in PKR"
    )

    st.subheader("Important Limitations")
    st.warning(
        """
        - The dataset contains only 34 salary records.
        - The model uses only job role and city.
        - Experience, education, skills and company size are not included.
        - The test R² score was negative, meaning the model did not
          outperform a simple mean-based prediction on the test set.
        - Salary estimates can vary between companies and individuals.
        - Predictions are for educational and research purposes only.
        """
    )

    st.info(
        "Do not use these estimates as guaranteed salary offers "
        "or for important financial decisions."
    )

st.divider()
st.caption("Pakistan Job Market Analysis & Salary Prediction | Data Science Project")

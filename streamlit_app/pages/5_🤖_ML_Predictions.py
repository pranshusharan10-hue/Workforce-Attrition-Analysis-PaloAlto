"""
🤖 ML Predictions
==================
Real-time attrition risk prediction using the trained ML model.
Input employee features and get a live attrition probability.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT_DIR)

st.set_page_config(page_title="ML Predictions", page_icon="🤖", layout="wide")

st.markdown("# 🤖 ML Attrition Risk Predictor")
st.markdown("*Input employee details to predict attrition probability using our trained model*")
st.divider()

# ============================================
# Load Model
# ============================================
MODEL_PATH = os.path.join(ROOT_DIR, "models", "best_model.pkl")
SCALER_PATH = os.path.join(ROOT_DIR, "models", "scaler.pkl")
FEATURE_COLS_PATH = os.path.join(ROOT_DIR, "models", "feature_columns.pkl")

model_loaded = False

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    model_loaded = True
    if os.path.exists(FEATURE_COLS_PATH):
        feature_columns = joblib.load(FEATURE_COLS_PATH)
    if os.path.exists(SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)
    else:
        scaler = None
    st.success("✅ ML Model loaded successfully!")
else:
    st.warning("⚠️ No trained model found. Please run the modeling notebook (04_modeling.ipynb) first.")
    st.info("The model will be saved at: `models/best_model.pkl`")
    st.stop()

# ============================================
# Input Form
# ============================================
st.markdown("### 📝 Enter Employee Details")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Personal Info**")
    age = st.slider("Age", 18, 60, 30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    education = st.selectbox("Education Level", 
                              options=[1, 2, 3, 4, 5],
                              format_func=lambda x: {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"}[x])
    education_field = st.selectbox("Education Field", 
                                    ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"])
    distance = st.slider("Distance from Home (km)", 1, 29, 10)

with col2:
    st.markdown("**Job Info**")
    department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
    job_role = st.selectbox("Job Role", [
        "Sales Executive", "Research Scientist", "Laboratory Technician",
        "Manufacturing Director", "Healthcare Representative", "Manager",
        "Sales Representative", "Research Director", "Human Resources"
    ])
    job_level = st.slider("Job Level", 1, 5, 2)
    monthly_income = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=500)
    stock_option = st.slider("Stock Option Level", 0, 3, 1)
    job_involvement = st.slider("Job Involvement (1-4)", 1, 4, 3)
    job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)

with col3:
    st.markdown("**Work Factors**")
    overtime = st.selectbox("Works Overtime?", ["No", "Yes"])
    business_travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
    years_at_company = st.slider("Years at Company", 0, 40, 5)
    total_working_years = st.slider("Total Working Years", 0, 40, 10)
    years_in_role = st.slider("Years in Current Role", 0, 18, 3)
    years_since_promo = st.slider("Years Since Last Promotion", 0, 15, 1)
    years_with_mgr = st.slider("Years with Current Manager", 0, 17, 3)
    num_companies = st.slider("Number of Companies Worked", 0, 9, 2)
    env_satisfaction = st.slider("Environment Satisfaction (1-4)", 1, 4, 3)
    relationship_satisfaction = st.slider("Relationship Satisfaction (1-4)", 1, 4, 3)
    work_life_balance = st.slider("Work-Life Balance (1-4)", 1, 4, 3)
    training_times = st.slider("Training Times Last Year", 0, 6, 2)
    percent_salary_hike = st.slider("Percent Salary Hike", 11, 25, 14)
    performance_rating = st.selectbox("Performance Rating", [3, 4])

st.divider()

# ============================================
# Prediction
# ============================================
if st.button("🔮 Predict Attrition Risk", type="primary", use_container_width=True):
    # Create input dataframe
    input_data = {
        "Age": age, "BusinessTravel": business_travel, "DailyRate": 800,
        "Department": department, "DistanceFromHome": distance, "Education": education,
        "EducationField": education_field, "EnvironmentSatisfaction": env_satisfaction,
        "Gender": gender, "HourlyRate": 65, "JobInvolvement": job_involvement,
        "JobLevel": job_level, "JobRole": job_role, "JobSatisfaction": job_satisfaction,
        "MaritalStatus": marital_status, "MonthlyIncome": monthly_income,
        "MonthlyRate": 14000, "NumCompaniesWorked": num_companies,
        "OverTime": overtime, "PercentSalaryHike": percent_salary_hike,
        "PerformanceRating": performance_rating, "RelationshipSatisfaction": relationship_satisfaction,
        "StockOptionLevel": stock_option, "TotalWorkingYears": total_working_years,
        "TrainingTimesLastYear": training_times, "WorkLifeBalance": work_life_balance,
        "YearsAtCompany": years_at_company, "YearsInCurrentRole": years_in_role,
        "YearsSinceLastPromotion": years_since_promo, "YearsWithCurrManager": years_with_mgr,
    }
    
    input_df = pd.DataFrame([input_data])
    
    # Encode to match model features
    # Binary encoding
    input_df["OverTime"] = (input_df["OverTime"] == "Yes").astype(int)
    input_df["Gender"] = (input_df["Gender"] == "Male").astype(int)
    
    # Engineer features
    input_df["IncomePerLevel"] = input_df["MonthlyIncome"] / input_df["JobLevel"]
    input_df["YearsPerCompany"] = input_df["TotalWorkingYears"] / (input_df["NumCompaniesWorked"] + 1)
    input_df["PromotionStagnation"] = (input_df["YearsSinceLastPromotion"] > 3).astype(int)
    sat_cols = ["EnvironmentSatisfaction", "JobSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance"]
    input_df["SatisfactionScore"] = input_df[sat_cols].mean(axis=1)
    input_df["RoleStagnation"] = input_df["YearsInCurrentRole"] / (input_df["YearsAtCompany"] + 1)
    
    travel_flag = (input_df["BusinessTravel"] == "Travel_Frequently").astype(int)
    low_sat = (input_df["SatisfactionScore"] < 2.5).astype(int)
    input_df["HighRiskFlag"] = (input_df["OverTime"] + travel_flag + low_sat >= 2).astype(int)
    
    # Initialize all training feature columns to 0 in input_df to prevent pd.get_dummies drop_first single-row issue
    if 'feature_columns' in dir():
        for col in feature_columns:
            if col not in input_df.columns:
                input_df[col] = 0
                
    # Explicitly set the appropriate one-hot columns to 1 based on user selection
    if business_travel == "Travel_Frequently":
        input_df["BusinessTravel_Travel_Frequently"] = 1
    elif business_travel == "Travel_Rarely":
        input_df["BusinessTravel_Travel_Rarely"] = 1
        
    if department == "Research & Development":
        input_df["Department_Research & Development"] = 1
    elif department == "Sales":
        input_df["Department_Sales"] = 1
        
    if education_field == "Life Sciences":
        input_df["EducationField_Life Sciences"] = 1
    elif education_field == "Marketing":
        input_df["EducationField_Marketing"] = 1
    elif education_field == "Medical":
        input_df["EducationField_Medical"] = 1
    elif education_field == "Other":
        input_df["EducationField_Other"] = 1
    elif education_field == "Technical Degree":
        input_df["EducationField_Technical Degree"] = 1
        
    if job_role == "Human Resources":
        input_df["JobRole_Human Resources"] = 1
    elif job_role == "Laboratory Technician":
        input_df["JobRole_Laboratory Technician"] = 1
    elif job_role == "Manager":
        input_df["JobRole_Manager"] = 1
    elif job_role == "Manufacturing Director":
        input_df["JobRole_Manufacturing Director"] = 1
    elif job_role == "Research Director":
        input_df["JobRole_Research Director"] = 1
    elif job_role == "Research Scientist":
        input_df["JobRole_Research Scientist"] = 1
    elif job_role == "Sales Executive":
        input_df["JobRole_Sales Executive"] = 1
    elif job_role == "Sales Representative":
        input_df["JobRole_Sales Representative"] = 1
        
    if marital_status == "Married":
        input_df["MaritalStatus_Married"] = 1
    elif marital_status == "Single":
        input_df["MaritalStatus_Single"] = 1
        
    # Reorder columns to match the exact training set schema
    if 'feature_columns' in dir():
        input_df = input_df[feature_columns]

    
    # Scale if scaler exists
    if scaler is not None:
        cols_to_scale = list(scaler.feature_names_in_)
        input_df[cols_to_scale] = scaler.transform(input_df[cols_to_scale])
    
    # Predict
    try:
        probability = model.predict_proba(input_df)[0][1]
        prediction = model.predict(input_df)[0]
        
        # Display results
        st.markdown("---")
        st.markdown("## 🎯 Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if probability < 0.3:
                st.success(f"### ✅ LOW RISK")
                st.markdown(f"**Attrition Probability: {probability:.1%}**")
            elif probability < 0.6:
                st.warning(f"### ⚠️ MEDIUM RISK")
                st.markdown(f"**Attrition Probability: {probability:.1%}**")
            else:
                st.error(f"### 🚨 HIGH RISK")
                st.markdown(f"**Attrition Probability: {probability:.1%}**")
        
        with col2:
            st.metric("Probability Score", f"{probability:.2%}")
        
        with col3:
            st.metric("Prediction", "Will Leave" if prediction == 1 else "Will Stay",
                      delta=f"{probability:.1%}" if prediction == 1 else f"-{(1-probability):.1%}",
                      delta_color="inverse" if prediction == 1 else "normal")
        
        # Risk gauge
        import plotly.graph_objects as go
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            title={"text": "Attrition Risk Score", "font": {"size": 20}},
            number={"suffix": "%", "font": {"size": 40}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#FF6D00"},
                "steps": [
                    {"range": [0, 30], "color": "#C8E6C9"},
                    {"range": [30, 60], "color": "#FFE0B2"},
                    {"range": [60, 100], "color": "#FFCDD2"},
                ],
                "threshold": {
                    "line": {"color": "#D32F2F", "width": 4},
                    "thickness": 0.75,
                    "value": probability * 100
                }
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
        
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        st.info("Make sure the model was trained with the same feature set.")

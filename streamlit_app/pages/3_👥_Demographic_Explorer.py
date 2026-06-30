"""
👥 Demographic Attrition Explorer
==================================
Age, gender, education, and marital status-based attrition analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT_DIR)
from src.utils import calculate_attrition_rate, PALO_ALTO_COLORS
from src.feature_engineering import create_age_bucket

st.set_page_config(page_title="Demographic Explorer", page_icon="👥", layout="wide")

@st.cache_data
def load_data():
    processed_path = os.path.join(ROOT_DIR, "data", "processed", "cleaned_data.csv")
    raw_path = os.path.join(ROOT_DIR, "data", "raw", "palo_alto_networks.csv")
    if os.path.exists(processed_path):
        return pd.read_csv(processed_path)
    return pd.read_csv(raw_path)

df = load_data()
df["AgeBucket"] = create_age_bucket(df["Age"])

st.markdown("# 👥 Demographic Attrition Explorer")
st.markdown("*Explore attrition patterns across age, gender, education, and marital status*")
st.divider()

# ============================================
# Sidebar Filters
# ============================================
st.sidebar.markdown("### 🔧 Demographic Filters")
age_range = st.sidebar.slider("Age Range", int(df["Age"].min()), int(df["Age"].max()), 
                               (int(df["Age"].min()), int(df["Age"].max())))
selected_gender = st.sidebar.multiselect("Gender", df["Gender"].unique().tolist(), 
                                          default=df["Gender"].unique().tolist())
selected_marital = st.sidebar.multiselect("Marital Status", df["MaritalStatus"].unique().tolist(),
                                           default=df["MaritalStatus"].unique().tolist())
selected_edu = st.sidebar.multiselect("Education Field", df["EducationField"].unique().tolist(),
                                       default=df["EducationField"].unique().tolist())

# Apply filters
mask = (
    (df["Age"] >= age_range[0]) & (df["Age"] <= age_range[1]) &
    (df["Gender"].isin(selected_gender)) &
    (df["MaritalStatus"].isin(selected_marital)) &
    (df["EducationField"].isin(selected_edu))
)
df_filtered = df[mask]

st.info(f"📌 Showing **{len(df_filtered):,}** employees based on filters")

# ============================================
# Age Group Analysis
# ============================================
st.markdown("### 🎂 Age Group Attrition")

col1, col2 = st.columns(2)

with col1:
    age_rates = calculate_attrition_rate(df_filtered, "AgeBucket")
    fig_age = px.bar(
        age_rates.reset_index(),
        x="AgeBucket", y="Attrition Rate (%)",
        color="Attrition Rate (%)",
        color_continuous_scale=["#2E7D32", "#FFA000", "#D32F2F"],
        text="Attrition Rate (%)",
    )
    fig_age.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_age.update_layout(title="Attrition Rate by Age Group", height=400, showlegend=False)
    st.plotly_chart(fig_age, use_container_width=True)

with col2:
    # Age distribution histogram with attrition
    fig_age_hist = px.histogram(
        df_filtered, x="Age", 
        color=df_filtered["Attrition"].map({0: "Retained", 1: "Left"}),
        nbins=15, barmode="overlay", opacity=0.7,
        color_discrete_map={"Retained": "#00C853", "Left": "#D32F2F"},
        labels={"color": "Status"},
    )
    fig_age_hist.update_layout(title="Age Distribution by Status", height=400)
    st.plotly_chart(fig_age_hist, use_container_width=True)

st.divider()

# ============================================
# Gender & Marital Status
# ============================================
st.markdown("### ⚥ Gender & Marital Status")

col1, col2 = st.columns(2)

with col1:
    gender_rates = calculate_attrition_rate(df_filtered, "Gender")
    fig_gender = px.bar(
        gender_rates.reset_index(),
        x="Gender", y="Attrition Rate (%)",
        color="Gender",
        color_discrete_sequence=["#1976D2", "#FF6D00"],
        text="Attrition Rate (%)",
    )
    fig_gender.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_gender.update_layout(title="Attrition Rate by Gender", height=400, showlegend=False)
    st.plotly_chart(fig_gender, use_container_width=True)

with col2:
    marital_rates = calculate_attrition_rate(df_filtered, "MaritalStatus")
    fig_marital = px.bar(
        marital_rates.reset_index(),
        x="MaritalStatus", y="Attrition Rate (%)",
        color="Attrition Rate (%)",
        color_continuous_scale=["#2E7D32", "#FFA000", "#D32F2F"],
        text="Attrition Rate (%)",
    )
    fig_marital.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_marital.update_layout(title="Attrition Rate by Marital Status", height=400, showlegend=False)
    st.plotly_chart(fig_marital, use_container_width=True)

st.divider()

# ============================================
# Education Analysis
# ============================================
st.markdown("### 🎓 Education Analysis")

col1, col2 = st.columns(2)

with col1:
    edu_map = {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"}
    df_filtered["EducationLabel"] = df_filtered["Education"].map(edu_map)
    edu_rates = calculate_attrition_rate(df_filtered, "EducationLabel")
    fig_edu = px.bar(
        edu_rates.reset_index(),
        x="EducationLabel", y="Attrition Rate (%)",
        color="Attrition Rate (%)",
        color_continuous_scale=["#2E7D32", "#FFA000", "#D32F2F"],
        text="Attrition Rate (%)",
    )
    fig_edu.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_edu.update_layout(title="Attrition Rate by Education Level", height=400, showlegend=False)
    st.plotly_chart(fig_edu, use_container_width=True)

with col2:
    field_rates = calculate_attrition_rate(df_filtered, "EducationField")
    fig_field = px.bar(
        field_rates.reset_index().sort_values("Attrition Rate (%)", ascending=True),
        y="EducationField", x="Attrition Rate (%)",
        orientation="h",
        color="Attrition Rate (%)",
        color_continuous_scale=["#2E7D32", "#FFA000", "#D32F2F"],
        text="Attrition Rate (%)",
    )
    fig_field.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_field.update_layout(title="Attrition Rate by Education Field", height=400, showlegend=False)
    st.plotly_chart(fig_field, use_container_width=True)

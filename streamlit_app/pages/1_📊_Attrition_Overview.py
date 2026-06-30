"""
📊 Attrition Overview Dashboard
================================
Overall attrition rate, retained vs exited distribution,
and key performance indicators.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT_DIR)
from src.utils import calculate_attrition_rate, PALO_ALTO_COLORS

st.set_page_config(page_title="Attrition Overview", page_icon="📊", layout="wide")

# Load data
@st.cache_data
def load_data():
    processed_path = os.path.join(ROOT_DIR, "data", "processed", "cleaned_data.csv")
    raw_path = os.path.join(ROOT_DIR, "data", "raw", "palo_alto_networks.csv")
    if os.path.exists(processed_path):
        return pd.read_csv(processed_path)
    return pd.read_csv(raw_path)

df = load_data()

# ============================================
# Header
# ============================================
st.markdown("# 📊 Attrition Overview Dashboard")
st.markdown("*Comprehensive view of workforce attrition at Palo Alto Networks*")
st.divider()

# ============================================
# KPI Cards
# ============================================
total = len(df)
left = int(df["Attrition"].sum())
retained = total - left
attrition_rate = left / total * 100
avg_age_left = df[df["Attrition"] == 1]["Age"].mean()
avg_income_left = df[df["Attrition"] == 1]["MonthlyIncome"].mean()
avg_tenure_left = df[df["Attrition"] == 1]["YearsAtCompany"].mean()

col1, col2, col3, col4, col5, col6 = st.columns(6)
with col1:
    st.metric("👥 Total Employees", f"{total:,}")
with col2:
    st.metric("✅ Retained", f"{retained:,}")
with col3:
    st.metric("🚪 Left", f"{left:,}")
with col4:
    st.metric("📊 Attrition Rate", f"{attrition_rate:.1f}%")
with col5:
    st.metric("🎂 Avg Age (Left)", f"{avg_age_left:.0f}")
with col6:
    st.metric("📅 Avg Tenure (Left)", f"{avg_tenure_left:.1f} yrs")

st.divider()

# ============================================
# Charts Row 1: Distribution
# ============================================
col1, col2 = st.columns(2)

with col1:
    # Donut Chart: Retained vs Left
    fig_donut = go.Figure(data=[go.Pie(
        labels=["Retained", "Left"],
        values=[retained, left],
        hole=0.55,
        marker_colors=["#00C853", "#D32F2F"],
        textinfo="label+percent",
        textfont_size=14,
    )])
    fig_donut.update_layout(
        title="Employee Retention Distribution",
        title_font_size=18,
        showlegend=True,
        height=400,
        annotations=[dict(text=f"{attrition_rate:.1f}%", x=0.5, y=0.5, 
                         font_size=28, font_color="#D32F2F", showarrow=False)]
    )
    st.plotly_chart(fig_donut, use_container_width=True)

with col2:
    # Bar Chart: Attrition by Department
    dept_rates = calculate_attrition_rate(df, "Department")
    fig_dept = px.bar(
        dept_rates.reset_index(),
        x="Department", y="Attrition Rate (%)",
        color="Attrition Rate (%)",
        color_continuous_scale=["#00C853", "#FFA000", "#D32F2F"],
        text="Attrition Rate (%)",
    )
    fig_dept.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_dept.update_layout(
        title="Attrition Rate by Department",
        title_font_size=18,
        height=400,
        showlegend=False,
    )
    st.plotly_chart(fig_dept, use_container_width=True)

# ============================================
# Charts Row 2: Age & Income Distributions
# ============================================
col1, col2 = st.columns(2)

with col1:
    # Age distribution by attrition
    fig_age = px.histogram(
        df, x="Age", color=df["Attrition"].map({0: "Retained", 1: "Left"}),
        nbins=20, barmode="overlay",
        color_discrete_map={"Retained": "#00C853", "Left": "#D32F2F"},
        opacity=0.7,
        labels={"color": "Status"},
    )
    fig_age.update_layout(
        title="Age Distribution by Attrition Status",
        title_font_size=18, height=400,
        xaxis_title="Age", yaxis_title="Count",
    )
    st.plotly_chart(fig_age, use_container_width=True)

with col2:
    # Monthly Income distribution by attrition
    fig_income = px.box(
        df, x=df["Attrition"].map({0: "Retained", 1: "Left"}),
        y="MonthlyIncome",
        color=df["Attrition"].map({0: "Retained", 1: "Left"}),
        color_discrete_map={"Retained": "#00C853", "Left": "#D32F2F"},
    )
    fig_income.update_layout(
        title="Monthly Income Distribution by Attrition",
        title_font_size=18, height=400,
        xaxis_title="Status", yaxis_title="Monthly Income ($)",
        showlegend=False,
    )
    st.plotly_chart(fig_income, use_container_width=True)

# ============================================
# Summary Stats Table
# ============================================
st.markdown("### 📋 Summary Statistics")
summary = df.groupby(df["Attrition"].map({0: "Retained", 1: "Left"})).agg({
    "Age": "mean",
    "MonthlyIncome": "mean",
    "YearsAtCompany": "mean",
    "TotalWorkingYears": "mean",
    "DistanceFromHome": "mean",
    "NumCompaniesWorked": "mean",
}).round(1)
summary.columns = ["Avg Age", "Avg Monthly Income", "Avg Tenure", 
                    "Avg Total Experience", "Avg Distance", "Avg Companies Worked"]
st.dataframe(summary, use_container_width=True)

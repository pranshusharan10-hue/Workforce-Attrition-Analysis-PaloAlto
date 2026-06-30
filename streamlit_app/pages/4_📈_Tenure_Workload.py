"""
📈 Tenure & Workload Analysis
==============================
Attrition by tenure buckets, overtime, business travel, and distance.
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
from src.utils import calculate_attrition_rate, calculate_workload_attrition_index, calculate_early_tenure_attrition
from src.feature_engineering import create_tenure_bucket, create_career_stage, create_distance_bucket

st.set_page_config(page_title="Tenure & Workload", page_icon="📈", layout="wide")

@st.cache_data
def load_data():
    processed_path = os.path.join(ROOT_DIR, "data", "processed", "cleaned_data.csv")
    raw_path = os.path.join(ROOT_DIR, "data", "raw", "palo_alto_networks.csv")
    if os.path.exists(processed_path):
        return pd.read_csv(processed_path)
    return pd.read_csv(raw_path)

df = load_data()
df["TenureBucket"] = create_tenure_bucket(df["YearsAtCompany"])
df["CareerStage"] = create_career_stage(df["TotalWorkingYears"])
df["DistanceBucket"] = create_distance_bucket(df["DistanceFromHome"])

st.markdown("# 📈 Tenure & Workload Analysis")
st.markdown("*Analyze how tenure, overtime, travel, and distance impact attrition*")
st.divider()

# ============================================
# Sidebar Filters
# ============================================
st.sidebar.markdown("### 🔧 Filters")
tenure_range = st.sidebar.slider("Tenure Range (Years)", 
                                  int(df["YearsAtCompany"].min()), 
                                  int(df["YearsAtCompany"].max()),
                                  (int(df["YearsAtCompany"].min()), int(df["YearsAtCompany"].max())))

overtime_filter = st.sidebar.toggle("Show Overtime Only", value=False)
travel_filter = st.sidebar.multiselect("Business Travel", 
                                        df["BusinessTravel"].unique().tolist(),
                                        default=df["BusinessTravel"].unique().tolist())

mask = (
    (df["YearsAtCompany"] >= tenure_range[0]) & (df["YearsAtCompany"] <= tenure_range[1]) &
    (df["BusinessTravel"].isin(travel_filter))
)
if overtime_filter:
    mask = mask & (df["OverTime"] == "Yes")

df_filtered = df[mask]

# ============================================
# KPI Row
# ============================================
workload_idx = calculate_workload_attrition_index(df)
early_tenure = calculate_early_tenure_attrition(df)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("🏋️ Workload Attrition Rate", 
              f"{workload_idx['Workload Attrition Rate (%)']:.1f}%")
with col2:
    st.metric("😌 Normal Attrition Rate", 
              f"{workload_idx['Normal Attrition Rate (%)']:.1f}%")
with col3:
    st.metric("🆕 Early Tenure (≤2 yrs)", 
              f"{early_tenure['Early Tenure Attrition Rate (%)']:.1f}%")
with col4:
    st.metric("👴 Experienced (>2 yrs)", 
              f"{early_tenure['Experienced Attrition Rate (%)']:.1f}%")

st.divider()

# ============================================
# Tenure Analysis
# ============================================
st.markdown("### 📅 Tenure-Based Attrition")

col1, col2 = st.columns(2)

with col1:
    tenure_rates = calculate_attrition_rate(df_filtered, "TenureBucket")
    fig_tenure = px.bar(
        tenure_rates.reset_index(),
        x="TenureBucket", y="Attrition Rate (%)",
        color="Attrition Rate (%)",
        color_continuous_scale=["#2E7D32", "#FFA000", "#D32F2F"],
        text="Attrition Rate (%)",
    )
    fig_tenure.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_tenure.update_layout(title="Attrition Rate by Tenure Bucket", height=400, showlegend=False)
    st.plotly_chart(fig_tenure, use_container_width=True)

with col2:
    career_rates = calculate_attrition_rate(df_filtered, "CareerStage")
    fig_career = px.bar(
        career_rates.reset_index(),
        x="CareerStage", y="Attrition Rate (%)",
        color="Attrition Rate (%)",
        color_continuous_scale=["#2E7D32", "#FFA000", "#D32F2F"],
        text="Attrition Rate (%)",
    )
    fig_career.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_career.update_layout(title="Attrition Rate by Career Stage", height=400, showlegend=False)
    st.plotly_chart(fig_career, use_container_width=True)

st.divider()

# ============================================
# Workload Impact
# ============================================
st.markdown("### 🏋️ Workload Impact on Attrition")

col1, col2 = st.columns(2)

with col1:
    # Overtime comparison
    ot_rates = calculate_attrition_rate(df, "OverTime")
    fig_ot = px.bar(
        ot_rates.reset_index(),
        x="OverTime", y="Attrition Rate (%)",
        color="OverTime",
        color_discrete_map={"Yes": "#D32F2F", "No": "#00C853"},
        text="Attrition Rate (%)",
    )
    fig_ot.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_ot.update_layout(title="⏰ Overtime vs Attrition", height=400, showlegend=False)
    st.plotly_chart(fig_ot, use_container_width=True)

with col2:
    # Business travel comparison
    travel_rates = calculate_attrition_rate(df, "BusinessTravel")
    fig_travel = px.bar(
        travel_rates.reset_index(),
        x="BusinessTravel", y="Attrition Rate (%)",
        color="Attrition Rate (%)",
        color_continuous_scale=["#2E7D32", "#FFA000", "#D32F2F"],
        text="Attrition Rate (%)",
    )
    fig_travel.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_travel.update_layout(title="✈️ Business Travel vs Attrition", height=400, showlegend=False)
    st.plotly_chart(fig_travel, use_container_width=True)

st.divider()

# ============================================
# Distance & Promotion Stagnation
# ============================================
st.markdown("### 📍 Distance & Promotion Impact")

col1, col2 = st.columns(2)

with col1:
    dist_rates = calculate_attrition_rate(df, "DistanceBucket")
    fig_dist = px.bar(
        dist_rates.reset_index(),
        x="DistanceBucket", y="Attrition Rate (%)",
        color="Attrition Rate (%)",
        color_continuous_scale=["#2E7D32", "#FFA000", "#D32F2F"],
        text="Attrition Rate (%)",
    )
    fig_dist.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_dist.update_layout(title="🏠 Distance from Home vs Attrition", height=400, showlegend=False)
    st.plotly_chart(fig_dist, use_container_width=True)

with col2:
    # Promotion stagnation
    promo_bins = pd.cut(df["YearsSinceLastPromotion"], bins=[0, 1, 3, 5, 20], 
                        labels=["0-1 yr", "2-3 yrs", "4-5 yrs", "6+ yrs"], include_lowest=True)
    df_temp = df.copy()
    df_temp["PromoBucket"] = promo_bins
    promo_rates = calculate_attrition_rate(df_temp, "PromoBucket")
    fig_promo = px.bar(
        promo_rates.reset_index(),
        x="PromoBucket", y="Attrition Rate (%)",
        color="Attrition Rate (%)",
        color_continuous_scale=["#2E7D32", "#FFA000", "#D32F2F"],
        text="Attrition Rate (%)",
    )
    fig_promo.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_promo.update_layout(title="📈 Years Since Last Promotion vs Attrition", height=400, showlegend=False)
    st.plotly_chart(fig_promo, use_container_width=True)

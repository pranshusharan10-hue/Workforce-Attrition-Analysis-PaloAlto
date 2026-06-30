"""
🏢 Department & Role Analysis
==============================
Attrition heatmaps, high-risk departments, and role-wise breakdowns.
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

st.set_page_config(page_title="Department & Role Analysis", page_icon="🏢", layout="wide")

@st.cache_data
def load_data():
    processed_path = os.path.join(ROOT_DIR, "data", "processed", "cleaned_data.csv")
    raw_path = os.path.join(ROOT_DIR, "data", "raw", "palo_alto_networks.csv")
    if os.path.exists(processed_path):
        return pd.read_csv(processed_path)
    return pd.read_csv(raw_path)

df = load_data()

st.markdown("# 🏢 Department & Role Analysis")
st.markdown("*Identify high-risk departments and job roles with concentrated attrition*")
st.divider()

# ============================================
# Sidebar Filters
# ============================================
st.sidebar.markdown("### 🔧 Filters")
selected_dept = st.sidebar.multiselect(
    "Select Departments",
    options=df["Department"].unique().tolist(),
    default=df["Department"].unique().tolist()
)

df_filtered = df[df["Department"].isin(selected_dept)]

# ============================================
# Department-Level Analysis
# ============================================
st.markdown("### 📊 Department-Level Attrition")

col1, col2 = st.columns(2)

with col1:
    dept_rates = calculate_attrition_rate(df_filtered, "Department")
    fig_dept = px.bar(
        dept_rates.reset_index(),
        x="Department", y="Attrition Rate (%)",
        color="Attrition Rate (%)",
        color_continuous_scale=["#2E7D32", "#FFA000", "#D32F2F"],
        text="Attrition Rate (%)",
    )
    fig_dept.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_dept.update_layout(title="Attrition Rate by Department", height=400, showlegend=False)
    st.plotly_chart(fig_dept, use_container_width=True)

with col2:
    # Stacked bar: Retained vs Left by Department
    dept_counts = df_filtered.groupby(["Department", df_filtered["Attrition"].map({0: "Retained", 1: "Left"})]).size().reset_index(name="Count")
    dept_counts.columns = ["Department", "Status", "Count"]
    fig_stack = px.bar(
        dept_counts, x="Department", y="Count", color="Status",
        color_discrete_map={"Retained": "#00C853", "Left": "#D32F2F"},
        barmode="stack",
    )
    fig_stack.update_layout(title="Employee Count by Department & Status", height=400)
    st.plotly_chart(fig_stack, use_container_width=True)

st.divider()

# ============================================
# Job Role Analysis
# ============================================
st.markdown("### 💼 Job Role Attrition Breakdown")

role_rates = calculate_attrition_rate(df_filtered, "JobRole")

fig_role = px.bar(
    role_rates.reset_index().sort_values("Attrition Rate (%)", ascending=True),
    y="JobRole", x="Attrition Rate (%)",
    orientation="h",
    color="Attrition Rate (%)",
    color_continuous_scale=["#2E7D32", "#FFA000", "#D32F2F"],
    text="Attrition Rate (%)",
)
fig_role.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
fig_role.update_layout(title="Attrition Rate by Job Role", height=500, showlegend=False)
st.plotly_chart(fig_role, use_container_width=True)

# ============================================
# Heatmap: Department × Job Role
# ============================================
st.markdown("### 🔥 Attrition Intensity Heatmap")

pivot = df_filtered.pivot_table(
    values="Attrition", index="JobRole", columns="Department",
    aggfunc="mean"
) * 100

fig_heat = px.imshow(
    pivot.round(1),
    text_auto=True,
    color_continuous_scale="YlOrRd",
    labels={"color": "Attrition Rate (%)"},
    aspect="auto",
)
fig_heat.update_layout(
    title="Attrition Rate (%) — Department × Job Role",
    height=500, width=900,
)
st.plotly_chart(fig_heat, use_container_width=True)

# ============================================
# Detailed Table
# ============================================
st.markdown("### 📋 Detailed Role Statistics")
role_detail = role_rates.reset_index()
role_detail = role_detail.rename(columns={"index": "Job Role"})
st.dataframe(role_detail, use_container_width=True, hide_index=True)

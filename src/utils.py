"""
Utility Module
==============
Helper functions for plotting, KPI calculations, and common operations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, Tuple
import os


# ============================================
# Plot Configuration
# ============================================

def set_plot_style():
    """Set consistent plot styling across the project."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "figure.figsize": (12, 6),
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 100,
    })
    
    # Color palette for attrition (0=Retained, 1=Left)
    #ATTRITION_PALETTE = {0: "#2ecc71", 1: "#e74c3c", "0": "#2ecc71", "1": "#e74c3c"}  # Green=Retained, Red=Left
    ATTRITION_PALETTE = {0: "#2ecc71", 1: "#e74c3c", "0": "#2ecc71", "1": "#e74c3c"}  # Green=Retained, Red=Left
    return ATTRITION_PALETTE


# Palo Alto Networks inspired color scheme
PALO_ALTO_COLORS = {
    "primary": "#00C853",       # Green
    "secondary": "#1A237E",     # Dark Blue
    "accent": "#FF6D00",        # Orange
    "danger": "#D32F2F",        # Red
    "success": "#2E7D32",       # Dark Green
    "warning": "#FFA000",       # Amber
    "info": "#1976D2",          # Blue
    "dark": "#212121",          # Near Black
    "light": "#F5F5F5",         # Light Gray
    "gradient": ["#00C853", "#1A237E", "#FF6D00", "#D32F2F", "#9C27B0"]
}


# ============================================
# KPI Calculations
# ============================================

def calculate_attrition_rate(df: pd.DataFrame, group_col: Optional[str] = None) -> pd.DataFrame:
    """
    Calculate attrition rate, optionally grouped by a column.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataset with 'Attrition' column.
    group_col : str, optional
        Column to group by.
        
    Returns
    -------
    pd.DataFrame
        Attrition rate per group (or overall).
    """
    # Coerce Attrition to integer to prevent errors if it was cast to string elsewhere
    df_local = df.copy()
    df_local["Attrition"] = df_local["Attrition"].astype(int)
    
    if group_col is None:
        total = len(df_local)
        left = df_local["Attrition"].sum()
        return pd.DataFrame({
            "Total": [total],
            "Left": [left],
            "Retained": [total - left],
            "Attrition Rate (%)": [round(left / total * 100, 2)]
        })
    
    grouped = df_local.groupby(group_col).agg(
        Total=("Attrition", "count"),
        Left=("Attrition", "sum")
    )
    grouped["Retained"] = grouped["Total"] - grouped["Left"]
    grouped["Attrition Rate (%)"] = round(grouped["Left"] / grouped["Total"] * 100, 2)
    grouped = grouped.sort_values("Attrition Rate (%)", ascending=False)
    
    return grouped


def calculate_workload_attrition_index(df: pd.DataFrame) -> dict:
    """
    Calculate the Workload Attrition Index.
    Attrition rate among employees with OverTime=Yes OR Travel_Frequently.
    """
    df_local = df.copy()
    df_local["Attrition"] = df_local["Attrition"].astype(int)
    
    if df_local["OverTime"].dtype == "object":
        workload_mask = (df_local["OverTime"] == "Yes") | (df_local["BusinessTravel"] == "Travel_Frequently")
    else:
        workload_mask = (df_local["OverTime"] == 1) | (df_local["BusinessTravel"] == "Travel_Frequently")
    
    workload_df = df_local[workload_mask]
    normal_df = df_local[~workload_mask]
    
    return {
        "Workload Group Size": len(workload_df),
        "Workload Attrition Rate (%)": round(workload_df["Attrition"].mean() * 100, 2),
        "Normal Group Size": len(normal_df),
        "Normal Attrition Rate (%)": round(normal_df["Attrition"].mean() * 100, 2),
    }


def calculate_early_tenure_attrition(df: pd.DataFrame, threshold: int = 2) -> dict:
    """
    Calculate attrition rate for early-tenure employees (YearsAtCompany <= threshold).
    """
    df_local = df.copy()
    df_local["Attrition"] = df_local["Attrition"].astype(int)
    
    early = df_local[df_local["YearsAtCompany"] <= threshold]
    rest = df_local[df_local["YearsAtCompany"] > threshold]
    
    return {
        f"Early Tenure (<={threshold} yrs) Size": len(early),
        f"Early Tenure Attrition Rate (%)": round(early["Attrition"].mean() * 100, 2),
        f"Experienced (>{threshold} yrs) Size": len(rest),
        f"Experienced Attrition Rate (%)": round(rest["Attrition"].mean() * 100, 2),
    }


# ============================================
# Plotting Helpers
# ============================================

def plot_attrition_by_category(df: pd.DataFrame, col: str, title: Optional[str] = None,
                                figsize: Tuple = (12, 6), save_path: Optional[str] = None,
                                palette: Optional[dict] = None):
    """
    Plot attrition rate by a categorical column.
    """
    if palette is None:
        palette = {0: "#2ecc71", 1: "#e74c3c", "0": "#2ecc71", "1": "#e74c3c"}
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Count plot
    sns.countplot(data=df, x=col, hue="Attrition", ax=axes[0], palette=palette)
    axes[0].set_title(f"Attrition Count by {col}")
    axes[0].set_xlabel(col)
    axes[0].set_ylabel("Count")
    axes[0].legend(title="Attrition", labels=["Retained", "Left"])
    axes[0].tick_params(axis="x", rotation=45)
    
    # Attrition rate plot
    rates = calculate_attrition_rate(df, col)
    rates["Attrition Rate (%)"].plot(kind="bar", ax=axes[1], color=PALO_ALTO_COLORS["accent"])
    axes[1].set_title(f"Attrition Rate (%) by {col}")
    axes[1].set_xlabel(col)
    axes[1].set_ylabel("Attrition Rate (%)")
    axes[1].tick_params(axis="x", rotation=45)
    
    # Add value labels on bars
    for bar in axes[1].patches:
        axes[1].annotate(
            f"{bar.get_height():.1f}%",
            (bar.get_x() + bar.get_width() / 2., bar.get_height()),
            ha="center", va="bottom", fontsize=9, fontweight="bold"
        )
    
    if title:
        fig.suptitle(title, fontsize=16, fontweight="bold", y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 Plot saved to: {save_path}")
    
    plt.show()


def plot_attrition_heatmap(df: pd.DataFrame, row_col: str, col_col: str,
                            title: str = "Attrition Heatmap",
                            figsize: Tuple = (14, 8), save_path: Optional[str] = None):
    """
    Create a heatmap of attrition rates by two categorical variables.
    """
    df_local = df.copy()
    df_local["Attrition"] = df_local["Attrition"].astype(int)
    pivot = df_local.pivot_table(
        values="Attrition", index=row_col, columns=col_col,
        aggfunc="mean"
    ) * 100
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        pivot, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5,
        ax=ax, cbar_kws={"label": "Attrition Rate (%)"}
    )
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel(col_col)
    ax.set_ylabel(row_col)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 Heatmap saved to: {save_path}")
    
    plt.show()


def save_figure(fig, path: str, dpi: int = 150):
    """Save a matplotlib figure to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"💾 Figure saved to: {path}")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import os


def save_matplotlib_plots(df):
    os.makedirs("outputs/plots", exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    age_target = df.groupby("age")["target"].mean()
    ax.plot(age_target.index, age_target.values, color="#c0392b", linewidth=2, marker="o", markersize=3)
    ax.set_title("Heart Disease Rate by Age", fontsize=14, fontweight="bold")
    ax.set_xlabel("Age")
    ax.set_ylabel("Proportion with Heart Disease")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/plots/plot_1_age_disease_rate.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df[df["target"] == 0]["age"], bins=20, alpha=0.7, label="No Disease", color="#2980b9")
    ax.hist(df[df["target"] == 1]["age"], bins=20, alpha=0.7, label="Disease", color="#c0392b")
    ax.set_title("Age Distribution by Heart Disease Status", fontsize=14, fontweight="bold")
    ax.set_xlabel("Age")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/plots/plot_2_age_histogram.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    target_counts = df["target"].value_counts()
    bars = ax.bar(["No Disease", "Disease"], target_counts.values, color=["#2980b9", "#c0392b"], width=0.5)
    for bar, val in zip(bars, target_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, str(val), ha="center", fontsize=12)
    ax.set_title("Heart Disease Class Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Diagnosis")
    ax.set_ylabel("Number of Patients")
    plt.tight_layout()
    plt.savefig("outputs/plots/plot_3_class_distribution.png", dpi=150)
    plt.close()

    print("Matplotlib plots saved.")


def save_plotly_plots(df):
    os.makedirs("outputs/plots", exist_ok=True)

    fig1 = px.scatter(
        df,
        x="age",
        y="chol",
        color=df["target"].map({0: "No Disease", 1: "Disease"}),
        color_discrete_map={"No Disease": "#2980b9", "Disease": "#c0392b"},
        title="Age vs Cholesterol by Heart Disease Status",
        labels={"age": "Age", "chol": "Cholesterol (mg/dl)", "color": "Diagnosis"},
        opacity=0.75,
        size_max=8
    )
    fig1.update_layout(legend_title_text="Diagnosis")
    fig1.write_html("outputs/plots/plot_4_age_chol_scatter.html")

    avg_hr = df.groupby(df["target"].map({0: "No Disease", 1: "Disease"}))["max_heart_rate"].mean().reset_index()
    avg_hr.columns = ["Diagnosis", "Avg Max Heart Rate"]
    fig2 = px.bar(
        avg_hr,
        x="Diagnosis",
        y="Avg Max Heart Rate",
        color="Diagnosis",
        color_discrete_map={"No Disease": "#2980b9", "Disease": "#c0392b"},
        title="Average Maximum Heart Rate by Diagnosis",
        text_auto=".1f"
    )
    fig2.update_layout(showlegend=False)
    fig2.write_html("outputs/plots/plot_5_avg_heartrate_bar.html")

    print("Plotly plots saved.")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from data_exploration import load_dataset
    from preprocessing import preprocess
    df_raw = load_dataset()
    _, _, _, _, df_clean = preprocess(df_raw)
    save_matplotlib_plots(df_clean)
    save_plotly_plots(df_clean)

import pandas as pd
import numpy as np


def load_dataset(path="data/heart_disease.csv"):
    df = pd.read_csv(path)
    return df


def explore(df):
    print("=" * 60)
    print("HEART DISEASE DATASET — EXPLORATION REPORT")
    print("=" * 60)

    print("\n--- First 5 Rows ---")
    print(df.head())

    print("\n--- Dataset Info ---")
    print(df.info())

    print("\n--- Summary Statistics ---")
    print(df.describe())

    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    print("\n--- Target Distribution ---")
    print(df["target"].value_counts())

    print("\n--- Shape ---")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    print("\n--- Age Stats ---")
    print(df["age"].agg(["mean", "min", "max"]))

    sorted_by_chol = df.sort_values("chol", ascending=False)
    print("\n--- Top 5 by Cholesterol ---")
    print(sorted_by_chol[["age", "chol", "target"]].head())

    age_group_target = df.groupby("target")["age"].mean()
    print("\n--- Mean Age by Target ---")
    print(age_group_target)

    df_filtered = df[df["age"] > 50]
    print(f"\n--- Patients Over 50: {len(df_filtered)} ---")

    df["age_group"] = pd.cut(df["age"], bins=[20, 40, 55, 80], labels=["Young", "Middle", "Senior"])
    print("\n--- Age Group Counts ---")
    print(df["age_group"].value_counts())

    df = df.drop(columns=["age_group"])

    print("\n--- NumPy Tasks ---")
    age_array = df["age"].to_numpy()
    print(f"Mean Age (np.mean): {np.mean(age_array):.2f}")
    print(f"Std Age (np.std):   {np.std(age_array):.2f}")

    chol_array = df["chol"].to_numpy()
    normalized_chol = (chol_array - np.min(chol_array)) / (np.max(chol_array) - np.min(chol_array))
    print(f"Cholesterol normalized range: [{normalized_chol.min():.2f}, {normalized_chol.max():.2f}]")

    target_array = df["target"].to_numpy()
    disease_rate = np.sum(target_array) / len(target_array)
    print(f"Disease Rate (np.sum): {disease_rate:.4f}")

    age_percentiles = np.percentile(age_array, [25, 50, 75])
    print(f"Age Percentiles [25, 50, 75]: {age_percentiles}")

    return df


if __name__ == "__main__":
    df = load_dataset()
    explore(df)

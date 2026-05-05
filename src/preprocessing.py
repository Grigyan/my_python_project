import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def preprocess(df):
    df = df.copy()

    df["ca"] = df["ca"].fillna(df["ca"].median())
    df["thal"] = df["thal"].fillna(df["thal"].mode()[0])

    df = df.rename(columns={
        "trestbps": "resting_bp",
        "thalach": "max_heart_rate",
        "exang": "exercise_angina",
        "oldpeak": "st_depression"
    })

    df["high_chol"] = (df["chol"] > 240).astype(int)

    df["thal"] = df["thal"].astype(int)
    df["ca"] = df["ca"].astype(int)

    if "age_group" in df.columns:
        df = df.drop(columns=["age_group"])

    print(f"\n--- Final Shape after Preprocessing: {df.shape} ---")
    print(f"Missing values remaining: {df.isnull().sum().sum()}")

    feature_cols = [c for c in df.columns if c != "target"]
    X = df[feature_cols]
    y = df["target"]

    print(f"\nFeatures: {list(X.columns)}")
    print(f"Target: target (0 = No Disease, 1 = Disease)")

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    return X_train, X_test, y_train, y_test, df


if __name__ == "__main__":
    from data_exploration import load_dataset
    df = load_dataset()
    X_train, X_test, y_train, y_test, df_clean = preprocess(df)

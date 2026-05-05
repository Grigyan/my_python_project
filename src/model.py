import numpy as np
from sklearn.ensemble import RandomForestClassifier


def train_model(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print(f"Model trained: {model.__class__.__name__}")
    return model


def predict(model, X_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return predictions, probabilities


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from data_exploration import load_dataset
    from preprocessing import preprocess
    df = load_dataset()
    X_train, X_test, y_train, y_test, _ = preprocess(df)
    model = train_model(X_train, y_train)
    preds, probs = predict(model, X_test)
    print(f"Sample predictions: {preds[:10]}")

import numpy as np
import pandas as pd
import os
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    recall_score,
    precision_score,
    classification_report
)


def evaluate(model, X_test, y_test, predictions):
    accuracy = accuracy_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions, target_names=["No Disease", "Disease"])

    print("\n" + "=" * 60)
    print("MODEL EVALUATION RESULTS")
    print("=" * 60)
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"Precision : {precision:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(report)

    return {
        "accuracy": accuracy,
        "recall": recall,
        "precision": precision,
        "confusion_matrix": cm,
        "report": report
    }


def save_results(metrics, X_test, y_test, predictions, probabilities):
    os.makedirs("outputs/results", exist_ok=True)

    with open("outputs/results/metrics.txt", "w") as f:
        f.write("HEART DISEASE CLASSIFICATION — MODEL EVALUATION\n")
        f.write("=" * 50 + "\n\n")
        f.write("Task        : Binary Classification\n")
        f.write("Model       : Random Forest Classifier\n\n")
        f.write(f"Accuracy    : {metrics['accuracy']:.4f}\n")
        f.write(f"Recall      : {metrics['recall']:.4f}\n")
        f.write(f"Precision   : {metrics['precision']:.4f}\n\n")
        f.write("Confusion Matrix:\n")
        f.write(str(metrics['confusion_matrix']) + "\n\n")
        f.write("Classification Report:\n")
        f.write(metrics['report'] + "\n\n")
        f.write("Interpretation:\n")
        f.write("- Accuracy reflects the fraction of correct predictions overall.\n")
        f.write("- Recall measures how well the model detects actual disease cases.\n")
        f.write("- Precision measures how reliable a positive prediction is.\n")
        f.write("- The confusion matrix shows TP, FP, TN, FN counts.\n")

    results_df = pd.DataFrame({
        "actual": y_test.values,
        "predicted": predictions,
        "predicted_probability": probabilities
    })
    results_df.to_csv("outputs/results/predictions.csv", index=False)

    print("\nResults saved to outputs/results/")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from data_exploration import load_dataset
    from preprocessing import preprocess
    from model import train_model, predict
    df = load_dataset()
    X_train, X_test, y_train, y_test, _ = preprocess(df)
    model = train_model(X_train, y_train)
    preds, probs = predict(model, X_test)
    metrics = evaluate(model, X_test, y_test, preds)
    save_results(metrics, X_test, y_test, preds, probs)

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from data_exploration import load_dataset, explore
from preprocessing import preprocess
from visualization import save_matplotlib_plots, save_plotly_plots
from model import train_model, predict
from evaluation import evaluate, save_results


def main():
    print("\n>>> [1/5] Loading and Exploring Dataset")
    df_raw = load_dataset(path="data/heart_disease.csv")
    explore(df_raw)

    print("\n>>> [2/5] Preprocessing")
    X_train, X_test, y_train, y_test, df_clean = preprocess(df_raw)

    print("\n>>> [3/5] Generating Visualizations")
    save_matplotlib_plots(df_clean)
    save_plotly_plots(df_clean)

    print("\n>>> [4/5] Training Model")
    model = train_model(X_train, y_train)
    predictions, probabilities = predict(model, X_test)

    print("\n>>> [5/5] Evaluating and Saving Results")
    metrics = evaluate(model, X_test, y_test, predictions)
    save_results(metrics, X_test, y_test, predictions, probabilities)

    print("\n" + "=" * 60)
    print("Pipeline complete. All outputs saved.")
    print("=" * 60)


if __name__ == "__main__":
    main()

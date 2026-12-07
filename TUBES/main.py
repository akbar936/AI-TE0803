from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from decision_tree import run as run_decision_tree
from random_forest import run as run_random_forest
from svr import run as run_svr
from arima import run as run_arima
from lstm import run as run_lstm
from evaluation import calculate_metrics, RESULTS_DIR


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    models = [
        ("Decision Tree", run_decision_tree),
        ("Random Forest", run_random_forest),
        ("SVR", run_svr),
        ("ARIMA", run_arima),
        ("LSTM", run_lstm),
    ]

    summary = []
    actual_reference = None
    predictions_for_plot = {}

    for name, run_model in models:
        print(f"\n{'=' * 55}")
        print(f"Menjalankan {name}")
        print("=" * 55)

        y_true, y_pred = run_model()

        if actual_reference is None:
            actual_reference = y_true

        metrics = calculate_metrics(y_true, y_pred)
        summary.append({"Algorithm": name, **metrics})
        predictions_for_plot[name] = y_pred

    results = pd.DataFrame(summary).sort_values("RMSE")
    output_csv = RESULTS_DIR / "comparison_metrics.csv"
    results.to_csv(output_csv, index=False)

    print("\nPERBANDINGAN MODEL")
    print(results.to_string(index=False))
    print(f"\nRingkasan disimpan: {output_csv}")

    # Grafik perbandingan aktual dan prediksi
    plt.figure(figsize=(14, 6))
    plt.plot(
        actual_reference.index,
        actual_reference.values,
        label="Aktual",
        linewidth=2
    )

    for name, prediction in predictions_for_plot.items():
        plt.plot(
            actual_reference.index,
            prediction,
            label=name,
            alpha=0.8
        )

    plt.title("Perbandingan Prediksi Konsumsi Energi Harian")
    plt.xlabel("Tanggal")
    plt.ylabel("Energi (kWh/hari)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    graph_path = RESULTS_DIR / "comparison_plot.png"
    plt.savefig(graph_path, dpi=150)
    plt.show()
    print(f"Grafik disimpan: {graph_path}")


if __name__ == "__main__":
    main()

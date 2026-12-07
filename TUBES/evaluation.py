from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()

    if len(y_true) != len(y_pred):
        raise ValueError("Panjang data aktual dan prediksi harus sama.")

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # MAPE tidak terdefinisi jika nilai aktual nol.
    nonzero = y_true != 0
    if nonzero.any():
        mape = np.mean(
            np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])
        ) * 100
    else:
        mape = np.nan

    return {"MAE": mae, "RMSE": rmse, "MAPE_percent": mape}


def save_prediction(name, y_true, y_pred):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame({
        "date": y_true.index,
        "actual_kwh": np.asarray(y_true),
        "predicted_kwh": np.asarray(y_pred)
    })
    output = RESULTS_DIR / f"{name.lower().replace(' ', '_')}_predictions.csv"
    result.to_csv(output, index=False)
    metrics = calculate_metrics(y_true, y_pred)
    print(f"\n{name}")
    print(f"MAE  : {metrics['MAE']:.4f}")
    print(f"RMSE : {metrics['RMSE']:.4f}")
    print(f"MAPE : {metrics['MAPE_percent']:.2f}%")
    print(f"Hasil prediksi disimpan: {output}")
    return metrics

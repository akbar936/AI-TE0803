import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from dataset import load_dataset
from evaluation import save_prediction


def run():
    data = load_dataset()
    history = data["y_train_full"].astype(float).copy()

    # Rolling one-step-ahead forecast:
    # prediksi satu hari, masukkan nilai aktual hari tersebut
    # ke histori, lalu prediksi hari berikutnya.
    model_fit = ARIMA(history, order=(2, 1, 2)).fit()
    predictions = []

    for actual_value in data["y_test"].astype(float):
        forecast = model_fit.forecast(steps=1)
        predictions.append(float(forecast.iloc[0] if hasattr(
            forecast, "iloc"
        ) else forecast[0]))

        # Update histori dengan nilai aktual, tanpa melatih ulang
        # seluruh parameter ARIMA dari awal.
        model_fit = model_fit.append(
            [actual_value], refit=False
        )

    prediction = np.asarray(predictions)
    save_prediction("ARIMA", data["y_test"], prediction)
    return data["y_test"], prediction


if __name__ == "__main__":
    run()

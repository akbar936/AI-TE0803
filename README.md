# AI-TE1003
import numpy as np
import pandas as pd

from statsmodels.tsa.arima.model import ARIMA

from dataset import load_dataset
from evaluation import save_prediction


def run():

    data = load_dataset()

    # Mengubah data menjadi index numerik berurutan
    y_train = pd.Series(
        data["y_train_full"].to_numpy(),
        index=pd.RangeIndex(
            len(data["y_train_full"])
        )
    )

    # Training ARIMA
    model = ARIMA(
        y_train,
        order=(2, 1, 2)
    )

    model_fit = model.fit()

    predictions = []

    # Rolling one-step-ahead prediction
    for actual_value in data["y_test"].to_numpy():

        # Prediksi satu hari berikutnya
        forecast = model_fit.forecast(steps=1)

        predictions.append(float(forecast.iloc[0]))

        # Memasukkan nilai aktual ke histori
        model_fit = model_fit.append(
            [float(actual_value)],
            refit=False
        )

    prediction = np.array(predictions)

    # Evaluasi
    save_prediction(
        "ARIMA",
        data["y_test"],
        prediction
    )

    return data["y_test"], prediction


if __name__ == "__main__":
    run()

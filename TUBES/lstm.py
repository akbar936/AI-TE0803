import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from dataset import load_dataset
from evaluation import save_prediction


def make_sequences(values, sequence_length):
    X, y, target_positions = [], [], []
    for i in range(sequence_length, len(values)):
        X.append(values[i-sequence_length:i])
        y.append(values[i])
        target_positions.append(i)
    return (
        np.asarray(X),
        np.asarray(y),
        np.asarray(target_positions)
    )


def run():
    data = load_dataset()
    sequence_length = 14

    y_train = data["y_train_full"].to_numpy(dtype=float)
    y_test = data["y_test"].to_numpy(dtype=float)

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(y_train.reshape(-1, 1))

    # Data test ditambahkan agar model dapat membuat prediksi
    # satu langkah ke depan menggunakan 14 nilai aktual terakhir.
    all_values = np.concatenate([y_train, y_test])
    all_scaled = scaler.transform(all_values.reshape(-1, 1)).ravel()

    X_seq, y_seq, positions = make_sequences(
        all_scaled, sequence_length
    )

    train_length = len(y_train)
    train_mask = positions < train_length
    test_mask = positions >= train_length

    X_train = X_seq[train_mask].reshape(-1, sequence_length, 1)
    y_train_seq = y_seq[train_mask]
    X_test = X_seq[test_mask].reshape(-1, sequence_length, 1)

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Data sequence LSTM tidak cukup.")

    model = Sequential([
        Input(shape=(sequence_length, 1)),
        LSTM(50),
        Dropout(0.2),
        Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse")

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train_seq,
        epochs=40,
        batch_size=32,
        validation_split=0.15,
        shuffle=False,
        callbacks=[early_stop],
        verbose=1
    )

    prediction_scaled = model.predict(X_test, verbose=0)
    prediction = scaler.inverse_transform(
        prediction_scaled
    ).ravel()

    save_prediction("LSTM", data["y_test"], prediction)
    return data["y_test"], prediction


if __name__ == "__main__":
    run()

from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from dataset import load_dataset
from evaluation import save_prediction


def run():
    data = load_dataset()

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    X_train = scaler_x.fit_transform(data["X_train_full"])
    X_test = scaler_x.transform(data["X_test"])

    y_train = scaler_y.fit_transform(
        data["y_train_full"].to_numpy().reshape(-1, 1)
    ).ravel()

    model = SVR(kernel="rbf", C=10, epsilon=0.1)
    model.fit(X_train, y_train)

    prediction_scaled = model.predict(X_test)
    prediction = scaler_y.inverse_transform(
        prediction_scaled.reshape(-1, 1)
    ).ravel()

    save_prediction("SVR", data["y_test"], prediction)
    return data["y_test"], prediction


if __name__ == "__main__":
    run()

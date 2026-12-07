from sklearn.ensemble import RandomForestRegressor
from dataset import load_dataset
from evaluation import save_prediction


def run():
    data = load_dataset()
    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    model.fit(data["X_train_full"], data["y_train_full"])
    prediction = model.predict(data["X_test"])
    save_prediction("Random Forest", data["y_test"], prediction)
    return data["y_test"], prediction


if __name__ == "__main__":
    run()

from sklearn.tree import DecisionTreeRegressor
from dataset import load_dataset
from evaluation import save_prediction


def run():
    data = load_dataset()
    model = DecisionTreeRegressor(
        max_depth=10,
        min_samples_leaf=5,
        random_state=42
    )
    model.fit(data["X_train_full"], data["y_train_full"])
    prediction = model.predict(data["X_test"])
    save_prediction("Decision Tree", data["y_test"], prediction)
    return data["y_test"], prediction


if __name__ == "__main__":
    run()

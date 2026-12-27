from sklearn.datasets import load_diabetes, load_iris
from sklearn.model_selection import train_test_split

from graforvfl import DeepRvflClassifier, DeepRvflRegressor


if __name__ == "__main__":
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    regressor = DeepRvflRegressor(size_hidden=24, n_layers=3, act_name="tanh", reg_alpha=0.1, seed=42)
    regressor.fit(X_train, y_train)
    print("Regression", regressor.scores(X_test, y_test, ("MAE", "RMSE")))

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    classifier = DeepRvflClassifier(size_hidden=16, n_layers=3, act_name="tanh", reg_alpha=0.1, seed=42)
    classifier.fit(X_train, y_train)
    print("Classification", classifier.scores(X_test, y_test, ("AS", "F1S")))

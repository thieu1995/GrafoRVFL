import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV

from graforvfl import DeepRvflClassifier, DeepRvflRegressor, GfoRvflCV, IntegerVar, RvflClassifier, RvflRegressor


@pytest.mark.parametrize("deep, shallow", [(DeepRvflRegressor, RvflRegressor), (DeepRvflClassifier, RvflClassifier)])
def test_one_layer_deep_model_matches_standard_rvfl(deep, shallow):
    X, y = load_iris(return_X_y=True)
    params = {"size_hidden": 7, "act_name": "tanh", "reg_alpha": 0.1, "seed": 42}
    expected = shallow(**params).fit(X, y).predict(X)
    model = deep(n_layers=1, **params).fit(X, y)
    np.testing.assert_allclose(model.predict(X), expected)


def test_deep_readout_uses_input_and_all_hidden_layers():
    X = np.random.default_rng(42).normal(size=(30, 3))
    y = np.column_stack((X[:, 0] ** 2, X[:, 1]))
    model = DeepRvflRegressor(size_hidden=2, n_layers=2, act_name="tanh", reg_alpha=0.2, seed=7)
    model.fit(X, y)
    weights = model.get_weights()
    hidden1 = np.tanh(X @ weights["Wh"].T + weights["bh"])
    hidden2 = np.tanh(hidden1 @ weights["Wh_2"].T + weights["bh_2"])
    design = np.column_stack((X, hidden1, hidden2))
    coefficients = np.linalg.solve(design.T @ design + 0.2 * np.eye(7), design.T @ y)
    np.testing.assert_allclose(model.predict(X), design @ coefficients)

    streamed = clone(model).fit(X[:10], y[:10]).partial_fit(X[10:], y[10:])
    np.testing.assert_allclose(streamed.predict(X), model.predict(X))
    with pytest.raises(ValueError, match="n_layers"):
        clone(model).set_params(n_layers=0).fit(X, y)


def test_deep_classifier_uses_sklearn_and_mealpy_searches():
    X, y = load_iris(return_X_y=True)
    model = DeepRvflClassifier(size_hidden=5, seed=0, reg_alpha=0.1)
    sklearn_search = GridSearchCV(model, {"n_layers": [1, 2]}, cv=3, scoring="accuracy").fit(X, y)
    probabilities = sklearn_search.best_estimator_.predict_proba(X)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert probabilities.shape == (len(y), 3)

    mealpy_search = GfoRvflCV(
        problem_type="classification", estimator=model, bounds=[IntegerVar(1, 3, name="n_layers")],
        optim_params={"epoch": 1, "pop_size": 5}, seed=9, verbose=False,
    ).fit(X, y)
    assert isinstance(mealpy_search.best_estimator, DeepRvflClassifier)
    assert mealpy_search.best_estimator.size_hidden == 5
    assert mealpy_search.best_estimator.n_layers == mealpy_search.best_params["n_layers"]
    assert not model.is_fitted

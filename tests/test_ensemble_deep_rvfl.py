import numpy as np
from scipy.special import softmax
from sklearn.base import clone
from sklearn.datasets import load_iris

from graforvfl import EnsembleDeepRvflClassifier, EnsembleDeepRvflRegressor, RvflClassifier


def test_ensemble_classifier_averages_per_layer_probabilities():
    X, y = load_iris(return_X_y=True)
    model = EnsembleDeepRvflClassifier(size_hidden=5, n_layers=2, seed=5, act_name="tanh", reg_alpha=0.1)
    model.fit(X, y)
    weights = model.get_weights()
    hidden1 = np.tanh(X @ weights["Wh"].T + weights["bh"])
    design1 = np.column_stack((X, hidden1))
    hidden2 = np.tanh(design1 @ weights["Wh_2"].T + weights["bh_2"])
    design2 = np.column_stack((X, hidden2))
    expected = (softmax(design1 @ weights["Wioho"][0], axis=1) + softmax(design2 @ weights["Wioho"][1], axis=1)) / 2
    np.testing.assert_allclose(model.predict_proba(X), expected)
    np.testing.assert_array_equal(model.predict(X), model.classes_[expected.argmax(axis=1)])

    one_layer = clone(model).set_params(n_layers=1).fit(X, y)
    shallow = RvflClassifier(size_hidden=5, seed=5, act_name="tanh", reg_alpha=0.1).fit(X, y)
    np.testing.assert_allclose(one_layer.predict_proba(X), shallow.predict_proba(X))


def test_ensemble_regression_batch_and_online_match(tmp_path):
    X = np.random.default_rng(42).standard_normal((30, 3))
    y = X[:, 0] ** 2 + X[:, 1]
    model = EnsembleDeepRvflRegressor(size_hidden=6, n_layers=3, seed=0, reg_alpha=0.2)
    online = clone(model).partial_fit(X[:10], y[:10]).partial_fit(X[10:], y[10:])
    warm = clone(model).fit(X[:10], y[:10]).partial_fit(X[10:], y[10:])
    batch = model.fit(X, y)
    np.testing.assert_allclose(online.predict(X), batch.predict(X))
    np.testing.assert_allclose(warm.predict(X), batch.predict(X))
    online.save_model(tmp_path)
    np.testing.assert_allclose(batch.load_model(tmp_path).predict(X), batch.predict(X))

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.metrics import f1_score, log_loss

from graforvfl import RvflClassifier, RvflRegressor


@pytest.mark.parametrize("estimator", [RvflRegressor, RvflClassifier])
def test_fixed_hidden_weights_are_used_by_fit_and_partial_fit(estimator):
    X = [[-1.0, 0.0], [1.0, 0.5], [2.0, 1.0]]
    y = [0, 1, 1]
    weights = {"Wh": np.full((2, 2), 0.5), "bh": np.full(2, 0.25)}
    model = estimator(size_hidden=2, seed=3, reg_alpha=0.1)
    model.set_weights(weights)
    weights["Wh"][:] = 0.0
    kwargs = {"classes": [1, 0]} if estimator is RvflClassifier else {}
    model.partial_fit(X[:1], y[:1], **kwargs).partial_fit(X[1:], y[1:])
    streaming_predictions = model.predict(X)
    model.fit(X, y)
    np.testing.assert_array_equal(model.weights["Wh"], np.full((2, 2), 0.5))
    np.testing.assert_array_equal(model.weights["bh"], np.full(2, 0.25))
    np.testing.assert_allclose(model.predict(X), streaming_predictions)
    assert "Wioho" not in weights

    model.set_weights({"Wh": np.ones((3, 2))})
    with pytest.raises(ValueError, match="Wh must have shape"):
        model.fit(X, y)
    model.set_weights({})
    model.fit(X, y)
    assert not np.array_equal(model.weights["Wh"], np.full((2, 2), 0.5))


def test_rrelu_refit_prediction_and_serialization_are_reproducible(tmp_path):
    X = np.linspace(-2, 2, 20).reshape(-1, 1)
    y = X[:, 0] ** 2
    model = RvflRegressor(size_hidden=4, act_name="rrelu", seed=0, reg_alpha=0.01)
    state = np.random.get_state()
    model.fit(X, y)
    expected = model.predict(X)
    np.testing.assert_allclose(np.concatenate([model.predict(X[:5]), model.predict(X[5:])]), expected)
    np.testing.assert_allclose(model.fit(X, y).predict(X), expected)
    np.testing.assert_allclose(clone(model).fit(X, y).predict(X), expected)
    assert not np.array_equal(model.weights["Wh"].ravel(), model.weights["bh"])
    model.save_model(tmp_path)
    np.testing.assert_allclose(model.load_model(tmp_path).predict(X), expected)
    later_state = np.random.get_state()
    np.testing.assert_array_equal(later_state[1], state[1])
    assert later_state[2:] == state[2:]


def test_multioutput_recursive_ridge_matches_batch_fit(tmp_path):
    X = np.random.default_rng(42).normal(size=(40, 4))
    y = np.column_stack((X[:, 0] - X[:, 1], X[:, 2] ** 2))
    model = RvflRegressor(reg_alpha=0.3, seed=0)
    streamed = clone(model).partial_fit(X[:10], y[:10]).partial_fit(X[10:], y[10:])
    warm = clone(model).fit(X[:10], y[:10]).partial_fit(X[10:], y[10:])
    expected = model.fit(X, y).predict(X)
    np.testing.assert_allclose(streamed.predict(X), expected)
    np.testing.assert_allclose(warm.predict(X), expected)
    assert np.isscalar(warm.score(X, y))
    with pytest.raises(ValueError, match="features"):
        warm.partial_fit(X[:, :3], y)
    np.testing.assert_allclose(warm.predict(X), expected)
    warm.save_y_predicted(X[:1], y[:1], tmp_path)
    assert pd.read_csv(tmp_path / "y_predicted.csv").shape == (1, 4)


def test_classifier_counts_labels_and_uses_probabilities_in_losses():
    X = pd.DataFrame({"first": [-2, -1, 1, 2], "second": [0, 1, 0, 1]})
    y = ["cold", "cold", "hot", "hot"]
    model = RvflClassifier(seed=5)
    assert is_classifier(model)
    assert is_regressor(RvflRegressor())
    with pytest.raises(NotFittedError):
        model.predict_proba(X)
    model.partial_fit(X.iloc[:2], y[:2], classes=["hot", "cold"]).partial_fit(X.iloc[2:], y[2:])
    assert model.classes_.tolist() == ["cold", "hot"]
    probabilities = model.predict_proba(X.iloc[:2])
    expected = log_loss(y[:2], probabilities, labels=model.classes_)
    metrics = model.scores(X.iloc[:2], y[:2], ("AS", "CEL"))
    assert metrics["CEL"] == pytest.approx(expected)
    assert metrics["AS"] == 1
    with pytest.raises(ValueError, match="Feature names"):
        model.predict(X[["second", "first"]])

    model.fit(X.iloc[:2], y[:2])
    np.testing.assert_array_equal(model.predict_proba(X), np.ones((4, 1)))
    np.testing.assert_array_equal(model.predict(X), ["cold"] * 4)


def test_classification_metrics_support_multiclass_and_string_labels():
    X = np.arange(9).reshape(-1, 1)
    labels = ["low"] * 3 + ["mid"] * 3 + ["high"] * 3
    model = RvflClassifier(seed=0, reg_alpha=0.1).fit(X, labels)
    expected = f1_score(labels, model.predict(X), average="macro")
    assert model.scores(X, labels, ("F1S",))["F1S"] == pytest.approx(expected)
    averaged_metrics = model.evaluate(labels, model.predict(X), ("CKS", "MCC", "HML"))
    assert all(np.isfinite(value) for value in averaged_metrics.values())
    binary = RvflClassifier(seed=0).fit(X[:6], labels[:6])
    assert binary.scores(X[:6], labels[:6], ("RS",))["RS"] == 1
    binary_predictions = ["low", "low", "low", "low", "mid", "mid"]
    expected_binary = f1_score(labels[:6], binary_predictions, average="macro")
    assert binary.evaluate(labels[:6], binary_predictions, ("F1S",))["F1S"] == pytest.approx(expected_binary)

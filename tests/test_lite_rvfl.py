import numpy as np
import pytest
from sklearn.base import clone

from graforvfl import LiteRvflClassifier, LiteRvflRegressor, RvflRegressor


@pytest.mark.parametrize("factor", [0.85, 1.0])
def test_lite_rvfl_matches_weighted_ridge_with_different_batch_sizes(factor):
    X = np.random.default_rng(42).standard_normal((30, 3))
    y = np.column_stack((X[:, 0] ** 2, X[:, 1]))
    model = LiteRvflRegressor(size_hidden=4, act_name="tanh", reg_alpha=0.2, seed=42, forgetting_factor=factor)
    batch = clone(model).fit(X, y)
    warm = clone(model).fit(X[:5], y[:5]).partial_fit(X[5:18], y[5:18]).partial_fit(X[18:], y[18:])
    streaming = clone(model).partial_fit(X[:10], y[:10]).partial_fit(X[10:], y[10:])
    projection = batch.get_weights()
    hidden = np.tanh(X @ projection["Wh"].T + projection["bh"])
    design = np.column_stack((X, hidden))
    weight = factor ** np.arange(len(X) - 1, -1, -1)
    weighted_design = design * weight[:, None]
    coefficients = np.linalg.solve(design.T @ weighted_design + 0.2 * np.eye(7), weighted_design.T @ y)
    expected = design @ coefficients
    for estimator in (batch, warm, streaming):
        np.testing.assert_allclose(estimator.predict(X), expected, atol=1e-12)
    if factor == 1.0:
        standard = RvflRegressor(size_hidden=4, act_name="tanh", reg_alpha=0.2, seed=42).fit(X, y)
        np.testing.assert_allclose(standard.predict(X), expected)


def test_lite_rvfl_adapts_to_reversed_relationship():
    X = np.random.default_rng(42).uniform(-1, 1, (1000, 1))
    previous, recent = X[:900], X[900:]
    adapting = LiteRvflRegressor(reg_alpha=0.02, seed=0, forgetting_factor=0.93)
    baseline = clone(adapting).set_params(forgetting_factor=1)
    test = np.linspace(-1, 1, 30).reshape(-1, 1)
    for estimator in (adapting, baseline):
        estimator.fit(previous, previous[:, 0])
        estimator.partial_fit(recent, -recent[:, 0])
    adapt_error = np.mean(np.abs(adapting.predict(test) + test[:, 0]))
    baseline_error = np.mean(np.abs(baseline.predict(test) + test[:, 0]))
    assert adapt_error < 0.1 * baseline_error


def test_lite_classifier_keeps_classes_during_streaming():
    X = [[-2.0], [-1.0], [1.0], [2.0]]
    labels = ["left", "left", "right", "right"]
    model = LiteRvflClassifier(seed=4, forgetting_factor=0.95)
    model.partial_fit(X[:2], labels[:2], classes=["right", "left"]).partial_fit(X[2:], labels[2:])
    np.testing.assert_array_equal(model.classes_, ["left", "right"])
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0)
    np.testing.assert_array_equal(model.predict(X), labels)
    with pytest.raises(ValueError, match="forgetting_factor"):
        clone(model).set_params(forgetting_factor=0).fit(X, labels)
    with pytest.raises(ValueError, match="reg_alpha"):
        clone(model).set_params(reg_alpha=None).fit(X, labels)

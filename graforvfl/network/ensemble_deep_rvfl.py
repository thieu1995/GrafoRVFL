"""Ensemble Deep Random Vector Functional Link estimators."""

import numpy as np
from scipy.special import softmax

from graforvfl.network.deep_rvfl import _DeepRVFL
from graforvfl.network.standard_rvfl import RvflClassifier, RvflRegressor


class _EnsembleDeepRVFL(_DeepRVFL):
    def _hidden_shapes(self, n_features):
        shapes = super()._hidden_shapes(n_features)
        return [shapes[0]] + [(width, fan_in + n_features) for width, fan_in in shapes[1:]]

    def _designs(self, X):
        design = X
        for layer in range(self.n_layers):
            hidden = self._activate_layer(design, layer)
            design = np.concatenate((X, hidden), axis=1)
            yield design

    def _fit_readout(self, X, y):
        coefficients, grams = [], []
        for design in self._designs(X):
            coefficients.append(self._linear_fit(design, y))
            grams.append(design.T @ design)
        self.weights["Wioho"] = np.stack(coefficients)
        self._gram = np.stack(grams)
        self.P = None

    def _partial_fit_readout(self, X, y, reset):
        if not reset and self.P is None and self._gram is None:
            raise ValueError("Call fit before resuming partial_fit after replacing the fitted weights.")
        coefficients, covariances = [], []
        for layer, design in enumerate(self._designs(X)):
            if reset:
                weights, covariance = self._readout_for_update(design, y, reset=True)
            else:
                weights = self.weights["Wioho"][layer]
                covariance = (self.P[layer] if self.P is not None
                              else self._initial_covariance(self._gram[layer], design.shape[1]))
            updated, covariance = self._rls_update(design, y, weights, covariance)
            coefficients.append(updated)
            covariances.append(covariance)
        self.weights["Wioho"] = np.stack(coefficients)
        self.P = np.stack(covariances)
        self._gram = None

    def _layer_scores(self, X):
        for design, coefficients in zip(self._designs(X), self.weights["Wioho"]):
            yield design @ coefficients


class EnsembleDeepRvflRegressor(_EnsembleDeepRVFL, RvflRegressor):
    """Ensemble deep RVFL regressor with a readout per hidden layer.

    Each layer after the first receives the original input and the preceding
    layer's output. Each linear readout uses the original input and the
    features from its own layer. Predictions are averaged across the readouts.
    See Shi et al. (2021), https://arxiv.org/abs/1907.00350.
    The constructor uses the parameters of :class:`~graforvfl.network.deep_rvfl.DeepRvflRegressor`.
    """

    def _predict_readout(self, X):
        return np.mean(list(self._layer_scores(X)), axis=0)


class EnsembleDeepRvflClassifier(_EnsembleDeepRVFL, RvflClassifier):
    """Ensemble deep RVFL classifier using soft voting across the readouts.

    Each readout is fitted to the same one-hot labels. The class probabilities
    are the mean of the per-layer softmax probabilities.
    See :class:`EnsembleDeepRvflRegressor` for the hidden architecture.
    """

    def _predict_readout(self, X):
        return np.mean([softmax(scores, axis=1) for scores in self._layer_scores(X)], axis=0)

    def predict_proba(self, X):
        """Return average class probabilities in the order of ``classes_``."""
        return self._predict_scores(X)

"""RVFL estimators with exponentially weighted online updates."""

from numbers import Real

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from graforvfl.network.standard_rvfl import RvflClassifier, RvflRegressor


class _LiteRVFL:
    def __init__(self, size_hidden=10, act_name="sigmoid", weight_initializer="random_normal",
                 reg_alpha=0.1, seed=None, *, forgetting_factor=0.99):
        super().__init__(size_hidden=size_hidden, act_name=act_name, weight_initializer=weight_initializer,
                         reg_alpha=reg_alpha, seed=seed)
        self.forgetting_factor = forgetting_factor

    def _init_weights(self, n_features):
        factor = self.forgetting_factor
        if not isinstance(factor, Real) or isinstance(factor, bool) or not 0 < factor <= 1:
            raise ValueError("forgetting_factor must be in (0, 1].")
        alpha = self.reg_alpha
        if not isinstance(alpha, Real) or isinstance(alpha, bool) or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Lite RVFL requires a finite, positive reg_alpha.")
        super()._init_weights(n_features)

    def _fit_readout(self, X, y):
        self._partial_fit_readout(X, y, reset=True)

    def _partial_fit_readout(self, X, y, reset):
        if not reset and self._gram is None:
            raise ValueError("Call fit before resuming partial_fit after replacing the fitted weights.")
        design = self._get_D(X)
        rows, columns = design.shape
        factor = self.forgetting_factor if reset else self.forgetting_factor_
        alpha = self.reg_alpha if reset else self._reg_alpha
        vector_output = y.ndim == 1 if reset else self.weights["Wioho"].ndim == 1

        # Normalize the newest weight to one. Each previous row keeps a factor
        # of its weight for every sample that has arrived since it was seen.
        sample_weights = factor ** np.arange(rows - 1, -1, -1)
        weighted_design = design * sample_weights[:, None]
        gram = design.T @ weighted_design
        cross_product = weighted_design.T @ y.reshape(rows, -1)
        if not reset:
            decay = factor ** rows
            gram += decay * self._gram
            cross_product += decay * self._target_cross_product

        system = (gram + gram.T) * 0.5 + alpha * np.eye(columns)
        coefficients = cho_solve(cho_factor(system), cross_product)
        self.weights["Wioho"] = coefficients.ravel() if vector_output else coefficients
        self._gram = gram
        self._target_cross_product = cross_product
        self.P = None
        self.forgetting_factor_, self._reg_alpha = factor, alpha


class LiteRvflRegressor(_LiteRVFL, RvflRegressor):
    """RVFL regressor with exponential forgetting for ordered data.

    This implementation uses the bounded sample weights suggested in the
    discussion of Hu, Liu, and He (2025), https://arxiv.org/abs/2506.08063.
    It maintains the weighted sufficient statistics of a ridge readout.
    The newest row has weight one and a row aged by `k` observations has
    weight ``forgetting_factor ** k``. The ridge penalty stays fixed.

    Parameters
    ----------
    size_hidden : int, default=10
        Number of hidden units.
    act_name : str, default="sigmoid"
        Hidden activation.
    weight_initializer : str, default="random_normal"
        Random projection initializer.
    reg_alpha : float, default=0.1
        Positive L2 regularization of the readout.
    seed : int or None, default=None
        Seed for the hidden projections.
    forgetting_factor : float, default=0.99
        Per-observation discount of historic weights. A value of one gives
        ordinary ridge training across all observations.
    """


class LiteRvflClassifier(_LiteRVFL, RvflClassifier):
    """RVFL classifier with the Lite-RVFL forgetting scheme.

    Each update fits the readout to one-hot encoded labels from ordered
    observations. See :class:`LiteRvflRegressor` for the network parameters.
    """

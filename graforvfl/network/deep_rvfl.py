"""Deep Random Vector Functional Link estimators."""

from numbers import Integral

import numpy as np

from graforvfl.network.standard_rvfl import RvflClassifier, RvflRegressor


class _DeepRVFL:
    def __init__(self, size_hidden=10, act_name="sigmoid", weight_initializer="random_normal",
                 reg_alpha=None, seed=None, *, n_layers=3):
        super().__init__(size_hidden=size_hidden, act_name=act_name, weight_initializer=weight_initializer,
                         reg_alpha=reg_alpha, seed=seed)
        self.n_layers = n_layers

    def _hidden_shapes(self, n_features):
        if not isinstance(self.n_layers, Integral) or isinstance(self.n_layers, bool) or self.n_layers < 1:
            raise ValueError("n_layers must be a positive integer.")
        return [(self.size_hidden, n_features)] + [(self.size_hidden, self.size_hidden)] * (self.n_layers - 1)

    def _get_D(self, X):
        features = [X]
        hidden = X
        for layer in range(self.n_layers):
            hidden = self._activate_layer(hidden, layer)
            features.append(hidden)
        return np.concatenate(features, axis=1)


class DeepRvflRegressor(_DeepRVFL, RvflRegressor):
    """Deep RVFL regressor with a single linear readout.

    The readout uses the original features and all hidden layers, following
    Shi et al. (2021), https://arxiv.org/abs/1907.00350.
    Hidden weights are fixed during both batch and incremental training.

    Parameters
    ----------
    size_hidden : int, default=10
        Number of units in each hidden layer.
    act_name : str, default="sigmoid"
        Hidden activation supported by :class:`~graforvfl.RvflRegressor`.
    weight_initializer : str, default="random_normal"
        Random projection initializer.
    reg_alpha : float or None, default=None
        L2 regularization of the readout.
    seed : int or None, default=None
        Seed for the random projections.
    n_layers : int, default=3
        Number of stacked hidden layers. One layer gives the standard RVFL.
    """


class DeepRvflClassifier(_DeepRVFL, RvflClassifier):
    """Deep RVFL classifier with a single readout of class scores.

    The readout is fitted to one-hot labels using the input and every hidden
    layer. See :class:`DeepRvflRegressor` for the network parameters.
    """

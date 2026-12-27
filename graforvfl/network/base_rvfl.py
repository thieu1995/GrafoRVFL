#!/usr/bin/env python
# Created by "Thieu" at 09:48, 17/08/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import inspect
import pprint
import pickle
from collections.abc import Mapping
from functools import partial
from numbers import Integral, Real
import numpy as np
import pandas as pd
from pathlib import Path
from permetrics import RegressionMetric, ClassificationMetric
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.utils.validation import check_array, check_consistent_length
from graforvfl.shared import activator, boundary_controller, randomer
from graforvfl.shared.scorer import CLASS_AVERAGED_METRICS, get_all_regression_metrics, get_all_classification_metrics


class BaseRVFL(BaseEstimator):
    """
    This class defines the general Random Vector Functional Link (RVFL) network.
    It is a single-hidden layer network with direct connection between input and output.

    Parameters
    ----------
    size_hidden : int, default=10
        Number of nodes in the hidden layer.

    act_name : str, default="sigmoid"
        Name of the activation function for the hidden layer. Supported values include:
        ["none", "relu", "leaky_relu", "celu", "prelu", "gelu", "elu", "selu", "rrelu", "tanh", "hard_tanh",
        "sigmoid", "hard_sigmoid", "log_sigmoid", "silu", "swish", "hard_swish", "soft_plus", "mish",
        "soft_sign", "tanh_shrink", "soft_shrink", "hard_shrink", "softmin", "softmax", "log_softmax" ]

    weight_initializer : str, default="random_uniform"
        Method for initializing weights (input-hidden weights). Supported methods include:
        ["orthogonal", "he_uniform", "he_normal", "glorot_uniform", "glorot_normal",
        "lecun_uniform", "lecun_normal", "random_uniform", "random_normal"]
        For definition of these methods, please check it at: https://keras.io/api/layers/initializers/

    reg_alpha : float (Optional), default=None
        Regularization parameter for L2 training. Effective only when `reg_alpha` > 0.

    seed: int, default=None
        Determines random number generation for weights and bias initialization.
        Pass an int for reproducible results across multiple function calls.

    Attributes
    ----------
    weights : dict
        Dictionary containing the initialized weights for hidden layers and output layers.
    act_func : callable
        The activation function applied to the hidden layer.
    size_input : int
        Number of features in the input data.
    size_output : int
        Number of outputs based on the target data dimensionality.
    loss_train : list
        Stores the loss history during training, if applicable.
    """

    SUPPORTED_CLS_METRICS = get_all_classification_metrics()
    SUPPORTED_REG_METRICS = get_all_regression_metrics()
    CLS_OBJ_LOSSES = None
    SUPPORTED_WEIGHT_INITIALIZER = [
        "orthogonal", "he_uniform", "he_normal", "glorot_uniform", "glorot_normal",
        "lecun_uniform", "lecun_normal", "random_uniform", "random_normal"
    ]
    SUPPORTED_ACTIVATION = ["none", "relu", "leaky_relu", "celu", "prelu", "gelu", "elu", "selu", "rrelu",
                            "tanh", "hard_tanh", "sigmoid", "hard_sigmoid", "log_sigmoid", "silu", "swish",
                            "hard_swish", "soft_plus", "mish", "soft_sign", "tanh_shrink", "soft_shrink",
                            "hard_shrink", "softmin", "softmax", "log_softmax"]

    def __init__(self, size_hidden=10, act_name='sigmoid', weight_initializer="random_uniform", reg_alpha=None, seed=None):
        self.size_hidden = size_hidden
        self.act_name = act_name
        self.weight_initializer = weight_initializer
        self.reg_alpha = reg_alpha
        self.seed = seed
        self.is_fitted = False

        self.act_func, self.weight_randomer = None, None
        self.size_input, self.size_output = None, None
        self.weights = {}
        self.loss_train = None
        self.feature_names, self.label_name = None, None

    def __repr__(self, **kwargs):
        """Pretty-print parameters like scikit-learn's Estimator."""
        param_order = list(inspect.signature(self.__init__).parameters.keys())
        param_dict = {k: getattr(self, k) for k in param_order}

        param_str = ", ".join(f"{k}={repr(v)}" for k, v in param_dict.items())
        if len(param_str) <= 80:
            return f"{self.__class__.__name__}({param_str})"
        else:
            formatted_params = ",\n  ".join(f"{k}={pprint.pformat(v)}" for k, v in param_dict.items())
            return f"{self.__class__.__name__}(\n  {formatted_params}\n)"

    def __sklearn_is_fitted__(self):
        return self.is_fitted

    @staticmethod
    def _column_names(data, width, prefix):
        if isinstance(data, pd.DataFrame):
            return data.columns.tolist()
        if isinstance(data, pd.Series) and data.name is not None:
            return [data.name]
        return [f"{prefix}_{i}" for i in range(width)]

    def _validate_X(self, X, *, reset=False):
        values = np.asarray(X)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        values = check_array(values, dtype="numeric")
        if not reset and values.shape[1] != self.size_input:
            raise ValueError(f"X has {values.shape[1]} features, but {self.__class__.__name__} "
                             f"is expecting {self.size_input} features as input.")
        if not reset and hasattr(self, "feature_names_in_") and isinstance(X, pd.DataFrame):
            if list(X.columns) != list(self.feature_names_in_):
                raise ValueError("Feature names and order must match the columns used during fit.")
        return values

    def _get_weight_initializer(self, name):
        if isinstance(name, str):
            wi = boundary_controller.check_str("weight_initializer", name, self.SUPPORTED_WEIGHT_INITIALIZER)
            wr = getattr(randomer, f"{wi}_initializer")
            return wr
        else:
            raise ValueError(f"weight_initializer should be a string and belongs to {self.SUPPORTED_WEIGHT_INITIALIZER}")

    def _hidden_shapes(self, n_features):
        return [(self.size_hidden, n_features)]

    @staticmethod
    def _layer_keys(layer):
        suffix = "" if layer == 0 else f"_{layer + 1}"
        return f"Wh{suffix}", f"bh{suffix}"

    def _init_weights(self, n_features):
        if not isinstance(self.size_hidden, Integral) or isinstance(self.size_hidden, bool) or self.size_hidden < 1:
            raise ValueError("size_hidden must be a positive integer.")
        if self.reg_alpha is not None and (
            not isinstance(self.reg_alpha, Real) or not np.isfinite(self.reg_alpha) or self.reg_alpha < 0
        ):
            raise ValueError("reg_alpha must be None or a finite nonnegative number.")
        name = boundary_controller.check_str("act_name", self.act_name, self.SUPPORTED_ACTIVATION)
        initializer = self._get_weight_initializer(self.weight_initializer)
        generator = randomer.get_generator(self.seed)
        activation = getattr(activator, name)
        if name == "rrelu":
            activation = partial(activator.prelu, alpha=generator.uniform(1 / 8, 1 / 3))

        preset = getattr(self, "_hidden_weights", {})
        weights = {}
        for layer, (width, fan_in) in enumerate(self._hidden_shapes(n_features)):
            weight_key, bias_key = self._layer_keys(layer)
            # The initializers use (fan_in, fan_out). The public weights store the transpose.
            weights[weight_key] = initializer((fan_in, width), seed=generator).T
            weights[bias_key] = initializer(width, seed=generator).ravel()
        for key, value in preset.items():
            if key not in weights:
                raise ValueError(f"Unknown hidden parameter {key!r} for this estimator.")
            if value.shape != weights[key].shape:
                raise ValueError(f"{key} must have shape {weights[key].shape}, got {value.shape}.")
            weights[key] = value.copy()
        self.act_func = activation
        self.weight_randomer = initializer
        self.weights = weights

    def _activate_layer(self, X, layer=0):
        weight_key, bias_key = self._layer_keys(layer)
        return self.act_func(X @ self.weights[weight_key].T + self.weights[bias_key])

    def _get_D(self, X):
        return np.concatenate([X, self._activate_layer(X)], axis=1)

    def _linear_fit(self, design, targets):
        if not self.reg_alpha:
            coefficients = np.linalg.pinv(design) @ targets
        else:
            ridge = Ridge(alpha=self.reg_alpha, fit_intercept=False)
            coefficients = ridge.fit(design, targets).coef_.T
        return coefficients

    def _fit_readout(self, X, y):
        design = self._get_D(X)
        self.weights["Wioho"] = self._linear_fit(design, y)
        self._gram = design.T @ design
        self.P = None

    def _initial_covariance(self, gram, n_features):
        # A small prior keeps recursive least squares defined before the design is full rank.
        alpha = self.reg_alpha or 1e-5
        identity = np.eye(n_features)
        if gram is None:
            return identity / alpha
        matrix = gram + alpha * identity
        try:
            return cho_solve(cho_factor(matrix), identity)
        except LinAlgError:
            return np.linalg.pinv(matrix, hermitian=True)

    @staticmethod
    def _rls_update(design, targets, coefficients, covariance):
        targets = targets.reshape(len(design), -1)
        output = coefficients.reshape(design.shape[1], -1).copy()
        covariance = covariance.copy()
        for row, target in zip(design, targets):
            projection = covariance @ row
            gain = projection / (1.0 + row @ projection)
            output += np.outer(gain, target - row @ output)
            covariance -= np.outer(gain, projection)
        return output.reshape(coefficients.shape), covariance

    def _partial_fit_readout(self, X, y, reset):
        design = self._get_D(X)
        coefficients, covariance = self._readout_for_update(design, y, reset)
        self.weights["Wioho"], self.P = self._rls_update(design, y, coefficients, covariance)
        self._gram = None

    def _readout_for_update(self, design, y, reset):
        n_features = design.shape[1]
        if reset:
            return np.zeros((n_features,) + y.shape[1:]), self._initial_covariance(None, n_features)
        if self.P is None and self._gram is None:
            raise ValueError("Call fit before resuming partial_fit after replacing the fitted weights.")
        covariance = self.P if self.P is not None else self._initial_covariance(self._gram, n_features)
        return self.weights["Wioho"], covariance

    def _train(self, X, y, feature_names, label_names, *, reset, incremental):
        check_consistent_length(X, y)
        n_outputs = 1 if y.ndim == 1 else y.shape[1]
        if reset:
            self._init_weights(X.shape[1])
            self.is_fitted = False
        elif n_outputs != self.size_output:
            raise ValueError(f"y must contain {self.size_output} outputs, got {n_outputs}.")

        if incremental:
            self._partial_fit_readout(X, y, reset)
        else:
            self._fit_readout(X, y)
        if reset:
            self.size_input = self.n_features_in_ = X.shape[1]
            self.size_output = n_outputs
            self.feature_names, self.label_name = feature_names, label_names
        self.is_fitted = True
        return self

    def _train_regression(self, X, y, *, reset, incremental):
        values = self._validate_X(X, reset=reset)
        targets = check_array(y, ensure_2d=False, dtype="numeric", input_name="y")
        names = self._column_names(X, values.shape[1], "feature")
        labels = self._column_names(y, 1 if targets.ndim == 1 else targets.shape[1], "label")
        self._train(values, targets, names, labels, reset=reset, incremental=incremental)
        if reset:
            self._set_feature_names(X)
        return self

    def _set_feature_names(self, X):
        if isinstance(X, pd.DataFrame) and all(isinstance(name, str) for name in X.columns):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_

    def fit(self, X, y):
        """
        Fit the RVFL model to the entire training data using closed-form solution.

        The model is trained via ordinary least squares (OLS) when `reg_alpha=0` or
        ridge regression when `reg_alpha > 0`. Input data is passed through both
        the nonlinear hidden layer and the direct input-to-output connection.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training input features.

        y : ndarray of shape (n_samples,) or (n_samples, n_outputs)
            Target values for regression.

        Returns
        -------
        self : BaseRVFL
            Returns the fitted model.
        """
        return self._train_regression(X, y, reset=True, incremental=False)

    def partial_fit(self, X, y):
        """
        Perform an online (incremental) update to the model using mini-batch data.

        This method enables streaming or batch-wise training using recursive least squares (RLS)
        update rules. The model must be initialized in the first call, after which weights are
        updated incrementally without retraining on previous data.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input features for the current mini-batch.

        y : ndarray of shape (n_samples,) or (n_samples, n_outputs)
            Target values for the current mini-batch.

        Returns
        -------
        self : BaseRVFL
            Returns the partially updated model.
        """
        return self._train_regression(X, y, reset=not self.is_fitted, incremental=True)

    def _predict_scores(self, X):
        if not self.is_fitted:
            raise NotFittedError(f"{self.__class__.__name__} is not fitted. Call fit or partial_fit first.")
        values = self._validate_X(X)
        return self._predict_readout(values)

    def _predict_readout(self, X):
        return self._get_D(X) @ self.weights["Wioho"]

    def predict(self, X):
        """
        Predict target values using the fitted RVFL model.

        The input features are transformed via both the nonlinear hidden layer and
        the direct input-output connection, and predictions are made via matrix multiplication
        with the output weights.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input data for prediction.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,) or (n_samples, n_outputs)
            Predicted continuous target values.
        """
        return self._predict_scores(X)

    def __call__(self, X):
        return self.predict(X)

    def get_weights(self):
        """
        Retrieve the current weights of the RVFL model.

        Returns
        -------
        weights : dict
            Dictionary containing the current model weights.
        """
        return self.weights

    def set_weights(self, weights):
        """
        Supply fixed hidden weights for subsequent fits.

        ``Wh`` has shape ``(size_hidden, n_features)`` and ``bh`` has shape
        ``(size_hidden,)``. Either may be omitted to use the initializer.
        Passing an empty mapping clears the overrides. A new fit computes
        its own output weights. Supplying ``Wioho`` also sets the current
        output weights of a fitted model for prediction.

        Parameters
        ----------
        weights : mapping
            Mapping from parameter names to real-valued arrays. The arrays
            are copied so training cannot mutate the supplied data.
        """
        if not isinstance(weights, Mapping):
            raise TypeError("weights must be a mapping of parameter names to arrays.")
        copied = {key: check_array(value, ensure_2d=False, allow_nd=True, dtype=float, copy=True)
                  for key, value in weights.items()}
        self._hidden_weights = {key: value.copy() for key, value in copied.items() if key != "Wioho"}
        if not self.is_fitted:
            self.weights = copied
        elif "Wioho" in copied:
            self.weights.update(copied)
            self.P = self._gram = None

    def get_weights_size(self):
        """
        Calculate the total number of parameters in the model.

        Returns
        -------
        size : int
            Total number of parameters across all weights.
        """
        return sum(item.size for item in self.weights.values())

    def _evaluate_reg(self, y_true, y_pred, list_metrics=("MSE", "MAE")):
        y_true = np.asarray(y_true)
        rm = RegressionMetric(y_true=y_true, y_pred=y_pred)
        return rm.get_metrics_by_list_names(list_metrics)

    def _evaluate_cls(self, y_true, y_pred, list_metrics=("AS", "RS")):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_pred.ndim == 2 and y_pred.shape[1] > 1:
            labels = self.ohe_scaler
            encoded = labels.transform(y_true) if self.is_fitted else None
            return self._classification_metrics(y_true, y_pred, encoded, list_metrics)
        return self._classification_metrics(y_true, y_pred, None, list_metrics)

    @staticmethod
    def _classification_metrics(y_true, y_pred, encoded, list_metrics):
        results = {}
        for metric in list_metrics:
            metric_name = "HGL" if metric == "HL" else metric
            if encoded is not None and metric_name == "HGL":
                correct = encoded.astype(bool)
                other = np.max(np.where(correct, -np.inf, y_pred), axis=1)
                margin = np.sum(y_pred * encoded, axis=1) - other
                results[metric] = float(np.mean(np.maximum(0, 1 - margin)))
                continue
            use_one_hot = metric_name in ("CEL", "KLDL", "BSL", "TKAS", "APS", "ECE", "MCE")
            targets = encoded if use_one_hot and encoded is not None else y_true
            cm = ClassificationMetric(targets, y_pred)
            options = {}
            if metric_name in CLASS_AVERAGED_METRICS:
                _, _, labels, _ = cm.get_processed_data()
                if len(labels) > 2:
                    options = {"average": "macro"}
                elif len(labels) == 2 and 1 not in list(labels):
                    options = {"pos_label": max(labels)}
            results[metric] = cm.get_metric_by_name(metric_name, options)[metric_name]
        return results

    def _score_reg(self, X, y, metric="RMSE"):
        y_pred = self.predict(X)
        results = self._evaluate_reg(y, y_pred, (metric,))
        return float(np.mean(results[metric]))

    def _scores_reg(self, X, y, list_metrics=("MSE", "MAE")):
        y_pred = self.predict(X)
        return self._evaluate_reg(y_true=y, y_pred=y_pred, list_metrics=list_metrics)

    def _score_cls(self, X, y, metric="AS"):
        return self._scores_cls(X, y, (metric,))[metric]

    def _scores_cls(self, X, y, list_metrics=("AS", "RS")):
        probabilities = self.predict_proba(X)
        score_metrics = [metric for metric in list_metrics if metric in self._PROBABILITY_METRICS]
        label_metrics = [metric for metric in list_metrics if metric not in self._PROBABILITY_METRICS]
        result = {}
        if score_metrics:
            y_true = np.asarray(y)
            encoded = self.ohe_scaler.transform(y_true)
            if self.n_labels == 1:
                # The single known class has probability one in every row.
                zero_losses = set(self.CLS_OBJ_LOSSES).intersection(score_metrics)
                result.update(dict.fromkeys(zero_losses, 0.0))
                score_metrics = [metric for metric in score_metrics if metric not in zero_losses]
            result.update(self._classification_metrics(y_true, probabilities, encoded, score_metrics))
        if label_metrics:
            labels = self.ohe_scaler.inverse_transform(probabilities)
            result.update(self._evaluate_cls(y, labels, label_metrics))
        return {metric: result[metric] for metric in list_metrics}

    def score(self, X, y):
        """Default interface for score function"""
        pass

    def scores(self, X, y, list_metrics=None):
        """Default interface for scores function"""
        pass

    def evaluate(self, y_true, y_pred, list_metrics=None):
        """Default interface for evaluate function"""
        pass

    def save_loss_train(self, save_path="history", filename="loss.csv"):
        """
        Save the loss (convergence) during the training process to csv file.

        Parameters
        ----------
        save_path : saved path (relative path, consider from current executed script path)
        filename : name of the file, needs to have ".csv" extension
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if self.loss_train is None or all(loss is None for loss in self.loss_train):
            print(f"{self.__class__.__name__} network doesn't have training loss!")
        else:
            data = {"epoch": list(range(1, len(self.loss_train) + 1)), "loss": self.loss_train}
            pd.DataFrame(data).to_csv(f"{save_path}/{filename}", index=False)

    def save_metrics(self, y_true, y_pred, list_metrics=("RMSE", "MAE"), save_path="history", filename="metrics.csv"):
        """
        Save evaluation metrics to csv file

        Parameters
        ----------
        y_true : ndarray
            Ground truth target values.
        y_pred : ndarray
            Predicted target values.
        list_metrics : list of str, default=("RMSE", "MAE")
            List of metrics to calculate.
        save_path : str, default="history"
            Directory to save the file.
        filename : str, default="metrics.csv"
            Name of the file (must end with `.csv`).
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        results = self.evaluate(y_true, y_pred, list_metrics)
        df = pd.DataFrame.from_dict(results, orient='index').T
        df.to_csv(f"{save_path}/{filename}", index=False)

    def save_y_predicted(self, X, y_true, save_path="history", filename="y_predicted.csv"):
        """
        Save the predicted results to csv file

        Parameters
        ----------
        X : ndarray
            Input features.
        y_true : ndarray
            Ground truth target values.
        save_path : str, default="history"
            Directory to save the file.
        filename : str, default="y_predicted.csv"
            Name of the file (must end with `.csv`).
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        y_pred = self.predict(X)
        check_consistent_length(y_true, y_pred)
        actual = np.asarray(y_true).reshape(len(y_pred), -1)
        predicted = np.asarray(y_pred).reshape(len(y_pred), -1)
        if actual.shape != predicted.shape:
            raise ValueError("y_true must match the shape of the model predictions.")
        if predicted.shape[1] == 1:
            data = {"y_true": actual[:, 0], "y_pred": predicted[:, 0]}
        else:
            data = {f"{name}_{i}": array[:, i] for name, array in (("y_true", actual), ("y_pred", predicted))
                    for i in range(array.shape[1])}
        pd.DataFrame(data).to_csv(Path(save_path) / filename, index=False)

    def save_model(self, save_path="history", filename="network.pkl"):
        """
        Save network to pickle file

        Parameters
        ----------
        save_path : str, default="history"
            Directory to save the file.
        filename : str, default="network.pkl"
            Name of the file (must end with `.pkl`).
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if filename[-4:] != ".pkl":
            filename += ".pkl"
        with (Path(save_path) / filename).open("wb") as file:
            pickle.dump(self, file)

    @staticmethod
    def load_model(load_path="history", filename="network.pkl"):
        """
        Load a saved model from a pickle file.

        Parameters
        ----------
        load_path : str, default="history"
            Directory containing the saved file.
        filename : str, default="network.pkl"
            Name of the file (must end with `.pkl`).

        Returns
        -------
        model : BaseRVFL
            Loaded model instance.
        """
        if filename[-4:] != ".pkl":
            filename += ".pkl"
        with (Path(load_path) / filename).open("rb") as file:
            return pickle.load(file)

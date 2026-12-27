#!/usr/bin/env python
# Created by "Thieu" at 10:04, 04/12/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import inspect
import pickle
import pprint
from copy import deepcopy
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils.validation import check_consistent_length, column_or_1d
from mealpy import Problem, get_optimizer_by_class, Optimizer, IntegerVar, StringVar, FloatVar
from permetrics import ClassificationMetric, RegressionMetric
from graforvfl.shared.scorer import get_all_classification_metrics, get_all_regression_metrics
from graforvfl.shared import boundary_controller
from graforvfl.network.standard_rvfl import RvflRegressor, RvflClassifier


def _cv_splits(X, y, cv, classification, shuffle, seed):
    check_consistent_length(X, y)
    n_splits = 2 if cv is None or cv < 2 else cv
    splitter = StratifiedKFold if classification else KFold
    kfold = splitter(n_splits=n_splits, shuffle=shuffle, random_state=seed if shuffle else None)
    return list(kfold.split(X, column_or_1d(y) if classification else y))


def _make_estimator(model_class, estimator, parameters, seed):
    params = parameters.copy()
    if estimator is None:
        params.setdefault("seed", seed)
        return model_class(**params)
    if seed is not None:
        params.setdefault("seed", seed)
    return clone(estimator).set_params(**params)


class HyperparameterProblem(Problem):
    """
    This class defines the Hyper-parameter tuning problem that will be used for Mealpy library.

    Parameters
    ----------
    bounds : from Mealpy library.

    minmax : from Mealpy library.

    X : array-like of shape (n_samples, n_features)
        Test samples. For some estimators this may be a precomputed kernel matrix or a list of generic objects instead with shape
        ``(n_samples, n_samples_fitted)``, where ``n_samples_fitted`` is the number of samples used in the fitting for the estimator.

    y : array-like of shape (n_samples,) or (n_samples, n_outputs)
        True values for `X`.

    model_class : RvflRegressor or RvflClassifier
        The class definition of RVFL network for regression or classification problem.

    metric_class : RegressionMetric or ClassificationMetric
        The class definition of Performance Metrics for regression or classification problem.

    obj_name : str
        The name of the loss function used in network

    cv : int, default=None
        The k fold cross-validation method

    shuffle: bool, default=True
        Shuffle or not the dataset when performs k-fold cross validation.

    seed: int, default=None
        Determines random number generation for weights and bias initialization.
        Pass an int for reproducible results across multiple function calls.
    """

    def __init__(self, bounds=None, minmax="max", X=None, y=None, model_class=None,
                 metric_class=None, obj_name=None, cv=None, shuffle=True, seed=None, estimator=None, **kwargs):
        self.model_class = model_class
        self.estimator = estimator
        self.X = np.asarray(X)
        self.y = np.asarray(y)
        self.metric_class = metric_class
        self.obj_name = obj_name
        classification = metric_class is ClassificationMetric
        self.splits = _cv_splits(self.X, self.y, cv, classification, shuffle, seed)
        super().__init__(bounds, minmax, seed=seed, **kwargs)

    def obj_func(self, x):
        params = self.decode_solution(x)
        model = _make_estimator(self.model_class, self.estimator, params, self.seed)
        scores = []
        for train_idx, test_idx in self.splits:
            model.fit(self.X[train_idx], self.y[train_idx])
            X_test, y_test = self.X[test_idx], self.y[test_idx]
            if self.metric_class in (RegressionMetric, ClassificationMetric):
                score = model.scores(X_test, y_test, (self.obj_name,))[self.obj_name]
            else:
                metric = self.metric_class(y_test, model.predict(X_test))
                score = metric.get_metric_by_name(self.obj_name)[self.obj_name]
            scores.append(float(np.mean(score)))
        return float(np.mean(scores))


class GfoRvflCV:
    """
    Defines the Gradient Free Optimization-based Random Vector Functional Link Network.

    Parameters
    ----------
    problem_type : str, default="regression"
        The problem type

    bounds : from Mealpy library, default=None
        The boundary for RVFL hyper-parameters. It can be an instance of these classes:
        [FloatVar, BoolVar, StringVar, IntegerVar, PermutationVar, BinaryVar, MixedSetVar]

    cv : int, default=None
        The k fold cross-validation method.

    scoring : str, optional
        Permetrics objective. Defaults to MSE for regression and AS for classification.

    optim : str or instance of Optimizer class (from Mealpy library), default="OriginalWOA"
        The Metaheuristic Algorithm that use to solve the feature selection problem.
        See the list of optimizers at https://github.com/thieu1995/mealpy.
        If a custom optimizer is passed, make sure it is an instance of `Optimizer` class.

    optim_params : None or dict of parameter, default=None
        The parameter for the `optim` object.
        If `None`, defaults are used for an optimizer instance. Named optimizers
        default to 250 epochs and a population of 20.
        If `dict` is passed, make sure it has at least `epoch` and `pop_size` parameters.

    verbose : bool, default=False
        Whether to print progress messages to stdout.

    seed: int, default=None
        Determines random number generation for weights and bias initialization.
        Pass an int for reproducible results across multiple function calls.

    mode : str, optional
        Mode for optimization (default is 'single').

    n_workers : int, optional
        Number of workers for parallel processing (default is None).

    termination : any, optional
        Termination criteria for optimization (default is None).

    estimator : RvflRegressor or RvflClassifier, optional
        An RVFL estimator configured for the specified problem type. The search
        clones its constructor parameters and tunes those named in the bounds.
        Set ``seed`` on the search to use it for the optimizer, folds, and model.

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from graforvfl import GfoRvflCV, IntegerVar
    >>> X, y = load_iris(return_X_y=True)
    >>> bounds = [IntegerVar(lb=4, ub=12, name="size_hidden")]
    >>> search = GfoRvflCV(problem_type="classification", bounds=bounds,
    ...                    optim_params={"epoch": 1, "pop_size": 5}, seed=42, verbose=False)
    >>> _ = search.fit(X, y)
    >>> search.predict(X).shape
    (150,)
    """

    SUPPORTED_CLS_METRICS = get_all_classification_metrics()
    SUPPORTED_REG_METRICS = get_all_regression_metrics()

    def __init__(self, problem_type="regression", bounds=None,
                 optim="OriginalWOA", optim_params=None,
                 scoring=None, cv=None, seed=None, verbose=True,
                 mode='single', n_workers=None, termination=None, estimator=None, **kwargs):
        self.scoring, self.minmax = self._get_scoring(problem_type, scoring)
        if problem_type == "regression":
            self.network_class = RvflRegressor
            self.metric_class = RegressionMetric
        else:
            self.network_class = RvflClassifier
            self.metric_class = ClassificationMetric
        if estimator is not None and not isinstance(estimator, self.network_class):
            raise TypeError(f"estimator must be an instance of {self.network_class.__name__} for {problem_type}.")
        self.estimator = estimator
        self.seed = seed
        self.problem_type = problem_type
        self.bounds = bounds
        if bounds is None:
            self.bounds = [
                IntegerVar(lb=3, ub=50, name="size_hidden"),
                StringVar(valid_sets=("none", "relu", "leaky_relu", "celu", "prelu", "gelu", "elu",
                                      "selu", "rrelu", "tanh", "hard_tanh", "sigmoid", "hard_sigmoid",
                                      "log_sigmoid", "silu", "swish", "hard_swish", "soft_plus", "mish",
                                      "soft_sign", "tanh_shrink", "soft_shrink", "hard_shrink",
                                      "softmin", "softmax", "log_softmax"), name="act_name"),
                StringVar(valid_sets=("orthogonal", "he_uniform", "he_normal", "glorot_uniform",
                                      "glorot_normal", "lecun_uniform", "lecun_normal", "random_uniform",
                                      "random_normal"), name="weight_initializer"),
                FloatVar(lb=0., ub=10., name="reg_alpha"),
            ]
        self.cv = cv
        self.verbose = verbose
        self.optim_params = optim_params
        self.optim = optim
        self._optimizer_spec = optim
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
        self.kwargs = kwargs
        self.best_params = None
        self.best_estimator = None
        self.loss_train = None

    def __repr__(self, **kwargs):
        """Pretty-print parameters like scikit-learn's Estimator.
        """
        param_order = list(inspect.signature(self.__init__).parameters.keys())
        param_dict = {k: getattr(self, k) for k in param_order}

        param_str = ", ".join(f"{k}={repr(v)}" for k, v in param_dict.items())
        if len(param_str) <= 80:
            return f"{self.__class__.__name__}({param_str})"
        else:
            formatted_params = ",\n  ".join(f"{k}={pprint.pformat(v)}" for k, v in param_dict.items())
            return f"{self.__class__.__name__}(\n  {formatted_params}\n)"

    @classmethod
    def _get_scoring(cls, problem_type, scoring):
        if problem_type == "regression":
            metrics, default = cls.SUPPORTED_REG_METRICS, "MSE"
        elif problem_type == "classification":
            metrics, default = cls.SUPPORTED_CLS_METRICS, "AS"
        else:
            raise ValueError("problem_type must be 'regression' or 'classification'.")
        selected = boundary_controller.check_str("scoring", default if scoring is None else scoring, metrics)
        return selected, metrics[selected]

    def _set_optimizer(self, optim=None, optim_params=None):
        if isinstance(optim, str):
            opt_class = get_optimizer_by_class(optim)
            if opt_class is None:
                raise ValueError(f"Unknown Mealpy optimizer {optim!r}.")
            return opt_class(**({"epoch": 250, "pop_size": 20} if not optim_params else optim_params))
        if not isinstance(optim, Optimizer):
            raise TypeError("optim must be a Mealpy optimizer name or instance.")
        instance = deepcopy(optim)
        if optim_params:
            params = optim_params.copy()
            name = params.pop("name", None)
            if name is not None:
                instance.name = name
            if params:
                instance.set_parameters(params)
        return instance

    def fit(self, X, y):
        optim = self._set_optimizer(getattr(self, "_optimizer_spec", self.optim), self.optim_params)
        options = {"log_to": "console" if self.verbose else "None", **self.kwargs}
        template = getattr(self, "estimator", None)
        problem = HyperparameterProblem(self.bounds, self.minmax, X, y, self.network_class, self.metric_class,
                                        obj_name=self.scoring, cv=self.cv, seed=self.seed, estimator=template, **options)
        best = optim.solve(problem, seed=self.seed, mode=self.mode, termination=self.termination, n_workers=self.n_workers)
        best_params = problem.decode_solution(best.solution)
        estimator = _make_estimator(self.network_class, template, best_params, self.seed).fit(X, y)
        self.optim, self.problem = optim, problem
        self.best_params, self.best_estimator = best_params, estimator
        self.loss_train = optim.history.list_global_best_fit
        return self

    def _fitted_estimator(self):
        if self.best_params is None or self.best_estimator is None:
            raise ValueError("Model is not trained. Call fit first.")
        return self.best_estimator

    def predict(self, X):
        return self._fitted_estimator().predict(X)

    def score(self, X, y):
        return self._fitted_estimator().score(X, y)

    def scores(self, X, y, list_metrics=None):
        estimator = self._fitted_estimator()
        return estimator.scores(X, y) if list_metrics is None else estimator.scores(X, y, list_metrics)

    def evaluate(self, y_true, y_pred, list_metrics=None):
        estimator = self._fitted_estimator()
        return estimator.evaluate(y_true, y_pred) if list_metrics is None else estimator.evaluate(y_true, y_pred, list_metrics)

    def save_convergence(self, save_path="history", filename="convergence.csv"):
        """
        Save the convergence (fitness value) during the training process to csv file.

        Parameters
        ----------
        save_path : saved path (relative path, consider from current executed script path)
        filename : name of the file, needs to have ".csv" extension
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if self.loss_train is None:
            print(f"{self.__class__.__name__} network doesn't have training loss!")
        else:
            data = {"epoch": list(range(1, len(self.loss_train) + 1)), "loss": self.loss_train}
            pd.DataFrame(data).to_csv(f"{save_path}/{filename}", index=False)

    def save_performance_metrics(self, y_true, y_pred, list_metrics=None, save_path="history", filename="metrics.csv"):
        """
        Save evaluation metrics to csv file

        Parameters
        ----------
        y_true : ground truth data
        y_pred : predicted output
        list_metrics : list of evaluation metrics
        save_path : saved path (relative path, consider from current executed script path)
        filename : name of the file, needs to have ".csv" extension
        """
        estimator = self._fitted_estimator()
        if list_metrics is None:
            list_metrics = ("RMSE", "MAE") if self.problem_type == "regression" else ("AS", "RS")
        estimator.save_metrics(y_true, y_pred, list_metrics, save_path, filename)

    def save_y_predicted(self, X, y_true, save_path="history", filename="y_predicted.csv"):
        """
        Save the predicted results to csv file

        Parameters
        ----------
        X : The features data, nd.ndarray
        y_true : The ground truth data
        save_path : saved path (relative path, consider from current executed script path)
        filename : name of the file, needs to have ".csv" extension
        """
        self._fitted_estimator().save_y_predicted(X, y_true, save_path, filename)

    def save_model(self, save_path="history", filename="network.pkl"):
        """
        Save network to pickle file

        Parameters
        ----------
        save_path : saved path (relative path, consider from current executed script path)
        filename : name of the file, needs to have ".pkl" extension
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

#!/usr/bin/env python
# Created by "Thieu" at 22:28, 02/04/2025 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from graforvfl.shared.scorer import get_all_classification_metrics, get_all_regression_metrics
from sklearn.model_selection import ParameterGrid, ParameterSampler
from graforvfl.network.gfo_rvfl_cv import GfoRvflCV, _cv_splits


class GfoRvflTuner:
    """
    Hyperparameter tuner for the metaheuristic algorithm used in GfoRvflCV.

    Parameters
    ----------

    problem_type : str, default="regression"
        The type of problem you are trying to solve (regression or classification)

    bounds : list, default=None
        The boundary for parameters of RVFL network.

    optim : str or instance of Optimizer class (from Mealpy library), default="OriginalWOA"
        The Metaheuristic Algorithm that use to solve the feature selection problem.
        Current supported list, please check it here: https://github.com/thieu1995/mealpy.
        If a custom optimizer is passed, make sure it is an instance of `Optimizer` class.

    optim_param_grid : dict
        Dictionary of hyperparameter ranges for the metaheuristic algorithm.
        If `dict` is passed, make sure it has at least `epoch` and `pop_size` parameters.

    scoring : str, optional
        Permetrics objective used on the inner and outer folds. Defaults to MSE
        for regression and AS for classification.

    cv : int, default=None
        Number of inner and outer cross-validation folds. Defaults to two.

    search_type : str, default="random"
        - "grid" for exhaustive grid search.
        - "random" for randomized search.

    n_iter : int, default=10
        Number of random search iterations (only used when search_type="random").

    seed: int, default=None
        Determines random number generation for weights and bias initialization.
        Pass an int for reproducible results across multiple function calls.

    verbose : bool, default=False
        Whether to print progress messages to stdout.

    mode : str, optional
        Mode for optimization (default is 'single').

    n_workers : int, optional
        Number of workers for parallel processing (default is None).

    termination : any, optional
        Termination criteria for optimization (default is None).

    Attributes
    ----------
    best_optim_params : dict
        The best found hyperparameters for the metaheuristic optimizer.

    best_score : float
        The best evaluation score.

    best_searcher : GfoRvflCV
        The best trained model using the optimized metaheuristic parameters.

    """

    SUPPORTED_CLS_METRICS = get_all_classification_metrics()
    SUPPORTED_REG_METRICS = get_all_regression_metrics()

    def __init__(self, problem_type="regression", bounds=None,
                 optim="OriginalWOA", optim_param_grid=None,
                 scoring=None, cv=None,
                 search_type="random", n_iter=10, seed=None, verbose=True,
                 mode='single', n_workers=None, termination=None, **kwargs):
        self.problem_type = problem_type
        self.bounds = bounds
        self.optim = optim
        self.optim_param_grid = optim_param_grid
        self.scoring, self.minmax = GfoRvflCV._get_scoring(problem_type, scoring)
        self.cv = cv
        self.search_type = search_type
        self.n_iter = n_iter
        self.seed = seed
        self.verbose = verbose
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination

        self.best_optim_params = None
        self.best_searcher = None
        self.kwargs = kwargs

        self.best_score = np.inf if self.minmax == "min" else -np.inf

    def _get_param_combinations(self):
        """Generate parameter combinations based on search type."""
        grid = self.optim_param_grid if self.optim_param_grid is not None else {}
        if self.search_type == "grid":
            return list(ParameterGrid(grid))
        if self.search_type != "random":
            raise ValueError("search_type must be 'grid' or 'random'.")
        if not grid:
            return [{}]
        return list(ParameterSampler(grid, n_iter=self.n_iter, random_state=self.seed))

    def fit(self, X, y):
        """Optimize the metaheuristic parameters for GfoRvflCV."""
        param_combinations = self._get_param_combinations()
        X_values, y_values = np.asarray(X), np.asarray(y)
        classification = self.problem_type == "classification"
        splits = _cv_splits(X_values, y_values, self.cv, classification, self.kwargs.get("shuffle", True), self.seed)
        best_score = np.inf if self.minmax == "min" else -np.inf
        best_searcher = None

        for idx, optim_params in enumerate(param_combinations):
            if self.verbose:
                print(f"Testing {idx+1}/{len(param_combinations)}: {optim_params}")

            model = GfoRvflCV(problem_type=self.problem_type, bounds=self.bounds,
                              optim=self.optim, optim_params=optim_params,
                              scoring=self.scoring, cv=self.cv, seed=self.seed, verbose=self.verbose,
                              mode=self.mode, n_workers=self.n_workers, termination=self.termination, **self.kwargs)

            scores = []
            for train_idx, val_idx in splits:
                model.fit(X_values[train_idx], y_values[train_idx])
                score = model.scores(X_values[val_idx], y_values[val_idx], (self.scoring,))[self.scoring]
                scores.append(float(np.mean(score)))
            avg_score = float(np.mean(scores))
            better = avg_score < best_score if self.minmax == "min" else avg_score > best_score
            if np.isfinite(avg_score) and better:
                best_score, best_searcher = avg_score, model

        if best_searcher is None:
            raise ValueError("The tuner did not find an optimizer setting with a finite validation score.")

        best_searcher.fit(X, y)
        self.best_score = best_score
        self.best_optim_params = best_searcher.optim_params
        self.best_searcher = best_searcher

        if self.verbose:
            print(f"Best optimizer parameters: {self.best_optim_params}")
            print(f"Best score: {self.best_score}")

        return self

    def predict(self, X):
        """Predict using the best found estimator."""
        if self.best_searcher is None:
            raise ValueError("Tuner has not been fitted yet. Call fit() first.")
        return self.best_searcher.predict(X)

    def score(self, X, y):
        """Evaluate the best model on given data."""
        if self.best_searcher is None:
            raise ValueError("Tuner has not been fitted yet. Call fit() first.")
        return self.best_searcher.score(X, y)

#!/usr/bin/env python
# Created by "Thieu" at 06:52, 10/08/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from inspect import signature
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import cross_val_predict
from sklearn.model_selection import cross_validate
from sklearn.model_selection import learning_curve
from sklearn.model_selection import permutation_test_score
from sklearn.model_selection import validation_curve
from permetrics.regression import RegressionMetric
from permetrics.classification import ClassificationMetric
from sklearn.metrics import make_scorer


CLASS_PROBABILITY_METRICS = (
    "CEL", "HL", "HGL", "KLDL", "BSL", "TKAS", "APS", "ECE", "MCE", "ROC-AUC", "ROC", "AUC", "RAS", "GINI"
)
CLASS_AVERAGED_METRICS = ("PS", "NPV", "RS", "SS", "F1S", "F2S", "FBS", "MCC", "HML", "LS", "CKS", "JSI", "JSS", "GMS")

__all__ = [
    "cross_val_score", "cross_val_predict", "cross_validate", "learning_curve", "permutation_test_score",
    "validation_curve", "get_metrics", "get_all_regression_metrics", "get_all_classification_metrics",
    "get_metric_sklearn",
]


def get_metrics(problem, y_true, y_pred, metrics=None, testcase="test"):
    """
    Calculates metrics for regression or classification tasks.

    This function takes the true labels (y_true), predicted labels (y_pred), problem type
    (regression or classification), a dictionary or list of metrics to calculate, and an
    optional test case name. It returns a dictionary containing the calculated metrics with
    descriptive names.

    Args:
        problem (str): The type of problem, either "regression" or "classification".
        y_true (array-like): The true labels.
        y_pred (array-like): The predicted labels.
        metrics (dict or list, optional): A dictionary or list of metrics to calculate. Defaults to None.
        testcase (str, optional): An optional test case name to prepend to the metric names. Defaults to "test".

    Returns:
        dict: A dictionary containing the calculated metrics with descriptive names.

    Raises:
        ValueError: If the `metrics` parameter is not a list or dictionary.
    """
    if problem == "regression":
        evaluator, default, params = RegressionMetric(y_true, y_pred), ("MSE", "MAE"), {}
    elif problem == "classification":
        evaluator, default, params = ClassificationMetric(y_true, y_pred), ("AS", "RS"), {"average": "weighted"}
    else:
        raise ValueError("problem must be 'regression' or 'classification'.")
    metrics = default if metrics is None else metrics
    if isinstance(metrics, dict):
        result = evaluator.get_metrics_by_dict(metrics)     # Calculate metrics using a dictionary
    elif isinstance(metrics, (tuple, list)):
        names = ["HGL" if problem == "classification" and name == "HL" else name for name in metrics]
        values = evaluator.get_metrics_by_list_names(names, [params.copy() for _ in names])
        result = {key: values[name] for key, name in zip(metrics, names)}
    else:
        raise ValueError("metrics parameter should be a list or dict")
    final_result = {}
    for key, value in result.items():
        if testcase is None or testcase == "":
            final_result[f"{key}"] = value              # Add metric name without test case prefix if not provided
        else:
            final_result[f"{key}_{testcase}"] = value   # Add metric name with test case prefix
    return final_result


def get_all_regression_metrics():
    """
    Gets a dictionary of all supported regression metrics.

    This function returns a dictionary where keys are metric names and values are their optimization types ("min" or "max").

    Returns:
        dict: A dictionary containing all supported regression metrics.
    """
    UNUSED_METRICS = ("RE", "RB", "AE", "SE", "SLE")        # List of unused metrics
    dict_results = {}
    for key, value in RegressionMetric.SUPPORT.items():
        if (key not in UNUSED_METRICS) and (value["type"] in ("min", "max")):
            dict_results[key] = value["type"]
    return dict_results


def get_all_classification_metrics():
    """
    Gets a dictionary of all supported classification metrics.

    This function returns a dictionary where keys are metric names and values are their optimization types ("min" or "max").

    Returns:
        dict: A dictionary containing all supported classification metrics.
    """
    dict_results = {}
    for key, value in ClassificationMetric.SUPPORT.items():
        if value["type"] in ("min", "max"):
            dict_results[key] = value["type"]   # Add supported metrics and their optimization types
    if "HGL" in dict_results:
        dict_results.setdefault("HL", dict_results["HGL"])
    return dict_results


def get_metric_sklearn(task="classification", metric_names=None):
    """
      Creates a dictionary of scorers for scikit-learn cross-validation.

      This function takes the task type (classification or regression) and a list of metric names.
      It creates an appropriate metrics instance (ClassificationMetric or RegressionMetric) and iterates
      through the provided metric names. For each metric name, it checks if it exists in the metrics
      instance and retrieves the corresponding method. Finally, it uses `make_scorer` to convert the
      method to a scorer and adds it to a dictionary.

      Args:
          task (str, optional): The task type, either "classification" or "regression". Defaults to "classification".
          metric_names (list, optional): A list of metric names. Defaults to None.

      Returns:
          dict: A dictionary of scorers for scikit-learn cross-validation.
      """
    if task == "classification":
        met, supported = ClassificationMetric(), get_all_classification_metrics()
    elif task == "regression":
        met, supported = RegressionMetric(), get_all_regression_metrics()
    else:
        raise ValueError("task must be 'regression' or 'classification'.")
    default = ("AS",) if task == "classification" else ("R2",)
    metric_names = default if metric_names is None else metric_names
    response_method = "response_method" in signature(make_scorer).parameters
    scorers = {}
    for metric_name in metric_names:
        if metric_name not in supported:
            continue
        name = "HGL" if task == "classification" and metric_name == "HL" else metric_name
        options = {"average": "macro"} if task == "classification" and name in CLASS_AVERAGED_METRICS else {}
        if task == "classification" and metric_name in CLASS_PROBABILITY_METRICS:
            options = {"response_method": "predict_proba"} if response_method else {"needs_proba": True}
        scorers[metric_name] = make_scorer(getattr(met, name), greater_is_better=supported[metric_name] == "max", **options)
    return scorers

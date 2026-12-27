import numpy as np
import pandas as pd
import pytest
from mealpy.swarm_based import WOA
from graforvfl import GfoRvflCV, GfoRvflTuner, IntegerVar


@pytest.mark.parametrize("mode", ["single", "thread"])
def test_gfo_refit_uses_same_folds_and_candidate_scores(mode):
    features = pd.DataFrame({"first": np.linspace(-1, 1, 30)})
    y = pd.Series(np.where(features["first"] < 0, "red", "blue"))
    params = {"name": "Custom", "epoch": 1}
    optimizer = WOA.OriginalWOA(epoch=1, pop_size=5)
    model = GfoRvflCV(
        problem_type="classification", scoring="CEL", bounds=[IntegerVar(2, 4, name="size_hidden")],
        optim=optimizer, optim_params=params, cv=3, seed=7, verbose=False,
        mode=mode, n_workers=2 if mode == "thread" else None,
    )
    model.fit(features, y)
    expected = model.best_params.copy(), model.loss_train[:], model.predict(features)
    model.fit(features, y)
    assert model.best_params == expected[0]
    np.testing.assert_allclose(model.loss_train, expected[1])
    np.testing.assert_array_equal(model.predict(features), expected[2])
    assert params == {"name": "Custom", "epoch": 1}
    assert optimizer.name != "Custom"


def test_tuner_scores_actual_outer_folds_and_refits_selected_optimizer(monkeypatch):
    class Search:
        def __init__(self, *, optim_params, **kwargs):
            self.optim_params = optim_params
            self.validation_rows = []

        def fit(self, X, y):
            self.training_rows = np.asarray(X).ravel().copy()
            return self

        def scores(self, X, y, list_metrics):
            assert list_metrics == ("MSE",)
            rows = np.asarray(X).ravel()
            assert np.intersect1d(rows, self.training_rows).size == 0
            self.validation_rows.extend(rows)
            return {"MSE": self.optim_params["epoch"]}

    tuner = GfoRvflTuner(cv=3, search_type="grid", optim_param_grid={"epoch": [2, 1]}, seed=4, verbose=False)
    monkeypatch.setattr("graforvfl.network.gfo_rvfl_tuner.GfoRvflCV", Search)
    X = np.arange(12).reshape(-1, 1)
    tuner.fit(X, X.ravel())
    assert tuner.best_optim_params == {"epoch": 1}
    assert tuner.best_score == 1
    assert sorted(tuner.best_searcher.validation_rows) == list(X.ravel())
    np.testing.assert_array_equal(tuner.best_searcher.training_rows, X.ravel())

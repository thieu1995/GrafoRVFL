Installation
============

Install GrafoRVFL from `PyPI <https://pypi.org/project/graforvfl/>`_.

.. code-block:: bash

   python -m pip install graforvfl

To install a checkout from source, run the following commands.

.. code-block:: bash

   git clone https://github.com/thieu1995/GrafoRVFL.git
   cd GrafoRVFL
   python -m pip install .

Verify the installed version.

.. code-block:: bash

   python -c "from graforvfl import __version__; print(__version__)"

Training an RVFL model
======================

``Data`` can hold NumPy arrays or pandas data. ``DataTransformer`` applies
scalers in sequence and supports scikit-learn pipelines. Fit any preprocessing
on the training data before transforming the test data.

.. code-block:: python

   from graforvfl import Data, DataTransformer, RvflRegressor
   from sklearn.datasets import load_diabetes
   from sklearn.pipeline import make_pipeline

   X, y = load_diabetes(return_X_y=True)
   data = Data(X, y)
   data.split_train_test(test_size=0.2, random_state=42)
   model = make_pipeline(
       DataTransformer(scaling_methods=("standard", "minmax")),
       RvflRegressor(size_hidden=20, act_name="tanh", reg_alpha=0.5, seed=42),
   )
   model.fit(data.X_train, data.y_train)
   print(model.score(data.X_test, data.y_test))
   print(model[-1].scores(model[:-1].transform(data.X_test), data.y_test, ("MAE", "RMSE")))

Use ``RvflClassifier`` for class labels. It accepts strings and integers,
and the columns of ``predict_proba`` follow the order of ``classes_``.
For streaming updates, pass the full label set as ``classes`` on the first
``partial_fit`` call.

Gradient-free tuning
====================

``GfoRvflCV`` searches the provided Mealpy bounds with cross-validation
and trains the best estimator on the full training split.

.. code-block:: python

   from graforvfl import Data, GfoRvflCV, IntegerVar
   from sklearn.datasets import load_iris

   X, y = load_iris(return_X_y=True)
   data = Data(X, y)
   data.split_train_test(test_size=0.2, stratify=y, random_state=42)
   search = GfoRvflCV(
       problem_type="classification",
       bounds=[IntegerVar(lb=4, ub=24, name="size_hidden")],
       optim="OriginalWOA",
       optim_params={"epoch": 5, "pop_size": 10},
       cv=3,
       seed=42,
       verbose=False,
   )
   search.fit(data.X_train, data.y_train)
   print(search.best_params)
   print(search.scores(data.X_test, data.y_test, ("AS", "F1S")))

Deep RVFL
=========

``DeepRvflRegressor`` and ``DeepRvflClassifier`` use stacked, fixed random
projections. Their shared readout sees the original features and all hidden
layers. Pass one of these estimators to ``GfoRvflCV`` to tune depth or width.
See the architecture in `Shi et al. (2021) <https://arxiv.org/abs/1907.00350>`_.

.. code-block:: python

   from graforvfl import DeepRvflClassifier, GfoRvflCV, IntegerVar
   from sklearn.datasets import load_iris

   X, y = load_iris(return_X_y=True)
   deep_search = GfoRvflCV(
       problem_type="classification",
       estimator=DeepRvflClassifier(size_hidden=12, reg_alpha=0.1),
       bounds=[IntegerVar(lb=1, ub=4, name="n_layers")],
       optim_params={"epoch": 5, "pop_size": 10},
       seed=42,
       verbose=False,
   )
   deep_search.fit(X, y)
   print(deep_search.best_params)

For fixed projections, the first layer uses ``Wh`` and ``bh``. Later layers
use ``Wh_2``, ``bh_2``, and subsequent numbered keys.

Ensemble deep RVFL
==================

``EnsembleDeepRvflRegressor`` and ``EnsembleDeepRvflClassifier`` fit a separate
readout for each hidden layer. The original features feed all hidden layers and
all readouts. The regressor averages the readout predictions, and the classifier
averages the per-layer softmax probabilities. Both estimators support
``partial_fit``.

.. code-block:: python

   from graforvfl import EnsembleDeepRvflClassifier
   from sklearn.datasets import load_iris

   X, y = load_iris(return_X_y=True)
   classifier = EnsembleDeepRvflClassifier(size_hidden=12, n_layers=3, reg_alpha=0.1, seed=42)
   classifier.partial_fit(X[:75], y[:75], classes=[0, 1, 2])
   classifier.partial_fit(X[75:], y[75:])
   print(classifier.predict_proba(X[:2]))

Streaming with concept drift
============================

``LiteRvflRegressor`` and ``LiteRvflClassifier`` give recent observations
more influence on the readout. The implementation uses the bounded
weighting proposed by `Hu, Liu, and He (2025) <https://arxiv.org/abs/2506.08063>`_.
Pass samples in arrival order. A sample aged by ``k`` observations has
weight ``forgetting_factor ** k``, with a fixed positive ``reg_alpha``.
The estimator retains the weighted statistics, so each update needs only
the new batch. Use ``forgetting_factor=1`` to keep equal weights.

.. code-block:: python

   from graforvfl import LiteRvflRegressor

   model = LiteRvflRegressor(reg_alpha=0.05, forgetting_factor=0.95, seed=42)
   model.partial_fit([[0.5], [1.0], [1.5]], [0.5, 1.0, 1.5])
   model.partial_fit([[0.5], [1.0], [1.5]], [-0.5, -1.0, -1.5])
   print(model.predict([[1.0]]))

Saving results
==============

The trained estimator can export metrics and predictions to CSV and save its
parameters for later use.

.. code-block:: python

   estimator = search.best_estimator
   y_pred = estimator.predict(data.X_test)
   estimator.save_metrics(data.y_test, y_pred, list_metrics=("AS", "F1S"), save_path="history")
   estimator.save_y_predicted(data.X_test, data.y_test, save_path="history")
   estimator.save_model(save_path="history")
   restored = estimator.load_model(load_path="history")

Reproducible experiments
========================

Set ``seed`` on the estimator, search, or comparator, and set
``random_state`` explicitly when splitting data. Record your input order,
package versions, optimizer mode, and worker count alongside the seed. Parallel
settings and numerical libraries can affect floating-point results. Use an epoch
or evaluation limit to reproduce runs that need the same stopping point.

A seeded fit draws from a local generator. The ``rrelu`` activation draws its
negative slope at initialization and reuses it during prediction. A comparator
reuses its trial seeds for each optimizer and includes them in its results.

To fix the random projection for an experiment, provide ``Wh`` with shape
``(size_hidden, n_features)`` and ``bh`` with shape ``(size_hidden,)``. Either
can be omitted to use the configured initializer.

.. code-block:: python

   import numpy as np
   from graforvfl import RvflRegressor
   from sklearn.datasets import load_diabetes

   X, y = load_diabetes(return_X_y=True)
   rng = np.random.default_rng(42)
   model = RvflRegressor(size_hidden=8, reg_alpha=0.1, seed=42)
   model.set_weights({"Wh": rng.normal(size=(8, X.shape[1])), "bh": np.zeros(8)})
   model.fit(X, y)

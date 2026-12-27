import numpy as np

from graforvfl import LiteRvflRegressor


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X = rng.uniform(-1, 1, size=(500, 1))
    y = X[:, 0].copy()
    y[300:] *= -1  # At observation 300 the relationship reverses.

    model = LiteRvflRegressor(reg_alpha=0.05, forgetting_factor=0.95, seed=42)
    model.fit(X[:100], y[:100])
    for start in range(100, len(X), 50):
        batch = slice(start, start + 50)
        error = model.scores(X[batch], y[batch], ("MAE",))["MAE"]
        print(f"Start {start:3d}  MAE before update {error:.3f}")
        model.partial_fit(X[batch], y[batch])

import numpy as np
import pytest
from sklearn.base import clone

from graforvfl import Data, DataTransformer


@pytest.mark.parametrize("lmbda", [None, 0.0, 1.0, 2.0])
def test_yeo_johnson_round_trip_for_positive_and_negative_values(lmbda):
    X = [[-3.0, 7.0], [1.0, 0.0], [-4.0, 10.0]]
    transformer = DataTransformer(("yeo-johnson", "standard"), [{"lmbda": lmbda}, {}])
    fitted = clone(transformer).fit(X)
    np.testing.assert_allclose(fitted.inverse_transform(fitted.transform(X)), X, atol=1e-12)
    with pytest.raises(ValueError, match="Input dimension"):
        fitted.inverse_transform([[1.0]])


def test_data_scale_keeps_one_row_and_non_inplace_split_keeps_data():
    X, y = [[1, 2], [3, 4], [5, 6]], [0, 1, 1]
    data = Data(X, y)
    X_train, X_test, y_train, y_test = data.split_train_test(test_size=1, shuffle=False, inplace=False)
    assert data.X_train is None
    np.testing.assert_array_equal(y_train, [0, 1])
    np.testing.assert_array_equal(y_test, [1])
    assert X_train.shape == (2, 2)
    scaled, transformer = Data.scale(X_test)
    assert scaled.shape == (1, 2)
    np.testing.assert_array_equal(transformer.inverse_transform(scaled), X_test)

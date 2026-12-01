from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.preprocessor import TabularPreprocessor


def test_reported_training_clipping_and_imputation_are_frozen() -> None:
    train = pd.DataFrame({"a": np.arange(100, dtype=float)})
    later = pd.DataFrame({"a": [-1., 500., np.nan]})
    pre = TabularPreprocessor(scale=False).fit(train)
    low, high = pre.low_bounds_.copy(), pre.high_bounds_.copy()
    np.testing.assert_allclose(pre.transform(later).ravel(), [.99, 98.01, 49.5])
    np.testing.assert_array_equal(pre.low_bounds_, low)
    np.testing.assert_array_equal(pre.high_bounds_, high)
    scaled = TabularPreprocessor(scale=True).fit(train)
    mean, scale = scaled.scaler.mean_.copy(), scaled.scaler.scale_.copy()
    np.testing.assert_allclose(scaled.transform(later).ravel(),
                               (np.array([.99, 98.01, 49.5]) - mean) / scale)
    np.testing.assert_array_equal(scaled.scaler.mean_, mean)
    np.testing.assert_array_equal(scaled.scaler.scale_, scale)


def test_preprocessor_fit_transform_shape() -> None:
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [10.0, 20.0, 30.0, 1000.0],
            "c": [0.1, 0.2, np.nan, 0.4],
        }
    )
    pre = TabularPreprocessor(scale=True)
    arr = pre.fit_transform(df)
    assert arr.shape == (4, 3)
    assert np.isfinite(arr).all()


def test_preprocessor_column_guard() -> None:
    df_train = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    df_bad = pd.DataFrame({"a": [5.0, 6.0], "c": [7.0, 8.0]})

    pre = TabularPreprocessor(scale=False)
    pre.fit(df_train)

    try:
        pre.transform(df_bad)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for mismatched columns")

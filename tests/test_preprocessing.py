"""Unit tests for data splitting and preprocessing."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from backend.config import CLASSIFICATION, REGRESSION
from backend.ml.preprocessing import (
    create_preprocessor,
    split_data,
    validate_binary_classification_target,
)


def test_validate_target_accepts_two_classes():
    y = pd.Series(["a", "b", "a", "b"])
    validate_binary_classification_target(y, "target")  # should not raise


@pytest.mark.parametrize("values", [["only"], ["a", "b", "c"]])
def test_validate_target_rejects_non_binary(values):
    y = pd.Series(values * 5)
    with pytest.raises(ValueError):
        validate_binary_classification_target(y, "target")


def test_split_is_stratified_for_classification(imbalanced_classification_df):
    features = ["x1", "x2", "num3"]
    X_train, X_test, y_train, y_test, _, _ = split_data(
        imbalanced_classification_df, "target", features, test_size=0.3, problem_type=CLASSIFICATION
    )
    # Both classes must appear in train and test (stratification guarantees this).
    assert set(y_train.unique()) == {"rare", "common"}
    assert set(y_test.unique()) == {"rare", "common"}
    # Positive-class proportion is preserved within a small tolerance.
    full_ratio = (imbalanced_classification_df["target"] == "rare").mean()
    test_ratio = (y_test == "rare").mean()
    assert abs(full_ratio - test_ratio) < 0.05


def test_split_with_no_test_set(numeric_classification_df):
    features = ["x1", "x2", "num3"]
    X_train, X_test, y_train, y_test, _, _ = split_data(
        numeric_classification_df, "target", features, test_size=0.0, problem_type=CLASSIFICATION
    )
    assert len(X_train) == len(numeric_classification_df)
    assert len(X_test) == 0 and len(y_test) == 0


def test_preprocessor_output_is_dense_with_categoricals():
    """OneHotEncoder must not yield a sparse matrix (would crash SHAP)."""
    df = pd.DataFrame(
        {"num": np.arange(10.0), "cat": ["a", "b"] * 5}
    )
    pre = create_preprocessor(["cat"], ["num"], "StandardScaler", "OneHotEncoder")
    transformed = pre.fit_transform(df)
    assert not sparse.issparse(transformed)


@pytest.mark.parametrize("categorical_encoder", ["OneHotEncoder", "OrdinalEncoder", "passthrough"])
def test_preprocessor_encoder_variants(categorical_encoder):
    df = pd.DataFrame({"num": np.arange(6.0), "cat": ["a", "b", "c", "a", "b", "c"]})
    pre = create_preprocessor(["cat"], ["num"], "StandardScaler", categorical_encoder)
    transformed = pre.fit_transform(df)
    assert transformed.shape[0] == len(df)


def test_regression_split_returns_all_columns():
    df = pd.DataFrame(
        {"n1": np.arange(10.0), "c1": ["x", "y"] * 5, "target": np.arange(10.0)}
    )
    _, _, _, _, categorical, numerical = split_data(
        df, "target", ["n1", "c1"], test_size=0.2, problem_type=REGRESSION
    )
    assert numerical == ["n1"]
    assert categorical == ["c1"]

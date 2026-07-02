"""Data preparation and feature preprocessing."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from backend.config import (
    CLASSIFICATION,
    MAX_CLASSES_FOR_CLASSIFICATION,
    MIN_CLASSES_FOR_CLASSIFICATION,
    RANDOM_SEED,
)
from backend.ml.columns import infer_column_types


def validate_binary_classification_target(y: pd.Series, target_name: str) -> None:
    """Ensure a classification target has exactly two classes.

    Raises:
        ValueError: if the target does not have exactly two unique values.
    """
    n_classes = y.nunique()
    if n_classes < MIN_CLASSES_FOR_CLASSIFICATION:
        raise ValueError(
            f"Target variable '{target_name}' has only {n_classes} unique value(s). "
            f"Binary classification requires exactly {MAX_CLASSES_FOR_CLASSIFICATION} classes."
        )
    if n_classes > MAX_CLASSES_FOR_CLASSIFICATION:
        raise ValueError(
            f"Target variable '{target_name}' has {n_classes} unique values: "
            f"{sorted(y.unique())}. This tool only supports binary classification "
            f"(exactly {MAX_CLASSES_FOR_CLASSIFICATION} classes). "
            "Please preprocess your data to create a binary target variable."
        )


def split_data(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    test_size: float,
    problem_type: str,
    random_seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str], list[str]]:
    """Build train/test splits and infer categorical/numeric feature columns.

    For classification the split is stratified on the target so that class
    proportions are preserved in both partitions (important for imbalanced
    data). Stratification silently falls back to a plain split if a class is
    too small to stratify.

    Returns:
        ``(X_train, X_test, y_train, y_test, categorical_cols, numerical_cols)``.
        When ``test_size`` is 0 the test partitions are empty.
    """
    X = df[feature_columns]
    y = df[target_column]

    if problem_type == CLASSIFICATION:
        validate_binary_classification_target(y, target_column)

    categorical_cols, numerical_cols = infer_column_types(X)

    if test_size and test_size > 0:
        stratify = y if problem_type == CLASSIFICATION else None
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_seed, stratify=stratify
            )
        except ValueError:
            # Stratification can fail when a class has fewer than 2 samples.
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_seed
            )
    else:
        X_train, y_train = X, y
        X_test, y_test = X.iloc[0:0], y.iloc[0:0]

    return X_train, X_test, y_train, y_test, categorical_cols, numerical_cols


def create_preprocessor(
    categorical_cols: list[str],
    numerical_cols: list[str],
    numeric_preprocessor: str = "StandardScaler",
    categorical_preprocessor: str = "OneHotEncoder",
) -> ColumnTransformer:
    """Create a :class:`ColumnTransformer` for the given columns.

    ``OneHotEncoder`` is configured with ``sparse_output=False`` so the
    transformed matrix is always dense. This keeps every downstream consumer
    (SHAP's ``TreeExplainer``, the dependence plot's positional indexing) working
    even when categorical features dominate — a sparse matrix would otherwise
    crash those code paths.
    """
    numeric_transformer = (
        StandardScaler() if numeric_preprocessor == "StandardScaler" else "passthrough"
    )

    if categorical_preprocessor == "OneHotEncoder":
        categorical_transformer = OneHotEncoder(
            handle_unknown="ignore", drop="if_binary", sparse_output=False
        )
    elif categorical_preprocessor == "OrdinalEncoder":
        categorical_transformer = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
    else:  # "passthrough"
        categorical_transformer = "passthrough"

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

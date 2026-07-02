"""High-level training orchestration (framework-agnostic)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from backend.config import CLASSIFICATION, RANDOM_SEED
from backend.ml.models.registry import filter_valid_params, get_model_class
from backend.ml.preprocessing import split_data

# Test-metric keys populated with ``None`` when training uses all data.
_EMPTY_TEST_METRICS = {
    "test_roc_auc": None,
    "test_mse": None,
    "test_r2": None,
    "test_confusion_matrix": None,
    "test_classification_report": None,
}


def train_model(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    model_type: str,
    problem_type: str,
    test_size: float = 0.3,
    param_ranges: dict[str, Any] | None = None,
    n_trials: int | None = None,
    numeric_preprocessor: str = "StandardScaler",
    categorical_preprocessor: str = "OneHotEncoder",
    random_seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train a model end to end and return its results dictionary.

    Raises:
        ValueError: if ``model_type`` is unknown.
    """
    model_class = get_model_class(model_type)
    if model_class is None:
        raise ValueError(f"Unsupported model type: {model_type}")

    X_train, X_test, y_train, y_test, categorical_cols, numerical_cols = split_data(
        df, target_column, feature_columns, test_size, problem_type, random_seed
    )

    if param_ranges:
        param_ranges = filter_valid_params(param_ranges, model_type)

    model = model_class(
        problem_type,
        numeric_preprocessor=numeric_preprocessor,
        categorical_preprocessor=categorical_preprocessor,
        random_seed=random_seed,
    )
    results = model.train(
        X_train, y_train, categorical_cols, numerical_cols, param_ranges, n_trials
    )

    if test_size and test_size > 0:
        results.update(model.evaluate(X_test, y_test))
    else:
        results.update(_EMPTY_TEST_METRICS)

    return results


def build_model_record(
    model_type: str,
    problem_type: str,
    results: dict[str, Any],
    model_id: str,
) -> dict[str, Any]:
    """Create a single tabular record describing a trained model."""
    test_score = (
        results.get("test_roc_auc")
        if problem_type == CLASSIFICATION
        else results.get("test_mse")
    )
    return {
        "Model ID": model_id,
        "Model Type": model_type,
        "Problem Type": "Classification" if problem_type == CLASSIFICATION else "Regression",
        "Trained At": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "CV Score": results["cv_mean_score"],
        "Test Score": test_score,
        "Params": str(results.get("best_params", "N/A")),
        "Best Trial": results.get("best_trial", "N/A"),
    }

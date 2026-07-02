"""Unit tests for model wrappers: guards, regression side, reproducibility."""

import numpy as np
import pytest

from backend.config import (
    CLASSIFICATION,
    DECISION_TREE,
    RANDOM_FOREST,
    REGRESSION,
    XGBOOST,
)
from backend.ml.models import LinearRegressionModel
from backend.ml.training import train_model
from tests.conftest import FAST_DT_GRID, FAST_N_TRIALS


def test_linear_regression_rejects_classification():
    with pytest.raises(ValueError):
        LinearRegressionModel(CLASSIFICATION)


@pytest.mark.slow
@pytest.mark.parametrize("model_type", [RANDOM_FOREST, DECISION_TREE, XGBOOST])
def test_tree_models_train_for_regression(regression_df, model_type):
    kwargs = {"test_size": 0.3}
    if model_type == DECISION_TREE:
        kwargs["param_ranges"] = FAST_DT_GRID
    else:
        kwargs["n_trials"] = FAST_N_TRIALS
    results = train_model(
        regression_df, "target", ["x1", "x2", "cat"], model_type, REGRESSION, **kwargs
    )
    # Regression CV score is reported as a positive MSE.
    assert results["cv_mean_score"] > 0
    assert results["test_mse"] >= 0
    assert "feature_importance" in results


@pytest.mark.slow
def test_reproducible_with_fixed_seed(numeric_classification_df):
    """Same seed -> identical predictions (Optuna sampler + estimators seeded)."""
    features = ["x1", "x2", "num3"]

    def run():
        results = train_model(
            numeric_classification_df, "target", features, RANDOM_FOREST, CLASSIFICATION,
            test_size=0.3, n_trials=3, random_seed=42,
        )
        return results["model"].predict(numeric_classification_df[features])

    np.testing.assert_array_equal(run(), run())

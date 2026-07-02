"""Unit tests for the training orchestration entry point."""

import pytest

from backend.config import CLASSIFICATION, RANDOM_FOREST
from backend.ml.training import train_model
from tests.conftest import FAST_N_TRIALS, NUMERIC_FEATURES


def test_unknown_model_type_raises(numeric_classification_df):
    with pytest.raises(ValueError, match="Unsupported model type"):
        train_model(
            numeric_classification_df,
            "target",
            NUMERIC_FEATURES,
            "Not A Model",
            CLASSIFICATION,
        )


@pytest.mark.slow
def test_training_without_test_set_yields_none_metrics(numeric_classification_df):
    results = train_model(
        numeric_classification_df,
        "target",
        NUMERIC_FEATURES,
        RANDOM_FOREST,
        CLASSIFICATION,
        test_size=0.0,
        n_trials=FAST_N_TRIALS,
    )
    # Training still produces a model + CV score, but no test metrics.
    assert results["model"] is not None
    assert results["cv_mean_score"] is not None
    assert results["test_roc_auc"] is None
    assert results["test_confusion_matrix"] is None

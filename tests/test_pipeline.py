"""End-to-end backend behaviour: training, evaluation, SHAP, persistence."""

from datetime import datetime

import numpy as np
import pytest

from backend.config import (
    CLASSIFICATION,
    DECISION_TREE,
    LINEAR_REGRESSION,
    RANDOM_FOREST,
    REGRESSION,
    XGBOOST,
)
from backend.ml.persistence import list_available_models, save_model
from backend.ml.prediction import ModelPredictor
from backend.ml.shap_analysis import compute_shap_values
from backend.ml.training import build_model_record, train_model
from tests.conftest import FAST_DT_GRID, FAST_N_TRIALS, NUMERIC_FEATURES

pytestmark = pytest.mark.slow


def _train_classifier(df, model_type, features=NUMERIC_FEATURES, test_size=0.3):
    """Train a classifier with the smallest search that still exercises the code."""
    kwargs = {"test_size": test_size}
    if model_type == DECISION_TREE:
        kwargs["param_ranges"] = FAST_DT_GRID
    else:
        kwargs["n_trials"] = FAST_N_TRIALS
    return train_model(df, "target", features, model_type, CLASSIFICATION, **kwargs)


@pytest.mark.parametrize("model_type", [RANDOM_FOREST, DECISION_TREE, XGBOOST])
def test_classification_training_and_metrics(numeric_classification_df, model_type):
    results = _train_classifier(numeric_classification_df, model_type)

    assert 0.0 <= results["cv_mean_score"] <= 1.0
    assert 0.0 <= results["test_roc_auc"] <= 1.0
    # Confusion-matrix labels are the ORIGINAL classes, not encoded 0/1.
    assert set(results["classes"]) == {"No", "Yes"}
    assert results["test_confusion_matrix"].shape == (2, 2)
    # The trained pipeline predicts original string labels for every model.
    preds = results["model"].predict(numeric_classification_df[NUMERIC_FEATURES])
    assert set(np.unique(preds)).issubset({"No", "Yes"})


def test_xgboost_predicts_original_labels(numeric_classification_df):
    """Regression test for the label-encoding bug: XGBoost must not leak 0/1."""
    results = _train_classifier(numeric_classification_df, XGBOOST)
    preds = results["model"].predict(numeric_classification_df[NUMERIC_FEATURES])
    assert set(np.unique(preds)) <= {"No", "Yes"}
    assert list(results["model"].classes_) == ["No", "Yes"]


@pytest.mark.parametrize("model_type", [RANDOM_FOREST, XGBOOST])
def test_shap_on_categorical_heavy_data(categorical_heavy_classification_df, model_type):
    """Regression test for the sparse-matrix SHAP crash."""
    features = [c for c in categorical_heavy_classification_df.columns if c != "target"]
    results = _train_classifier(categorical_heavy_classification_df, model_type, features=features)

    model = results["model"]
    shap_results = compute_shap_values(
        model.named_steps["estimator"],
        categorical_heavy_classification_df[features],
        model.named_steps["preprocessor"],
        features,
        CLASSIFICATION,
    )
    shap_values = shap_results["shap_values"]
    assert shap_values.ndim == 2
    assert shap_values.shape[0] == len(categorical_heavy_classification_df)
    assert not shap_results["feature_importance"].empty


def test_linear_regression_uses_real_cv_and_reports_r2(regression_df):
    results = train_model(
        regression_df, "target", ["x1", "x2", "cat"], LINEAR_REGRESSION, REGRESSION, test_size=0.3
    )
    assert results["cv_mean_score"] > 0  # positive MSE
    assert "train_r2" in results and "test_r2" in results
    assert results["train_r2"] > 0.8  # strong linear signal by construction


def test_persistence_roundtrip(tmp_path, numeric_classification_df):
    results = _train_classifier(numeric_classification_df, RANDOM_FOREST)
    models_dir = tmp_path / "ml_models"
    path = save_model(
        results["model"], RANDOM_FOREST, CLASSIFICATION, datetime(2024, 1, 1), models_dir=models_dir
    )
    assert path.suffix == ".joblib"

    available = list_available_models(CLASSIFICATION, models_dir=models_dir)
    assert len(available) == 1

    predictor = ModelPredictor(models_dir=models_dir)
    predictor.load_model(available[0], CLASSIFICATION)
    preds = predictor.predict(numeric_classification_df[NUMERIC_FEATURES])
    assert set(np.unique(preds)) <= {"No", "Yes"}
    assert predictor.predict_proba(numeric_classification_df[NUMERIC_FEATURES]).shape == (
        len(numeric_classification_df),
        2,
    )


def test_build_model_record_shape(numeric_classification_df):
    results = _train_classifier(numeric_classification_df, RANDOM_FOREST)
    record = build_model_record(RANDOM_FOREST, CLASSIFICATION, results, "Model_1")
    assert record["Model ID"] == "Model_1"
    assert record["Problem Type"] == "Classification"
    assert record["Test Score"] is not None

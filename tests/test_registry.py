"""Unit tests for the model registry."""

from backend.config import (
    CLASSIFICATION,
    DECISION_TREE,
    LINEAR_REGRESSION,
    RANDOM_FOREST,
    REGRESSION,
    XGBOOST,
)
from backend.ml.models import LinearRegressionModel, RandomForestModel
from backend.ml.models.registry import available_models, filter_valid_params, get_model_class


def test_get_model_class_known_and_unknown():
    assert get_model_class(RANDOM_FOREST) is RandomForestModel
    assert get_model_class(LINEAR_REGRESSION) is LinearRegressionModel
    assert get_model_class("Nonexistent") is None


def test_available_models_excludes_linear_regression_for_classification():
    classification_models = available_models(CLASSIFICATION)
    assert LINEAR_REGRESSION not in classification_models
    assert set(classification_models) == {RANDOM_FOREST, DECISION_TREE, XGBOOST}

    regression_models = available_models(REGRESSION)
    assert LINEAR_REGRESSION in regression_models


def test_filter_valid_params_drops_unknown_keys():
    params = {"n_estimators": 100, "max_depth": 5, "bogus_param": 1}
    filtered = filter_valid_params(params, RANDOM_FOREST)
    assert filtered == {"n_estimators": 100, "max_depth": 5}


def test_filter_valid_params_linear_regression_has_none():
    assert filter_valid_params({"anything": 1}, LINEAR_REGRESSION) == {}

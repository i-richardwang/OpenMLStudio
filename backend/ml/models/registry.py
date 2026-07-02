"""Registry mapping model names to their implementations and valid parameters."""

from __future__ import annotations

from typing import Any

from backend.config import (
    CLASSIFICATION,
    DECISION_TREE,
    LINEAR_REGRESSION,
    RANDOM_FOREST,
    XGBOOST,
)
from backend.ml.models.base import BaseModel
from backend.ml.models.decision_tree import DecisionTreeModel
from backend.ml.models.linear_regression import LinearRegressionModel
from backend.ml.models.random_forest import RandomForestModel
from backend.ml.models.xgboost_model import XGBoostModel

MODEL_REGISTRY: dict[str, type[BaseModel]] = {
    RANDOM_FOREST: RandomForestModel,
    DECISION_TREE: DecisionTreeModel,
    XGBOOST: XGBoostModel,
    LINEAR_REGRESSION: LinearRegressionModel,
}

# Hyper-parameters each model accepts; anything else the UI sends is dropped.
VALID_PARAMS: dict[str, list[str]] = {
    RANDOM_FOREST: [
        "n_estimators",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "max_features",
    ],
    DECISION_TREE: [
        "estimator__max_depth",
        "estimator__min_samples_split",
        "estimator__min_samples_leaf",
        "estimator__max_leaf_nodes",
    ],
    XGBOOST: [
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
        "reg_alpha",
        "reg_lambda",
    ],
    LINEAR_REGRESSION: [],
}


def get_model_class(model_type: str) -> type[BaseModel] | None:
    """Return the model class for a model name, or ``None`` if unknown."""
    return MODEL_REGISTRY.get(model_type)


def available_models(problem_type: str) -> list[str]:
    """List models usable for a problem type (Linear Regression is regression-only)."""
    models = list(MODEL_REGISTRY.keys())
    if problem_type == CLASSIFICATION:
        models.remove(LINEAR_REGRESSION)
    return models


def filter_valid_params(params: dict[str, Any], model_type: str) -> dict[str, Any]:
    """Drop any parameters not accepted by the given model."""
    valid = VALID_PARAMS.get(model_type, [])
    return {key: value for key, value in params.items() if key in valid}

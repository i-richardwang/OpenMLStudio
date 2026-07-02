"""Random Forest model (Optuna-tuned)."""

from __future__ import annotations

from typing import Any

import optuna
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from backend.config import (
    CLASSIFICATION,
    DEFAULT_RF_N_TRIALS,
    DEFAULT_RF_PARAM_RANGES,
    RANDOM_FOREST,
)
from backend.ml.models.base import OptunaSearchModel


class RandomForestModel(OptunaSearchModel):
    """Random Forest for binary classification or regression."""

    name = RANDOM_FOREST
    default_param_ranges = DEFAULT_RF_PARAM_RANGES
    default_n_trials = DEFAULT_RF_N_TRIALS

    def _suggest_params(self, trial: optuna.Trial, ranges: dict[str, Any]) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", ranges["n_estimators"][0], ranges["n_estimators"][1]
            ),
            "max_depth": trial.suggest_int(
                "max_depth", ranges["max_depth"][0], ranges["max_depth"][1]
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split",
                ranges["min_samples_split"][0],
                ranges["min_samples_split"][1],
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf",
                ranges["min_samples_leaf"][0],
                ranges["min_samples_leaf"][1],
            ),
            "max_features": trial.suggest_categorical("max_features", ranges["max_features"]),
        }

    def _make_estimator(self, params: dict[str, Any]) -> Any:
        if self.problem_type == CLASSIFICATION:
            return RandomForestClassifier(**params, random_state=self.random_seed)
        return RandomForestRegressor(**params, random_state=self.random_seed)

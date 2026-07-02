"""XGBoost model (Optuna-tuned) with label-preserving classification."""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor

from backend.config import (
    CLASSIFICATION,
    DEFAULT_XGB_N_TRIALS,
    DEFAULT_XGB_PARAM_RANGES,
    XGBOOST,
)
from backend.ml.models.base import OptunaSearchModel


class LabelEncodedXGBClassifier(BaseEstimator, ClassifierMixin):
    """XGBoost classifier that transparently preserves the original labels.

    ``XGBClassifier`` only accepts integer class labels in ``0..n-1``. Rather
    than encoding the target upstream (which leaks ``0/1`` labels into
    predictions, the confusion matrix and every saved model), this wrapper owns
    the :class:`LabelEncoder`: it encodes on ``fit`` and decodes on ``predict``,
    exposing ``classes_`` in the original label space. Because the encoder lives
    inside the estimator, a persisted pipeline round-trips the user's real
    labels without any external mapping.

    Parameters are stored verbatim in a single ``params`` argument (never
    mutated in ``__init__``) so the estimator stays clone-safe for
    scikit-learn's cross-validation machinery.
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        # Store the argument unchanged (no ``or {}``) so scikit-learn's
        # ``clone`` round-trips this estimator exactly; ``fit`` handles ``None``.
        self.params = params

    def fit(self, X: Any, y: Any) -> LabelEncodedXGBClassifier:
        self._encoder = LabelEncoder()
        y_encoded = self._encoder.fit_transform(y)
        self.classes_ = self._encoder.classes_
        self._model = XGBClassifier(**(self.params or {}))
        self._model.fit(X, y_encoded)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self._encoder.inverse_transform(self._model.predict(X))

    def predict_proba(self, X: Any) -> np.ndarray:
        # Column j corresponds to ``self.classes_[j]`` by construction.
        return self._model.predict_proba(X)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Feature importances from the underlying XGBoost model."""
        return self._model.feature_importances_

    @property
    def inner_model_(self) -> XGBClassifier:
        """The underlying tree model, for SHAP's ``TreeExplainer``."""
        return self._model


class XGBoostModel(OptunaSearchModel):
    """XGBoost for binary classification or regression."""

    name = XGBOOST
    default_param_ranges = DEFAULT_XGB_PARAM_RANGES
    default_n_trials = DEFAULT_XGB_N_TRIALS

    def _suggest_params(self, trial: optuna.Trial, ranges: dict[str, Any]) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", ranges["n_estimators"][0], ranges["n_estimators"][1]
            ),
            "max_depth": trial.suggest_int(
                "max_depth", ranges["max_depth"][0], ranges["max_depth"][1]
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                ranges["learning_rate"][0],
                ranges["learning_rate"][1],
                log=True,
            ),
            "subsample": trial.suggest_float(
                "subsample", ranges["subsample"][0], ranges["subsample"][1]
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                ranges["colsample_bytree"][0],
                ranges["colsample_bytree"][1],
            ),
            "min_child_weight": trial.suggest_int(
                "min_child_weight",
                ranges["min_child_weight"][0],
                ranges["min_child_weight"][1],
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", ranges["reg_alpha"][0], ranges["reg_alpha"][1]
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", ranges["reg_lambda"][0], ranges["reg_lambda"][1]
            ),
        }

    def _make_estimator(self, params: dict[str, Any]) -> Any:
        if self.problem_type == CLASSIFICATION:
            return LabelEncodedXGBClassifier(
                {**params, "random_state": self.random_seed, "eval_metric": "logloss"}
            )
        return XGBRegressor(**params, random_state=self.random_seed, eval_metric="rmse")

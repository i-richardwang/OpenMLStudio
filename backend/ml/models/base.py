"""Common base classes for all model wrappers."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import optuna
import pandas as pd
from optuna.samplers import TPESampler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from backend.config import CV_FOLDS, RANDOM_SEED, REGRESSION
from backend.ml.evaluation import compute_feature_importance, cv_scoring, evaluate_model
from backend.ml.preprocessing import create_preprocessor

# Optuna is noisy at INFO; keep its per-trial logs out of the app output.
optuna.logging.set_verbosity(optuna.logging.WARNING)

# (fitted_pipeline, best_params, cv_mean_score, best_trial_number). The trial
# number is 1-based (or ``None`` for models without an iterative search).
SearchResult = tuple[Pipeline, dict[str, Any], float, int | None]


class BaseModel(ABC):
    """Uniform interface for training, evaluating and interpreting a model.

    Concrete subclasses implement :meth:`_search`, which is responsible for
    finding the best pipeline (preprocessor + estimator) and returning it fitted
    alongside its parameters and cross-validation score.
    """

    #: Human-readable model name (matches the value shown in the UI).
    name: str = ""
    #: Fallback search space used when the caller passes ``None``.
    default_param_ranges: dict[str, Any] = {}

    def __init__(
        self,
        problem_type: str,
        numeric_preprocessor: str = "StandardScaler",
        categorical_preprocessor: str = "OneHotEncoder",
        random_seed: int = RANDOM_SEED,
    ) -> None:
        self.problem_type = problem_type
        self.numeric_preprocessor = numeric_preprocessor
        self.categorical_preprocessor = categorical_preprocessor
        self.random_seed = random_seed
        self.model: Pipeline | None = None
        self.logger = logging.getLogger(self.__class__.__name__)

    # -- interface ---------------------------------------------------------- #

    @abstractmethod
    def _search(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        preprocessor: ColumnTransformer,
        param_ranges: dict[str, Any],
        n_trials: int | None,
    ) -> SearchResult:
        """Find, fit and return the best pipeline.

        Returns:
            ``(fitted_pipeline, best_params, cv_mean_score, best_trial)`` where
            ``best_trial`` is ``None`` for models without an iterative search.
            ``cv_mean_score`` is already expressed as a positive number.
        """

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        categorical_cols: list[str],
        numerical_cols: list[str],
        param_ranges: dict[str, Any] | None = None,
        n_trials: int | None = None,
    ) -> dict[str, Any]:
        """Train the model and return a results dictionary."""
        self.logger.info("Training %s (%s)", self.name, self.problem_type)
        preprocessor = create_preprocessor(
            categorical_cols,
            numerical_cols,
            self.numeric_preprocessor,
            self.categorical_preprocessor,
        )
        param_ranges = param_ranges or self.default_param_ranges

        pipeline, best_params, cv_mean_score, best_trial = self._search(
            X_train, y_train, preprocessor, param_ranges, n_trials
        )
        self.model = pipeline

        results: dict[str, Any] = {
            "model": self.model,
            "feature_importance": self.get_feature_importance(),
            "cv_mean_score": cv_mean_score,
            "best_params": best_params,
        }
        if best_trial is not None:
            results["best_trial"] = best_trial

        self.logger.info("Finished training %s. CV score: %.4f", self.name, cv_mean_score)
        return results

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
        """Evaluate the fitted pipeline on a held-out test set."""
        return evaluate_model(self.model, X_test, y_test, self.problem_type)

    def get_feature_importance(self) -> pd.Series:
        """Return feature importances from the fitted pipeline."""
        return compute_feature_importance(
            self.model.named_steps["estimator"],
            self.model.named_steps["preprocessor"],
        )

    # -- shared helpers ----------------------------------------------------- #

    def _cross_val_mean(self, pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
        """Raw mean cross-validation score (kept signed for optimisation).

        The inner CV runs on all cores while the outer hyper-parameter search
        stays single-threaded, avoiding the CPU over-subscription that nested
        ``n_jobs=-1`` calls would otherwise cause.
        """
        scores = cross_val_score(
            pipeline, X, y, cv=CV_FOLDS, scoring=cv_scoring(self.problem_type), n_jobs=-1
        )
        return float(np.mean(scores))

    def _as_positive_score(self, score: float) -> float:
        """Regression CV uses negative MSE; report it as a positive number."""
        return abs(score) if self.problem_type == REGRESSION else score


class OptunaSearchModel(BaseModel):
    """Base class for models tuned with Optuna (TPE) hyper-parameter search."""

    #: Default number of trials when the caller does not specify one.
    default_n_trials: int = 100

    @abstractmethod
    def _suggest_params(self, trial: optuna.Trial, ranges: dict[str, Any]) -> dict[str, Any]:
        """Sample a hyper-parameter set from the search space."""

    @abstractmethod
    def _make_estimator(self, params: dict[str, Any]) -> Any:
        """Instantiate the underlying estimator for the given parameters."""

    def _search(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        preprocessor: ColumnTransformer,
        param_ranges: dict[str, Any],
        n_trials: int | None,
    ) -> SearchResult:
        n_trials = n_trials or self.default_n_trials

        def objective(trial: optuna.Trial) -> float:
            params = self._suggest_params(trial, param_ranges)
            pipeline = Pipeline(
                steps=[("preprocessor", preprocessor), ("estimator", self._make_estimator(params))]
            )
            return self._cross_val_mean(pipeline, X_train, y_train)

        # Both roc_auc and neg_mse are "higher is better", so we always maximise.
        study = optuna.create_study(
            direction="maximize", sampler=TPESampler(seed=self.random_seed)
        )
        # Sequential trials keep the TPE sampler deterministic and reproducible.
        study.optimize(objective, n_trials=n_trials, n_jobs=1)

        best_params = study.best_params
        best_pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("estimator", self._make_estimator(best_params)),
            ]
        )
        best_pipeline.fit(X_train, y_train)

        cv_mean_score = self._as_positive_score(study.best_value)
        # Report the winning trial as 1-based; Optuna numbers trials from 0.
        best_trial = study.best_trial.number + 1
        return best_pipeline, best_params, cv_mean_score, best_trial

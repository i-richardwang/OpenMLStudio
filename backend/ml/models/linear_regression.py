"""Linear Regression model (no hyper-parameter search)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from backend.config import CV_FOLDS, LINEAR_REGRESSION, REGRESSION
from backend.ml.models.base import BaseModel, SearchResult


class LinearRegressionModel(BaseModel):
    """Ordinary least squares regression (regression tasks only)."""

    name = LINEAR_REGRESSION

    def __init__(self, problem_type: str, *args: Any, **kwargs: Any) -> None:
        if problem_type != REGRESSION:
            raise ValueError(
                "LinearRegressionModel only supports regression tasks. "
                "For binary classification use Random Forest, Decision Tree, or XGBoost."
            )
        super().__init__(problem_type, *args, **kwargs)

    def _search(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        preprocessor: ColumnTransformer,
        param_ranges: dict[str, Any],  # unused
        n_trials: int | None,  # unused
    ) -> SearchResult:
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("estimator", LinearRegression())]
        )
        # Compute a real cross-validated MSE so this model's score is directly
        # comparable to the tree models when selecting the "best" model.
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=CV_FOLDS, scoring="neg_mean_squared_error", n_jobs=-1
        )
        cv_mean_score = self._as_positive_score(float(np.mean(cv_scores)))

        pipeline.fit(X_train, y_train)
        return pipeline, {}, cv_mean_score, None

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        categorical_cols: list[str],
        numerical_cols: list[str],
        param_ranges: dict[str, Any] | None = None,
        n_trials: int | None = None,
    ) -> dict[str, Any]:
        """Train and add the train-set MSE/R² diagnostics specific to OLS."""
        results = super().train(
            X_train, y_train, categorical_cols, numerical_cols, param_ranges, n_trials
        )

        # Report training-fit diagnostics that are specific to linear regression.
        y_train_pred = self.model.predict(X_train)
        results["train_mse"] = float(np.mean((np.asarray(y_train) - y_train_pred) ** 2))
        results["train_r2"] = float(self.model.score(X_train, y_train))
        return results

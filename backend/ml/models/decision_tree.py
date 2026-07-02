"""Decision Tree model (GridSearchCV-tuned)."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from backend.config import CLASSIFICATION, CV_FOLDS, DECISION_TREE, DEFAULT_DT_PARAM_GRID
from backend.ml.evaluation import cv_scoring
from backend.ml.models.base import BaseModel, SearchResult


class DecisionTreeModel(BaseModel):
    """Decision Tree for binary classification or regression."""

    name = DECISION_TREE
    default_param_ranges = DEFAULT_DT_PARAM_GRID

    def _search(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        preprocessor: ColumnTransformer,
        param_ranges: dict[str, Any],
        n_trials: int | None,  # unused: grid search is exhaustive
    ) -> SearchResult:
        if self.problem_type == CLASSIFICATION:
            estimator = DecisionTreeClassifier(random_state=self.random_seed)
        else:
            estimator = DecisionTreeRegressor(random_state=self.random_seed)

        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("estimator", estimator)])
        search = GridSearchCV(
            pipeline,
            param_ranges,
            cv=CV_FOLDS,
            scoring=cv_scoring(self.problem_type),
            n_jobs=-1,
        )
        search.fit(X_train, y_train)

        cv_mean_score = self._as_positive_score(search.best_score_)
        return search.best_estimator_, search.best_params_, cv_mean_score, None

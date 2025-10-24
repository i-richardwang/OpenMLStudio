import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from typing import List, Dict, Any, Tuple
import logging

from backend.analysis.model_utils import (
    BaseModel,
    create_preprocessor,
    evaluate_model,
    get_feature_importance,
)


class DecisionTreeModel(BaseModel):
    """
    Decision Tree model wrapper for binary classification and regression.
    
    For classification tasks, only binary (2-class) problems are supported.
    Multi-class classification is not supported.
    """

    def __init__(self, problem_type: str):
        super().__init__(problem_type)
        self.numeric_preprocessor = "StandardScaler"
        self.categorical_preprocessor = "OneHotEncoder"
        self.logger = logging.getLogger(__name__)

    def optimize(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        categorical_cols: List[str],
        numerical_cols: List[str],
        param_grid: Dict[str, Any],
        n_trials: int,
    ) -> Tuple[Pipeline, Dict[str, Any], float, None]:
        """
        Optimize Decision Tree hyperparameters

        Args:
            X_train: training features
            y_train: training labels
            categorical_cols: categorical column names
            numerical_cols: numerical column names
            param_grid: parameter grid
            n_trials: unused (kept for API compatibility)

        Returns:
            Tuple[Pipeline, Dict[str, Any], float, None]:
            best pipeline, best params, best score, None (no trials for grid search)
        """
        self.logger.info("Start Decision Tree hyperparameter optimization")
        preprocessor = create_preprocessor(
            categorical_cols,
            numerical_cols,
            self.numeric_preprocessor,
            self.categorical_preprocessor,
        )

        if self.problem_type == "classification":
            dt = DecisionTreeClassifier(random_state=42)
            scoring = "roc_auc"
        else:
            dt = DecisionTreeRegressor(random_state=42)
            scoring = "neg_mean_squared_error"

        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("estimator", dt)])

        grid_search = GridSearchCV(
            pipeline, param_grid, cv=5, scoring=scoring, n_jobs=-1
        )
        grid_search.fit(X_train, y_train)

        self.logger.info(f"Decision Tree hyperparameter optimization finished. Best score: {grid_search.best_score_}")
        return (
            grid_search.best_estimator_,
            grid_search.best_params_,
            grid_search.best_score_,
            None,  # decision tree uses grid search; no trials
        )

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        categorical_cols: List[str],
        numerical_cols: List[str],
        param_ranges: Dict[str, Any] = None,
        n_trials: int = 100,
        numeric_preprocessor: str = "StandardScaler",
        categorical_preprocessor: str = "OneHotEncoder",
    ) -> Dict[str, Any]:
        """
        Train Decision Tree model

        Args:
            X_train: training features
            y_train: training labels
            categorical_cols: categorical column names
            numerical_cols: numerical column names
            param_ranges: parameter grid (for decision tree)
            n_trials: unused (kept for API compatibility)
            numeric_preprocessor: numeric preprocessing method
            categorical_preprocessor: categorical preprocessing method

        Returns:
            Dict[str, Any]: training results
        """
        self.logger.info("Start Decision Tree training")
        self.numeric_preprocessor = numeric_preprocessor
        self.categorical_preprocessor = categorical_preprocessor

        default_param_grid = {
            "estimator__max_depth": [2, 4, 6, 8, 10, None],
            "estimator__min_samples_split": [2, 5, 10],
            "estimator__min_samples_leaf": [1, 2, 4],
            "estimator__max_leaf_nodes": [10, 20, 30, None],
        }

        # If param_ranges provided, update defaults
        if param_ranges:
            default_param_grid.update(param_ranges)

        param_grid = default_param_grid

        best_pipeline, best_params, cv_mean_score, _ = self.optimize(
            X_train, y_train, categorical_cols, numerical_cols, param_grid, n_trials
        )

        self.model = best_pipeline

        results = {
            "model": self.model,
            "feature_importance": self.get_feature_importance(),
            "cv_mean_score": cv_mean_score,
            "best_params": best_params,
        }

        # For regression, CV score is negative MSE; take absolute value
        if self.problem_type == "regression":
            results["cv_mean_score"] = abs(results["cv_mean_score"])

        self.logger.info("Decision Tree training finished")
        return results

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """
        Evaluate Decision Tree model

        Args:
            X_test: test features
            y_test: test labels

        Returns:
            Dict[str, Any]: evaluation metrics
        """
        self.logger.info("Start Decision Tree evaluation")
        return evaluate_model(self.model, X_test, y_test, self.problem_type)

    def get_feature_importance(self) -> pd.Series:
        """
        Get feature importance

        Returns:
            pd.Series: feature importance
        """
        return get_feature_importance(
            self.model.named_steps["estimator"],
            self.model.named_steps["preprocessor"],
        )

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from typing import List, Dict, Any, Tuple
import logging

from backend.analysis.model_utils import (
    BaseModel,
    create_preprocessor,
    evaluate_model,
    get_feature_importance,
)


class LinearRegressionModel(BaseModel):
    """
    Linear Regression model wrapper for regression tasks only.
    
    This model does not support classification problems.
    Use Random Forest, Decision Tree, or XGBoost for binary classification.
    """

    def __init__(self, problem_type: str):
        if problem_type != "regression":
            raise ValueError(
                "LinearRegressionModel only supports regression tasks. "
                "For binary classification, use Random Forest, Decision Tree, or XGBoost."
            )
        super().__init__(problem_type)
        self.logger = logging.getLogger(__name__)
        self.numeric_preprocessor = "StandardScaler"
        self.categorical_preprocessor = "OneHotEncoder"

    def optimize(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        categorical_cols: List[str],
        numerical_cols: List[str],
        param_ranges: Dict[str, Any],
        n_trials: int,
    ) -> Tuple[Pipeline, Dict[str, Any], float, int]:
        """
        Linear Regression does not require hyperparameter optimization.

        Returns:
            Tuple[None, None, None, None]: placeholder values to satisfy the interface
        """
        return None, None, None, None

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        categorical_cols: List[str],
        numerical_cols: List[str],
        param_ranges: Dict[str, Any] = None,
        n_trials: int = None,
        numeric_preprocessor: str = "StandardScaler",
        categorical_preprocessor: str = "OneHotEncoder",
    ) -> Dict[str, Any]:
        """
        Train a Linear Regression model.

        Args:
            X_train: training features
            y_train: training labels
            categorical_cols: categorical column names
            numerical_cols: numerical column names
            param_ranges: unused
            n_trials: unused
            numeric_preprocessor: numeric preprocessing method
            categorical_preprocessor: categorical preprocessing method

        Returns:
            Dict[str, Any]: results dictionary
        """
        self.logger.info("Start Linear Regression training")
        self.numeric_preprocessor = numeric_preprocessor
        self.categorical_preprocessor = categorical_preprocessor

        preprocessor = create_preprocessor(
            categorical_cols,
            numerical_cols,
            self.numeric_preprocessor,
            self.categorical_preprocessor,
        )
        model = LinearRegression()
        self.model = Pipeline(
            steps=[("preprocessor", preprocessor), ("estimator", model)]
        )

        # Fit on all training data
        self.model.fit(X_train, y_train)

        # Compute training MSE and R²
        y_train_pred = self.model.predict(X_train)
        train_mse = np.mean((y_train - y_train_pred) ** 2)
        train_r2 = self.model.score(X_train, y_train)

        self.logger.info(f"Train MSE: {train_mse}, R²: {train_r2}")

        results = {
            "model": self.model,
            "feature_importance": self.get_feature_importance(),
            "train_mse": train_mse,
            "train_r2": train_r2,
        }

        # Add coefficients and intercept
        linear_model = self.model.named_steps["estimator"]
        coefficients = linear_model.coef_
        feature_names = self.model.named_steps["preprocessor"].get_feature_names_out()
        # Flatten and align defensively
        if hasattr(coefficients, "ndim") and coefficients.ndim > 1:
            if coefficients.shape[0] == 1:
                coefficients = coefficients.ravel()
            else:
                coefficients = coefficients.flatten()
        if len(coefficients) != len(feature_names):
            min_len = min(len(coefficients), len(feature_names))
            coefficients = coefficients[:min_len]
            feature_names = feature_names[:min_len]
        results["coefficients"] = pd.Series(coefficients, index=feature_names)
        results["intercept"] = linear_model.intercept_

        # To keep interface consistent with other models, mirror train_mse as cv_mean_score
        results["cv_mean_score"] = train_mse

        return results

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """
        Evaluate Linear Regression model.

        Args:
            X_test: test features
            y_test: test labels

        Returns:
            Dict[str, Any]: evaluation metrics
        """
        self.logger.info("Start model evaluation")
        return evaluate_model(self.model, X_test, y_test, self.problem_type)

    def get_feature_importance(self) -> pd.Series:
        """
        Get feature importance (absolute coefficients).

        Returns:
            pd.Series: feature importance
        """
        linear_model = self.model.named_steps["estimator"]
        feature_names = self.model.named_steps["preprocessor"].get_feature_names_out()
        importance = np.abs(linear_model.coef_)
        return pd.Series(importance, index=feature_names).sort_values(ascending=False)

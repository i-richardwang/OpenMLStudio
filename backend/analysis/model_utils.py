import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix,
    mean_squared_error,
    r2_score,
)
from typing import List, Dict, Any, Tuple
import joblib
from datetime import datetime
import os
from abc import ABC, abstractmethod

from backend.analysis.model_predictor import ModelPredictor
from backend.config import (
    RANDOM_SEED,
    MIN_CLASSES_FOR_CLASSIFICATION,
    MAX_CLASSES_FOR_CLASSIFICATION,
)


def validate_binary_classification_target(y: pd.Series, target_name: str) -> None:
    """
    Validate that the target variable is suitable for binary classification.

    Args:
        y: target variable series
        target_name: name of the target column

    Raises:
        ValueError: if target has more or less than 2 unique values
    """
    n_classes = y.nunique()
    if n_classes < MIN_CLASSES_FOR_CLASSIFICATION:
        raise ValueError(
            f"Target variable '{target_name}' has only {n_classes} unique value(s). "
            f"Binary classification requires exactly {MAX_CLASSES_FOR_CLASSIFICATION} classes."
        )
    if n_classes > MAX_CLASSES_FOR_CLASSIFICATION:
        unique_values = sorted(y.unique())
        raise ValueError(
            f"Target variable '{target_name}' has {n_classes} unique values: {unique_values}. "
            f"This tool only supports binary classification (exactly {MAX_CLASSES_FOR_CLASSIFICATION} classes). "
            "Please preprocess your data to create a binary target variable."
        )


class BaseModel(ABC):
    """Base model class providing a common interface for all models"""

    def __init__(self, problem_type: str):
        self.problem_type = problem_type
        self.model = None
        self.preprocessor = None

    @abstractmethod
    def optimize(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        categorical_cols: List[str],
        numerical_cols: List[str],
        param_ranges: Dict[str, Any],
        n_trials: int,
    ) -> Tuple[Pipeline, Dict[str, Any], float, int]:
        """Optimize model hyperparameters"""
        pass

    @abstractmethod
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
        """Train the model"""
        pass

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Evaluate model performance"""
        return evaluate_model(self.model, X_test, y_test, self.problem_type)

    def get_feature_importance(self) -> pd.Series:
        """Get feature importance"""
        return get_feature_importance(
            self.model.named_steps["estimator"],
            self.model.named_steps["preprocessor"],
        )


def prepare_data(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: List[str],
    test_size: float = 0.3,
    problem_type: str = "classification",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str], List[str]]:
    """
    Prepare train/test splits and infer categorical/numeric columns.

    Args:
        df: original dataframe
        target_column: target column name
        feature_columns: list of feature column names
        test_size: test set proportion
        problem_type: 'classification' or 'regression'

    Returns:
        X_train, X_test, y_train, y_test, categorical_cols, numerical_cols

    Raises:
        ValueError: if classification target is not binary
    """
    X = df[feature_columns]
    y = df[target_column]

    # Validate binary classification requirement
    if problem_type == "classification":
        validate_binary_classification_target(y, target_column)

    if test_size > 0:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_SEED
        )
    else:
        X_train, y_train = X, y
        X_test, y_test = pd.DataFrame(), pd.Series()

    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    return X_train, X_test, y_train, y_test, categorical_cols, numerical_cols


def create_preprocessor(
    categorical_cols: List[str],
    numerical_cols: List[str],
    numeric_preprocessor: str = "StandardScaler",
    categorical_preprocessor: str = "OneHotEncoder",
) -> ColumnTransformer:
    """
    Create a ColumnTransformer preprocessor.

    Args:
        categorical_cols: categorical column names
        numerical_cols: numerical column names
        numeric_preprocessor: numeric preprocessing method
        categorical_preprocessor: categorical preprocessing method

    Returns:
        ColumnTransformer preprocessor
    """
    numeric_transformer = (
        StandardScaler() if numeric_preprocessor == "StandardScaler" else "passthrough"
    )

    if categorical_preprocessor == "OneHotEncoder":
        categorical_transformer = OneHotEncoder(
            handle_unknown="ignore", drop="if_binary"
        )
    elif categorical_preprocessor == "OrdinalEncoder":
        categorical_transformer = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
    else:  # 'passthrough'
        categorical_transformer = "passthrough"

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )


def evaluate_model(
    model: Any, X_test: pd.DataFrame, y_test: pd.Series, problem_type: str
) -> Dict[str, Any]:
    """
    Evaluate model performance.

    Args:
        model: trained model
        X_test: test features
        y_test: test labels
        problem_type: 'classification' or 'regression'

    Returns:
        dict of evaluation metrics
    """
    y_test_pred = model.predict(X_test)

    if problem_type == "classification":
        y_test_pred_proba = model.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_test_pred)
        # Derive class labels in the same ordering used by confusion_matrix (sorted unique labels)
        classes = sorted(list(set(pd.Series(y_test).unique()).union(set(pd.Series(y_test_pred).unique()))))
        return {
            "test_roc_auc": roc_auc_score(y_test, y_test_pred_proba),
            "test_confusion_matrix": cm,
            "test_classification_report": classification_report(y_test, y_test_pred),
            "classes": classes,
        }
    else:  # regression
        mse = mean_squared_error(y_test, y_test_pred)
        r2 = r2_score(y_test, y_test_pred)
        return {
            "test_mse": mse,
            "test_r2": r2,
            "y_test": y_test,
            "y_pred": y_test_pred,
        }


def get_feature_importance(model: Any, preprocessor: ColumnTransformer) -> pd.Series:
    """
    Compute feature importance.

    Args:
        model: trained estimator
        preprocessor: fitted preprocessor

    Returns:
        pandas Series of feature importances
    """
    feature_names = preprocessor.get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        feature_importance = pd.Series(
            model.feature_importances_,
            index=feature_names,
        ).sort_values(ascending=False)
    elif hasattr(model, "coef_"):
        coefficients = model.coef_
        # Flatten coefficients if shape is (1, n_features)
        if hasattr(coefficients, "ndim") and coefficients.ndim > 1:
            if coefficients.shape[0] == 1:
                coefficients = coefficients.ravel()
            else:
                # Fallback: align to common length to avoid crashing UI
                coefficients = coefficients.flatten()
        # Align lengths defensively
        if len(coefficients) != len(feature_names):
            min_len = min(len(coefficients), len(feature_names))
            coefficients = coefficients[:min_len]
            feature_names = feature_names[:min_len]
        feature_importance = pd.Series(
            np.abs(coefficients),
            index=feature_names,
        ).sort_values(ascending=False)
    else:
        raise ValueError("Model does not support feature importance computation")
    return feature_importance


def train_model(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: List[str],
    model_type: str,
    problem_type: str,
    test_size: float = 0.3,
    param_ranges: Dict[str, Any] = None,
    n_trials: int = 100,
    numeric_preprocessor: str = "StandardScaler",
    categorical_preprocessor: str = "OneHotEncoder",
) -> Dict[str, Any]:
    """
    Main entry to train a model.

    Args:
        df: original dataframe
        target_column: target column name
        feature_columns: feature column names
        model_type: model type string
        problem_type: 'classification' or 'regression'
        test_size: test set proportion
        param_ranges: hyperparameter ranges
        n_trials: optimization trials
        numeric_preprocessor: numeric preprocessing method
        categorical_preprocessor: categorical preprocessing method

    Returns:
        dict of training results
    """
    X_train, X_test, y_train, y_test, categorical_cols, numerical_cols = prepare_data(
        df, target_column, feature_columns, test_size, problem_type
    )

    model_class = get_model_class(model_type)

    if param_ranges:
        param_ranges = filter_valid_params(param_ranges, get_valid_params(model_type))

    model = model_class(problem_type)

    results = model.train(
        X_train,
        y_train,
        categorical_cols,
        numerical_cols,
        param_ranges,
        n_trials,
        numeric_preprocessor=numeric_preprocessor,
        categorical_preprocessor=categorical_preprocessor,
    )

    if test_size > 0:
        test_metrics = model.evaluate(X_test, y_test)
        results.update(test_metrics)
    else:
        results.update(
            {
                "test_roc_auc": None,
                "test_mse": None,
                "test_r2": None,
                "test_confusion_matrix": None,
                "test_classification_report": None,
            }
        )

    return results


def get_model_class(model_type: str):
    """Map model type to its class."""
    from backend.analysis.random_forest_trainer import RandomForestModel
    from backend.analysis.decision_tree_trainer import DecisionTreeModel
    from backend.analysis.xgboost_trainer import XGBoostModel
    from backend.analysis.linear_regression_trainer import (
        LinearRegressionModel,
    )

    model_classes = {
        "Random Forest": RandomForestModel,
        "Decision Tree": DecisionTreeModel,
        "XGBoost": XGBoostModel,
        "Linear Regression": LinearRegressionModel,
    }
    return model_classes.get(model_type)


def save_model(
    model: Any,
    model_type: str,
    problem_type: str,
    timestamp: datetime,
    save_path: str = "data/ml_models",
) -> str:
    """
    Persist a trained model to disk.

    Args:
        model: trained pipeline
        model_type: model type string
        problem_type: problem type
        timestamp: timestamp
        save_path: root save path

    Returns:
        saved file path
    """
    problem_folder = (
        "classification" if problem_type == "classification" else "regression"
    )
    full_save_path = os.path.join(save_path, problem_folder)
    os.makedirs(full_save_path, exist_ok=True)

    file_name = (
        f"{model_type}_{problem_type}_{timestamp.strftime('%Y%m%d_%H%M%S')}.joblib"
    )
    file_path = os.path.join(full_save_path, file_name)
    joblib.dump(model, file_path)
    return file_path


def add_model_record(
    model_records: pd.DataFrame,
    model_type: str,
    problem_type: str,
    model_results: Dict[str, Any],
    model_id: str,
) -> pd.DataFrame:
    """
    Append a new model record to the records dataframe.

    Args:
        model_records: existing records dataframe
        model_type: model type string
        problem_type: problem type
        model_results: results dict
        model_id: unique model identifier

    Returns:
        updated dataframe
    """
    new_record = {
        "Model ID": model_id,
        "Model Type": model_type,
        "Problem Type": "Classification" if problem_type == "classification" else "Regression",
        "Trained At": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "CV Score": model_results["cv_mean_score"],
        "Test Score": (
            model_results["test_roc_auc"]
            if problem_type == "classification"
            else model_results["test_mse"]
        ),
        "Params": str(model_results.get("best_params", "N/A")),
        "Best Trial": model_results.get("best_trial", "N/A"),
    }

    return pd.concat([model_records, pd.DataFrame([new_record])], ignore_index=True)


def filter_valid_params(
    params: Dict[str, Any], valid_params: List[str]
) -> Dict[str, Any]:
    """Filter out invalid hyperparameters"""
    return {k: v for k, v in params.items() if k in valid_params}


def get_valid_params(model_type: str) -> List[str]:
    """Return the list of valid hyperparameters for a model type"""
    valid_params = {
        "Random Forest": [
            "n_estimators",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "max_features",
        ],
        "Decision Tree": [
            "estimator__max_depth",
            "estimator__min_samples_split",
            "estimator__min_samples_leaf",
            "estimator__max_leaf_nodes",
        ],
        "XGBoost": [
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
            "min_child_weight",
            "reg_alpha",
            "reg_lambda",
        ],
        "Linear Regression": [],
    }
    return valid_params.get(model_type, [])


def initialize_session_state() -> Dict[str, Any]:
    """Initialize Streamlit session state defaults"""
    return {
        "df": None,
        "model_results": None,
        "target_column": None,
        "feature_columns": None,
        "model_type": "Random Forest",
        "problem_type": "classification",
        "rf_param_grid": {
            "n_estimators": (10, 200),
            "max_depth": (5, 30),
            "min_samples_split": (2, 20),
            "min_samples_leaf": (1, 20),
            "max_features": ["sqrt", "log2"],
        },
        "dt_param_grid": {
            "estimator__max_depth": [2, 4, 5, 6, 7, None],
            "estimator__min_samples_split": [2, 3, 4, 5, 8],
            "estimator__min_samples_leaf": [2, 5, 10, 15, 20, 25],
            "estimator__max_leaf_nodes": [10, 20, 25, 30, 35, 40, 45, None],
        },
        "xgb_param_ranges": {
            "n_estimators": (50, 500),
            "max_depth": (3, 10),
            "learning_rate": (0.01, 1.0),
            "subsample": (0.5, 1.0),
            "colsample_bytree": (0.5, 1.0),
            "min_child_weight": (1, 10),
            "reg_alpha": (0, 10),
            "reg_lambda": (0, 10),
        },
        "custom_param_ranges": None,
        "model_records": pd.DataFrame(
            columns=[
                "Model ID",
                "Model Type",
                "Problem Type",
                "Trained At",
                "Params",
                "CV Score",
                "Test Score",
                "Best Trial",
            ]
        ),
        "trained_models": {},  # Store model objects: {model_id: pipeline}
        "rf_n_trials": 100,
        "xgb_n_trials": 200,
        "predictor": ModelPredictor(),
        "uploaded_data": None,
        "predictions": None,
        "probabilities": None,
        "data_validated": False,
        "mode": "train",
        "do_model_interpretation": False,
        "numeric_preprocessor": "StandardScaler",
        "categorical_preprocessor": "OneHotEncoder",
        # Data split related defaults to ensure consistent availability across the app
        "split_test_set": True,
        "current_test_size": 0.3,
        "confirmed_test_size": 0.3,
        "test_size": 0.3,
        # Validation state to gate training button
        "problem_valid": True,
    }

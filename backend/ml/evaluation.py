"""Model scoring and evaluation utilities."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from backend.config import CLASSIFICATION


def roc_auc_scorer(estimator: Any, X: Any, y: Any) -> float:
    """Binary ROC-AUC scorer that works for any classifier interface.

    The built-in ``"roc_auc"`` scorer cannot always locate the positive-class
    probability column for custom estimator wrappers (e.g. our label-encoding
    XGBoost classifier), and it rejects string targets without a ``pos_label``.
    This callable resolves the positive class from ``estimator.classes_`` and
    binarises the target explicitly, so it behaves identically for native
    scikit-learn classifiers and for wrapped estimators.
    """
    proba = estimator.predict_proba(X)
    classes = list(estimator.classes_)
    positive_label = classes[1]
    y_true = (np.asarray(y) == positive_label).astype(int)
    return roc_auc_score(y_true, proba[:, 1])


def cv_scoring(problem_type: str) -> str | Callable:
    """Return the cross-validation scorer for the given problem type."""
    if problem_type == CLASSIFICATION:
        return roc_auc_scorer
    return "neg_mean_squared_error"


def evaluate_model(
    model: Any, X_test: pd.DataFrame, y_test: pd.Series, problem_type: str
) -> dict[str, Any]:
    """Evaluate a fitted pipeline on a held-out test set.

    Class labels for the confusion matrix are taken from ``model.classes_`` so
    they reflect the model's own (original, non-encoded) label space and stay
    consistent across every algorithm.
    """
    y_pred = model.predict(X_test)

    if problem_type == CLASSIFICATION:
        classes = list(model.classes_)
        positive_label = classes[1]
        proba = model.predict_proba(X_test)[:, 1]
        y_true_bin = (np.asarray(y_test) == positive_label).astype(int)
        return {
            "test_roc_auc": roc_auc_score(y_true_bin, proba),
            "test_confusion_matrix": confusion_matrix(y_test, y_pred, labels=classes),
            "test_classification_report": classification_report(y_test, y_pred),
            "classes": classes,
        }

    return {
        "test_mse": mean_squared_error(y_test, y_pred),
        "test_r2": r2_score(y_test, y_pred),
        "y_test": y_test,
        "y_pred": y_pred,
    }


def compute_feature_importance(
    estimator: Any, preprocessor: ColumnTransformer
) -> pd.Series:
    """Return feature importances (or absolute coefficients) as a sorted Series.

    Raises:
        ValueError: if the estimator exposes neither importances nor coefficients.
    """
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_)
    elif hasattr(estimator, "coef_"):
        values = np.asarray(estimator.coef_)
        if values.ndim > 1:
            values = values.ravel()
        values = np.abs(values)
    else:
        raise ValueError("Estimator does not support feature importance computation.")

    # Guard against any length mismatch so the UI never crashes.
    if len(values) != len(feature_names):
        length = min(len(values), len(feature_names))
        values, feature_names = values[:length], feature_names[:length]

    return pd.Series(values, index=feature_names).sort_values(ascending=False)

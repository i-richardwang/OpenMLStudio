"""SHAP value computation for model interpretation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from scipy import sparse

from backend.config import CLASSIFICATION


def compute_shap_values(
    estimator: Any,
    X: pd.DataFrame,
    preprocessor: Any,
    feature_names: list[str],
    problem_type: str,
) -> dict[str, Any]:
    """Compute SHAP values for a fitted estimator.

    Args:
        estimator: the fitted estimator step (tree model, linear model, or the
            label-encoding XGBoost wrapper).
        X: raw feature dataframe (original columns).
        preprocessor: the fitted preprocessor from the pipeline.
        feature_names: original feature names (fallback for naming).
        problem_type: ``"classification"`` or ``"regression"``.

    Returns:
        A dict with ``shap_values`` (2-D array), ``feature_importance`` (Series),
        ``processed_feature_names`` (array) and ``X_processed`` (dense array).

    Raises:
        ValueError: if the resulting SHAP values are not 2-dimensional.
    """
    X_processed = preprocessor.transform(X)
    # TreeExplainer cannot consume sparse matrices; densify defensively even
    # though the preprocessor is configured for dense output.
    if sparse.issparse(X_processed):
        X_processed = X_processed.toarray()

    if hasattr(preprocessor, "get_feature_names_out"):
        processed_feature_names = preprocessor.get_feature_names_out()
    else:
        processed_feature_names = np.array(feature_names)

    # The XGBoost classification wrapper exposes its underlying tree model here.
    tree_model = getattr(estimator, "inner_model_", estimator)

    if problem_type == CLASSIFICATION:
        explainer = shap.TreeExplainer(tree_model)
        shap_values = explainer.shap_values(X_processed)
        shap_values = _select_positive_class(shap_values)
    elif hasattr(estimator, "coef_"):  # linear models
        explainer = shap.LinearExplainer(estimator, X_processed)
        shap_values = explainer.shap_values(X_processed)
    else:  # tree-based regressors
        explainer = shap.TreeExplainer(tree_model)
        shap_values = explainer.shap_values(X_processed)

    shap_values = np.asarray(shap_values)
    if shap_values.ndim != 2:
        raise ValueError(f"Unexpected SHAP values shape: {shap_values.shape}")

    feature_importance = pd.Series(
        np.abs(shap_values).mean(axis=0), index=processed_feature_names
    ).sort_values(ascending=False)

    return {
        "shap_values": shap_values,
        "feature_importance": feature_importance,
        "processed_feature_names": processed_feature_names,
        "X_processed": X_processed,
    }


def _select_positive_class(shap_values: Any) -> np.ndarray:
    """Reduce multi-output classification SHAP values to the positive class."""
    if isinstance(shap_values, list):
        # Older SHAP returns one array per class.
        return np.asarray(shap_values[1])
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        # Newer SHAP returns (n_samples, n_features, n_classes).
        return shap_values[:, :, 1]
    return shap_values

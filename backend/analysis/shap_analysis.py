import shap
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from typing import Any, Dict, List, Tuple


def calculate_shap_values(
    model: Any,
    X: pd.DataFrame,
    preprocessor: Any,
    feature_names: List[str],
    problem_type: str,
) -> Dict[str, Any]:
    """
    Compute SHAP values and prepare summary data.

    Args:
        model: trained estimator
        X: raw features dataframe
        preprocessor: fitted preprocessor
        feature_names: original feature names
        problem_type: "classification" or "regression"

    Returns:
        dict containing SHAP values and chart data
    """
    # Preprocess data
    X_processed = preprocessor.transform(X)

    # Get processed feature names
    if hasattr(preprocessor, "get_feature_names_out"):
        processed_feature_names = preprocessor.get_feature_names_out()
    else:
        processed_feature_names = np.array(feature_names)

    # Create SHAP explainer
    if problem_type == "classification":
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_processed)
        if isinstance(shap_values, list):
            shap_values = shap_values[
                1
            ]  # For binary classification, we use the positive class
        elif shap_values.ndim == 3:
            shap_values = shap_values[
                :, :, 1
            ]  # For binary classification with 3D output
    else:
        if hasattr(model, "coef_"):  # Linear models
            explainer = shap.LinearExplainer(model, X_processed)
            shap_values = explainer.shap_values(X_processed)
        else:  # Tree-based models
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_processed)

    # Ensure shap_values is 2D
    if shap_values.ndim != 2:
        raise ValueError(f"Unexpected SHAP values shape: {shap_values.shape}")

    # Compute feature importance
    feature_importance = np.abs(shap_values).mean(0)
    feature_importance = pd.Series(
        feature_importance, index=processed_feature_names
    ).sort_values(ascending=False)

    # Build SHAP summary data
    summary_data = []
    for feature in feature_importance.index:
        feature_shap = shap_values[:, list(processed_feature_names).index(feature)]
        summary_data.append(
            {
                "feature": feature,
                "importance": feature_importance[feature],
                "shap_values": feature_shap.tolist(),
            }
        )

    return {
        "shap_values": shap_values,
        "feature_importance": feature_importance,
        "summary_data": summary_data,
        "processed_feature_names": processed_feature_names,
        "X_processed": X_processed,
    }

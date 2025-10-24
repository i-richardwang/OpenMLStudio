import plotly.graph_objects as go
import pandas as pd
import numpy as np
from typing import List, Dict, Any


def create_confusion_matrix_plot(cm: np.ndarray, class_labels: List[Any] = None) -> go.Figure:
    """
    Create heatmap for the confusion matrix.

    Args:
        cm (np.ndarray): confusion matrix

    Returns:
        go.Figure: Plotly figure
    """
    cm_sum = np.sum(cm)
    cm_percentages = cm / cm_sum * 100

    # Determine axis labels dynamically
    if class_labels is None:
        x_labels = ["Predicted: 0", "Predicted: 1"]
        y_labels = ["Actual: 0", "Actual: 1"]
    else:
        # Ensure exactly two labels for binary classification
        labels = list(class_labels)
        if len(labels) == 2:
            x_labels = [f"Predicted: {labels[0]}", f"Predicted: {labels[1]}"]
            y_labels = [f"Actual: {labels[0]}", f"Actual: {labels[1]}"]
        else:
            x_labels = ["Predicted: 0", "Predicted: 1"]
            y_labels = ["Actual: 0", "Actual: 1"]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm_percentages,
            x=x_labels,
            y=y_labels,
            hoverongaps=False,
            colorscale="Blues",
            text=[
                [f"{v:.1f}%<br>({cm[i][j]})" for j, v in enumerate(row)]
                for i, row in enumerate(cm_percentages)
            ],
            texttemplate="%{text}",
            textfont={"size": 14},
        )
    )
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class",
        width=400,
        height=400,
        margin=dict(t=40),
    )
    return fig


def create_residual_plot(y_test: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    """
    Create residual plot.

    Args:
        y_test (np.ndarray): ground-truth
        y_pred (np.ndarray): predictions

    Returns:
        go.Figure: Plotly figure
    """
    residuals = y_test - y_pred

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_pred, y=residuals, mode="markers"))
    fig.update_layout(
        title="Residual Plot", xaxis_title="Predicted Value", yaxis_title="Residual", width=600, height=400
    )
    return fig


def create_feature_importance_plot(feature_importance: pd.Series) -> go.Figure:
    """
    Create horizontal bar chart for feature importance.

    Args:
        feature_importance (pd.Series): feature importance series

    Returns:
        go.Figure: Plotly figure
    """
    fig = go.Figure(
        data=[
            go.Bar(
                x=feature_importance.values, y=feature_importance.index, orientation="h"
            )
        ]
    )
    fig.update_layout(
        title="Feature Importance",
        xaxis_title="Importance Score",
        yaxis_title="Feature",
        height=max(500, len(feature_importance) * 25),
        width=600,
        margin=dict(t=40),
    )
    return fig


def create_prediction_distribution_plot(
    predictions: np.ndarray, problem_type: str
) -> go.Figure:
    """
    Create histogram for prediction distribution.

    Args:
        predictions (np.ndarray): predictions
        problem_type (str): "classification" or "regression"

    Returns:
        go.Figure: Plotly figure
    """
    fig = go.Figure(data=[go.Histogram(x=predictions)])
    fig.update_layout(
        title="Prediction Distribution",
        xaxis_title="Predicted Class" if problem_type == "classification" else "Predicted Value",
        yaxis_title="Count",
        height=400,
        margin=dict(t=40),
    )
    return fig


def create_shap_importance_plot(
    feature_importance: pd.Series, max_display: int = 20
) -> go.Figure:
    """
    Create SHAP feature importance bar chart.

    Args:
        feature_importance (pd.Series): pandas Series of feature importances
        max_display (int): max features to display

    Returns:
        go.Figure: Plotly figure
    """
    top_features = feature_importance.nlargest(max_display)

    fig = go.Figure(
        go.Bar(x=top_features.values, y=top_features.index, orientation="h")
    )
    fig.update_layout(
        title="SHAP Feature Importance",
        xaxis_title="Mean |SHAP value| (feature importance)",
        yaxis_title="Feature",
        height=max(500, len(top_features) * 25),
        width=800,
        yaxis=dict(autorange="reversed"),
    )
    return fig


def create_shap_dependence_plot(
    shap_values: np.ndarray,
    features: np.ndarray,
    feature_names: np.ndarray,
    selected_feature: str,
) -> go.Figure:
    """
    Create SHAP dependence plot for a selected feature.

    Args:
        shap_values (np.ndarray): SHAP values array
        features (np.ndarray): preprocessed features
        feature_names (np.ndarray): preprocessed feature names
        selected_feature (str): chosen feature

    Returns:
        go.Figure: Plotly figure
    """
    feature_index = np.where(feature_names == selected_feature)[0][0]
    feature_value = features[:, feature_index]
    shap_value = shap_values[:, feature_index]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=feature_value,
            y=shap_value,
            mode="markers",
            marker=dict(
                size=8,
                color=feature_value,
                colorscale="RdBu",
                showscale=True,
                colorbar=dict(title=selected_feature),
            ),
            text=[
                f"{selected_feature}: {val}<br>SHAP value: {shap:.2f}"
                for val, shap in zip(feature_value, shap_value)
            ],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=f"SHAP Dependence Plot for {selected_feature}",
        xaxis_title=selected_feature,
        yaxis_title="SHAP value",
        width=800,
        height=600,
    )
    return fig

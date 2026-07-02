"""Plotly chart builders for the UI (no Streamlit dependency)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from backend.config import CLASSIFICATION


def create_confusion_matrix_plot(
    cm: np.ndarray, class_labels: list[Any] | None = None
) -> go.Figure:
    """Render a confusion matrix as an annotated percentage heatmap."""
    cm_percentages = cm / np.sum(cm) * 100

    if class_labels is not None and len(class_labels) == 2:
        labels = list(class_labels)
    else:
        labels = [0, 1]
    x_labels = [f"Predicted: {labels[0]}", f"Predicted: {labels[1]}"]
    y_labels = [f"Actual: {labels[0]}", f"Actual: {labels[1]}"]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm_percentages,
            x=x_labels,
            y=y_labels,
            hoverongaps=False,
            colorscale="Blues",
            text=[
                [f"{value:.1f}%<br>({cm[i][j]})" for j, value in enumerate(row)]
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
    """Scatter predicted values against residuals."""
    residuals = np.asarray(y_test) - np.asarray(y_pred)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_pred, y=residuals, mode="markers"))
    fig.update_layout(
        title="Residual Plot",
        xaxis_title="Predicted Value",
        yaxis_title="Residual",
        width=600,
        height=400,
    )
    return fig


def create_feature_importance_plot(feature_importance: pd.Series) -> go.Figure:
    """Horizontal bar chart of feature importances."""
    fig = go.Figure(
        data=[
            go.Bar(x=feature_importance.values, y=feature_importance.index, orientation="h")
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
    """Histogram of prediction outputs."""
    fig = go.Figure(data=[go.Histogram(x=predictions)])
    fig.update_layout(
        title="Prediction Distribution",
        xaxis_title="Predicted Class" if problem_type == CLASSIFICATION else "Predicted Value",
        yaxis_title="Count",
        height=400,
        margin=dict(t=40),
    )
    return fig


def create_shap_importance_plot(
    feature_importance: pd.Series, max_display: int = 20
) -> go.Figure:
    """Horizontal bar chart of the top mean-|SHAP| feature importances."""
    top_features = feature_importance.nlargest(max_display)

    fig = go.Figure(go.Bar(x=top_features.values, y=top_features.index, orientation="h"))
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
    """Dependence scatter of a feature's value against its SHAP value."""
    feature_index = int(np.where(feature_names == selected_feature)[0][0])
    feature_value = np.asarray(features)[:, feature_index]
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
                f"{selected_feature}: {value}<br>SHAP value: {sv:.2f}"
                for value, sv in zip(feature_value, shap_value)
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

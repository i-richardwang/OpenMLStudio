"""Unit tests for scoring, metrics and feature importance."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from backend.config import CLASSIFICATION, REGRESSION
from backend.ml.evaluation import (
    compute_feature_importance,
    cv_scoring,
    evaluate_model,
    roc_auc_scorer,
)


class _StubClassifier:
    """Minimal classifier exposing classes_ + predict_proba for scorer tests."""

    classes_ = np.array(["No", "Yes"])

    def predict_proba(self, X):
        return np.asarray(X)  # X already holds [[p_no, p_yes], ...]


def test_roc_auc_scorer_perfect_separation():
    est = _StubClassifier()
    # Positive class ("Yes") probability perfectly ranks the positives last.
    X = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    y = np.array(["No", "No", "Yes", "Yes"])
    assert roc_auc_scorer(est, X, y) == pytest.approx(1.0)


def test_roc_auc_scorer_handles_string_labels():
    est = _StubClassifier()
    X = np.array([[0.6, 0.4], [0.3, 0.7], [0.9, 0.1], [0.2, 0.8]])
    y = np.array(["Yes", "No", "No", "Yes"])
    score = roc_auc_scorer(est, X, y)
    assert 0.0 <= score <= 1.0


def test_cv_scoring_selection():
    assert callable(cv_scoring(CLASSIFICATION))
    assert cv_scoring(REGRESSION) == "neg_mean_squared_error"


def _fit_pipeline_bits():
    rng = np.random.RandomState(0)
    pre = ColumnTransformer([("num", StandardScaler(), ["a", "b"])])
    X = pd.DataFrame({"a": rng.randn(40), "b": rng.randn(40)})
    return pre, X


def test_feature_importance_from_tree():
    pre, X = _fit_pipeline_bits()
    Xt = pre.fit_transform(X)
    y = (X["a"] > 0).astype(int)
    est = RandomForestClassifier(n_estimators=10, random_state=0).fit(Xt, y)
    importance = compute_feature_importance(est, pre)
    assert len(importance) == 2
    assert (importance >= 0).all()


def test_feature_importance_from_linear_coefficients():
    pre, X = _fit_pipeline_bits()
    Xt = pre.fit_transform(X)
    y = 2 * X["a"] - X["b"]
    est = LinearRegression().fit(Xt, y)
    importance = compute_feature_importance(est, pre)
    assert len(importance) == 2
    assert (importance >= 0).all()  # absolute coefficients


def test_feature_importance_raises_without_support():
    pre, X = _fit_pipeline_bits()
    pre.fit(X)

    class _NoImportance:
        pass

    with pytest.raises(ValueError):
        compute_feature_importance(_NoImportance(), pre)


def test_evaluate_regression_metrics():
    pre, X = _fit_pipeline_bits()
    Xt = pre.fit_transform(X)
    y = 3 * X["a"]
    est = LinearRegression().fit(Xt, y)

    class _PipelineLike:
        def predict(self, data):
            return est.predict(pre.transform(data))

    metrics = evaluate_model(_PipelineLike(), X, y, REGRESSION)
    assert "test_mse" in metrics and "test_r2" in metrics
    assert metrics["test_r2"] > 0.99

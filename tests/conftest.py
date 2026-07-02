"""Shared fixtures and helpers: small synthetic datasets for fast tests."""

import numpy as np
import pandas as pd
import pytest

# Keep hyper-parameter searches tiny so the suite stays fast and deterministic.
FAST_N_TRIALS = 1
# A small explicit grid keeps the Decision Tree GridSearchCV from exploding.
FAST_DT_GRID = {
    "estimator__max_depth": [3, 5],
    "estimator__min_samples_split": [2, 3],
}

NUMERIC_FEATURES = ["x1", "x2", "num3"]


@pytest.fixture
def numeric_classification_df():
    rng = np.random.RandomState(0)
    n = 200
    x1 = rng.randn(n)
    x2 = rng.randn(n)
    target = np.where(x1 + 0.5 * x2 + 0.3 * rng.randn(n) > 0, "Yes", "No")
    return pd.DataFrame({"x1": x1, "x2": x2, "num3": rng.randn(n), "target": target})


@pytest.fixture
def imbalanced_classification_df():
    """~10% positive class — used to check the split keeps both classes."""
    rng = np.random.RandomState(3)
    n = 300
    x1 = rng.randn(n)
    target = np.where(rng.rand(n) < 0.1, "rare", "common")
    return pd.DataFrame({"x1": x1, "x2": rng.randn(n), "num3": rng.randn(n), "target": target})


@pytest.fixture
def categorical_heavy_classification_df():
    """Mostly-categorical data: the case that produced a sparse matrix and
    crashed SHAP before the fix."""
    rng = np.random.RandomState(1)
    n = 200
    data = {
        f"cat{i}": rng.choice([f"v{j}" for j in range(6)], n).astype(object)
        for i in range(8)
    }
    data["num0"] = rng.randn(n)
    signal = (data["cat0"] == "v0").astype(int) + 0.5 * rng.randn(n)
    data["target"] = np.where(signal > 0, "Churn", "Stay")
    return pd.DataFrame(data)


@pytest.fixture
def regression_df():
    rng = np.random.RandomState(2)
    n = 200
    x1 = rng.randn(n)
    x2 = rng.randn(n)
    cat = rng.choice(["a", "b", "c"], n).astype(object)
    y = 3 * x1 - 2 * x2 + (cat == "a") * 1.5 + 0.2 * rng.randn(n)
    return pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "target": y})

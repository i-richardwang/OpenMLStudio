"""Streamlit session-state defaults."""

from __future__ import annotations

from typing import Any

import pandas as pd

from backend.config import (
    CLASSIFICATION,
    DEFAULT_DT_PARAM_GRID,
    DEFAULT_RF_N_TRIALS,
    DEFAULT_RF_PARAM_RANGES,
    DEFAULT_XGB_N_TRIALS,
    DEFAULT_XGB_PARAM_RANGES,
    RANDOM_FOREST,
)
from backend.ml.prediction import ModelPredictor

MODEL_RECORD_COLUMNS = [
    "Model ID",
    "Model Type",
    "Problem Type",
    "Trained At",
    "Params",
    "CV Score",
    "Test Score",
    "Best Trial",
]


def initial_session_state() -> dict[str, Any]:
    """Return the default session-state values for a fresh app session."""
    return {
        # Data & selections
        "df": None,
        "target_column": None,
        "feature_columns": None,
        "model_type": RANDOM_FOREST,
        "problem_type": CLASSIFICATION,
        # Hyper-parameter search spaces (copied so edits never mutate config).
        "rf_param_grid": dict(DEFAULT_RF_PARAM_RANGES),
        "dt_param_grid": {k: list(v) for k, v in DEFAULT_DT_PARAM_GRID.items()},
        "xgb_param_ranges": dict(DEFAULT_XGB_PARAM_RANGES),
        "rf_n_trials": DEFAULT_RF_N_TRIALS,
        "xgb_n_trials": DEFAULT_XGB_N_TRIALS,
        # Results & records
        "model_results": None,
        "model_records": pd.DataFrame(columns=MODEL_RECORD_COLUMNS),
        "trained_models": {},  # {model_id: fitted pipeline}
        # Prediction
        "predictor": ModelPredictor(),
        "uploaded_data": None,
        "predictions": None,
        "probabilities": None,
        "data_validated": False,
        # Modes & preprocessing
        "mode": "train",
        "do_model_interpretation": False,
        "numeric_preprocessor": "StandardScaler",
        "categorical_preprocessor": "OneHotEncoder",
        # Train/test split
        "split_test_set": True,
        "current_test_size": 0.3,
        "confirmed_test_size": 0.3,
        "test_size": 0.3,
        # Validation gate
        "problem_valid": True,
    }

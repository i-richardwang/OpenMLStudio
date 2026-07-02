"""Project-wide configuration for OpenMLStudio.

This module holds constants only and must remain free of any heavy or
UI-related imports so that it can be imported from anywhere (backend or
frontend) without side effects.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths (resolved relative to the project root, never the current working dir)
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATASETS_DIR: Path = DATA_DIR / "datasets"
MODELS_DIR: Path = DATA_DIR / "ml_models"
SAMPLE_DATASET: Path = DATASETS_DIR / "WA_Fn-UseC_-HR-Employee-Attrition.csv"

# --------------------------------------------------------------------------- #
# Reproducibility & training
# --------------------------------------------------------------------------- #
RANDOM_SEED: int = 42
CV_FOLDS: int = 5

# --------------------------------------------------------------------------- #
# Classification constraints (binary only)
# --------------------------------------------------------------------------- #
MIN_CLASSES_FOR_CLASSIFICATION: int = 2
MAX_CLASSES_FOR_CLASSIFICATION: int = 2
CLASS_IMBALANCE_THRESHOLD: float = 0.1

# --------------------------------------------------------------------------- #
# Problem / model vocabulary (single source of truth shared by UI and backend)
# --------------------------------------------------------------------------- #
CLASSIFICATION: str = "classification"
REGRESSION: str = "regression"

RANDOM_FOREST: str = "Random Forest"
DECISION_TREE: str = "Decision Tree"
XGBOOST: str = "XGBoost"
LINEAR_REGRESSION: str = "Linear Regression"

# --------------------------------------------------------------------------- #
# Preprocessing options
# --------------------------------------------------------------------------- #
NUMERIC_PREPROCESSORS: list[str] = ["StandardScaler", "passthrough"]
CATEGORICAL_PREPROCESSORS: list[str] = ["OneHotEncoder", "OrdinalEncoder", "passthrough"]

# --------------------------------------------------------------------------- #
# Default hyper-parameter search spaces (one source of truth for both the UI
# defaults and the trainers' fallbacks).
# --------------------------------------------------------------------------- #
DEFAULT_RF_PARAM_RANGES: dict = {
    "n_estimators": (10, 200),
    "max_depth": (5, 30),
    "min_samples_split": (2, 20),
    "min_samples_leaf": (1, 20),
    "max_features": ["sqrt", "log2"],
}

DEFAULT_XGB_PARAM_RANGES: dict = {
    "n_estimators": (50, 500),
    "max_depth": (3, 10),
    "learning_rate": (0.01, 1.0),
    "subsample": (0.5, 1.0),
    "colsample_bytree": (0.5, 1.0),
    "min_child_weight": (1, 10),
    "reg_alpha": (0, 10),
    "reg_lambda": (0, 10),
}

DEFAULT_DT_PARAM_GRID: dict = {
    "estimator__max_depth": [2, 4, 5, 6, 7, None],
    "estimator__min_samples_split": [2, 3, 4, 5, 8],
    "estimator__min_samples_leaf": [2, 5, 10, 15, 20, 25],
    "estimator__max_leaf_nodes": [10, 20, 25, 30, 35, 40, 45, None],
}

DEFAULT_RF_N_TRIALS: int = 100
DEFAULT_XGB_N_TRIALS: int = 200

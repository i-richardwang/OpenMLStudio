"""Loading saved models and running predictions on new data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from backend.config import CLASSIFICATION, MODELS_DIR


class ModelPredictor:
    """Loads a persisted pipeline and applies it to new data.

    Security note: model files are unpickled with :func:`joblib.load`. Only load
    ``.joblib`` files produced by this application or otherwise trusted sources.
    """

    def __init__(self, models_dir: str | Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.model: Pipeline | None = None
        self.model_info: dict[str, Any] = {}
        self.original_features: list[str] = []
        self.preprocessor: ColumnTransformer | None = None
        self.problem_type: str | None = None

    def load_model(self, model_filename: str, problem_type: str) -> None:
        """Load a saved pipeline from ``<models_dir>/<problem_type>/<filename>``."""
        model_path = self.models_dir / problem_type / model_filename
        if not model_path.exists():
            raise FileNotFoundError(f"Model file {model_path} does not exist.")

        loaded_model = joblib.load(model_path)
        if not isinstance(loaded_model, Pipeline):
            raise ValueError("Loaded model is not a scikit-learn Pipeline.")

        self.model = loaded_model
        self.preprocessor = self.model.named_steps["preprocessor"]
        self.original_features = self._original_feature_names()
        self.problem_type = problem_type
        self.model_info = {
            "filename": model_filename,
            "type": type(self._estimator()).__name__,
            "problem_type": problem_type,
            "features": self.original_features,
        }

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Predict target values/classes for ``data``."""
        self._ensure_loaded()
        return self.model.predict(self._align_features(data))

    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities (classification models only)."""
        self._ensure_loaded()
        if self.problem_type != CLASSIFICATION:
            raise ValueError("predict_proba is only available for classification models.")
        return self.model.predict_proba(self._align_features(data))

    def get_model_info(self) -> dict[str, Any]:
        """Return metadata about the loaded model (name, type, features)."""
        return self.model_info

    # -- internals ---------------------------------------------------------- #

    def _ensure_loaded(self) -> None:
        if self.model is None:
            raise ValueError("Model is not loaded. Call load_model() first.")

    def _estimator(self) -> BaseEstimator:
        for name, step in self.model.named_steps.items():
            if name != "preprocessor":
                return step
        raise ValueError("Could not find an estimator step in the pipeline.")

    def _original_feature_names(self) -> list[str]:
        if not isinstance(self.preprocessor, ColumnTransformer):
            raise ValueError("Preprocessor is not a ColumnTransformer instance.")
        features: list[str] = []
        for name, _transformer, columns in self.preprocessor.transformers_:
            if name == "remainder":
                continue
            if isinstance(columns, str):
                features.append(columns)
            else:
                features.extend(columns)
        return features

    def _align_features(self, data: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.original_features) - set(data.columns)
        if missing:
            raise ValueError(f"Input data is missing required features: {sorted(missing)}")
        return data[self.original_features]

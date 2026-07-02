"""Unit tests for ModelPredictor error handling and persistence edges."""

import joblib
import pandas as pd
import pytest

from backend.config import CLASSIFICATION
from backend.ml.persistence import list_available_models
from backend.ml.prediction import ModelPredictor


def test_list_available_models_missing_dir_returns_empty(tmp_path):
    assert list_available_models(CLASSIFICATION, models_dir=tmp_path / "nope") == []


def test_load_missing_file_raises(tmp_path):
    predictor = ModelPredictor(models_dir=tmp_path)
    (tmp_path / CLASSIFICATION).mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        predictor.load_model("absent.joblib", CLASSIFICATION)


def test_load_non_pipeline_raises(tmp_path):
    folder = tmp_path / CLASSIFICATION
    folder.mkdir(parents=True)
    joblib.dump({"not": "a pipeline"}, folder / "bad.joblib")
    predictor = ModelPredictor(models_dir=tmp_path)
    with pytest.raises(ValueError):
        predictor.load_model("bad.joblib", CLASSIFICATION)


def test_predict_before_load_raises():
    predictor = ModelPredictor()
    with pytest.raises(ValueError):
        predictor.predict(pd.DataFrame({"x": [1, 2]}))


@pytest.mark.slow
def test_predict_missing_features_and_proba_guard(tmp_path, regression_df):
    from datetime import datetime

    from backend.config import LINEAR_REGRESSION, REGRESSION
    from backend.ml.persistence import save_model
    from backend.ml.training import train_model

    results = train_model(
        regression_df, "target", ["x1", "x2", "cat"], LINEAR_REGRESSION, REGRESSION, test_size=0.3
    )
    save_model(results["model"], LINEAR_REGRESSION, REGRESSION, datetime(2024, 1, 1), models_dir=tmp_path)
    available = list_available_models(REGRESSION, models_dir=tmp_path)

    predictor = ModelPredictor(models_dir=tmp_path)
    predictor.load_model(available[0], REGRESSION)

    # Missing a required feature -> informative ValueError.
    with pytest.raises(ValueError):
        predictor.predict(pd.DataFrame({"x1": [0.0], "x2": [0.0]}))

    # predict_proba is classification-only.
    with pytest.raises(ValueError):
        predictor.predict_proba(regression_df[["x1", "x2", "cat"]])

"""Saving and discovering trained model files on disk.

Models are stored under ``<models_dir>/<problem_type>/``, where ``problem_type``
is one of the :data:`~backend.config.CLASSIFICATION` / :data:`~backend.config.REGRESSION`
constants. Saving and loading therefore use the exact same folder name, keeping
the two sides symmetric.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from backend.config import MODELS_DIR


def save_model(
    model: Pipeline,
    model_type: str,
    problem_type: str,
    timestamp: datetime,
    models_dir: str | Path = MODELS_DIR,
) -> Path:
    """Persist a trained pipeline and return the file path it was written to."""
    target_dir = Path(models_dir) / problem_type
    target_dir.mkdir(parents=True, exist_ok=True)

    file_name = f"{model_type}_{problem_type}_{timestamp.strftime('%Y%m%d_%H%M%S')}.joblib"
    file_path = target_dir / file_name
    joblib.dump(model, file_path)
    return file_path


def list_available_models(
    problem_type: str, models_dir: str | Path = MODELS_DIR
) -> list[str]:
    """Return the ``.joblib`` model file names available for a problem type."""
    folder = Path(models_dir) / problem_type
    if not folder.is_dir():
        return []
    try:
        return sorted(path.name for path in folder.glob("*.joblib"))
    except (FileNotFoundError, PermissionError):
        return []

"""Feature column typing.

The previous implementation used ``select_dtypes(include=["int64", "float64"])``
for numeric columns and ``["object", "category"]`` for categorical columns.
Any column whose dtype fell outside those exact lists (``bool``, ``int32``,
``float32``, nullable ``Int64``, ``datetime`` ...) matched neither group and was
silently dropped by the ``ColumnTransformer`` (whose ``remainder`` defaults to
``"drop"``). This module assigns *every* feature to exactly one group so no
column is ever lost without notice.
"""

from __future__ import annotations

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


def infer_column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split feature columns into (categorical, numerical).

    Every column is classified: numeric-like dtypes (including ``bool`` and
    reduced-width / nullable integer and float types) become numerical, and
    everything else becomes categorical. This guarantees the downstream
    :class:`~sklearn.compose.ColumnTransformer` covers all features.

    Args:
        X: feature dataframe.

    Returns:
        A ``(categorical_cols, numerical_cols)`` tuple preserving column order.
    """
    categorical: list[str] = []
    numerical: list[str] = []

    for col in X.columns:
        series = X[col]
        # ``bool`` is numeric-friendly (0/1) and should be scaled, not one-hot
        # encoded; treat it as numeric to keep behaviour predictable.
        if is_bool_dtype(series) or is_numeric_dtype(series):
            numerical.append(col)
        else:
            categorical.append(col)

    return categorical, numerical

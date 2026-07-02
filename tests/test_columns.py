"""Column typing must classify every dtype (no silent drops)."""

import numpy as np
import pandas as pd

from backend.ml.columns import infer_column_types


def test_all_dtypes_are_classified():
    n = 20
    df = pd.DataFrame(
        {
            "f_float64": np.random.randn(n),
            "f_int64": np.random.randint(0, 5, n),
            "f_int32": np.random.randint(0, 5, n).astype("int32"),
            "f_float32": np.random.randn(n).astype("float32"),
            "f_bool": np.random.randint(0, 2, n).astype(bool),
            "f_Int64": pd.array(np.random.randint(0, 5, n), dtype="Int64"),
            "f_object": np.random.choice(["a", "b"], n).astype(object),
            "f_category": pd.Categorical(np.random.choice(["x", "y"], n)),
        }
    )
    categorical, numerical = infer_column_types(df)

    # Every column ends up in exactly one bucket.
    assert set(categorical) | set(numerical) == set(df.columns)
    assert not (set(categorical) & set(numerical))

    # Reduced-width / boolean / nullable numeric columns are NOT dropped.
    for col in ["f_int32", "f_float32", "f_bool", "f_Int64"]:
        assert col in numerical, f"{col} was lost"

    assert set(categorical) == {"f_object", "f_category"}

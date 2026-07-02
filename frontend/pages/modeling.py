"""Modeling page: train, evaluate, interpret, and predict."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from pandas.api.types import is_numeric_dtype  # noqa: E402

from backend.config import (  # noqa: E402
    CATEGORICAL_PREPROCESSORS,
    CLASS_IMBALANCE_THRESHOLD,
    CLASSIFICATION,
    DECISION_TREE,
    LINEAR_REGRESSION,
    MAX_CLASSES_FOR_CLASSIFICATION,
    MIN_CLASSES_FOR_CLASSIFICATION,
    NUMERIC_PREPROCESSORS,
    RANDOM_FOREST,
    REGRESSION,
    SAMPLE_DATASET,
    XGBOOST,
)
from backend.ml.explanations import (  # noqa: E402
    CLASSIFICATION_REPORT_EXPLANATION,
    CONFUSION_MATRIX_EXPLANATION,
    FEATURE_IMPORTANCE_EXPLANATION,
    LINEAR_REGRESSION_FEATURE_IMPORTANCE_EXPLANATION,
    REGRESSION_METRICS_EXPLANATION,
    SHAP_DEPENDENCE_PLOT_EXPLANATION,
    SHAP_FEATURE_IMPORTANCE_EXPLANATION,
)
from backend.ml.models.registry import available_models  # noqa: E402
from backend.ml.persistence import list_available_models, save_model  # noqa: E402
from backend.ml.shap_analysis import compute_shap_values  # noqa: E402
from backend.ml.training import build_model_record, train_model  # noqa: E402
from frontend import charts  # noqa: E402
from frontend.state import MODEL_RECORD_COLUMNS, initial_session_state  # noqa: E402
from frontend.ui_components import apply_common_styles, show_footer, show_sidebar  # noqa: E402


# --------------------------------------------------------------------------- #
# Page entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    apply_common_styles()
    show_sidebar()

    if "initialized" not in st.session_state:
        st.session_state.update(initial_session_state())
        st.session_state.initialized = True

    st.title("📊 OpenMLStudio - Modeling")
    st.markdown("---")

    display_info_message()
    display_operation_settings()

    if st.session_state.mode == "train":
        _render_training_flow()
    else:
        _render_prediction_flow()

    show_footer()


def display_info_message() -> None:
    st.info(
        "Welcome to OpenMLStudio! Supports binary classification (2 classes only) and "
        "regression. Upload data, train models, and generate predictions with automated "
        "hyperparameter tuning."
    )


def display_operation_settings() -> None:
    st.markdown("## Operation Settings")
    with st.container(border=True):
        col1, col2 = st.columns(2)
        with col1:
            mode = st.radio(
                "Choose Operation Mode",
                options=["Train a New Model", "Use a Saved Model"],
                index=0 if st.session_state.mode == "train" else 1,
            )
            st.session_state.mode = "train" if mode == "Train a New Model" else "predict"
        with col2:
            problem = st.radio(
                "Choose Problem Type",
                options=["Classification", "Regression"],
                index=0 if st.session_state.problem_type == CLASSIFICATION else 1,
            )
            st.session_state.problem_type = (
                CLASSIFICATION if problem == "Classification" else REGRESSION
            )

    if st.session_state.mode == "train":
        note = (
            "For classification, target must have exactly 2 classes."
            if st.session_state.problem_type == CLASSIFICATION
            else ""
        )
        st.info(f"Training mode selected. Upload your data and configure model parameters. {note}")


def _render_training_flow() -> None:
    display_data_upload_and_preview()
    if st.session_state.df is not None:
        display_column_selection()
        display_model_selection()
        display_model_training_and_advanced_settings()
        display_model_records()

    if st.session_state.model_results:
        display_results()

        do_interpretation = st.checkbox(
            "Run model interpretation", value=st.session_state.do_model_interpretation
        )
        if do_interpretation != st.session_state.do_model_interpretation:
            st.session_state.do_model_interpretation = do_interpretation
            if not do_interpretation and "shap_results" in st.session_state:
                del st.session_state.shap_results

        if st.session_state.do_model_interpretation:
            display_model_interpretation()


def _render_prediction_flow() -> None:
    display_saved_model_selection()
    display_data_upload_and_preview(for_prediction=True)
    if st.session_state.data_validated:
        display_prediction_execution()
        display_prediction_results()


# --------------------------------------------------------------------------- #
# Data upload & preview
# --------------------------------------------------------------------------- #
def display_data_upload_and_preview(for_prediction: bool = False) -> None:
    st.markdown("## Data Upload & Preview")
    with st.container(border=True):
        uploaded_file = st.file_uploader(
            "Upload CSV or Excel file", type=["csv", "xlsx", "xls"]
        )
        use_sample = st.button("Use sample data (HR-Attrition)", type="secondary")

        data = None
        if uploaded_file is not None:
            data = _read_uploaded_file(uploaded_file)
        elif use_sample:
            data = _read_sample_data()

        if data is not None:
            st.session_state.data_validated = False
            if for_prediction:
                handle_prediction_data_upload(data)
            else:
                handle_training_data_upload(data)

            st.caption(f"Dataset: {len(data)} rows × {len(data.columns)} columns")
            st.dataframe(data.head().astype(str), width="stretch")
            with st.expander("View dtype info", expanded=False):
                st.dataframe(
                    data.dtypes.astype(str).to_frame(name="dtype"), width="stretch"
                )


def _read_uploaded_file(uploaded_file: Any) -> pd.DataFrame | None:
    try:
        if uploaded_file.name.lower().endswith(".csv"):
            return pd.read_csv(uploaded_file)
        return pd.read_excel(uploaded_file)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user
        st.error(f"Error processing file: {exc}")
        return None


def _read_sample_data() -> pd.DataFrame | None:
    try:
        return pd.read_csv(SAMPLE_DATASET)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user
        st.error(f"Error loading sample data: {exc}")
        return None


def handle_training_data_upload(data: pd.DataFrame) -> None:
    st.session_state.df = data
    st.session_state.data_validated = True
    st.success("File uploaded successfully!")


def handle_prediction_data_upload(data: pd.DataFrame) -> None:
    if st.session_state.predictor.model is None:
        st.warning("⚠️ Please select a model before uploading data.")
        return

    model_features = set(st.session_state.predictor.original_features)
    missing_features = model_features - set(data.columns)
    if missing_features:
        st.warning(
            f"⚠️ Missing features in uploaded data: {', '.join(sorted(missing_features))}"
        )
        return

    st.session_state.uploaded_data = data
    st.session_state.data_validated = True
    st.success("✅ Data uploaded successfully!")

    extra_features = set(data.columns) - model_features
    if extra_features:
        st.info(f"ℹ️ Extra features: {', '.join(sorted(extra_features))}")


# --------------------------------------------------------------------------- #
# Column selection & validation
# --------------------------------------------------------------------------- #
def display_column_selection() -> None:
    if st.session_state.df is None:
        return

    st.markdown("## Variable Selection")
    with st.container(border=True):
        st.session_state.target_column = st.selectbox(
            "Select target column",
            options=st.session_state.df.columns,
            key="target_column_select",
        )
        non_target_columns = [
            col for col in st.session_state.df.columns if col != st.session_state.target_column
        ]
        with st.expander("Select feature columns", expanded=False):
            st.session_state.feature_columns = st.multiselect(
                "Select feature columns",
                options=non_target_columns,
                default=non_target_columns,
                key="feature_columns_select",
            )

        validate_problem_type()

        if st.button("Confirm features and target"):
            original_count = len(st.session_state.df)
            st.session_state.df = st.session_state.df.dropna(
                subset=[st.session_state.target_column] + st.session_state.feature_columns
            )
            removed = original_count - len(st.session_state.df)
            st.success(
                f"Removed {removed} rows with missing values. "
                f"Remaining rows: {len(st.session_state.df)}."
            )


def validate_problem_type() -> None:
    target_col = st.session_state.target_column
    target_data = st.session_state.df[target_col]
    st.session_state.problem_valid = True

    if st.session_state.problem_type == CLASSIFICATION:
        _validate_classification_target(target_col, target_data)
    else:
        _validate_regression_target(target_col, target_data)


def _validate_classification_target(target_col: str, target_data: pd.Series) -> None:
    n_classes = target_data.nunique()
    if n_classes < MIN_CLASSES_FOR_CLASSIFICATION:
        st.error(
            f"❌ Target variable '{target_col}' has only {n_classes} unique value(s). "
            f"Binary classification requires exactly {MAX_CLASSES_FOR_CLASSIFICATION} classes."
        )
        st.session_state.problem_valid = False
        return
    if n_classes > MAX_CLASSES_FOR_CLASSIFICATION:
        preview = sorted(target_data.unique())[:10]
        st.error(
            f"❌ Target variable '{target_col}' has {n_classes} unique values "
            f"(e.g., {preview}{'...' if n_classes > 10 else ''}).\n\n"
            f"**This tool only supports binary classification "
            f"(exactly {MAX_CLASSES_FOR_CLASSIFICATION} classes).**\n\n"
            "💡 Suggestions:\n"
            "- Convert your target to binary (e.g., 'Yes/No', '0/1', 'True/False')\n"
            "- Combine multiple classes into two groups\n"
            "- Use another tool that supports multi-class classification"
        )
        st.session_state.problem_valid = False
        return

    class_values = sorted(target_data.unique())
    class_counts = target_data.value_counts()
    st.success(
        f"✅ Binary classification target detected: **{class_values[0]}** "
        f"({class_counts[class_values[0]]}) vs **{class_values[1]}** "
        f"({class_counts[class_values[1]]})"
    )
    class_ratio = class_counts.min() / class_counts.max()
    if class_ratio < CLASS_IMBALANCE_THRESHOLD:
        st.warning(
            f"⚠️ Class imbalance detected (ratio: {class_ratio:.2%}). "
            "Consider techniques like SMOTE, class weights, or stratified sampling."
        )
    if is_numeric_dtype(target_data) and n_classes > 10:
        st.warning(
            "⚠️ The target appears to be continuous numeric data. "
            "Consider using **Regression** instead of Classification."
        )


def _validate_regression_target(target_col: str, target_data: pd.Series) -> None:
    if not is_numeric_dtype(target_data):
        st.error(
            f"❌ Target variable '{target_col}' is not numeric (dtype: {target_data.dtype}). "
            "Regression requires a numeric target variable."
        )
        st.session_state.problem_valid = False
        return
    st.success(
        f"✅ Regression target validated: "
        f"Range [{target_data.min():.2f}, {target_data.max():.2f}], "
        f"Mean: {target_data.mean():.2f}, Std: {target_data.std():.2f}"
    )


# --------------------------------------------------------------------------- #
# Model selection & training settings
# --------------------------------------------------------------------------- #
def display_model_selection() -> None:
    st.markdown("## Model Selection")
    with st.container(border=True):
        options = available_models(st.session_state.problem_type)
        current = st.session_state.model_type
        index = options.index(current) if current in options else 0
        st.session_state.model_type = st.radio("Choose model type", options, index=index)


def display_model_training_and_advanced_settings() -> None:
    if not (
        st.session_state.df is not None
        and st.session_state.target_column
        and st.session_state.feature_columns
    ):
        return

    st.markdown("## Model Training")
    with st.container(border=True):
        display_data_split_settings()
        display_preprocessing_settings()
        display_model_parameters_settings()

        training_disabled = not st.session_state.get("problem_valid", True)
        if training_disabled:
            st.warning("Fix target/feature validation issues before training.")
        if st.button("Start Training", disabled=training_disabled):
            train_and_evaluate_model()


def display_data_split_settings() -> None:
    with st.expander("Data split settings", expanded=False):
        st.markdown("#### Train/Test split")
        st.session_state.split_test_set = st.checkbox(
            "Create a test set",
            value=st.session_state.get("split_test_set", True),
            help="Uncheck to use all data for training (no separate test set)",
        )
        if st.session_state.split_test_set:
            new_test_size = st.slider(
                "Test size proportion",
                min_value=0.1,
                max_value=0.5,
                value=st.session_state.current_test_size,
                step=0.05,
                help="Set the proportion of data used for testing (recommended: 0.2-0.3)",
            )
            st.session_state.current_test_size = new_test_size
            if st.button("Confirm data split settings"):
                st.session_state.confirmed_test_size = new_test_size
                st.success(f"Data split updated. Test size: {new_test_size:.2f}")
        else:
            st.info("Using all data for training (no test set).")

    st.session_state.test_size = (
        st.session_state.confirmed_test_size if st.session_state.split_test_set else 0.0
    )


def display_preprocessing_settings() -> None:
    with st.expander("Preprocessing settings", expanded=False):
        st.markdown("#### Choose preprocessing methods")
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.numeric_preprocessor = st.selectbox(
                "Numeric features preprocessor",
                options=NUMERIC_PREPROCESSORS,
                index=NUMERIC_PREPROCESSORS.index(st.session_state.numeric_preprocessor),
                help="StandardScaler: standardize numeric features\npassthrough: no processing",
            )
        with col2:
            st.session_state.categorical_preprocessor = st.selectbox(
                "Categorical features preprocessor",
                options=CATEGORICAL_PREPROCESSORS,
                index=CATEGORICAL_PREPROCESSORS.index(st.session_state.categorical_preprocessor),
                help=(
                    "OneHotEncoder: one-hot encoding\n"
                    "OrdinalEncoder: ordinal encoding\npassthrough: no processing"
                ),
            )
        if st.button("Confirm preprocessing settings"):
            st.success(
                f"Preprocessing updated. Numeric: {st.session_state.numeric_preprocessor}, "
                f"Categorical: {st.session_state.categorical_preprocessor}"
            )


def display_model_parameters_settings() -> None:
    with st.expander("Model parameter settings", expanded=False):
        model_type = st.session_state.model_type
        if model_type == RANDOM_FOREST:
            display_random_forest_settings()
        elif model_type == DECISION_TREE:
            display_decision_tree_settings()
        elif model_type == XGBOOST:
            display_xgboost_settings()
        elif model_type == LINEAR_REGRESSION:
            st.info(
                "Linear Regression requires no additional hyperparameters. "
                "It will fit the best coefficients automatically."
            )


def display_random_forest_settings() -> None:
    st.markdown("#### Random Forest hyperparameters")
    grid = st.session_state.rf_param_grid
    col1, col2 = st.columns(2)
    with col1:
        n_estimators = st.slider("n_estimators range", 10, 500, grid["n_estimators"], step=10)
        max_depth = st.slider("max_depth range", 1, 50, grid["max_depth"])
    with col2:
        min_samples_split = st.slider("min_samples_split range", 2, 30, grid["min_samples_split"])
        min_samples_leaf = st.slider("min_samples_leaf range", 1, 30, grid["min_samples_leaf"])

    max_features = st.multiselect(
        "max_features options",
        options=["sqrt", "log2"] + list(range(1, len(st.session_state.feature_columns) + 1)),
        default=grid["max_features"],
    )
    st.session_state.rf_n_trials = st.slider(
        "Optimization iterations (n_trials)",
        50,
        500,
        st.session_state.rf_n_trials,
        step=10,
        help="Increasing iterations may improve performance but will increase training time.",
    )
    if st.button("Confirm Random Forest settings"):
        st.session_state.rf_param_grid = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "max_features": max_features,
        }
        st.success("Random Forest parameters updated. They will be used in the next training run.")
    if st.session_state.rf_n_trials > 300:
        st.warning("Note: Large iteration counts can significantly increase training time.")


def display_decision_tree_settings() -> None:
    st.markdown("#### Decision Tree hyperparameters")
    defaults = st.session_state.dt_param_grid

    def build_range(label: str, default_values: list) -> list:
        non_none = [v for v in default_values if v is not None]
        min_val, max_val = min(non_none), max(non_none)
        step = min(
            (non_none[i + 1] - non_none[i] for i in range(len(non_none) - 1)), default=1
        )
        col1, col2, col3, col4 = st.columns([3, 3, 3, 2])
        with col1:
            start = st.number_input(f"{label} min", value=min_val, step=step)
        with col2:
            end = st.number_input(f"{label} max", value=max_val, step=step)
        with col3:
            custom_step = st.number_input(f"{label} step", value=step, min_value=step)
        with col4:
            include_none = st.checkbox(
                "Include None", key=f"{label}_none", value=None in default_values
            )
        values = list(range(int(start), int(end) + int(custom_step), int(custom_step)))
        if include_none:
            values.append(None)
        return values

    max_depth = build_range("max_depth", defaults["estimator__max_depth"])
    min_samples_split = build_range("min_samples_split", defaults["estimator__min_samples_split"])
    min_samples_leaf = build_range("min_samples_leaf", defaults["estimator__min_samples_leaf"])
    max_leaf_nodes = build_range("max_leaf_nodes", defaults["estimator__max_leaf_nodes"])

    if st.button("Confirm Decision Tree settings"):
        new_grid = {
            "estimator__max_depth": max_depth,
            "estimator__min_samples_split": min_samples_split,
            "estimator__min_samples_leaf": min_samples_leaf,
            "estimator__max_leaf_nodes": max_leaf_nodes,
        }
        st.session_state.dt_param_grid = new_grid
        param_space_size = int(np.prod([len(v) for v in new_grid.values()]))
        st.success(
            f"Decision Tree parameters updated. Parameter space size: "
            f"{param_space_size:,} combinations."
        )
        if param_space_size > 1_000_000:
            st.warning(
                "Warning: Parameter space is very large and may cause long training times. "
                "Consider reducing ranges or increasing steps."
            )


def display_xgboost_settings() -> None:
    st.markdown("#### XGBoost hyperparameters")
    ranges = st.session_state.xgb_param_ranges
    col1, col2 = st.columns(2)
    with col1:
        n_estimators = st.slider("n_estimators range", 50, 1000, ranges["n_estimators"], step=50)
        max_depth = st.slider("max_depth range", 1, 15, ranges["max_depth"])
        learning_rate = st.slider(
            "learning_rate range", 0.01, 1.0, ranges["learning_rate"], step=0.01
        )
    with col2:
        subsample = st.slider("subsample range", 0.5, 1.0, ranges["subsample"], step=0.1)
        colsample_bytree = st.slider(
            "colsample_bytree range", 0.5, 1.0, ranges["colsample_bytree"], step=0.1
        )
        min_child_weight = st.slider("min_child_weight range", 1, 20, ranges["min_child_weight"])

    st.session_state.xgb_n_trials = st.slider(
        "Optimization iterations (n_trials)",
        100,
        2000,
        st.session_state.xgb_n_trials,
        step=50,
        help="Increasing iterations may improve performance but will increase training time.",
    )
    if st.button("Confirm XGBoost settings"):
        st.session_state.xgb_param_ranges = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "min_child_weight": min_child_weight,
            "reg_alpha": ranges["reg_alpha"],
            "reg_lambda": ranges["reg_lambda"],
        }
        st.success("XGBoost parameters updated. They will be used in the next training run.")
    if st.session_state.xgb_n_trials > 500:
        st.warning("Note: Large iteration counts can significantly increase training time.")


def get_model_params() -> tuple[dict[str, Any] | None, int | None]:
    """Return (param_ranges, n_trials) for the currently selected model."""
    model_type = st.session_state.model_type
    if model_type == RANDOM_FOREST:
        return st.session_state.rf_param_grid, st.session_state.rf_n_trials
    if model_type == DECISION_TREE:
        return st.session_state.dt_param_grid, None
    if model_type == XGBOOST:
        return st.session_state.xgb_param_ranges, st.session_state.xgb_n_trials
    if model_type == LINEAR_REGRESSION:
        return None, None
    raise ValueError(f"Unsupported model type: {model_type}")


# --------------------------------------------------------------------------- #
# Training & records
# --------------------------------------------------------------------------- #
def train_and_evaluate_model() -> None:
    with st.spinner("Training in progress, please wait..."):
        try:
            param_ranges, n_trials = get_model_params()
            results = train_model(
                st.session_state.df,
                st.session_state.target_column,
                st.session_state.feature_columns,
                st.session_state.model_type,
                st.session_state.problem_type,
                st.session_state.test_size,
                param_ranges=param_ranges,
                n_trials=n_trials,
                numeric_preprocessor=st.session_state.numeric_preprocessor,
                categorical_preprocessor=st.session_state.categorical_preprocessor,
            )
            st.session_state.model_results = results

            model_id = f"Model_{len(st.session_state.model_records) + 1}"
            st.session_state.trained_models[model_id] = results["model"]
            record = build_model_record(
                st.session_state.model_type, st.session_state.problem_type, results, model_id
            )
            _append_model_record(record)
            display_training_success_message()

            if st.session_state.do_model_interpretation:
                calculate_and_store_shap_values()
                st.success("Model interpretation completed!")
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            st.error(f"Error during training: {exc}")


def _append_model_record(record: dict[str, Any]) -> None:
    """Append a record to the in-memory model-records table.

    An explicit empty-check replaces ``pd.concat`` on an empty frame, which
    would otherwise raise the pandas empty-concat ``FutureWarning``.
    """
    new_row = pd.DataFrame([record]).reindex(columns=MODEL_RECORD_COLUMNS)
    records = st.session_state.model_records
    if records.empty:
        st.session_state.model_records = new_row
    else:
        st.session_state.model_records = pd.concat([records, new_row], ignore_index=True)


def display_training_success_message() -> None:
    message = "Model training completed!"
    if "best_trial" in st.session_state.model_results:
        best_trial = st.session_state.model_results["best_trial"]
        message += f" Best hyperparameters found at trial {best_trial}."
    st.success(message)


def display_model_records() -> None:
    if st.session_state.model_records.empty:
        return

    st.markdown("## Model Records")
    with st.container(border=True):
        columns_order = [
            "Model ID",
            "Model Type",
            "Problem Type",
            "CV Score",
            "Test Score",
            "Best",
            "Save",
            "Trained At",
            "Params",
        ]
        table = st.session_state.model_records.reindex(columns=columns_order)
        table["Save"] = False
        table["Best"] = False
        table.loc[_select_best_model_index(table), "Best"] = True

        edited = _render_model_record_table(table, columns_order)
        _save_selected_models(edited)


def _select_best_model_index(df: pd.DataFrame) -> int:
    # Higher ROC-AUC is better for classification; lower MSE is better for regression.
    if st.session_state.problem_type == CLASSIFICATION:
        return df["CV Score"].idxmax()
    return df["CV Score"].idxmin()


def _render_model_record_table(df: pd.DataFrame, columns_order: list[str]) -> pd.DataFrame:
    return st.data_editor(
        df,
        column_config={
            "Save": st.column_config.CheckboxColumn(
                "Save", help="Select models to persist", default=False
            ),
            "Best": st.column_config.CheckboxColumn(
                "Best", help="Best-performing model", default=False
            ),
            "CV Score": st.column_config.NumberColumn(
                "CV Score",
                format="%.4f",
                help="Cross-validated ROC-AUC (classification) or MSE (regression).",
            ),
            "Test Score": st.column_config.NumberColumn("Test Score", format="%.4f"),
        },
        disabled=[
            "Model ID",
            "Model Type",
            "Problem Type",
            "Trained At",
            "Params",
            "CV Score",
            "Test Score",
            "Best",
        ],
        hide_index=True,
        column_order=columns_order,
        width="stretch",
    )


def _save_selected_models(edited_df: pd.DataFrame) -> None:
    models_to_save = edited_df[edited_df["Save"]]
    for _, row in models_to_save.iterrows():
        model_id = row["Model ID"]
        if model_id not in st.session_state.trained_models:
            st.warning(f"Cannot save {model_id}: model object not found in memory.")
            continue
        problem_type = CLASSIFICATION if row["Problem Type"] == "Classification" else REGRESSION
        timestamp = datetime.strptime(row["Trained At"], "%Y-%m-%d %H:%M:%S")
        file_path = save_model(
            st.session_state.trained_models[model_id], row["Model Type"], problem_type, timestamp
        )
        st.success(f"Model {model_id} ({row['Model Type']}) saved to {file_path}")


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
def display_results() -> None:
    if not st.session_state.model_results:
        return

    st.markdown("## Model Results")
    with st.container(border=True):
        tabs = _result_tab_labels()
        tab_contents = st.tabs(tabs)
        with tab_contents[0]:
            display_model_performance_overview()

        if st.session_state.split_test_set:
            if st.session_state.problem_type == CLASSIFICATION:
                with tab_contents[1]:
                    display_confusion_matrix()
                with tab_contents[2]:
                    display_classification_report()
            else:
                with tab_contents[1]:
                    display_residual_plot()


def _result_tab_labels() -> list[str]:
    tabs = ["Performance Overview"]
    if st.session_state.split_test_set:
        if st.session_state.problem_type == CLASSIFICATION:
            tabs.extend(["Confusion Matrix", "Classification Report"])
        else:
            tabs.append("Residual Plot")
    return tabs


def display_model_performance_overview() -> None:
    results = st.session_state.model_results
    st.markdown("### Performance Overview")
    col1, col2 = st.columns(2)
    with col1:
        _metric_cv_score(results)
    if st.session_state.split_test_set:
        with col2:
            _metric_test_score(results)

    _metric_r2_scores(results)
    if not st.session_state.split_test_set:
        st.info("Model trained on full data with no separate test set.")


def _metric_cv_score(results: dict[str, Any]) -> None:
    if st.session_state.problem_type == CLASSIFICATION:
        st.metric("CV mean ROC AUC", f"{results['cv_mean_score']:.4f}")
    else:
        st.metric("CV mean MSE", f"{results['cv_mean_score']:.4f}")


def _metric_test_score(results: dict[str, Any]) -> None:
    if st.session_state.problem_type == CLASSIFICATION:
        st.metric("Test ROC AUC", f"{results['test_roc_auc']:.4f}")
    else:
        st.metric("Test MSE", f"{results['test_mse']:.4f}")


def _metric_r2_scores(results: dict[str, Any]) -> None:
    if not (
        st.session_state.problem_type == REGRESSION
        and st.session_state.model_type == LINEAR_REGRESSION
    ):
        return
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Train R²", f"{results['train_r2']:.4f}")
    if st.session_state.split_test_set:
        with col2:
            st.metric("Test R²", f"{results['test_r2']:.4f}")


def display_confusion_matrix() -> None:
    st.markdown("### Confusion Matrix")
    results = st.session_state.model_results
    fig = charts.create_confusion_matrix_plot(
        results["test_confusion_matrix"], results.get("classes")
    )
    st.plotly_chart(fig, width="content")
    with st.expander("How to read this", expanded=False):
        st.caption(CONFUSION_MATRIX_EXPLANATION)


def display_classification_report() -> None:
    st.markdown("### Classification Report")
    st.text(st.session_state.model_results["test_classification_report"])
    with st.expander("How to read this", expanded=False):
        st.caption(CLASSIFICATION_REPORT_EXPLANATION)


def display_residual_plot() -> None:
    st.markdown("### Residual Plot")
    results = st.session_state.model_results
    fig = charts.create_residual_plot(results["y_test"], results["y_pred"])
    st.plotly_chart(fig, width="content")
    with st.expander("How to read this", expanded=False):
        st.caption(REGRESSION_METRICS_EXPLANATION)


# --------------------------------------------------------------------------- #
# Interpretation (SHAP)
# --------------------------------------------------------------------------- #
def display_model_interpretation() -> None:
    if not (
        st.session_state.model_results and "feature_importance" in st.session_state.model_results
    ):
        return

    st.markdown("## Model Interpretation")
    with st.container(border=True):
        tab1, tab2, tab3 = st.tabs(["Feature Importance", "SHAP Analysis", "SHAP Dependence Plot"])
        with tab1:
            display_feature_importance()
        with tab2:
            display_shap_importance()
        with tab3:
            display_shap_dependence()


def display_feature_importance() -> None:
    st.markdown("### Feature Importance")
    feature_importance = st.session_state.model_results["feature_importance"].sort_values(
        ascending=True
    )
    st.plotly_chart(charts.create_feature_importance_plot(feature_importance), width="content")
    with st.expander("Explanation", expanded=False):
        if st.session_state.model_type == LINEAR_REGRESSION:
            st.caption(LINEAR_REGRESSION_FEATURE_IMPORTANCE_EXPLANATION)
        else:
            st.caption(FEATURE_IMPORTANCE_EXPLANATION)


def display_shap_importance() -> None:
    st.markdown("### SHAP Feature Importance")
    if "shap_results" not in st.session_state:
        calculate_and_store_shap_values()
    if "shap_results" not in st.session_state:
        return

    fig = charts.create_shap_importance_plot(st.session_state.shap_results["feature_importance"])
    st.plotly_chart(fig, width="stretch")
    with st.expander("Explanation", expanded=False):
        st.markdown(SHAP_FEATURE_IMPORTANCE_EXPLANATION)


def display_shap_dependence() -> None:
    st.markdown("### SHAP Dependence Plot")
    if "shap_results" not in st.session_state:
        return

    processed_feature_names = st.session_state.shap_results["processed_feature_names"]
    selected_feature = st.selectbox("Select feature", options=processed_feature_names)
    fig = charts.create_shap_dependence_plot(
        st.session_state.shap_results["shap_values"],
        st.session_state.shap_results["X_processed"],
        np.array(processed_feature_names),
        selected_feature,
    )
    st.plotly_chart(fig, width="stretch")
    with st.expander("Explanation", expanded=False):
        st.markdown(SHAP_DEPENDENCE_PLOT_EXPLANATION)


def calculate_and_store_shap_values() -> None:
    st.session_state.pop("shap_results", None)
    with st.spinner("Computing SHAP values, this may take a while..."):
        try:
            model = st.session_state.model_results["model"]
            st.session_state.shap_results = compute_shap_values(
                model.named_steps["estimator"],
                st.session_state.df[st.session_state.feature_columns],
                model.named_steps["preprocessor"],
                st.session_state.feature_columns,
                st.session_state.problem_type,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            st.error(f"Error computing SHAP values: {exc}")
            st.error("Please verify model type and data compatibility, or try another method.")


# --------------------------------------------------------------------------- #
# Prediction mode
# --------------------------------------------------------------------------- #
def display_saved_model_selection() -> None:
    st.markdown("## Select a Saved Model")
    with st.container(border=True):
        problem_type = st.session_state.problem_type
        models = list_available_models(problem_type)
        if not models:
            st.info(
                "No available models found. Please train and save a model in Training mode first."
            )
            return

        selected_model = st.selectbox("Choose a model", models)
        if not selected_model:
            return
        try:
            _load_and_display_model_info(selected_model, problem_type)
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            _handle_model_loading_error(exc, selected_model, problem_type)


def _load_and_display_model_info(selected_model: str, problem_type: str) -> None:
    st.session_state.predictor.load_model(selected_model, problem_type)
    st.success(f"Loaded model: {selected_model}")

    model_info = st.session_state.predictor.get_model_info()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Model Type", model_info["type"])
    with col2:
        st.metric(
            "Problem Type",
            "Classification" if problem_type == CLASSIFICATION else "Regression",
        )
    with col3:
        st.metric("Required Features", len(model_info["features"]))

    with st.expander("View required features"):
        st.dataframe(
            pd.DataFrame(model_info["features"], columns=["Feature Name"]),
            width="stretch",
        )
    st.info(
        f"Current model type: "
        f"{'Classification' if problem_type == CLASSIFICATION else 'Regression'}."
    )


def _handle_model_loading_error(error: Exception, selected_model: str, problem_type: str) -> None:
    st.error(f"Error loading model: {error}")
    st.error(f"Error type: {type(error).__name__}")
    st.error(f"Model file: {selected_model}")
    st.error(f"Problem type: {problem_type}")
    st.warning(
        "This may be due to incompatibility with the current version or a corrupted file. "
        "Try retraining the model."
    )


def display_prediction_execution() -> None:
    if not st.session_state.data_validated:
        return
    st.markdown("## Run Prediction")
    with st.container(border=True):
        if st.button("Run Prediction", type="primary"):
            _execute_prediction()


def _execute_prediction() -> None:
    with st.spinner("Running prediction..."):
        try:
            predictor = st.session_state.predictor
            st.session_state.predictions = predictor.predict(st.session_state.uploaded_data)
            if predictor.problem_type == CLASSIFICATION:
                st.session_state.probabilities = predictor.predict_proba(
                    st.session_state.uploaded_data
                )
            st.success("✅ Prediction completed!")
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            st.error(f"Error during prediction: {exc}")


def display_prediction_results() -> None:
    if st.session_state.predictions is None:
        return

    st.markdown("## Prediction Results")
    with st.container(border=True):
        st.markdown("### Prediction Distribution")
        fig = charts.create_prediction_distribution_plot(
            st.session_state.predictions, st.session_state.predictor.problem_type
        )
        st.plotly_chart(fig, width="stretch")

        results_df = _build_prediction_dataframe()
        st.markdown("### Prediction Preview")
        st.dataframe(results_df, width="stretch")

        st.download_button(
            label="📥 Download prediction results",
            data=results_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="prediction_results.csv",
            mime="text/csv",
        )


def _build_prediction_dataframe() -> pd.DataFrame:
    data = st.session_state.uploaded_data.copy()
    if st.session_state.predictor.problem_type == CLASSIFICATION:
        data["Predicted Class"] = st.session_state.predictions
        data["Predicted Probability"] = st.session_state.probabilities[:, 1]
    else:
        data["Predicted Value"] = st.session_state.predictions
    return data


main()

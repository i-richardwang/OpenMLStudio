import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import os

from backend.analysis.model_utils import (
    train_model,
    save_model,
    add_model_record,
)
from backend.config import CLASS_IMBALANCE_THRESHOLD, MIN_CLASSES_FOR_CLASSIFICATION, MAX_CLASSES_FOR_CLASSIFICATION
from backend.analysis.shap_analysis import calculate_shap_values
from backend.analysis.visualization import (
    create_confusion_matrix_plot,
    create_residual_plot,
    create_feature_importance_plot,
    create_shap_importance_plot,
    create_shap_dependence_plot,
)
from backend.analysis.ml_components import (
    display_data_split_settings,
    display_random_forest_settings,
    display_decision_tree_settings,
    display_xgboost_settings,
    display_linear_regression_settings,
    display_model_selection,
    display_preprocessing_settings,
)
from backend.analysis.ml_explanations import (
    CONFUSION_MATRIX_EXPLANATION,
    CLASSIFICATION_REPORT_EXPLANATION,
    REGRESSION_METRICS_EXPLANATION,
    FEATURE_IMPORTANCE_EXPLANATION,
    SHAP_FEATURE_IMPORTANCE_EXPLANATION,
    SHAP_DEPENDENCE_PLOT_EXPLANATION,
    LINEAR_REGRESSION_FEATURE_IMPORTANCE_EXPLANATION,
)


def display_data_upload_and_preview(for_prediction: bool = False) -> None:
    """
    Display the data upload and preview UI.

    Args:
        for_prediction: whether the upload is for prediction
    """
    st.markdown("## Data Upload & Preview")
    with st.container(border=True):
        # Regular file upload comes first
        uploaded_file = st.file_uploader(
            "Upload CSV or Excel file", type=["csv", "xlsx", "xls"]
        )

        # Example dataset button beneath uploader to avoid visual dominance
        use_sample = st.button("Use sample data (HR-Attrition)", type="secondary")

        data = None
        if uploaded_file is not None:
            try:
                data = (
                    pd.read_csv(uploaded_file)
                    if uploaded_file.name.endswith(".csv")
                    else pd.read_excel(uploaded_file)
                )
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
        elif use_sample:
            try:
                project_root = os.path.abspath(
                    os.path.join(os.path.dirname(__file__), "..", "..")
                )
                sample_path = os.path.join(
                    project_root,
                    "data",
                    "datasets",
                    "WA_Fn-UseC_-HR-Employee-Attrition.csv",
                )
                data = pd.read_csv(sample_path)
            except Exception as e:
                st.error(f"Error loading sample data: {str(e)}")

        # Unified display and session update logic to avoid duplicated views
        if data is not None:
            st.session_state.data_validated = False
            if for_prediction:
                handle_prediction_data_upload(data)
            else:
                handle_training_data_upload(data)

            st.caption(f"Dataset: {len(data)} rows × {len(data.columns)} columns")
            # Preview only; training still uses original data
            st.dataframe(data.head().astype(str), use_container_width=True)
            with st.expander("View dtype info", expanded=False):
                dtype_df = data.dtypes.astype(str).to_frame(name="dtype")
                st.dataframe(dtype_df, use_container_width=True)


def handle_prediction_data_upload(data: pd.DataFrame) -> None:
    """
    Handle prediction data upload.

    Args:
        data: uploaded data
    """
    if st.session_state.predictor.model is not None:
        model_features = set(st.session_state.predictor.original_features)
        data_features = set(data.columns)
        missing_features = model_features - data_features
        extra_features = data_features - model_features

        if missing_features:
            st.warning(f"⚠️ Missing features in uploaded data: {', '.join(missing_features)}")
            return

        st.session_state.uploaded_data = data
        st.session_state.data_validated = True
        st.success("✅ Data uploaded successfully!")

        if extra_features:
            st.info(f"ℹ️ Extra features: {', '.join(extra_features)}")
    else:
        st.warning("⚠️ Please select a model before uploading data.")


def handle_training_data_upload(data: pd.DataFrame) -> None:
    """
    Handle training data upload.

    Args:
        data: uploaded data
    """
    st.session_state.df = data
    st.session_state.data_validated = True
    st.success("File uploaded successfully!")


def display_column_selection() -> None:
    """Display column selection UI"""
    if st.session_state.df is not None:
        st.markdown("## Variable Selection")
        with st.container(border=True):
            st.session_state.target_column = st.selectbox(
                "Select target column",
                options=st.session_state.df.columns,
                key="target_column_select",
            )
            with st.expander("Select feature columns", expanded=False):
                st.session_state.feature_columns = st.multiselect(
                    "Select feature columns",
                    options=[
                        col
                        for col in st.session_state.df.columns
                        if col != st.session_state.target_column
                    ],
                    default=[
                        col
                        for col in st.session_state.df.columns
                        if col != st.session_state.target_column
                    ],
                    key="feature_columns_select",
                )

            validate_problem_type()

            # Drop rows that contain null values in selected columns
            if st.button("Confirm features and target"):
                original_row_count = len(st.session_state.df)
                st.session_state.df = st.session_state.df.dropna(
                    subset=[st.session_state.target_column]
                    + st.session_state.feature_columns
                )
                new_row_count = len(st.session_state.df)
                removed_rows = original_row_count - new_row_count
                st.success(
                    f"Removed {removed_rows} rows with missing values. Remaining rows: {new_row_count}."
                )


def validate_problem_type() -> None:
    """Validate problem type and target variable requirements"""
    target_col = st.session_state.target_column
    target_data = st.session_state.df[target_col]
    st.session_state.problem_valid = True
    
    if st.session_state.problem_type == "classification":
        # Check for binary classification requirement
        n_classes = target_data.nunique()
        
        if n_classes < MIN_CLASSES_FOR_CLASSIFICATION:
            st.error(
                f"❌ Target variable '{target_col}' has only {n_classes} unique value(s). "
                f"Binary classification requires exactly {MAX_CLASSES_FOR_CLASSIFICATION} classes."
            )
            st.session_state.problem_valid = False
        elif n_classes > MAX_CLASSES_FOR_CLASSIFICATION:
            unique_values = sorted(target_data.unique())[:10]  # Show first 10 values
            st.error(
                f"❌ Target variable '{target_col}' has {n_classes} unique values "
                f"(e.g., {unique_values}{'...' if n_classes > 10 else ''}).\n\n"
                f"**This tool only supports binary classification (exactly {MAX_CLASSES_FOR_CLASSIFICATION} classes).**\n\n"
                "💡 Suggestions:\n"
                "- Convert your target to binary (e.g., 'Yes/No', '0/1', 'True/False')\n"
                "- Combine multiple classes into two groups\n"
                "- Use another tool that supports multi-class classification"
            )
            st.session_state.problem_valid = False
        else:
            # Exactly 2 classes - show success message
            class_values = sorted(target_data.unique())
            class_counts = target_data.value_counts()
            st.success(
                f"✅ Binary classification target detected: **{class_values[0]}** ({class_counts[class_values[0]]}) "
                f"vs **{class_values[1]}** ({class_counts[class_values[1]]})"
            )
            
            # Warn if highly imbalanced
            class_ratio = min(class_counts) / max(class_counts)
            if class_ratio < CLASS_IMBALANCE_THRESHOLD:
                st.warning(
                    f"⚠️ Class imbalance detected (ratio: {class_ratio:.2%}). "
                    "Consider using techniques like SMOTE, class weights, or stratified sampling."
                )
        
        # Additional check for continuous-looking data
        if target_data.dtype in ["int64", "float64"] and n_classes > 10:
            st.warning(
                "⚠️ The target appears to be continuous numeric data. "
                "Consider using **Regression** instead of Classification."
            )
            
    else:  # regression
        if target_data.dtype not in ["int64", "float64"]:
            st.error(
                f"❌ Target variable '{target_col}' is not numeric (dtype: {target_data.dtype}). "
                "Regression requires a numeric target variable."
            )
            st.session_state.problem_valid = False
        else:
            # Show regression target statistics
            st.success(
                f"✅ Regression target validated: "
                f"Range [{target_data.min():.2f}, {target_data.max():.2f}], "
                f"Mean: {target_data.mean():.2f}, Std: {target_data.std():.2f}"
            )


def display_model_training_and_advanced_settings() -> None:
    """Display model training and advanced settings UI"""
    if (
        st.session_state.df is not None
        and st.session_state.target_column
        and st.session_state.feature_columns
    ):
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


def display_model_parameters_settings() -> None:
    """Display model parameter settings"""
    with st.expander("Model parameter settings", expanded=False):
        if st.session_state.model_type == "Random Forest":
            display_random_forest_settings()
        elif st.session_state.model_type == "Decision Tree":
            display_decision_tree_settings()
        elif st.session_state.model_type == "XGBoost":
            display_xgboost_settings()
        elif st.session_state.model_type == "Linear Regression":
            display_linear_regression_settings()


def train_and_evaluate_model() -> None:
    """Train and evaluate model"""
    with st.spinner("Training in progress, please wait..."):
        try:
            param_ranges, n_trials = get_model_params()

            st.session_state.model_results = train_model(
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
            
            # Generate unique model ID
            model_id = f"Model_{len(st.session_state.model_records) + 1}"
            
            # Store model in trained_models dict
            if "trained_models" not in st.session_state:
                st.session_state.trained_models = {}
            st.session_state.trained_models[model_id] = st.session_state.model_results["model"]
            
            # Add model record with model_id
            st.session_state.model_records = add_model_record(
                st.session_state.model_records,
                st.session_state.model_type,
                st.session_state.problem_type,
                st.session_state.model_results,
                model_id,
            )
            display_training_success_message()

            if st.session_state.do_model_interpretation:
                with st.spinner("Computing model interpretation..."):
                    calculate_and_store_shap_values()
                    st.success("Model interpretation completed!")

        except Exception as e:
            st.error(f"Error during training: {str(e)}")


def display_training_success_message() -> None:
    """Display training success message"""
    success_message = "Model training completed!"
    if "best_trial" in st.session_state.model_results:
        success_message += (
            f" Best hyperparameters found at trial {st.session_state.model_results['best_trial']}."
        )
    st.success(success_message)


def get_model_params() -> tuple:
    """Get model params"""
    if st.session_state.model_type == "Random Forest":
        return st.session_state.rf_param_grid, st.session_state.rf_n_trials
    elif st.session_state.model_type == "Decision Tree":
        return st.session_state.dt_param_grid, None
    elif st.session_state.model_type == "XGBoost":
        return st.session_state.xgb_param_ranges, st.session_state.xgb_n_trials
    elif st.session_state.model_type == "Linear Regression":
        return None, None
    else:
        raise ValueError(f"Unsupported model type: {st.session_state.model_type}")


def display_model_records() -> None:
    """Display model records"""
    if not st.session_state.model_records.empty:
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
            temp_df = st.session_state.model_records.reindex(columns=columns_order)
            temp_df["Save"] = False
            temp_df["Best"] = False

            best_model_index = select_best_model(temp_df)
            temp_df.loc[best_model_index, "Best"] = True

            edited_df = display_model_record_table(temp_df, columns_order)

            save_selected_models(edited_df)


def select_best_model(df: pd.DataFrame) -> int:
    """
    Select the best model.

    Args:
        df: model records dataframe

    Returns:
        index of the best model
    """
    return (
        df["CV Score"].idxmax()
        if st.session_state.problem_type == "classification"
        else df["CV Score"].idxmin()
    )


def display_model_record_table(df: pd.DataFrame, columns_order: list) -> pd.DataFrame:
    """
    Display the model record table.

    Args:
        df: model records dataframe
        columns_order: column order

    Returns:
        edited dataframe
    """
    return st.data_editor(
        df,
        column_config={
            "Save": st.column_config.CheckboxColumn(
                "Save",
                help="Select models to persist",
                default=False,
            ),
            "Best": st.column_config.CheckboxColumn(
                "Best",
                help="Best-performing model",
                default=False,
            ),
            "CV Score": st.column_config.NumberColumn(
                "CV Score",
                format="%.4f",
                help="For linear regression without CV, this is the training MSE.",
            ),
            "Test Score": st.column_config.NumberColumn(
                "Test Score",
                format="%.4f",
            ),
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
        use_container_width=True,
    )


def save_selected_models(edited_df: pd.DataFrame) -> None:
    """
    Save selected models to disk.

    Args:
        edited_df: edited model records dataframe
    """
    models_to_save = edited_df[edited_df["Save"]]
    if not models_to_save.empty:
        for _, row in models_to_save.iterrows():
            model_id = row["Model ID"]
            model_type = row["Model Type"]
            problem_type = (
                "classification" if row["Problem Type"] == "Classification" else "regression"
            )
            timestamp = datetime.strptime(row["Trained At"], "%Y-%m-%d %H:%M:%S")
            
            # Retrieve the correct model from trained_models dict
            if model_id in st.session_state.trained_models:
                model = st.session_state.trained_models[model_id]
                file_path = save_model(
                    model,
                    model_type,
                    problem_type,
                    timestamp,
                )
                st.success(
                    f"Model {model_id} ({model_type}) saved to {file_path}"
                )
            else:
                st.warning(f"Cannot save {model_id}: model object not found in memory.")


def display_results() -> None:
    """Display model results"""
    if st.session_state.model_results:
        st.markdown("## Model Results")

        with st.container(border=True):
            tabs = get_result_tabs()
            tab_contents = st.tabs(tabs)

            with tab_contents[0]:
                display_model_performance_overview()

            if st.session_state.split_test_set:
                if st.session_state.problem_type == "classification":
                    with tab_contents[1]:
                        display_confusion_matrix()
                    with tab_contents[2]:
                        display_classification_report()
                elif st.session_state.problem_type == "regression":
                    with tab_contents[1]:
                        display_residual_plot()


def get_result_tabs() -> list:
    """Get result tab labels"""
    if st.session_state.problem_type == "classification":
        tabs = ["Performance Overview"]
        if st.session_state.split_test_set:
            tabs.extend(["Confusion Matrix", "Classification Report"])
    else:
        tabs = ["Performance Overview"]
        if st.session_state.split_test_set:
            tabs.append("Residual Plot")
    return tabs


def display_model_performance_overview() -> None:
    """Display performance overview"""
    st.markdown("### Performance Overview")
    col1, col2 = st.columns(2)
    with col1:
        display_cv_score()

    if st.session_state.split_test_set:
        with col2:
            display_test_score()

    display_r2_score()

    if not st.session_state.split_test_set:
        st.info("Model trained on full data with no separate test set.")


def display_cv_score() -> None:
    """Display cross-validation score"""
    if st.session_state.problem_type == "classification":
        st.metric(
            label="CV mean ROC AUC",
            value=f"{st.session_state.model_results['cv_mean_score']:.4f}",
        )
    else:
        st.metric(
            label="CV mean MSE",
            value=f"{st.session_state.model_results['cv_mean_score']:.4f}",
            help="For linear regression without CV, this is the training MSE.",
        )


def display_test_score() -> None:
    """Display test score"""
    if st.session_state.problem_type == "classification":
        st.metric(
            label="Test ROC AUC",
            value=f"{st.session_state.model_results['test_roc_auc']:.4f}",
        )
    else:
        st.metric(
            label="Test MSE",
            value=f"{st.session_state.model_results['test_mse']:.4f}",
        )


def display_r2_score() -> None:
    """Display R² scores (linear regression only)"""
    if (
        st.session_state.problem_type == "regression"
        and st.session_state.model_type == "Linear Regression"
    ):
        col3, col4 = st.columns(2)
        with col3:
            st.metric(
                label="Train R²",
                value=f"{st.session_state.model_results['train_r2']:.4f}",
            )
        if st.session_state.split_test_set:
            with col4:
                st.metric(
                    label="Test R²",
                    value=f"{st.session_state.model_results['test_r2']:.4f}",
                )


def display_confusion_matrix() -> None:
    """Display confusion matrix"""
    st.markdown("### Confusion Matrix")
    cm = st.session_state.model_results["test_confusion_matrix"]
    class_labels = st.session_state.model_results.get("classes")
    fig = create_confusion_matrix_plot(cm, class_labels)
    st.plotly_chart(fig)

    with st.expander("How to read this", expanded=False):
        st.caption(CONFUSION_MATRIX_EXPLANATION)


def display_classification_report() -> None:
    """Display classification report"""
    st.markdown("### Classification Report")
    st.text(st.session_state.model_results["test_classification_report"])

    with st.expander("How to read this", expanded=False):
        st.caption(CLASSIFICATION_REPORT_EXPLANATION)


def display_residual_plot() -> None:
    """Display residual plot"""
    st.markdown("### Residual Plot")
    y_test = st.session_state.model_results["y_test"]
    y_pred = st.session_state.model_results["y_pred"]
    fig = create_residual_plot(y_test, y_pred)
    st.plotly_chart(fig)

    with st.expander("How to read this", expanded=False):
        st.caption(REGRESSION_METRICS_EXPLANATION)


def display_model_interpretation() -> None:
    """Display model interpretation"""
    if (
        st.session_state.model_results
        and "feature_importance" in st.session_state.model_results
    ):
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
    """Display feature importance"""
    st.markdown("### Feature Importance")
    feature_importance = st.session_state.model_results[
        "feature_importance"
    ].sort_values(ascending=True)
    fig = create_feature_importance_plot(feature_importance)
    st.plotly_chart(fig)

    with st.expander("Explanation", expanded=False):
        if st.session_state.model_type == "Linear Regression":
            st.caption(LINEAR_REGRESSION_FEATURE_IMPORTANCE_EXPLANATION)
        else:
            st.caption(FEATURE_IMPORTANCE_EXPLANATION)


def display_shap_importance() -> None:
    """Display SHAP feature importance analysis"""
    st.markdown("### SHAP Feature Importance")
    if "shap_results" not in st.session_state:
        calculate_and_store_shap_values()

    if "shap_results" in st.session_state:
        fig = create_shap_importance_plot(
            st.session_state.shap_results["feature_importance"]
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Explanation", expanded=False):
            st.markdown(SHAP_FEATURE_IMPORTANCE_EXPLANATION)


def display_shap_dependence() -> None:
    """Display SHAP dependence plot"""
    st.markdown("### SHAP Dependence Plot")
    if "shap_results" in st.session_state:
        processed_feature_names = st.session_state.shap_results[
            "processed_feature_names"
        ]
        selected_feature = st.selectbox("Select feature", options=processed_feature_names)

        fig = create_shap_dependence_plot(
            st.session_state.shap_results["shap_values"],
            st.session_state.shap_results["X_processed"],
            np.array(processed_feature_names),
            selected_feature,
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Explanation", expanded=False):
            st.markdown(SHAP_DEPENDENCE_PLOT_EXPLANATION)


def calculate_and_store_shap_values() -> None:
    """Compute and store SHAP values"""
    if "shap_results" in st.session_state:
        del st.session_state.shap_results

    with st.spinner("Computing SHAP values, this may take a while..."):
        try:
            model_step = "estimator"
            shap_results = calculate_shap_values(
                st.session_state.model_results["model"].named_steps[model_step],
                st.session_state.df[st.session_state.feature_columns],
                st.session_state.model_results["model"].named_steps["preprocessor"],
                st.session_state.feature_columns,
                st.session_state.problem_type,
            )
            st.session_state.shap_results = shap_results
        except Exception as e:
            st.error(f"Error computing SHAP values: {str(e)}")
            st.error("Please verify model type and data compatibility, or try alternative interpretation methods.")


# Main functions are in frontend; backend focuses on core logic


## Deprecated UI handlers removed (logic lives in frontend/page/modeling_analysis.py)


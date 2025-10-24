import os
import sys
import streamlit as st

# Ensure project root is on path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from frontend.ui_components import show_sidebar, show_footer, apply_common_styles

# Delegate all page logic to backend UI helpers to avoid duplication
from backend.analysis.ml_components import (
    display_info_message,
    display_model_selection,
)
from backend.analysis.model_training import (
    display_data_upload_and_preview,
    display_column_selection,
    display_model_training_and_advanced_settings,
    display_model_records,
    display_results,
    display_model_interpretation,
)
from backend.analysis.model_prediction import (
    display_saved_model_selection,
    display_prediction_execution,
    display_prediction_results,
)
from backend.analysis.model_utils import initialize_session_state


def display_operation_settings() -> None:
    """Display operation settings as a unified UI entry point."""
    st.markdown("## Operation Settings")
    with st.container(border=True):
        col1, col2 = st.columns(2)

        with col1:
            mode = st.radio(
                "Choose Operation Mode",
                options=["Train a New Model", "Use a Saved Model"],
                index=0 if st.session_state.mode == "train" else 1,
                key="mode_radio",
            )
            st.session_state.mode = "train" if mode == "Train a New Model" else "predict"

        with col2:
            problem_type = st.radio(
                "Choose Problem Type",
                options=["Classification", "Regression"],
                index=0 if st.session_state.problem_type == "classification" else 1,
                key="problem_type_radio",
            )
            st.session_state.problem_type = (
                "classification" if problem_type == "Classification" else "regression"
            )

    # Simple info message based on mode
    if st.session_state.mode == "train":
        note = "For classification, target must have exactly 2 classes." if st.session_state.problem_type == "classification" else ""
        st.info(f"Training mode selected. Upload your data and configure model parameters. {note}")


def main() -> None:
    apply_common_styles()
    show_sidebar()

    if "initialized" not in st.session_state:
        st.session_state.update(initialize_session_state())
        st.session_state.initialized = True

    st.title("📊 OpenMLStudio - Modeling")
    st.markdown("---")

    display_info_message()
    display_operation_settings()

    if st.session_state.mode == "train":
        display_data_upload_and_preview()
        if st.session_state.df is not None:
            display_column_selection()
            display_model_selection()
            display_model_training_and_advanced_settings()
            display_model_records()

        if st.session_state.model_results:
            display_results()

            do_model_interpretation = st.checkbox(
                "Run model interpretation", value=st.session_state.do_model_interpretation
            )

            if do_model_interpretation != st.session_state.do_model_interpretation:
                st.session_state.do_model_interpretation = do_model_interpretation
                if not do_model_interpretation and "shap_results" in st.session_state:
                    del st.session_state.shap_results

            if st.session_state.do_model_interpretation:
                display_model_interpretation()
    else:
        display_saved_model_selection()
        display_data_upload_and_preview(for_prediction=True)
        if st.session_state.data_validated:
            display_prediction_execution()
            display_prediction_results()

    show_footer()


main()



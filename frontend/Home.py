"""Landing page: project overview and architecture diagrams."""

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st  # noqa: E402

from frontend.ui_components import apply_common_styles, show_footer, show_sidebar  # noqa: E402

apply_common_styles()
show_sidebar()


def display_project_intro() -> None:
    st.info(
        "OpenMLStudio is an open-source ML platform for binary classification (2 classes) "
        "and regression. Train, evaluate, and interpret models without coding."
    )


def display_architecture_diagrams() -> None:
    st.markdown("## Architecture Diagrams")
    assets_dir = Path(__file__).resolve().parent / "assets"
    diagrams = [
        ("System Architecture", assets_dir / "system_architecture.svg"),
        ("Usage Flow", assets_dir / "usage_flow.svg"),
    ]
    for title, svg_path in diagrams:
        with st.expander(title, expanded=False):
            if svg_path.exists():
                st.image(str(svg_path), width="stretch")
            else:
                st.info(
                    "Diagram image not found. "
                    "Run 'uv run render-diagrams --format svg' to generate."
                )


def display_feature_overview() -> None:
    st.markdown("## Feature Overview")
    features = [
        ("📊 Data Import", "CSV/Excel upload with validation"),
        ("🤖 Algorithms", "Random Forest, Decision Tree, XGBoost, Linear Regression"),
        ("⚙️ Auto-tuning", "Optuna & GridSearchCV optimization"),
        ("📈 Evaluation", "ROC-AUC, confusion matrix, MSE, R²"),
        ("🔍 Interpretability", "SHAP analysis"),
        ("💾 Model Management", "Save and reuse models"),
    ]
    cols = st.columns(2)
    for i, (icon, desc) in enumerate(features):
        with cols[i % 2], st.container(border=True):
            st.markdown(f"##### {icon}")
            st.markdown(desc)


def display_project_highlights() -> None:
    st.markdown("## Highlights")
    st.markdown(
        """
        - No coding required - intuitive web UI
        - Binary classification (2 classes) and regression
        - Auto hyperparameter tuning (Optuna, GridSearchCV)
        - SHAP model interpretation
        - Save and reuse trained models
        """
    )


def main() -> None:
    st.title("🚀 OpenMLStudio")
    st.markdown("---")
    st.markdown("### Open-source Machine Learning Studio")

    display_project_intro()
    display_architecture_diagrams()
    display_feature_overview()
    display_project_highlights()
    show_footer()


main()

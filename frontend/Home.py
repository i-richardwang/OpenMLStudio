import streamlit as st
import sys
import os

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(project_root)

from frontend.ui_components import show_sidebar, show_footer, apply_common_styles
from pathlib import Path

# Apply custom styles
apply_common_styles()

# Render sidebar
show_sidebar()


def main():
    st.title("🚀 OpenMLStudio")
    st.markdown("---")
    st.markdown("### Open-source Machine Learning Studio")

    display_project_intro()
    display_architecture_diagrams()
    display_feature_overview()
    display_project_highlights()

    # Footer
    show_footer()


def display_project_intro():
    st.info(
        "OpenMLStudio is an open-source ML platform for binary classification (2 classes) and regression. "
        "Train, evaluate, and interpret models without coding."
    )


def display_feature_overview():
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
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f"##### {icon}")
                st.markdown(desc)


def display_project_highlights():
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


def display_architecture_diagrams():
    st.markdown("## Architecture Diagrams")
    assets_dir = Path(__file__).resolve().parent / "assets"

    diagrams = [
        ("System Architecture", assets_dir / "system_architecture.svg"),
        ("Usage Flow", assets_dir / "usage_flow.svg"),
    ]

    for title, svg_path in diagrams:
        with st.expander(title, expanded=False):
            if svg_path.exists():
                st.image(str(svg_path), use_container_width=True)
            else:
                st.info("Diagram image not found. Run 'uv run render-diagrams --format svg' to generate.")


main()

"""OpenMLStudio Streamlit entry point."""

import logging
import sys
from pathlib import Path

# Make the project importable even when the package is not installed.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

home_page = st.Page("Home.py", title="Home", icon=":material/home:", default=True)
modeling_page = st.Page("pages/modeling.py", title="Modeling", icon=":material/monitoring:")

navigation = st.navigation({"Home": [home_page], "Modeling": [modeling_page]})
navigation.run()

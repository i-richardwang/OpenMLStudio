import streamlit as st
import sys
import os
import logging

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(project_root)

# Basic logging configuration so model trainers' logs are visible consistently
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# Pages config
home_page = st.Page("Home.py", title="Home", icon=":material/home:", default=True)
modeling_analysis = st.Page(
    "page/modeling_analysis.py",
    title="Modeling",
    icon=":material/monitoring:",
)

# Page groups
account_pages = [home_page]
analysis_pages = [modeling_analysis]

# Create navigation
pg = st.navigation({
    "Home": account_pages,
    "Modeling": analysis_pages
})

pg.run()

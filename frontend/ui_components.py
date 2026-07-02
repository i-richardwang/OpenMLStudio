"""Shared UI chrome: sidebar, footer, and global styles."""

from __future__ import annotations

import streamlit as st

from frontend import VERSION

_SIDEBAR_STYLE = """
<style>
[data-testid="stSidebarNav"] {
    background-image: none;
    padding-top: 0;
    max-height: none;
}
[data-testid="stSidebarNav"] > ul {
    max-height: none;
    overflow-y: visible;
}
</style>
"""

_COMMON_STYLES = """
<style>
.stTextInput>div>div>input { border-color: #E0E0E0; }
.stProgress > div > div > div > div { background-color: #4F8BF9; }
h2, h3, h4 {
    border-bottom: 2px solid !important;
    padding-bottom: 0.5rem !important;
    margin-bottom: 1rem !important;
}
h2 {
    color: #1E90FF !important;
    border-bottom-color: #1E90FF !important;
    font-size: 1.8rem !important;
    margin-top: 1.5rem !important;
}
h3 {
    color: #16A085 !important;
    border-bottom-color: #16A085 !important;
    font-size: 1.5rem !important;
    margin-top: 1rem !important;
}
h4 {
    color: #E67E22 !important;
    border-bottom-color: #E67E22 !important;
    font-size: 1.2rem !important;
    margin-top: 0.5rem !important;
}
@media (prefers-color-scheme: dark) {
    h2 { color: #3498DB !important; border-bottom-color: #3498DB !important; }
    h3 { color: #2ECC71 !important; border-bottom-color: #2ECC71 !important; }
    h4 { color: #F39C12 !important; border-bottom-color: #F39C12 !important; }
}
</style>
"""


def apply_common_styles() -> None:
    """Inject the shared CSS used across every page."""
    st.markdown(_COMMON_STYLES, unsafe_allow_html=True)


def show_sidebar() -> None:
    """Render the sidebar chrome (styling + repository link)."""
    with st.sidebar:
        st.markdown(_SIDEBAR_STYLE, unsafe_allow_html=True)
        st.caption("[GitHub Repository](https://github.com/i-richardwang/OpenMLStudio)")


def show_footer() -> None:
    """Render a subtle version footer."""
    st.divider()
    st.caption(f"OpenMLStudio v{VERSION}")

"""Headless UI smoke tests using Streamlit's AppTest harness."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent
_HOME = str(_ROOT / "frontend" / "Home.py")
_MODELING = str(_ROOT / "frontend" / "pages" / "modeling.py")


def _sample_button(at):
    return [b for b in at.button if "sample" in (b.label or "").lower()]


def test_home_page_renders():
    at = AppTest.from_file(_HOME, default_timeout=60).run()
    assert not at.exception


def test_modeling_page_renders_and_switches_modes():
    at = AppTest.from_file(_MODELING, default_timeout=120).run()
    assert not at.exception

    # Load the bundled sample dataset.
    sample = _sample_button(at)
    assert sample, "sample-data button should be present"
    sample[0].click().run()
    assert not at.exception
    assert at.session_state["df"] is not None

    # Regression exposes Linear Regression as a model choice...
    at.radio[1].set_value("Regression").run()
    assert not at.exception
    if len(at.radio) >= 3:
        at.radio[2].set_value("Linear Regression").run()
        assert not at.exception

    # ...and switching back to Classification must NOT crash even though
    # Linear Regression is no longer an available option (regression test).
    at.radio[1].set_value("Classification").run()
    assert not at.exception
    assert at.session_state["model_type"] in {"Random Forest", "Decision Tree", "XGBoost"}

    # Prediction mode renders too.
    at.radio[0].set_value("Use a Saved Model").run()
    assert not at.exception


@pytest.mark.slow
def test_modeling_full_training_flow():
    at = AppTest.from_file(_MODELING, default_timeout=300).run()
    at.session_state["rf_n_trials"] = 1  # keep the search tiny

    _sample_button(at)[0].click().run()
    [s for s in at.selectbox if "target" in (s.label or "").lower()][0].set_value("Attrition").run()
    [b for b in at.button if "Confirm features" in (b.label or "")][0].click().run()
    assert at.session_state["problem_valid"] is True

    [b for b in at.button if "Start Training" in (b.label or "")][0].click().run()
    assert not at.exception

    results = at.session_state["model_results"]
    assert results is not None
    assert set(results["classes"]) == {"No", "Yes"}  # original labels, not 0/1
    assert 0.0 <= results["test_roc_auc"] <= 1.0
    assert len(at.session_state["model_records"]) == 1

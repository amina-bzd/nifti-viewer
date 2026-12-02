"""Smoke tests: run the Streamlit script headless and click through the main controls."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def test_example_loads_with_three_views(app):
    assert app.sidebar.radio[0].value == "Example phantom"
    titles = [m.value for m in app.markdown]
    for view in ("Axial", "Coronal", "Sagittal"):
        assert any(t.startswith(f"**{view}**") for t in titles)
    assert any("label 3 (lesion)" in c.value for c in app.main.caption)  # starts on the lesion


def test_controls_rerun_cleanly(app):
    app.sidebar.toggle[0].set_value(False).run()  # neurological convention
    assert not app.exception
    app.sidebar.selectbox[0].select("CT brain").run()
    assert not app.exception
    app.sidebar.toggle[-1].set_value(True).run()  # outline-only overlay
    assert not app.exception
    axial_key = next(s.key for s in app.slider if s.key and s.key.startswith("idx-axial"))
    app.slider(key=axial_key).set_value(5).run()
    assert not app.exception
    assert "slice 5 /" in " ".join(m.value for m in app.markdown)


def test_upload_mode_without_file_shows_hint(app):
    app.sidebar.radio[0].set_value("NIfTI file").run()
    assert not app.exception
    assert "Upload a NIfTI file" in app.info[0].value

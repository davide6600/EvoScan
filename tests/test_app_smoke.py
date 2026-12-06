"""
Smoke tests for the Streamlit application (app.py) via streamlit.testing.v1.AppTest.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_boots_cleanly():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.sidebar.radio) == 1


def test_app_local_engine_biophysics_end_to_end():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Switch to Local Foundation Model branch
    at.sidebar.radio[0].set_value("🧪 Nucleotide Transformer & Local Models").run()
    assert not at.exception

    # Ensure cloud engine is excluded from local model dropdown
    model_select = at.sidebar.selectbox[0]
    assert all("AlphaGenome Atlas" not in opt for opt in model_select.options)

    # Select deterministic offline Bio-Physics engine (selectbox uses integer indices with format_func)
    biophysics_idx = next(idx for idx, opt in enumerate(model_select.options) if "Bio-Physics" in opt)
    model_select.set_value(biophysics_idx).run()
    assert not at.exception

    # Trigger analysis on the loaded preset sequence
    run_btn = next(b for b in at.button if "Run Zero-Shot DMS" in b.label)
    run_btn.click().run()
    assert not at.exception
    assert len(at.success) >= 1

    # Search input with regex metacharacters must not crash
    search_box = next(t for t in at.text_input if "Search specific mutation" in t.label)
    search_box.set_value("[A(").run()
    assert not at.exception

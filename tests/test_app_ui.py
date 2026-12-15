"""Headless UI tests with Streamlit's AppTest (renders pages, clicks real buttons).

Run:  python -m pytest tests/test_app_ui.py -q
"""
from __future__ import annotations

import glob
import os

import pytest
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = sorted(glob.glob(os.path.join(ROOT, "sample audios", "S vs SH", "*.wav")))[:3]

PAGE_SCRIPT = """
import sys
sys.path.insert(0, {root!r})
from ui.common import inject_css
from ui import {module} as page
inject_css()
page.render()
"""


def page_app(module: str) -> AppTest:
    return AppTest.from_string(PAGE_SCRIPT.format(root=ROOT, module=module), default_timeout=300)


def run(at: AppTest) -> AppTest:
    at.run(timeout=300)
    assert not at.exception, [e.value for e in at.exception]
    return at


def load_into(at: AppTest, store_key: str, paths: list[str]) -> None:
    from ui.common import add_file

    store = {}
    for p in paths:
        with open(p, "rb") as f:
            ok, msg = add_file(store, f.read(), os.path.basename(p))
            assert ok, msg
    at.session_state[store_key] = store


def button(at: AppTest, key: str = None, label_startswith: str = None):
    for b in at.button:
        if (key and b.key == key) or (label_startswith and str(b.label).startswith(label_startswith)):
            return b
    raise AssertionError(f"button {key or label_startswith} not found: "
                         f"{[(b.key, b.label) for b in at.button]}")


def test_full_app_renders():
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300)
    run(at)


def test_pages_render_empty():
    for m in ("cleaner_page", "normalizer_page", "about_page"):
        run(page_app(m))


def _widgets_without_help(at: AppTest) -> list[str]:
    groups = ("slider", "select_slider", "selectbox", "toggle", "number_input", "text_input",
              "radio", "button", "segmented_control")
    missing = []
    for g in groups:
        for w in getattr(at, g, []):
            if not str(getattr(w, "help", "") or "").strip():
                missing.append(f"{g}: {w.label}")
    return missing


@pytest.mark.skipif(not SAMPLES, reason="sample audios not present")
def test_every_control_has_help():
    """Every setting/button on both tools (Advanced mode, with results) has a '?' tooltip."""
    for module, store_key, mode_key, run_key in (
            ("cleaner_page", "files_cleaner", "cl__mode", "cl_run"),
            ("normalizer_page", "files_normalizer", "nm__mode", "nm_run")):
        at = run(page_app(module))
        load_into(at, store_key, SAMPLES[:2])
        at.session_state[mode_key] = "Advanced"
        if module == "normalizer_page":
            at.session_state["nm_clean_first"] = True   # show the cleaning controls too
        run(at)
        button(at, key=run_key).click()
        run(at)
        missing = _widgets_without_help(at)
        assert not missing, f"{module}: controls without help: {missing}"


@pytest.mark.skipif(not SAMPLES, reason="sample audios not present")
def test_cleaner_end_to_end():
    at = run(page_app("cleaner_page"))
    load_into(at, "files_cleaner", SAMPLES)
    run(at)
    button(at, key="cl_run").click()
    run(at)
    res = at.session_state["cleaner_results"]
    assert len(res) == len(SAMPLES)
    assert all(r["error"] is None for r in res.values()), [r["error"] for r in res.values()]
    # Strong preset + advanced mode + MP3 export, then reprocess without re-uploading
    at.session_state["cl__mode"] = "Advanced"
    run(at)
    at.segmented_control(key="cl__preset").set_value("Strong")
    at.session_state["clx_fmt"] = "MP3"
    run(at)
    assert at.session_state["cl_noise_reduction"] == 100
    button(at, key="cl_run").click()
    run(at)
    res = at.session_state["cleaner_results"]
    assert all(r["settings"]["noise_reduction"] == 100 for r in res.values())


@pytest.mark.skipif(not SAMPLES, reason="sample audios not present")
def test_normalizer_end_to_end():
    at = run(page_app("normalizer_page"))
    load_into(at, "files_normalizer", SAMPLES)
    run(at)
    button(at, label_startswith="Detect speech").click()
    run(at)
    assert len(at.session_state["nm_analysis"]) == len(SAMPLES)
    at.segmented_control(key="nm__preset").set_value("Pronunciation Dataset")
    run(at)
    assert at.session_state["nm_target_lufs"] == -19.0
    assert at.session_state["nmx_channels"] == "mono"
    button(at, key="nm_run").click()
    run(at)
    res = at.session_state["nm_results"]
    assert len(res) == len(SAMPLES)
    for item in res.values():
        assert item["error"] is None
        r = item["r"]
        assert abs(r.loud.lufs_after - (-19.0)) < 0.5
        assert r.loud.tp_after <= -1.4
        assert r.measured_lead_ms is not None and abs(r.measured_lead_ms - 300) <= 15
    button(at, label_startswith="Prepare ZIP").click()
    run(at)
    assert "nm_zip" in at.session_state
    import io
    import zipfile

    z = zipfile.ZipFile(io.BytesIO(at.session_state["nm_zip"][1]))
    names = z.namelist()
    assert len(names) == len(SAMPLES) and all(n.endswith("_normalized.wav") for n in names)


@pytest.mark.skipif(not SAMPLES, reason="sample audios not present")
def test_normalizer_with_cleaning():
    """Clean-first option: same loudness and alignment targets, cleaner actually applied."""
    import numpy as np

    at = run(page_app("normalizer_page"))
    load_into(at, "files_normalizer", SAMPLES)
    at.session_state["nm__mode"] = "Advanced"
    run(at)
    at.toggle(key="nm_clean_first").set_value(True)
    run(at)
    assert at.session_state["nmc__preset"] == "Light"
    assert at.session_state["nmc_noise_reduction"] == 25
    at.segmented_control(key="nmc__preset").set_value("Balanced")
    run(at)
    assert at.session_state["nmc_noise_reduction"] == 60
    button(at, key="nm_run").click()
    run(at)
    res = at.session_state["nm_results"]
    cleaned = at.session_state["nm_cleaned"]
    assert len(res) == len(SAMPLES) and len(cleaned) == len(SAMPLES)
    for fid, item in res.items():
        assert item["error"] is None, item["error"]
        assert item["cleaned"] == "Balanced"
        r = item["r"]
        assert abs(r.loud.lufs_after - (-16.0)) < 0.5
        assert r.loud.tp_after <= -0.9
        assert r.measured_lead_ms is not None and abs(r.measured_lead_ms - 300) <= 15
        # "before" loudness describes the upload, not the cleaned intermediate
        from processing.loudness_normalizer import measure_lufs
        a = at.session_state["files_normalizer"][fid]["audio"]
        assert abs(r.loud.lufs_before - measure_lufs(a.samples, a.sr)) < 0.01
        # the cleaned intermediate really differs from the original
        assert not np.allclose(cleaned[fid][1].samples, a.samples)
    # turning cleaning off marks results as outdated (different settings hash)
    at.toggle(key="nm_clean_first").set_value(False)
    run(at)
    assert any("Settings changed" in str(i.value) for i in at.info)

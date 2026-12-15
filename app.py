"""AICA Audio Studio: Streamlit entry point.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import logging
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("DF").setLevel(logging.ERROR)

import streamlit as st  # noqa: E402

from config import APP_NAME  # noqa: E402
from ui import about_page, cleaner_page, normalizer_page  # noqa: E402
from ui.common import inject_css  # noqa: E402
from utils.file_manager import cleanup_stale_temp  # noqa: E402

st.set_page_config(page_title=APP_NAME, page_icon="🎙️", layout="wide",
                   initial_sidebar_state="collapsed")


@st.cache_resource(show_spinner=False)
def _startup() -> bool:
    """Runs once per server process: clean leftovers, preload models (shared by all users)."""
    cleanup_stale_temp()
    from processing.noise_reduction import warmup
    from processing.silence_detector import _vad

    warmup()
    _vad()
    return True


inject_css()
with st.spinner("Loading audio models (first start only)…"):
    _startup()

pages = [
    st.Page(cleaner_page.render, title="Audio Cleaner", icon=":material/graphic_eq:",
            url_path="cleaner", default=True),
    st.Page(normalizer_page.render, title="Batch Normalizer", icon=":material/tune:",
            url_path="normalizer"),
    st.Page(about_page.render, title="Privacy & About", icon=":material/shield:",
            url_path="about"),
]
nav = st.navigation(pages, position="top")
nav.run()

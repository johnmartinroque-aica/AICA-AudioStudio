"""Browser recording via Streamlit's native `st.audio_input` (MediaRecorder API).

It provides real start/stop, a live duration timer, playback and re-recording,
and returns a WAV file. Browsers only allow microphone access on HTTPS or localhost.
"""
from __future__ import annotations

from datetime import datetime

import streamlit as st

from ui.help_text import HELP


def record_audio(key: str):
    """Returns (bytes, filename) once a recording exists, else None."""
    rec = st.audio_input(
        "Record from your microphone",
        key=key,
        help=HELP["record"],
    )
    if rec is None:
        return None
    data = rec.getvalue()
    if not data:
        return None
    name_key = f"{key}__name"
    sig = (len(data), hash(data[:4096]))
    if st.session_state.get(f"{key}__sig") != sig:
        st.session_state[f"{key}__sig"] = sig
        st.session_state[name_key] = f"recording_{datetime.now():%Y%m%d_%H%M%S}.wav"
    return data, st.session_state[name_key]

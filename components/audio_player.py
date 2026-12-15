"""Audio preview helpers."""
from __future__ import annotations

import streamlit as st

from processing.audio_exporter import preview_wav
from processing.audio_loader import AudioData

_MIME = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac", "ogg": "audio/ogg",
         "m4a": "audio/mp4", "aac": "audio/aac"}


def play_original(data: bytes, filename: str) -> None:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "wav"
    st.audio(data, format=_MIME.get(ext, "audio/wav"))


def play_processed(audio: AudioData, cache: dict, key: str) -> None:
    """Render a 16-bit WAV preview of processed audio (cached per result)."""
    if key not in cache:
        cache[key] = preview_wav(audio.samples, audio.sr)
    st.audio(cache[key], format="audio/wav")

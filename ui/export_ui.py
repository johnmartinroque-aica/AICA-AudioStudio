"""Output/export settings panel shared by both tools."""
from __future__ import annotations

import streamlit as st

from config import (BIT_DEPTH_CHOICES, BITRATE_CHOICES, LOSSY_FORMATS, OUTPUT_FORMATS,
                    SAMPLE_RATE_CHOICES, ExportSettings)
from processing.audio_exporter import EXT, encode
from ui.common import init_settings, read_settings


def _sr_label(v: int) -> str:
    return "Keep original" if v == 0 else f"{v / 1000:g} kHz"


def export_settings_panel(prefix: str, defaults: ExportSettings, show_prefix: bool = False
                          ) -> ExportSettings:
    init_settings(prefix, defaults)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.selectbox("Format", OUTPUT_FORMATS, key=f"{prefix}fmt",
                     help="WAV and FLAC are lossless. MP3, OGG and M4A (AAC) are compressed.")
    fmt = st.session_state[f"{prefix}fmt"]
    with c2:
        if fmt in LOSSY_FORMATS:
            st.selectbox("Bitrate", BITRATE_CHOICES, key=f"{prefix}bitrate_kbps",
                         format_func=lambda v: f"{v} kbps",
                         help="192 kbps or higher is transparent for speech in most cases.")
        else:
            depths = BIT_DEPTH_CHOICES if fmt == "WAV" else [16, 24]
            if st.session_state[f"{prefix}bit_depth"] not in depths:
                st.session_state[f"{prefix}bit_depth"] = 24
            st.selectbox("Bit depth", depths, key=f"{prefix}bit_depth",
                         format_func=lambda v: "32-bit float" if v == 32 else f"{v}-bit",
                         help="24-bit keeps full quality after processing. 16-bit is CD quality.")
    with c3:
        st.selectbox("Sample rate", SAMPLE_RATE_CHOICES, key=f"{prefix}sample_rate",
                     format_func=_sr_label,
                     help="Keep original avoids resampling. Resampling uses a high-quality "
                          "band-limited filter.")
    c4, c5, c6 = st.columns(3)
    with c4:
        st.selectbox("Channels", ["original", "mono", "stereo"], key=f"{prefix}channels",
                     format_func=lambda v: {"original": "Keep original", "mono": "Mono",
                                            "stereo": "Stereo"}[v])
    with c5:
        st.text_input("Filename suffix", key=f"{prefix}suffix", max_chars=40,
                      placeholder="e.g. _cleaned",
                      help="Appended to the original filename. Leave empty to keep the name.")
    if show_prefix:
        with c6:
            st.text_input("Filename prefix", key=f"{prefix}prefix", max_chars=40,
                          placeholder="e.g. en_")
    es = read_settings(prefix, ExportSettings)
    if fmt in LOSSY_FORMATS:
        st.caption("Lossy formats discard some detail. Choose WAV or FLAC for datasets and "
                   "further editing.")
    return es


def encoded(cache: dict, key: str, samples, sr: int, es: ExportSettings) -> tuple[bytes, str]:
    """Encode with caching. Returns (bytes, extension)."""
    ck = (key, tuple(sorted(es.to_dict().items())))
    if ck not in cache:
        data, _ = encode(samples, sr, es)
        cache[ck] = data
    return cache[ck], EXT[es.fmt]

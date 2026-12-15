"""Section 1: Audio Cleaner UI."""
from __future__ import annotations

import time

import numpy as np
import streamlit as st

from components.audio_player import play_original, play_processed
from components.audio_recorder import record_audio
from components.raw_recorder import clear_raw, record_raw
from components.waveform import ACCENT, MUTED, normalize_for_display, waveform_figure
from config import (CLEANER_PRESET_HELP, CLEANER_PRESETS, SAMPLE_RATE_CHOICES, CleanerSettings,
                    ExportSettings, noise_reduction_to_atten_db)
from processing.audio_cleaner import clean_audio
from processing.audio_exporter import MIME
from ui.common import (add_file, apply_values, chips, file_meta_chips, file_store,
                       glossary_expander, hero,
                       ingest_uploader, init_settings, label, persist_keys, read_settings,
                       settings_hash, stats, step)
from ui.export_ui import encoded, export_settings_panel
from ui.help_text import HELP as H
from utils.audio_metadata import fmt_duration, fmt_lufs
from utils.file_manager import build_output_name, human_size, make_zip

P = "cl_"       # processing settings keys
E = "clx_"      # export settings keys


def _results() -> dict:
    return st.session_state.setdefault("cleaner_results", {})


def _cache() -> dict:
    """Encoded downloads / previews for this session. Bounded to limit RAM."""
    c = st.session_state.setdefault("cleaner_cache", {})
    if len(c) > 60:
        c.clear()
    return c


def _apply_preset():
    name = st.session_state.get("cl__preset")
    if name in CLEANER_PRESETS:
        apply_values(P, CLEANER_PRESETS[name])


def _raw_info(info: dict) -> None:
    """What the raw recording really is, as reported by the browser."""
    b = info.get("browser") or {}
    kept = [n for k, n in (("noiseSuppression", "noise suppression"),
                           ("echoCancellation", "echo cancellation"),
                           ("autoGainControl", "automatic volume")) if b.get(k)]
    items = [f"{info.get('sr', 0) / 1000:g} kHz", "24-bit WAV, uncompressed",
             "stereo" if info.get("channels") == 2 else "mono",
             fmt_duration(float(info.get("seconds") or 0))]
    peak = float(info.get("peak") or 0)
    items.append(f"peak {20 * np.log10(peak):.1f} dBFS" if peak > 0 else "silent")
    items.append(("browser processing off", "ok") if not kept
                 else (f"browser kept {', '.join(kept)} on", "warn"))
    st.markdown(chips(items), unsafe_allow_html=True)
    if info.get("clipped"):
        st.warning("The recording clipped (it hit the maximum level), which distorts the voice. "
                   "Move back from the microphone or lower its input volume, then record again.")
    elif 0 < peak < 0.03:
        st.info("The recording is very quiet. It will still work, but moving closer to the "
                "microphone or raising its input volume gives a cleaner result.")


def _input_section(store: dict) -> None:
    step(1, "Add audio")
    tab_up, tab_rec = st.tabs(["Upload files", "Record in browser"])
    with tab_up:
        ingest_uploader(store, "cl_uploader", "Drag and drop audio files", H["upload"])
    with tab_rec:
        st.session_state.setdefault("cl__rec_mode", "Raw")
        st.session_state.setdefault("cl__rec_channels", "Mono")
        m1, m2 = st.columns([2, 1.3])
        with m1:
            st.segmented_control("Recording mode", ["Raw", "Browser-processed"],
                                 key="cl__rec_mode", help=H["record_mode"])
        raw = st.session_state.get("cl__rec_mode") != "Browser-processed"
        if raw:
            with m2:
                st.segmented_control("Channels", ["Mono", "Stereo"], key="cl__rec_channels",
                                     help=H["record_channels"])
            stereo = st.session_state.get("cl__rec_channels") == "Stereo"
            got = record_raw("cl_raw_recorder", channels=2 if stereo else 1)
            if got:
                data, name, info = got
                _raw_info(info)
                play_original(data, name)
                got = (data, name)
        else:
            got = record_audio("cl_recorder")
        if got:
            data, name = got
            c1, c2 = st.columns(2)
            with c1:
                st.download_button("Download original recording", data, file_name=name,
                                   mime="audio/wav", width="stretch",
                                   help=H["download_recording"])
            with c2:
                if st.button("Send to cleaner", type="primary", width="stretch",
                             help=H["send_to_cleaner"]):
                    ok, msg = add_file(store, data, name)
                    (st.toast if ok else st.warning)(
                        f"Added {name}" if ok else msg)
            if raw and st.button("Discard recording", key="cl_raw_clear",
                                 help=H["clear_recording"]):
                clear_raw("cl_raw_recorder")
                st.rerun()
        else:
            st.caption("Recording needs microphone permission and works on HTTPS or localhost.")

    if not store:
        return
    head_l, head_r = st.columns([3, 1])
    with head_l:
        label(f"{len(store)} file(s) ready")
    with head_r:
        if st.button("Clear all", width="stretch", key="cl_clear", help=H["clear_all"]):
            store.clear()
            _results().clear()
            _cache().clear()
            st.rerun()
    for fid, rec in list(store.items()):
        with st.container(border=True):
            c1, c2, c3 = st.columns([2.2, 3, 0.6], vertical_alignment="center")
            with c1:
                st.markdown(f'<div class="aica-filename">{rec["name"]}</div>'
                            + file_meta_chips(rec), unsafe_allow_html=True)
            with c2:
                play_original(rec["data"], rec["name"])
            with c3:
                if st.button("✕", key=f"cl_rm_{fid}", help=H["remove_file"]):
                    store.pop(fid, None)
                    _results().pop(fid, None)
                    st.rerun()


def _settings_section() -> CleanerSettings:
    step(2, "Cleaning settings")
    init_settings(P, CleanerSettings())
    st.session_state.setdefault("cl__preset", "Balanced")
    st.session_state.setdefault("cl__mode", "Simple")

    c1, c2 = st.columns([3, 1.3])
    with c1:
        st.segmented_control("Preset", list(CLEANER_PRESETS), key="cl__preset",
                             on_change=_apply_preset, selection_mode="single",
                             help=H["cleaner_preset"])
        preset = st.session_state.get("cl__preset")
        if preset:
            st.caption(CLEANER_PRESET_HELP[preset])
    with c2:
        st.segmented_control("Mode", ["Simple", "Advanced"], key="cl__mode", help=H["mode"])
    advanced = st.session_state.get("cl__mode") == "Advanced"

    with st.container(border=True):
        a, b = st.columns(2)
        with a:
            st.slider("Noise reduction strength", 0, 100, key=f"{P}noise_reduction",
                      help=H["noise_reduction"])
            atten = noise_reduction_to_atten_db(st.session_state[f"{P}noise_reduction"])
            st.caption("Off" if atten == 0 else
                       ("Removes as much noise as possible" if atten is None
                        else f"Removes up to {atten:.0f} dB of noise"))
        with b:
            st.slider("Voice preservation", 0, 100, key=f"{P}voice_preservation",
                      help=H["voice_preservation"])
        st.toggle("Audio enhancement (clarity)", key=f"{P}enhancement", help=H["enhancement"])

    if advanced:
        with st.expander("Advanced processing", expanded=True):
            a, b, c = st.columns(3)
            with a:
                label("Noise")
                st.toggle("Extra suppression (post-filter)", key=f"{P}post_filter",
                          help=H["post_filter"])
                st.slider("Background suppression between words (dB)", 0.0, 24.0, step=1.0,
                          key=f"{P}background_suppression_db", help=H["background_suppression"])
                st.slider("Speech enhancement intensity", 0, 100, key=f"{P}clarity",
                          disabled=not st.session_state[f"{P}enhancement"], help=H["clarity"])
            with b:
                label("Filters")
                st.select_slider("High-pass filter", options=[0, 40, 60, 70, 80, 100, 120, 150],
                                 key=f"{P}highpass_hz",
                                 format_func=lambda v: "Off" if v == 0 else f"{v} Hz",
                                 help=H["highpass"])
                st.select_slider("Low-pass filter",
                                 options=[0, 6000, 8000, 10000, 12000, 14000, 16000, 18000],
                                 key=f"{P}lowpass_hz",
                                 format_func=lambda v: "Off" if v == 0 else f"{v / 1000:g} kHz",
                                 help=H["lowpass"])
                st.selectbox("Input sample rate", SAMPLE_RATE_CHOICES, key=f"{P}input_sample_rate",
                             format_func=lambda v: "Keep original (recommended)" if v == 0
                             else f"Resample to {v / 1000:g} kHz",
                             help=H["input_sample_rate"])
            with c:
                label("Level & silence")
                st.toggle("Loudness normalization", key=f"{P}loudness_normalize",
                          help=H["loudness_normalize"])
                st.number_input("Target loudness (LUFS)", -40.0, -6.0, step=0.5,
                                key=f"{P}target_lufs", help=H["target_lufs"],
                                disabled=not st.session_state[f"{P}loudness_normalize"])
                st.number_input("True peak limit (dBTP)", -6.0, 0.0, step=0.1,
                                key=f"{P}true_peak_db", help=H["true_peak"])
                st.slider("Output volume adjustment (dB)", -12.0, 12.0, step=0.5,
                          key=f"{P}output_gain_db", help=H["output_gain"])
                st.toggle("Remove leading silence", key=f"{P}trim_leading",
                          help=H["trim_leading"])
                st.toggle("Remove trailing silence", key=f"{P}trim_trailing",
                          help=H["trim_trailing"])
                st.slider("Silence kept around speech (ms)", 0, 1000, step=10,
                          key=f"{P}trim_keep_ms", help=H["trim_keep"],
                          disabled=not (st.session_state[f"{P}trim_leading"]
                                        or st.session_state[f"{P}trim_trailing"]))
    glossary_expander()
    return read_settings(P, CleanerSettings)


def _process(store: dict, s: CleanerSettings, ids: list[str]) -> None:
    results = _results()
    bar = st.progress(0.0, text="Starting…")
    n = len(ids)
    t_all = time.perf_counter()
    errors = []
    for i, fid in enumerate(ids):
        rec = store[fid]

        def prog(f, msg, i=i, name=rec["name"]):
            bar.progress(min(1.0, (i + f) / n), text=f"{name} — {msg}")

        try:
            res = clean_audio(rec["audio"], s, prog)
            results[fid] = {"result": res, "settings": s.to_dict(),
                            "hash": settings_hash(s), "error": None}
        except Exception as e:
            results[fid] = {"result": None, "settings": s.to_dict(), "hash": settings_hash(s),
                            "error": f"{type(e).__name__}: {e}"}
            errors.append(rec["name"])
    bar.empty()
    dt = time.perf_counter() - t_all
    if errors:
        st.session_state["cl__flash"] = ("error", f"{len(errors)} file(s) failed: {', '.join(errors)}")
    else:
        st.session_state["cl__flash"] = ("success", f"Cleaned {n} file(s) in {dt:.1f} s")


def _results_section(store: dict, s: CleanerSettings, es: ExportSettings) -> None:
    results = {fid: r for fid, r in _results().items() if fid in store}
    if not results:
        return
    step(4, "Compare and download")
    cur_hash = settings_hash(s)
    stale = [fid for fid, r in results.items() if r["hash"] != cur_hash]
    if stale:
        st.info("Settings changed since these files were processed. Click **Reprocess** to "
                "apply the new settings, with no need to upload again.")
    zip_files = []
    cache = _cache()
    for fid, r in results.items():
        rec = store[fid]
        with st.container(border=True):
            if r["error"]:
                st.markdown(f'<div class="aica-filename">{rec["name"]}</div>'
                            + chips([("Failed", "err")]), unsafe_allow_html=True)
                st.error(r["error"])
                if st.button("Retry", key=f"cl_retry_{fid}", help=H["retry"]):
                    _process(store, s, [fid])
                    st.rerun()
                continue
            res = r["result"]
            a0, a1 = rec["audio"], res.audio
            st.markdown(f'<div class="aica-filename">{rec["name"]}</div>'
                        + chips([("Cleaned", "ok")] + ([("Outdated settings", "warn")]
                                                        if fid in stale else [])),
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                label("Original")
                play_original(rec["data"], rec["name"])
            with c2:
                label("Cleaned")
                play_processed(a1, cache, f"pv_{fid}_{r['hash']}")
            fig = waveform_figure([
                ("Original", normalize_for_display(a0.mono()), a0.sr, MUTED),
                ("Cleaned", normalize_for_display(a1.mono()) * 0.98, a1.sr, ACCENT),
            ], height=150)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False},
                            key=f"cl_wf_{fid}_{r['hash']}")

            out_name_default = build_output_name(rec["name"], "x", es.suffix)[:-2]
            name_key = f"cl_name_{fid}"
            if st.session_state.get(f"{name_key}__base") != out_name_default:
                st.session_state[name_key] = out_name_default
                st.session_state[f"{name_key}__base"] = out_name_default
            data, ext = encoded(cache, fid + r["hash"], a1.samples, a1.sr, es)
            fname = build_output_name(rec["name"], ext, custom=st.session_state.get(name_key))
            zip_files.append((fname, data))
            stats([
                ("Duration", f"{fmt_duration(a0.duration)} → {fmt_duration(a1.duration)}"),
                ("Sample rate", f"{a0.sr / 1000:g} kHz → {(es.sample_rate or a1.sr) / 1000:g} kHz"),
                ("Loudness", f"{fmt_lufs(res.lufs_before)} → {fmt_lufs(res.lufs_after)}"),
                ("File size", f"{human_size(rec['size'])} → {human_size(len(data))}"),
                ("Processing", f"{res.seconds:.2f} s"),
            ])
            with st.expander("Processing steps"):
                st.caption(H["processing_steps"])
                st.markdown("\n".join(f"- {x}" for x in res.steps) or "No processing applied.")
            d1, d2 = st.columns([2, 1], vertical_alignment="bottom")
            with d1:
                st.text_input("Output filename", key=name_key, help=H["output_filename"])
            with d2:
                st.download_button(f"Download {ext.upper()}", data, file_name=fname,
                                   mime=MIME[es.fmt], type="primary", width="stretch",
                                   key=f"cl_dl_{fid}",
                                   help=f"Save the cleaned file as **{fname}**.")
    if len(zip_files) > 1:
        st.download_button(f"Download all ({len(zip_files)} files, ZIP)", make_zip(zip_files),
                           file_name="cleaned_audio.zip", mime="application/zip",
                           width="stretch", key="cl_zip", help=H["zip"])


def render() -> None:
    persist_keys(P, CleanerSettings,
                 extra=("cl__preset", "cl__mode", "cl__rec_mode", "cl__rec_channels"))
    persist_keys(E, ExportSettings)
    persist_keys("cl_name_")
    hero("Section 1", "Audio Cleaner",
         "Remove background noise such as fans, air conditioning, hiss, hum and keyboard clicks "
         "while keeping the speaker's natural voice and every consonant.")
    store = file_store("cleaner")
    _input_section(store)
    s = _settings_section()

    step(3, "Output")
    es = export_settings_panel(E, ExportSettings())

    flash = st.session_state.pop("cl__flash", None)
    if store:
        results = _results()
        label_btn = "Reprocess all" if any(fid in results for fid in store) else "Clean audio"
        c1, c2 = st.columns([1, 2])
        with c1:
            run = st.button(f"{label_btn} ({len(store)})", type="primary",
                            width="stretch", key="cl_run",
                            help=H["reprocess"] if label_btn.startswith("Re")
                            else "Clean every file in the list with the settings above.")
        if run:
            _process(store, s, list(store))
            st.rerun()
    else:
        st.caption("Add or record audio to start.")
    if flash:
        (st.success if flash[0] == "success" else st.error)(flash[1])
    _results_section(store, s, es)

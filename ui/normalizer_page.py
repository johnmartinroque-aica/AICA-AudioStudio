"""Section 2: Batch Audio Normalizer UI."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import streamlit as st

from components.audio_player import play_original, play_processed
from components.waveform import ACCENT, ACCENT_2, MUTED, normalize_for_display, waveform_figure
from config import (APP_NAME, CLEANER_PRESET_HELP, CLEANER_PRESETS, NORMALIZER_CLEAN_PRESET,
                    NORMALIZER_EXPORT_PRESETS, NORMALIZER_PRESETS, CleanerSettings,
                    ExportSettings, NormalizerSettings, noise_reduction_to_atten_db)
from processing.audio_exporter import MIME
from processing.batch_normalizer import analyze, preclean, process
from processing.loudness_normalizer import measure_lufs
from ui.common import (apply_values, chips, column_help, file_store, glossary_expander,
                       hero, ingest_uploader,
                       init_settings,
                       label, persist_keys, read_settings, settings_hash, stats, step)
from ui.export_ui import encoded, export_settings_panel
from ui.help_text import HELP as H
from utils.audio_metadata import channels_label, fmt_duration
from utils.file_manager import build_output_name, dedupe, make_zip

P = "nm_"
E = "nmx_"
C = "nmc_"      # Audio Cleaner settings used inside the normalizer
LEAD_CHOICES = ["100 ms", "200 ms", "300 ms", "500 ms", "Custom"]
LUFS_CHOICES = {"Speech (−16 LUFS)": -16.0, "Speech, mono (−19 LUFS)": -19.0, "Custom": None}
PAGE = 25


def _state(name: str) -> dict:
    return st.session_state.setdefault(f"nm_{name}", {})


def _cache() -> dict:
    c = st.session_state.setdefault("nm_cache", {})
    if len(c) > 1500:
        c.clear()
    return c


def _sync_choices():
    lead = st.session_state[f"{P}lead_ms"]
    st.session_state["nm__lead_choice"] = f"{lead} ms" if f"{lead} ms" in LEAD_CHOICES else "Custom"
    t = st.session_state[f"{P}target_lufs"]
    st.session_state["nm__lufs_choice"] = next(
        (k for k, v in LUFS_CHOICES.items() if v is not None and abs(v - t) < 1e-6), "Custom")


def _apply_preset():
    name = st.session_state.get("nm__preset")
    if name in NORMALIZER_PRESETS:
        apply_values(P, NORMALIZER_PRESETS[name])
        apply_values(E, NORMALIZER_EXPORT_PRESETS[name])
        _sync_choices()


def _on_lead_choice():
    c = st.session_state.get("nm__lead_choice")
    if c and c != "Custom":
        st.session_state[f"{P}lead_ms"] = int(c.split()[0])


def _on_lufs_choice():
    v = LUFS_CHOICES.get(st.session_state.get("nm__lufs_choice"))
    if v is not None:
        st.session_state[f"{P}target_lufs"] = v


def _apply_clean_preset():
    name = st.session_state.get("nmc__preset")
    if name in CLEANER_PRESETS:
        apply_values(C, CLEANER_PRESETS[name])


def _clean_label(cs: CleanerSettings) -> str:
    """Name of the cleaning preset these settings match, else 'Custom'."""
    d = cs.to_dict()
    for name, vals in CLEANER_PRESETS.items():
        if all(d.get(k) == v for k, v in vals.items()):
            return name
    return "Custom"


def _clean_hash(s: NormalizerSettings, cs: CleanerSettings) -> str:
    return settings_hash(cs) if s.clean_first else "off"


def _run_hash(s: NormalizerSettings, cs: CleanerSettings) -> str:
    return settings_hash(s, cs) if s.clean_first else settings_hash(s)


def _det_hash(s: NormalizerSettings, cs: CleanerSettings) -> str:
    d = {k: getattr(s, k) for k in ("sensitivity", "min_speech_ms", "min_silence_ms")}
    d["clean"] = _clean_hash(s, cs)
    return json.dumps(d, sort_keys=True)


def _cleaned(store: dict, fid: str, s: NormalizerSettings, cs: CleanerSettings):
    """The cleaned version of one file (cached per cleaning settings), or None when the
    cleaning step is off."""
    if not s.clean_first:
        return None
    cache = _state("cleaned")
    h = _clean_hash(s, cs)
    hit = cache.get(fid)
    if hit is None or hit[0] != h:
        hit = (h, preclean(store[fid]["audio"], cs).audio)
        cache[fid] = hit
    return hit[1]


# ------------------------------------------------------------------ files
def _files_section(store: dict, s: NormalizerSettings, cs: CleanerSettings) -> list[str]:
    step(1, "Upload recordings")
    ingest_uploader(store, "nm_uploader", "Drag and drop audio files (multiple allowed)",
                    H["upload"])
    if not store:
        st.caption("Upload the recordings you want to make consistent, e.g. a set of words or "
                   "sentences.")
        return []
    lufs = _state("lufs")
    analysis = _state("analysis")
    results = _state("results")
    dh = _det_hash(s, cs)
    rows = []
    for fid, rec in store.items():
        a = rec["audio"]
        if fid not in lufs:
            lufs[fid] = measure_lufs(a.samples, a.sr)
        an = analysis.get(fid)
        an_ok = an is not None and an["hash"] == dh
        b = an["bounds"] if an_ok else None
        r = results.get(fid)
        status = ("Failed" if r and r.get("error") else "Processed" if r else
                  "Analyzed" if an_ok else "Ready")
        rows.append({
            "Filename": rec["name"],
            "Duration": fmt_duration(a.duration),
            "Sample rate": f"{a.sr / 1000:g} kHz",
            "Channels": channels_label(a.channels),
            "Current loudness": (f"{lufs[fid]:.1f} LUFS" if np.isfinite(lufs[fid]) else "silent"),
            "Detected onset": (f"{b.onset_s * 1000:.0f} ms" if b and b.found
                               else ("no speech" if b else "—")),
            "Speech end": f"{b.offset_s * 1000:.0f} ms" if b and b.found else "—",
            "Status": status,
        })
    ids = list(store)
    df = pd.DataFrame(rows)
    label(f"{len(store)} file(s) · select rows to preview or remove", help=H["file_table"])
    ev = st.dataframe(df, hide_index=True, width="stretch", on_select="rerun",
                      selection_mode="multi-row", key=f"nm_table_{len(store)}",
                      column_config=column_help(df.columns),
                      height=min(420, 38 + 35 * len(df)))
    selected = [ids[i] for i in ev.selection.rows if i < len(ids)] if ev and ev.selection else []
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Detect speech boundaries", width="stretch",
                     help=H["detect"]):
            _analyze(store, s, cs, ids)
            st.rerun()
    with c2:
        if st.button(f"Remove selected ({len(selected)})", disabled=not selected,
                     width="stretch", help=H["remove_selected"]):
            for fid in selected:
                for d in (store, lufs, analysis, results, _state("cleaned")):
                    d.pop(fid, None)
            st.rerun()
    with c3:
        if st.button("Clear all", width="stretch", key="nm_clear", help=H["clear_all"]):
            for d in (store, lufs, analysis, results, _state("cleaned"), _cache()):
                d.clear()
            st.session_state.pop("nm_zip", None)
            st.rerun()
    _boundary_preview(store, s, cs, selected[:1] or ids[:1])
    return ids


def _analyze(store: dict, s: NormalizerSettings, cs: CleanerSettings, ids: list[str]) -> None:
    analysis = _state("analysis")
    bar = st.progress(0.0, text="Detecting speech…")
    dh = _det_hash(s, cs)
    verb = "Cleaning and analysing" if s.clean_first else "Analysing"
    for i, fid in enumerate(ids):
        rec = store[fid]
        bar.progress(i / len(ids), text=f"{verb} {rec['name']}")
        try:
            b, lufs = analyze(rec["audio"], s, _cleaned(store, fid, s, cs))
            analysis[fid] = {"bounds": b, "hash": dh}
        except Exception as e:
            analysis[fid] = {"bounds": None, "hash": dh, "error": str(e)}
    bar.empty()


def _boundary_preview(store: dict, s: NormalizerSettings, cs: CleanerSettings,
                      ids: list[str]) -> None:
    if not ids:
        return
    fid = ids[0]
    rec = store[fid]
    an = _state("analysis").get(fid)
    with st.expander(f"Preview: {rec['name']}", expanded=bool(an)):
        play_original(rec["data"], rec["name"])
        a = rec["audio"]
        markers, regions = [], []
        if an and an.get("bounds") is not None and an["hash"] == _det_hash(s, cs):
            b = an["bounds"]
            if b.found:
                keep_from = max(0.0, b.onset_s - s.safety_ms / 1000)
                markers = [(b.onset_s, f"onset {b.onset_s * 1000:.0f} ms", "#059669"),
                           (b.offset_s, f"end {b.offset_s * 1000:.0f} ms", "#DC2626")]
                regions = [(keep_from, b.offset_s, "#059669")]
                st.caption(
                    f"Speech detected from **{b.onset_s * 1000:.0f} ms** to "
                    f"**{b.offset_s * 1000:.0f} ms**"
                    + (f" (raw VAD onset {b.vad_onset_s * 1000:.0f} ms; refined for weak consonants)"
                       if b.vad_onset_s is not None else "")
                    + f". The output keeps {s.safety_ms} ms before the onset (safety buffer) and "
                      f"will start speech at {s.lead_ms} ms.")
            else:
                st.warning("No speech detected in this file. Try a higher sensitivity.")
        else:
            st.caption("Click **Detect speech boundaries** to see where speech starts and ends.")
        st.plotly_chart(waveform_figure([("Original", normalize_for_display(a.mono()), a.sr,
                                          ACCENT_2)], markers=markers, regions=regions,
                                        height=170),
                        width="stretch", config={"displayModeBar": False},
                        key=f"nm_prev_{fid}")


# ------------------------------------------------------------------ settings
def _init_clean() -> None:
    init_settings(C, CleanerSettings(**CLEANER_PRESETS[NORMALIZER_CLEAN_PRESET]))
    st.session_state.setdefault("nmc__preset", NORMALIZER_CLEAN_PRESET)


def _clean_settings(adv: bool) -> None:
    """Optional Audio Cleaner pass, with the same parameters as the Audio Cleaner tab."""
    with st.container(border=True):
        label("Noise removal")
        st.toggle("Clean audio first (AI noise removal)", key=f"{P}clean_first",
                  help=H["clean_first"])
        if not st.session_state[f"{P}clean_first"]:
            st.caption("Off: files are normalized as uploaded. Turn on to remove background "
                       "noise first, with the same AI model and settings as the Audio Cleaner.")
            return
        st.segmented_control("Cleaning preset", list(CLEANER_PRESETS), key="nmc__preset",
                             on_change=_apply_clean_preset, selection_mode="single",
                             help=H["cleaner_preset"])
        preset = st.session_state.get("nmc__preset")
        if preset:
            st.caption(CLEANER_PRESET_HELP[preset])
        a, b = st.columns(2)
        with a:
            st.slider("Noise reduction strength", 0, 100, key=f"{C}noise_reduction",
                      help=H["noise_reduction"])
            atten = noise_reduction_to_atten_db(st.session_state[f"{C}noise_reduction"])
            st.caption("Off" if atten == 0 else
                       ("Removes as much noise as possible" if atten is None
                        else f"Removes up to {atten:.0f} dB of noise"))
        with b:
            st.slider("Voice preservation", 0, 100, key=f"{C}voice_preservation",
                      help=H["voice_preservation"])
        st.toggle("Audio enhancement (clarity)", key=f"{C}enhancement", help=H["enhancement"])
        if adv:
            a, b = st.columns(2)
            with a:
                st.toggle("Extra suppression (post-filter)", key=f"{C}post_filter",
                          help=H["post_filter"])
                st.slider("Background suppression between words (dB)", 0.0, 24.0, step=1.0,
                          key=f"{C}background_suppression_db", help=H["background_suppression"])
                st.slider("Speech enhancement intensity", 0, 100, key=f"{C}clarity",
                          disabled=not st.session_state[f"{C}enhancement"], help=H["clarity"])
            with b:
                st.select_slider("High-pass filter", options=[0, 40, 60, 70, 80, 100, 120, 150],
                                 key=f"{C}highpass_hz",
                                 format_func=lambda v: "Off" if v == 0 else f"{v} Hz",
                                 help=H["highpass"])
                st.select_slider("Low-pass filter",
                                 options=[0, 6000, 8000, 10000, 12000, 14000, 16000, 18000],
                                 key=f"{C}lowpass_hz",
                                 format_func=lambda v: "Off" if v == 0 else f"{v / 1000:g} kHz",
                                 help=H["lowpass"])
            st.caption("Volume, silence and sample rate are set by the normalizer, so the "
                       "Audio Cleaner's level and trimming options are not used here.")


def _settings_section() -> tuple[NormalizerSettings, CleanerSettings]:
    step(2, "Normalization settings")
    init_settings(P, NormalizerSettings())
    _init_clean()
    init_settings(E, ExportSettings(suffix="_normalized"))
    if "nm__preset" not in st.session_state:
        st.session_state["nm__preset"] = "English Speech"
        _apply_preset()
    st.session_state.setdefault("nm__mode", "Simple")
    if "nm__lead_choice" not in st.session_state:
        _sync_choices()

    c1, c2 = st.columns([3, 1.3])
    with c1:
        st.segmented_control("Preset", list(NORMALIZER_PRESETS) + ["Custom"], key="nm__preset",
                             on_change=_apply_preset, help=H["normalizer_preset"])
        st.caption({
            "English Speech": "−16 LUFS, −1 dBTP, 300 ms before speech, 500 ms after.",
            "Pronunciation Dataset": "−19 LUFS, −1.5 dBTP, 300 ms lead, 400 ms tail, mono "
                                     "48 kHz 24-bit WAV, extra-sensitive onset detection.",
            "Custom": "Your own settings: adjust anything below.",
        }.get(st.session_state.get("nm__preset") or "Custom", ""))
    with c2:
        st.segmented_control("Mode", ["Simple", "Advanced"], key="nm__mode", help=H["mode"])
    adv = st.session_state.get("nm__mode") == "Advanced"

    with st.container(border=True):
        a, b = st.columns(2)
        with a:
            label("Loudness")
            st.selectbox("Target loudness", list(LUFS_CHOICES), key="nm__lufs_choice",
                         on_change=_on_lufs_choice, help=H["target_loudness_choice"])
            if st.session_state["nm__lufs_choice"] == "Custom":
                st.number_input("Custom target (LUFS)", -40.0, -6.0, step=0.5,
                                key=f"{P}target_lufs", help=H["custom_lufs"])
            st.number_input("True peak limit (dBTP)", -6.0, 0.0, step=0.1, key=f"{P}true_peak_db",
                            help=H["true_peak"])
        with b:
            label("Silence alignment")
            st.segmented_control("Silence before speech", LEAD_CHOICES, key="nm__lead_choice",
                                 on_change=_on_lead_choice, help=H["lead_silence"])
            if st.session_state.get("nm__lead_choice") == "Custom":
                st.number_input("Custom leading silence (ms)", 0, 10000, step=10,
                                key=f"{P}lead_ms", help=H["custom_lead"])
            st.radio("Silence after speech", ["target", "preserve", "remove"],
                     key=f"{P}trail_mode", horizontal=True,
                     format_func=lambda v: {"target": "Set to target", "preserve": "Keep original",
                                            "remove": "Remove"}[v],
                     help=H["trail_mode"])
            if st.session_state[f"{P}trail_mode"] == "target":
                st.number_input("Trailing silence (ms)", 0, 10000, step=10, key=f"{P}trail_ms",
                                help=H["trail_ms"])

    _clean_settings(adv)

    if adv:
        with st.expander("Advanced settings", expanded=True):
            a, b, c = st.columns(3)
            with a:
                label("Loudness")
                st.selectbox("Normalization mode", ["lufs", "peak", "off"],
                             key=f"{P}loudness_mode",
                             format_func=lambda v: {"lufs": "Loudness (LUFS), recommended",
                                                    "peak": "Peak normalization",
                                                    "off": "Off (align silence only)"}[v],
                             help=H["norm_mode"])
                if st.session_state[f"{P}loudness_mode"] == "peak":
                    st.number_input("Peak target (dBTP)", -12.0, 0.0, step=0.5,
                                    key=f"{P}peak_target_db", help=H["peak_target"])
                st.slider("Maximum gain (dB)", 0.0, 40.0, step=1.0, key=f"{P}max_gain_db",
                          help=H["max_gain"])
                st.toggle("Dynamic range compression", key=f"{P}compression",
                          help=H["compression"])
                if st.session_state[f"{P}compression"]:
                    st.slider("Ratio", 1.2, 4.0, step=0.1, key=f"{P}compression_ratio",
                              help=H["comp_ratio"])
                    st.slider("Threshold (dB relative to loudness)", -20.0, 6.0, step=1.0,
                              key=f"{P}compression_threshold_db", help=H["comp_threshold"])
            with b:
                label("Speech detection")
                st.slider("Detection sensitivity", 0, 100, key=f"{P}sensitivity",
                          help=H["sensitivity"])
                st.number_input("Safety buffer (ms)", 0, 500, step=5, key=f"{P}safety_ms",
                                help=H["safety_ms"])
                st.number_input("Minimum speech duration (ms)", 20, 2000, step=10,
                                key=f"{P}min_speech_ms",
                                help=H["min_speech"])
                st.number_input("Minimum silence duration (ms)", 20, 2000, step=10,
                                key=f"{P}min_silence_ms",
                                help=H["min_silence"])
            with c:
                label("Other")
                st.toggle("Align leading silence", key=f"{P}align_leading",
                          help=H["align_leading"])
                st.number_input("Maximum expected leading silence (ms)", 100, 60000, step=100,
                                key=f"{P}max_lead_ms",
                                help=H["max_lead"])

    glossary_expander()
    return read_settings(P, NormalizerSettings), read_settings(C, CleanerSettings)


def _preset_io(s: NormalizerSettings, cs: CleanerSettings, es: ExportSettings) -> None:
    with st.expander("Save or load a settings preset"):
        payload = json.dumps({"app": APP_NAME, "kind": "normalizer", "settings": s.to_dict(),
                              "cleaner": cs.to_dict(), "export": es.to_dict()}, indent=2)
        c1, c2 = st.columns(2)
        with c1:
            st.download_button("Save current settings (.json)", payload,
                               file_name="normalizer_preset.json", mime="application/json",
                               width="stretch", help=H["save_preset"])
        with c2:
            up = st.file_uploader("Load preset", type=["json"], key="nm_preset_up",
                                  help=H["load_preset"])
            if up is not None and st.session_state.get("nm__preset_loaded") != up.file_id:
                try:
                    data = json.loads(up.getvalue().decode("utf-8"))
                    if data.get("kind") != "normalizer":
                        raise ValueError("not a Batch Normalizer preset")
                    apply_values(P, NormalizerSettings.from_dict(data["settings"]).to_dict())
                    apply_values(E, ExportSettings.from_dict(data.get("export", {})).to_dict())
                    if "cleaner" in data:
                        apply_values(C, CleanerSettings.from_dict(data["cleaner"]).to_dict())
                        st.session_state["nmc__preset"] = None
                    st.session_state["nm__preset"] = "Custom"
                    _sync_choices()
                    st.session_state["nm__preset_loaded"] = up.file_id
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not load preset: {e}")


# ------------------------------------------------------------------ processing
def _process(store: dict, s: NormalizerSettings, cs: CleanerSettings, ids: list[str]) -> None:
    results = _state("results")
    h = _run_hash(s, cs)
    bar = st.progress(0.0, text="Starting…")
    t0 = time.perf_counter()
    verb = "Cleaning and normalizing" if s.clean_first else "Processing"
    for i, fid in enumerate(ids):
        rec = store[fid]
        bar.progress(i / len(ids), text=f"{verb} {i + 1}/{len(ids)}: {rec['name']}")
        try:
            r = process(rec["audio"], s, _cleaned(store, fid, s, cs))
            results[fid] = {"r": r, "hash": h, "error": None,
                            "cleaned": _clean_label(cs) if s.clean_first else None}
            _state("analysis")[fid] = {"bounds": r.bounds, "hash": _det_hash(s, cs)}
        except Exception as e:
            results[fid] = {"r": None, "hash": h, "error": f"{type(e).__name__}: {e}"}
    bar.empty()
    st.session_state.pop("nm_zip", None)
    st.session_state["nm__last_run"] = {"n": len(ids), "seconds": time.perf_counter() - t0}


def _out_name(rec: dict, es: ExportSettings, ext: str) -> str:
    return build_output_name(rec["name"], ext, es.suffix, es.prefix)


def _results_section(store: dict, s: NormalizerSettings, cs: CleanerSettings,
                     es: ExportSettings) -> None:
    results = {fid: r for fid, r in _state("results").items() if fid in store}
    if not results:
        return
    step(4, "Results")
    h = _run_hash(s, cs)
    if any(r["hash"] != h for r in results.values()):
        st.info("Settings changed since processing. Click **Process all** again to apply them.")
    run = st.session_state.get("nm__last_run", {})
    ok = [fid for fid, r in results.items() if not r["error"]]
    failed = [fid for fid, r in results.items() if r["error"]]
    lufs_after = [results[f]["r"].loud.lufs_after for f in ok
                  if np.isfinite(results[f]["r"].loud.lufs_after)]
    leads = [results[f]["r"].measured_lead_ms for f in ok
             if results[f]["r"].measured_lead_ms is not None]
    stats([
        ("Processed", f"{len(ok)} / {len(results)}"),
        ("Failed", str(len(failed))),
        ("Processing time", f"{run.get('seconds', 0):.1f} s"),
        ("Loudness spread", f"{max(lufs_after) - min(lufs_after):.2f} LU" if lufs_after else "—"),
        ("Leading silence", f"{min(leads):.0f}–{max(leads):.0f} ms" if leads else "—"),
    ])

    rows = []
    for fid, item in results.items():
        rec = store[fid]
        r = item["r"]
        if item["error"]:
            rows.append({"Filename": rec["name"], "Original LUFS": None, "Final LUFS": None,
                         "Detected onset (ms)": None, "Original lead (ms)": None,
                         "Final leading silence (ms)": None, "True peak (dBTP)": None,
                         "Cleaning": None, "Status": "❌ " + item["error"]})
            continue
        status = "✅ OK" if not r.warnings else "⚠️ " + "; ".join(r.warnings)
        fl = r.measured_lead_ms if r.measured_lead_ms is not None else r.final_lead_ms
        rows.append({
            "Filename": rec["name"],
            "Original LUFS": round(r.loud.lufs_before, 1) if np.isfinite(r.loud.lufs_before) else None,
            "Final LUFS": round(r.loud.lufs_after, 1) if np.isfinite(r.loud.lufs_after) else None,
            "Detected onset (ms)": round(r.bounds.onset_s * 1000) if r.bounds.found else None,
            "Original lead (ms)": round(r.original_lead_ms) if r.original_lead_ms is not None else None,
            "Final leading silence (ms)": round(fl) if fl is not None else None,
            "True peak (dBTP)": round(r.loud.tp_after, 2),
            "Cleaning": item.get("cleaned") or "Off",
            "Status": status,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config=column_help(rows[0].keys() if rows else []),
                 height=min(460, 38 + 35 * len(rows)))

    if failed:
        if st.button(f"Retry {len(failed)} failed file(s)", help=H["retry_failed"]):
            _process(store, s, cs, failed)
            st.rerun()

    cache = _cache()
    # ZIP: built on demand (encoding hundreds of files on every rerun would be wasteful)
    zkey = (h, tuple(sorted(es.to_dict().items())), tuple(ok))
    c1, c2 = st.columns([1, 2])
    with c1:
        if st.session_state.get("nm_zip", (None,))[0] != zkey:
            if st.button(f"Prepare ZIP ({len(ok)} files)", type="primary",
                         width="stretch", disabled=not ok, help=H["prepare_zip"]):
                bar = st.progress(0.0, text="Encoding…")
                files = []
                for i, fid in enumerate(ok):
                    a = results[fid]["r"].audio
                    data, ext = encoded(cache, fid + results[fid]["hash"], a.samples, a.sr, es)
                    files.append((_out_name(store[fid], es, ext), data))
                    bar.progress((i + 1) / len(ok))
                bar.empty()
                st.session_state["nm_zip"] = (zkey, make_zip(files))
                st.rerun()
        else:
            st.download_button(f"Download ZIP ({len(ok)} files)", st.session_state["nm_zip"][1],
                               file_name="normalized_audio.zip", mime="application/zip",
                               type="primary", width="stretch", help=H["zip"])

    # Before/after comparison for one file
    if ok:
        labels = dedupe([store[fid]["name"] for fid in ok])
        by_label = dict(zip(labels, ok))
        if st.session_state.get("nm_compare") not in by_label:
            st.session_state.pop("nm_compare", None)
        sel_label = st.selectbox("Compare before / after", labels, key="nm_compare",
                                 help=H["compare"])
        sel = by_label[sel_label]
        _compare(store[sel], results[sel], s, es, cache, sel)

    # Individual downloads (paginated)
    if ok:
        with st.expander(f"Individual downloads ({len(ok)})", expanded=len(ok) <= 10):
            pages = (len(ok) - 1) // PAGE + 1
            page = st.number_input("Page", 1, pages, 1, key="nm_page") if pages > 1 else 1
            chunk = ok[(page - 1) * PAGE: page * PAGE]
            names = dedupe([_out_name(store[f], es, "x")[:-2] for f in ok])
            name_of = dict(zip(ok, names))
            for fid in chunk:
                a = results[fid]["r"].audio
                data, ext = encoded(cache, fid + results[fid]["hash"], a.samples, a.sr, es)
                c1, c2 = st.columns([3, 1], vertical_alignment="center")
                with c1:
                    st.markdown(f"**{name_of[fid]}.{ext}**")
                with c2:
                    st.download_button("Download", data, file_name=f"{name_of[fid]}.{ext}",
                                       mime=MIME[es.fmt], key=f"nm_dl_{fid}",
                                       help=f"Save **{name_of[fid]}.{ext}**",
                                       width="stretch")


def _compare(rec: dict, item: dict, s: NormalizerSettings, es: ExportSettings, cache: dict,
             fid: str) -> None:
    r = item["r"]
    a0, a1 = rec["audio"], r.audio
    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            label("Before")
            play_original(rec["data"], rec["name"])
        with c2:
            label("After")
            play_processed(a1, cache, f"pv_{fid}_{item['hash']}")
        m0 = [(r.bounds.onset_s, "onset", "#059669")] if r.bounds.found else []
        lead = (r.measured_lead_ms or r.final_lead_ms or 0) / 1000
        m1 = [(lead, f"onset {lead * 1000:.0f} ms", "#059669")] if r.bounds.found else []
        # Same scale for before/after so loudness change is visible
        st.plotly_chart(waveform_figure([("Before", a0.mono(), a0.sr, MUTED)], markers=m0,
                                        height=130),
                        width="stretch", config={"displayModeBar": False},
                        key=f"nm_wf0_{fid}_{item['hash']}")
        st.plotly_chart(waveform_figure([("After", a1.mono(), a1.sr, ACCENT)], markers=m1,
                                        height=130),
                        width="stretch", config={"displayModeBar": False},
                        key=f"nm_wf1_{fid}_{item['hash']}")
        st.markdown(chips([f"LUFS {r.loud.lufs_before:.1f} → {r.loud.lufs_after:.1f}",
                           f"gain {r.loud.gain_db:+.1f} dB",
                           f"true peak {r.loud.tp_after:.2f} dBTP",
                           f"duration {fmt_duration(a0.duration)} → {fmt_duration(a1.duration)}"]
                          + ([f"cleaned: {item['cleaned']}"] if item.get("cleaned") else [])
                          + [(w, "warn") for w in r.warnings]), unsafe_allow_html=True)


def render() -> None:
    persist_keys(P, NormalizerSettings,
                 extra=("nm__preset", "nm__mode", "nm__lead_choice", "nm__lufs_choice"))
    persist_keys(E, ExportSettings)
    persist_keys(C, CleanerSettings, extra=("nmc__preset",))
    hero("Section 2", "Batch Audio Normalizer",
         "Make a set of recordings consistent: the same perceived loudness (LUFS) and the same "
         "silence before speech begins. Weak first consonants are kept intact.")
    store = file_store("normalizer")
    s_preview = read_settings(P, NormalizerSettings) if f"{P}sensitivity" in st.session_state \
        else NormalizerSettings()
    cs_preview = read_settings(C, CleanerSettings) if f"{C}noise_reduction" in st.session_state \
        else CleanerSettings(**CLEANER_PRESETS[NORMALIZER_CLEAN_PRESET])
    ids = _files_section(store, s_preview, cs_preview)
    s, cs = _settings_section()
    step(3, "Output")
    init_settings(E, ExportSettings(suffix="_normalized"))
    es = export_settings_panel(E, ExportSettings(suffix="_normalized"), show_prefix=True)
    _preset_io(s, cs, es)
    if ids:
        if st.button(f"Process all ({len(ids)})", type="primary", key="nm_run",
                     help=H["process_all"]):
            _process(store, s, cs, ids)
            st.rerun()
    _results_section(store, s, cs, es)

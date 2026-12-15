"""Shared UI helpers: theme, headings, session file store, settings binding."""
from __future__ import annotations

import hashlib
import html
import json
import os
import uuid
from dataclasses import fields

import streamlit as st

from config import MAX_BATCH_FILES
from processing.audio_loader import AudioDecodeError, load_audio
from utils.audio_metadata import channels_label, fmt_duration
from utils.file_manager import human_size
from utils.validators import ValidationError, validate_duration, validate_upload

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def inject_css() -> None:
    with open(os.path.join(ROOT, "assets", "style.css"), encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def hero(eyebrow: str, title: str, text: str) -> None:
    st.markdown(
        f'<div class="aica-hero"><div class="eyebrow">{html.escape(eyebrow)}</div>'
        f"<h1>{html.escape(title)}</h1><p>{html.escape(text)}</p></div>",
        unsafe_allow_html=True,
    )


def step(num: int | str, title: str) -> None:
    st.markdown(f'<div class="aica-step"><span class="num">{num}</span>{html.escape(title)}</div>',
                unsafe_allow_html=True)


def chips(items: list[str | tuple[str, str]]) -> str:
    out = []
    for it in items:
        text, cls = (it, "") if isinstance(it, str) else it
        out.append(f'<span class="aica-chip {cls}">{html.escape(text)}</span>')
    return '<div class="aica-meta">' + "".join(out) + "</div>"


def _help_mark(text: str | None) -> str:
    if not text:
        return ""
    return (f'<span class="aica-help" tabindex="0" role="note" '
            f'aria-label="{html.escape(text, quote=True)}">?'
            f'<span class="aica-tip">{html.escape(text)}</span></span>')


def glossary_expander() -> None:
    from ui.help_text import GLOSSARY

    with st.expander("What do these terms mean?  (dB, LUFS, Hz, sample rate…)",
                     icon=":material/menu_book:"):
        st.markdown("Hover over any **?** next to a setting for a short explanation. "
                    "Here are the common terms in one place:")
        st.markdown(GLOSSARY)


def column_help(columns) -> dict:
    """column_config giving every known table column a hover explanation."""
    from ui.help_text import COLUMN_HELP

    return {c: st.column_config.Column(help=COLUMN_HELP[c]) for c in columns if c in COLUMN_HELP}


def stats(items: list[tuple[str, str]]) -> None:
    from ui.help_text import STAT_HELP

    cells = "".join(
        f'<div class="aica-stat"><div class="label">{html.escape(k)}'
        f'{_help_mark(STAT_HELP.get(k))}</div>'
        f'<div class="value">{html.escape(v)}</div></div>' for k, v in items)
    st.markdown(f'<div class="aica-stats">{cells}</div>', unsafe_allow_html=True)


def label(text: str, help: str | None = None) -> None:
    st.markdown(f'<div class="aica-label">{html.escape(text)}{_help_mark(help)}</div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------ file store
def file_store(name: str) -> dict:
    """Per-session ordered dict of files: id -> record. Sessions never share it."""
    key = f"files_{name}"
    if key not in st.session_state:
        st.session_state[key] = {}
    return st.session_state[key]


def add_file(store: dict, data: bytes, filename: str, size: int | None = None) -> tuple[bool, str]:
    """Decode and add a file. Returns (ok, message)."""
    if len(store) >= MAX_BATCH_FILES:
        return False, f"Limit of {MAX_BATCH_FILES} files reached."
    digest = hashlib.sha1(data).hexdigest()
    for rec in store.values():
        if rec["digest"] == digest and rec["name"] == filename:
            return False, f"{filename} is already in the list."
    try:
        validate_upload(filename, size if size is not None else len(data))
        audio = load_audio(data, filename)
        validate_duration(audio.duration)
    except (ValidationError, AudioDecodeError) as e:
        return False, f"{filename}: {e}"
    except Exception as e:  # pragma: no cover - unexpected decoder errors
        return False, f"{filename}: could not read audio ({type(e).__name__})."
    fid = uuid.uuid4().hex[:10]
    store[fid] = {
        "id": fid, "name": filename, "data": data, "size": len(data), "digest": digest,
        "audio": audio,
    }
    return True, filename


def ingest_uploader(store: dict, uploader_key: str, label_text: str, help_text: str) -> None:
    """File uploader that moves files into the session store, then resets itself so the
    list (with per-file remove buttons) is fully managed by the app."""
    ver_key = f"{uploader_key}__v"
    st.session_state.setdefault(ver_key, 0)
    files = st.file_uploader(
        label_text, type=["wav", "mp3", "flac", "m4a", "aac", "ogg"], accept_multiple_files=True,
        key=f"{uploader_key}_{st.session_state[ver_key]}", help=help_text,
    )
    if files:
        added, errors = 0, []
        with st.spinner(f"Reading {len(files)} file(s)…"):
            for f in files:
                ok, msg = add_file(store, f.getvalue(), f.name, f.size)
                if ok:
                    added += 1
                else:
                    errors.append(msg)
        st.session_state[f"{uploader_key}__msg"] = (added, errors)
        st.session_state[ver_key] += 1
        st.rerun()
    msg = st.session_state.pop(f"{uploader_key}__msg", None)
    if msg:
        added, errors = msg
        if added:
            st.toast(f"Added {added} file(s)", icon="✅")
        for e in errors:
            st.warning(e)


def file_meta_chips(rec: dict) -> str:
    a = rec["audio"]
    return chips([fmt_duration(a.duration), human_size(rec["size"]), f"{a.sr / 1000:g} kHz",
                  channels_label(a.channels)])


# ------------------------------------------------------------------ settings binding
def persist_keys(prefix: str, cls=None, extra: tuple[str, ...] = ()) -> None:
    """Keep setting values alive while their widgets are hidden (Simple mode / other page).

    Only settings keys are touched: dataclass fields of `cls` under `prefix`, plus `extra`
    keys, or (cls=None) every key with the prefix. Never file uploaders or buttons.
    """
    if cls is not None:
        keys = [f"{prefix}{f.name}" for f in fields(cls)] + list(extra)
    else:
        keys = [k for k in st.session_state.keys() if isinstance(k, str) and k.startswith(prefix)]
    for k in keys:
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]


def init_settings(prefix: str, obj) -> None:
    for f in fields(obj):
        st.session_state.setdefault(f"{prefix}{f.name}", getattr(obj, f.name))


def apply_values(prefix: str, values: dict) -> None:
    for k, v in values.items():
        st.session_state[f"{prefix}{k}"] = v


def read_settings(prefix: str, cls):
    return cls(**{f.name: st.session_state.get(f"{prefix}{f.name}") for f in fields(cls)
                  if f"{prefix}{f.name}" in st.session_state})


def settings_hash(*objs) -> str:
    payload = json.dumps([o.to_dict() for o in objs], sort_keys=True, default=str)
    return hashlib.md5(payload.encode()).hexdigest()[:12]

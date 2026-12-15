"""Filenames, ZIP packaging and temp-file hygiene."""
from __future__ import annotations

import io
import os
import re
import shutil
import tempfile
import time
import unicodedata
import zipfile

_INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
             *(f"LPT{i}" for i in range(1, 10))}


def sanitize_filename(name: str, default: str = "audio", max_len: int = 120) -> str:
    """Make a safe base filename (no directories, no reserved names, no traversal)."""
    name = unicodedata.normalize("NFKC", name or "")
    name = os.path.basename(name.replace("\\", "/"))
    name = _INVALID.sub("_", name).strip().strip(".")
    name = re.sub(r"\s+", " ", name)
    if not name or name.upper() in _RESERVED:
        name = default
    return name[:max_len]


def stem(filename: str) -> str:
    return os.path.splitext(os.path.basename(filename))[0]


def build_output_name(original: str, ext: str, suffix: str = "", prefix: str = "",
                      custom: str | None = None) -> str:
    base = custom.strip() if custom and custom.strip() else f"{prefix}{stem(original)}{suffix}"
    base = stem(base) if base.lower().endswith(f".{ext.lower()}") else base
    return f"{sanitize_filename(base)}.{ext}"


def dedupe(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        key = n.lower()
        if key in seen:
            seen[key] += 1
            b, e = os.path.splitext(n)
            n = f"{b} ({seen[key]}){e}"
        else:
            seen[key] = 0
        out.append(n)
    return out


def make_zip(files: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    names = dedupe([n for n, _ in files])
    # Audio is already compressed or PCM; ZIP_STORED is fast and lossless.
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        for name, (_, data) in zip(names, files):
            z.writestr(name, data)
    return buf.getvalue()


def cleanup_stale_temp(max_age_s: int = 3600) -> int:
    """Remove leftover aica_* temp dirs (e.g. after a crash). Returns count removed."""
    root = tempfile.gettempdir()
    removed = 0
    now = time.time()
    try:
        for entry in os.scandir(root):
            if entry.name.startswith("aica_") and entry.is_dir():
                try:
                    if now - entry.stat().st_mtime > max_age_s:
                        shutil.rmtree(entry.path, ignore_errors=True)
                        removed += 1
                except OSError:
                    pass
    except OSError:
        pass
    return removed


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"

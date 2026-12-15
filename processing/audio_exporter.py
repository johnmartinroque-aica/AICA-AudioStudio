"""Encoding to WAV / FLAC (lossless, via libsndfile) and MP3 / OGG / M4A (via FFmpeg)."""
from __future__ import annotations

import io
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from config import ExportSettings
from processing.audio_loader import ffmpeg_path
from processing.dsp import convert_channels, resample

MIME = {
    "WAV": "audio/wav", "FLAC": "audio/flac", "MP3": "audio/mpeg",
    "OGG": "audio/ogg", "M4A": "audio/mp4",
}
EXT = {"WAV": "wav", "FLAC": "flac", "MP3": "mp3", "OGG": "ogg", "M4A": "m4a"}

# Sample rates the lossy encoders accept
_LOSSY_RATES = {
    "MP3": [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000],
    "M4A": [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000],
    "OGG": [8000, 11025, 16000, 22050, 32000, 44100, 48000],
}


def _nearest_supported(sr: int, rates: list[int]) -> int:
    higher = [r for r in rates if r >= sr]
    return min(higher) if higher else max(rates)


def prepare(x: np.ndarray, sr: int, es: ExportSettings) -> tuple[np.ndarray, int]:
    """Apply output channel layout and sample rate. Returns (samples, sr)."""
    y = convert_channels(x, es.channels)
    out_sr = es.sample_rate or sr
    if es.fmt in _LOSSY_RATES and out_sr not in _LOSSY_RATES[es.fmt]:
        out_sr = _nearest_supported(out_sr, _LOSSY_RATES[es.fmt])
    if es.fmt == "FLAC" and out_sr > 655350:
        out_sr = 192000
    y = resample(y, sr, out_sr)
    return y, out_sr


def encode(x: np.ndarray, sr: int, es: ExportSettings) -> tuple[bytes, int]:
    """Encode prepared-or-raw audio. Returns (bytes, final_sample_rate)."""
    y, out_sr = prepare(x, sr, es)
    fmt = es.fmt.upper()
    if fmt in ("WAV", "FLAC"):
        subtype = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT" if fmt == "WAV" else "PCM_24"}[
            int(es.bit_depth)]
        y = _clip_for_int(y) if subtype.startswith("PCM") else y
        buf = io.BytesIO()
        sf.write(buf, y, out_sr, subtype=subtype, format=fmt)
        return buf.getvalue(), out_sr
    return _encode_ffmpeg(_clip_for_int(y), out_sr, fmt, es.bitrate_kbps), out_sr


def _clip_for_int(y: np.ndarray) -> np.ndarray:
    return np.clip(y, -1.0, 1.0 - 1.0 / 32768)


def _encode_ffmpeg(y: np.ndarray, sr: int, fmt: str, kbps: int) -> bytes:
    ff = ffmpeg_path()
    codec = {"MP3": ["-c:a", "libmp3lame"], "OGG": ["-c:a", "libvorbis"],
             "M4A": ["-c:a", "aac"]}[fmt]
    ext = EXT[fmt]
    with tempfile.TemporaryDirectory(prefix="aica_enc_") as tmp:
        src = os.path.join(tmp, "in.wav")
        dst = os.path.join(tmp, f"out.{ext}")
        sf.write(src, y, sr, subtype="FLOAT")
        extra = ["-movflags", "+faststart"] if fmt == "M4A" else []
        proc = subprocess.run(
            [ff, "-v", "error", "-nostdin", "-y", "-i", src, *codec, "-b:a", f"{int(kbps)}k",
             *extra, dst],
            capture_output=True, timeout=600,
        )
        if proc.returncode != 0 and fmt == "OGG":
            # Some FFmpeg builds lack libvorbis: fall back to libsndfile's Vorbis encoder.
            buf = io.BytesIO()
            q = float(np.clip((kbps - 64) / 256, 0.1, 1.0))
            try:
                sf.write(buf, y, sr, format="OGG", subtype="VORBIS", compression_level=1 - q)
            except TypeError:
                sf.write(buf, y, sr, format="OGG", subtype="VORBIS")
            return buf.getvalue()
        if proc.returncode != 0:
            raise RuntimeError(f"{fmt} encoding failed: "
                               + proc.stderr.decode("utf-8", "ignore").strip()[-300:])
        with open(dst, "rb") as f:
            return f.read()


def preview_wav(x: np.ndarray, sr: int, max_sr: int = 48000) -> bytes:
    """16-bit WAV for in-browser preview players (small and universally playable)."""
    y = x
    if sr > max_sr:
        y = resample(x, sr, max_sr)
        sr = max_sr
    buf = io.BytesIO()
    sf.write(buf, _clip_for_int(y), sr, subtype="PCM_16", format="WAV")
    return buf.getvalue()

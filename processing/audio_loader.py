"""Decoding of uploaded / recorded audio into float32 arrays at the native rate."""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np
import soundfile as sf


@dataclass
class AudioData:
    samples: np.ndarray  # float32, shape (n_samples, n_channels)
    sr: int

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def n(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration(self) -> float:
        return self.n / float(self.sr) if self.sr else 0.0

    def mono(self) -> np.ndarray:
        return self.samples.mean(axis=1) if self.channels > 1 else self.samples[:, 0]


class AudioDecodeError(RuntimeError):
    pass


def ffmpeg_path() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise AudioDecodeError(
            "FFmpeg is not installed on the server, so this format cannot be decoded/encoded."
        )
    return path


def _ext(filename: str) -> str:
    return os.path.splitext(filename)[1].lower().lstrip(".")


def load_audio(data: bytes, filename: str) -> AudioData:
    """Decode bytes to AudioData without resampling or channel changes."""
    if not data:
        raise AudioDecodeError("The file is empty.")
    ext = _ext(filename)
    if ext in ("wav", "flac", "ogg", "mp3", ""):
        try:
            x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            return _validate(AudioData(x, int(sr)))
        except AudioDecodeError:
            raise
        except Exception:
            pass  # fall back to FFmpeg (e.g. unusual WAV codecs, MP3 edge cases)
    return _validate(_decode_ffmpeg(data, ext or "bin"))


def _decode_ffmpeg(data: bytes, ext: str) -> AudioData:
    ff = ffmpeg_path()
    with tempfile.TemporaryDirectory(prefix="aica_dec_") as tmp:
        src = os.path.join(tmp, f"input.{ext}")
        dst = os.path.join(tmp, "decoded.wav")
        with open(src, "wb") as f:
            f.write(data)
        # pcm_f32le keeps full precision; no -ar / -ac so rate and channels stay native.
        proc = subprocess.run(
            [ff, "-v", "error", "-nostdin", "-y", "-i", src, "-vn", "-c:a", "pcm_f32le", dst],
            capture_output=True, timeout=600,
        )
        if proc.returncode != 0 or not os.path.exists(dst):
            msg = proc.stderr.decode("utf-8", "ignore").strip().splitlines()
            raise AudioDecodeError(
                "Could not decode this file. " + (msg[-1] if msg else "Unsupported or corrupt audio.")
            )
        x, sr = sf.read(dst, dtype="float32", always_2d=True)
    return AudioData(x, int(sr))


def _validate(a: AudioData) -> AudioData:
    if a.n == 0 or a.sr <= 0:
        raise AudioDecodeError("The file contains no audio samples.")
    x = np.nan_to_num(a.samples, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    return AudioData(np.ascontiguousarray(x), a.sr)

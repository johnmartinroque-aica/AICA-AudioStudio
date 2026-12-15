from __future__ import annotations

from processing.audio_loader import AudioData


def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f} s"
    m, s = divmod(seconds, 60)
    return f"{int(m)}:{s:05.2f}"


def fmt_lufs(v: float | None) -> str:
    if v is None:
        return "—"
    return "silent" if v == float("-inf") else f"{v:.1f} LUFS"


def channels_label(n: int) -> str:
    return {1: "Mono", 2: "Stereo"}.get(n, f"{n} ch")


def describe(audio: AudioData) -> dict:
    return {
        "duration": audio.duration,
        "sample_rate": audio.sr,
        "channels": audio.channels,
    }

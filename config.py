"""Central configuration: limits, defaults and presets.

Every preset maps to concrete processing parameters that the pipelines use.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

APP_NAME = "AICA Audio Studio"

SUPPORTED_EXTENSIONS = ("wav", "mp3", "flac", "m4a", "aac", "ogg")
MAX_FILE_MB = 200            # per-file upload limit (also .streamlit/config.toml)
MAX_DURATION_S = 30 * 60     # longest file we accept (30 min)
MAX_BATCH_FILES = 500

SAMPLE_RATE_CHOICES = [0, 16000, 22050, 24000, 32000, 44100, 48000, 96000]  # 0 = original
OUTPUT_FORMATS = ["WAV", "FLAC", "MP3", "OGG", "M4A"]
LOSSY_FORMATS = {"MP3", "OGG", "M4A"}
BITRATE_CHOICES = [96, 128, 160, 192, 256, 320]
BIT_DEPTH_CHOICES = [16, 24, 32]  # 32 = 32-bit float (WAV only)


def _from_dict(cls, data: dict[str, Any]):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


# --------------------------------------------------------------------------- export
@dataclass
class ExportSettings:
    fmt: str = "WAV"
    bit_depth: int = 24          # WAV / FLAC
    bitrate_kbps: int = 192      # MP3 / OGG / M4A
    sample_rate: int = 0         # 0 = keep
    channels: str = "original"   # original | mono | stereo
    suffix: str = ""
    prefix: str = ""

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return _from_dict(cls, d)


# --------------------------------------------------------------------------- cleaner
@dataclass
class CleanerSettings:
    # AI denoising (DeepFilterNet3)
    noise_reduction: int = 60        # 0 = off, 100 = unlimited attenuation
    post_filter: bool = False        # DeepFilterNet post-filter (extra suppression)
    voice_preservation: int = 40     # re-blends original inside speech regions
    background_suppression_db: float = 6.0  # extra attenuation between words
    # Enhancement
    enhancement: bool = True
    clarity: int = 25                # presence / de-mud EQ intensity
    # Filters
    highpass_hz: int = 70            # 0 = off
    lowpass_hz: int = 0              # 0 = off
    input_sample_rate: int = 0       # 0 = original
    # Level
    loudness_normalize: bool = True
    target_lufs: float = -16.0
    true_peak_db: float = -1.0
    output_gain_db: float = 0.0
    # Silence trimming
    trim_leading: bool = False
    trim_trailing: bool = False
    trim_keep_ms: int = 150

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return _from_dict(cls, d)


CLEANER_PRESETS: dict[str, dict[str, Any]] = {
    "Light": dict(
        noise_reduction=25, post_filter=False, voice_preservation=70,
        background_suppression_db=0.0, enhancement=False, clarity=0, highpass_hz=60,
    ),
    "Balanced": dict(
        noise_reduction=60, post_filter=False, voice_preservation=40,
        background_suppression_db=6.0, enhancement=True, clarity=25, highpass_hz=70,
    ),
    "Strong": dict(
        noise_reduction=100, post_filter=True, voice_preservation=15,
        background_suppression_db=12.0, enhancement=True, clarity=30, highpass_hz=80,
    ),
}
CLEANER_PRESET_HELP = {
    "Light": "Minimal processing, maximum voice preservation. Best for fairly clean "
             "pronunciation recordings: keeps soft /f/ /h/ /v/ /θ/ onsets most intact.",
    "Balanced": "Good balance between noise removal and natural voice quality.",
    "Strong": "Aggressive suppression for noisy rooms. May slightly thin the voice.",
}


def noise_reduction_to_atten_db(strength: int) -> float | None:
    """Map 0-100 strength to a DeepFilterNet attenuation limit (dB). None = unlimited."""
    if strength <= 0:
        return 0.0
    if strength >= 100:
        return None
    return 6.0 + strength * 0.54  # 1 -> ~6.5 dB, 50 -> 33 dB, 99 -> ~59 dB


# --------------------------------------------------------------------------- normalizer
@dataclass
class NormalizerSettings:
    # Loudness
    loudness_mode: str = "lufs"      # lufs | peak | off
    target_lufs: float = -16.0
    true_peak_db: float = -1.0
    peak_target_db: float = -1.0
    max_gain_db: float = 30.0
    compression: bool = False
    compression_ratio: float = 2.0
    compression_threshold_db: float = -6.0   # relative to integrated loudness
    # Optional Audio Cleaner pass before normalizing (its settings are a CleanerSettings)
    clean_first: bool = False
    # Silence alignment
    align_leading: bool = True
    lead_ms: int = 300
    trail_mode: str = "target"       # target | preserve | remove
    trail_ms: int = 300
    sensitivity: int = 60            # 0-100
    min_speech_ms: int = 80
    min_silence_ms: int = 200
    safety_ms: int = 40
    max_lead_ms: int = 3000          # onsets later than this are flagged for review

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return _from_dict(cls, d)


NORMALIZER_PRESETS: dict[str, dict[str, Any]] = {
    "English Speech": dict(
        loudness_mode="lufs", target_lufs=-16.0, true_peak_db=-1.0, max_gain_db=30.0,
        compression=False, lead_ms=300, trail_mode="target", trail_ms=500,
        sensitivity=60, min_speech_ms=80, min_silence_ms=200, safety_ms=40,
    ),
    "Pronunciation Dataset": dict(
        loudness_mode="lufs", target_lufs=-19.0, true_peak_db=-1.5, max_gain_db=30.0,
        compression=False, lead_ms=300, trail_mode="target", trail_ms=400,
        sensitivity=70, min_speech_ms=60, min_silence_ms=250, safety_ms=50,
    ),
}
NORMALIZER_CLEAN_PRESET = "Light"   # default cleaning preset inside the normalizer

NORMALIZER_EXPORT_PRESETS: dict[str, dict[str, Any]] = {
    "English Speech": dict(fmt="WAV", bit_depth=24, sample_rate=0, channels="original"),
    "Pronunciation Dataset": dict(fmt="WAV", bit_depth=24, sample_rate=48000, channels="mono"),
}


@dataclass
class BatchPresetFile:
    """Shape of a saved preset JSON file."""
    app: str = APP_NAME
    kind: str = "normalizer"
    settings: dict = field(default_factory=dict)
    export: dict = field(default_factory=dict)

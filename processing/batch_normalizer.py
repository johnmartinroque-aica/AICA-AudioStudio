"""Batch Normalizer pipeline for one file.

  [optional Audio Cleaner pass] -> speech onset/offset detection -> silence alignment ->
  loudness normalisation (LUFS or peak) + true-peak limiting -> verification

Verification re-runs onset detection on the *output* so the reported final leading
silence is measured, not assumed.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

from config import CleanerSettings, NormalizerSettings
from processing.audio_cleaner import CleanResult, clean_audio
from processing.audio_loader import AudioData
from processing.loudness_normalizer import LoudnessReport, measure_lufs, normalize, true_peak_db
from processing.silence_aligner import align_silence
from processing.silence_detector import DetectionSettings, SpeechBounds, detect_speech


def detection_settings(s: NormalizerSettings) -> DetectionSettings:
    return DetectionSettings(sensitivity=s.sensitivity, min_speech_ms=s.min_speech_ms,
                             min_silence_ms=s.min_silence_ms)


def cleaner_for_batch(cs: CleanerSettings) -> CleanerSettings:
    """Cleaner settings as used inside the normalizer: only the noise-removal and tone
    steps. Level, trimming and resampling are left to the normalizer, which sets the final
    loudness and silence itself (doing them twice would only add a second limiter pass)."""
    return replace(cs, input_sample_rate=0, loudness_normalize=False, output_gain_db=0.0,
                   trim_leading=False, trim_trailing=False)


def preclean(audio: AudioData, cs: CleanerSettings, progress=None) -> CleanResult:
    """Run the Audio Cleaner on one file without level changes or clip limiting.
    Same sample rate and length as the input, kept in 32-bit float."""
    return clean_audio(audio, cleaner_for_batch(cs), progress, clip_protect=False)


DETECT_REF_LUFS = -16.0   # level for detection when the output level is not LUFS-based


def _detect(x: np.ndarray, sr: int, s: NormalizerSettings,
            cleaned: bool) -> tuple[SpeechBounds, float]:
    """Speech detection. Returns the bounds and the gain (dB) applied before detecting.

    Silero VAD is level-dependent: on a very quiet recording whose background noise has
    been removed it hears a soft first consonant (/s/, /f/) too late. Cleaned audio is
    therefore brought to the loudness the output will have first. Uncleaned audio is
    analysed as is (the validated behaviour)."""
    g = 0.0
    if cleaned:
        lufs = measure_lufs(x, sr)
        ref = s.target_lufs if s.loudness_mode == "lufs" else DETECT_REF_LUFS
        if np.isfinite(lufs):
            g = float(np.clip(ref - lufs, -20.0, 40.0))
    y = x if g == 0.0 else x * np.float32(10 ** (g / 20))
    return detect_speech(y.mean(axis=1), sr, detection_settings(s)), g


def analyze(audio: AudioData, s: NormalizerSettings,
            pre: AudioData | None = None) -> tuple[SpeechBounds, float]:
    """Detect speech boundaries (on the cleaned audio when given) and the original LUFS."""
    x = (audio if pre is None else pre).samples
    b, _ = _detect(x, audio.sr, s, pre is not None)
    return b, measure_lufs(audio.samples, audio.sr)


@dataclass
class BatchResult:
    audio: AudioData
    bounds: SpeechBounds
    loud: LoudnessReport
    original_lead_ms: float | None
    final_lead_ms: float | None
    measured_lead_ms: float | None
    final_trail_ms: float | None
    seconds: float
    warnings: list[str]


def process(audio: AudioData, s: NormalizerSettings,
            pre: AudioData | None = None) -> BatchResult:
    """Normalize one file. `pre` is the same file after `preclean` (optional); timing,
    loudness and alignment are then computed on it, while 'before' figures still describe
    the original upload."""
    t0 = time.perf_counter()
    sr = audio.sr
    warns: list[str] = []
    if pre is not None and (pre.sr != sr or len(pre.samples) != len(audio.samples)):
        raise ValueError("cleaned audio does not match the original file")
    x = (audio if pre is None else pre).samples
    b, det_gain = _detect(x, sr, s, pre is not None)

    orig_lead = final_lead = final_trail = measured = None
    loud: LoudnessReport
    if s.align_leading or s.trail_mode != "preserve":
        if b.found:
            r = align_silence(x, sr, b, s.lead_ms if s.align_leading else None,
                              s.trail_mode, s.trail_ms, s.safety_ms)
            x = r.samples
            orig_lead, final_lead, final_trail = r.original_lead_ms, r.final_lead_ms, r.final_trail_ms
            if orig_lead > s.max_lead_ms:
                warns.append(f"Speech starts late ({orig_lead:.0f} ms): check detection")
        else:
            warns.append("No speech detected: silence not aligned")

    # The gain cap protects against turning up background noise. Cleaning lowers a file's
    # loudness by the noise it removed, so measure the cap against the original upload.
    max_gain = s.max_gain_db
    if pre is not None:
        lo, lc = measure_lufs(audio.samples, sr), measure_lufs(pre.samples, sr)
        if np.isfinite(lo) and np.isfinite(lc):
            max_gain += float(np.clip(lo - lc, 0.0, 12.0))
    # Always runs: in "off" mode normalize() only measures and prevents clipping.
    x, loud = normalize(
        x, sr, s.loudness_mode, s.target_lufs, s.true_peak_db, s.peak_target_db,
        max_gain, s.compression, s.compression_ratio, s.compression_threshold_db,
    )
    if pre is not None:   # report 'before' for the file the user uploaded
        loud.lufs_before = measure_lufs(audio.samples, sr)
        loud.tp_before = true_peak_db(audio.samples, sr)
    if loud.gain_capped:
        warns.append(f"Gain capped at +{max_gain:.0f} dB to avoid amplifying noise")
    elif s.loudness_mode == "lufs" and np.isfinite(loud.lufs_after) \
            and loud.lufs_after < s.target_lufs - 0.5:
        warns.append(f"Reached {loud.lufs_after:.1f} LUFS (peaks limit loudness; "
                     f"lower the target or raise the true-peak limit)")

    if b.found and s.align_leading and b.thresholds_db:
        # Re-detect on the output with the input's thresholds shifted by the applied gain,
        # so the check uses the same definition of "speech starts here".
        g = loud.gain_db - det_gain   # thresholds were measured after det_gain
        vb = detect_speech(x.mean(axis=1), sr, detection_settings(s),
                           fixed_thresholds_db=(b.thresholds_db[0] + g, b.thresholds_db[1] + g))
        if vb.found:
            measured = vb.onset_s * 1000.0
            if abs(measured - (final_lead or 0)) > 30:
                warns.append(f"Verification: onset measured at {measured:.0f} ms")

    return BatchResult(AudioData(np.ascontiguousarray(x, dtype=np.float32), sr), b, loud,
                       orig_lead, final_lead, measured, final_trail,
                       time.perf_counter() - t0, warns)

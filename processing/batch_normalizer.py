"""Batch Normalizer pipeline for one file.

  [optional denoise] -> speech onset/offset detection -> silence alignment ->
  loudness normalisation (LUFS or peak) + true-peak limiting -> verification

Verification re-runs onset detection on the *output* so the reported final leading
silence is measured, not assumed.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from config import NormalizerSettings, noise_reduction_to_atten_db
from processing.audio_loader import AudioData
from processing.loudness_normalizer import LoudnessReport, measure_lufs, normalize
from processing.noise_reduction import denoise
from processing.silence_aligner import align_silence
from processing.silence_detector import DetectionSettings, SpeechBounds, detect_speech


def detection_settings(s: NormalizerSettings) -> DetectionSettings:
    return DetectionSettings(sensitivity=s.sensitivity, min_speech_ms=s.min_speech_ms,
                             min_silence_ms=s.min_silence_ms)


def _pre(audio: AudioData, s: NormalizerSettings) -> np.ndarray:
    x = audio.samples
    if s.denoise:
        x = denoise(x, audio.sr, noise_reduction_to_atten_db(s.denoise_strength))
    return x


def analyze(audio: AudioData, s: NormalizerSettings) -> tuple[SpeechBounds, float]:
    """Detect speech boundaries (on denoised audio if denoise is enabled) and LUFS."""
    x = _pre(audio, s)
    b = detect_speech(x.mean(axis=1), audio.sr, detection_settings(s))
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


def process(audio: AudioData, s: NormalizerSettings) -> BatchResult:
    t0 = time.perf_counter()
    sr = audio.sr
    warns: list[str] = []
    x = _pre(audio, s)
    b = detect_speech(x.mean(axis=1), sr, detection_settings(s))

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

    # Always runs: in "off" mode normalize() only measures and prevents clipping.
    x, loud = normalize(
        x, sr, s.loudness_mode, s.target_lufs, s.true_peak_db, s.peak_target_db,
        s.max_gain_db, s.compression, s.compression_ratio, s.compression_threshold_db,
    )
    if loud.gain_capped:
        warns.append(f"Gain capped at +{s.max_gain_db:.0f} dB to avoid amplifying noise")
    elif s.loudness_mode == "lufs" and np.isfinite(loud.lufs_after) \
            and loud.lufs_after < s.target_lufs - 0.5:
        warns.append(f"Reached {loud.lufs_after:.1f} LUFS (peaks limit loudness; "
                     f"lower the target or raise the true-peak limit)")

    if b.found and s.align_leading and b.thresholds_db:
        # Re-detect on the output with the input's thresholds shifted by the applied gain,
        # so the check uses the same definition of "speech starts here".
        g = loud.gain_db
        vb = detect_speech(x.mean(axis=1), sr, detection_settings(s),
                           fixed_thresholds_db=(b.thresholds_db[0] + g, b.thresholds_db[1] + g))
        if vb.found:
            measured = vb.onset_s * 1000.0
            if abs(measured - (final_lead or 0)) > 30:
                warns.append(f"Verification: onset measured at {measured:.0f} ms")

    return BatchResult(AudioData(np.ascontiguousarray(x, dtype=np.float32), sr), b, loud,
                       orig_lead, final_lead, measured, final_trail,
                       time.perf_counter() - t0, warns)

"""Audio Cleaner pipeline.

Order (each step only runs when enabled):
  input resample -> high-pass -> DeepFilterNet3 -> voice preservation blend ->
  inter-word suppression -> clarity EQ -> low-pass -> silence trim ->
  loudness normalisation + true-peak limit -> output gain (clip-safe)

Output sample rate / channels / bit depth are applied at export time.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from config import CleanerSettings, noise_reduction_to_atten_db
from processing import dsp
from processing.audio_loader import AudioData
from processing.loudness_normalizer import measure_lufs, normalize, true_peak_db, true_peak_limit
from processing.noise_reduction import denoise
from processing.silence_aligner import trim_silence
from processing.silence_detector import detect_speech, speech_mask


@dataclass
class CleanResult:
    audio: AudioData
    seconds: float
    lufs_before: float
    lufs_after: float
    tp_after: float
    steps: list[str] = field(default_factory=list)


def clean_audio(audio: AudioData, s: CleanerSettings,
                progress: Callable[[float, str], None] | None = None,
                clip_protect: bool = True) -> CleanResult:
    t0 = time.perf_counter()
    p = progress or (lambda f, m: None)
    steps: list[str] = []
    x = audio.samples.astype(np.float32)
    sr = audio.sr
    lufs_before = measure_lufs(x, sr)

    if s.input_sample_rate and s.input_sample_rate != sr:
        p(0.02, f"Resampling input to {s.input_sample_rate} Hz")
        x = dsp.resample(x, sr, s.input_sample_rate)
        sr = s.input_sample_rate
        steps.append(f"Input resampled to {sr} Hz")

    if s.highpass_hz > 0:
        x = dsp.highpass(x, sr, s.highpass_hz)
        steps.append(f"High-pass {s.highpass_hz} Hz")

    dry = x
    atten = noise_reduction_to_atten_db(s.noise_reduction)
    if atten is None or atten > 0:
        p(0.08, "Removing background noise (DeepFilterNet3)")
        x = denoise(x, sr, atten, post_filter=s.post_filter,
                    progress=lambda f: p(0.08 + 0.62 * f, "Removing background noise"))
        steps.append("DeepFilterNet3 noise removal "
                     + ("(unlimited)" if atten is None else f"(max {atten:.0f} dB)")
                     + (" + post-filter" if s.post_filter else ""))

        need_mask = s.voice_preservation > 0 or s.background_suppression_db > 0
        if need_mask:
            p(0.72, "Detecting speech regions")
            # Union of speech detected in the original and in the denoised signal, so a
            # weak consonant the model attenuated is still covered by the mask.
            mask = np.maximum(speech_mask(dry.mean(axis=1), sr),
                              speech_mask(x.mean(axis=1), sr))[:, None]
            if s.voice_preservation > 0:
                # Blend part of the (high-passed) original back *inside speech only*.
                # Residual noise there is masked by the voice, while it restores breath,
                # consonant detail and timbre that suppression may have thinned.
                amt = 0.6 * s.voice_preservation / 100.0
                x = x + amt * mask * (dry - x)
                steps.append(f"Voice preservation {s.voice_preservation}%")
            if s.background_suppression_db > 0:
                floor = dsp.db_to_lin(-s.background_suppression_db)
                x = x * (floor + (1.0 - floor) * mask)
                steps.append(f"Extra {s.background_suppression_db:.0f} dB suppression between words")

    if s.enhancement and s.clarity > 0:
        x = dsp.clarity_eq(x, sr, s.clarity / 100.0)
        steps.append(f"Clarity EQ {s.clarity}%")

    if s.lowpass_hz > 0:
        x = dsp.lowpass(x, sr, s.lowpass_hz)
        steps.append(f"Low-pass {s.lowpass_hz} Hz")

    if s.trim_leading or s.trim_trailing:
        p(0.80, "Trimming silence")
        b = detect_speech(x.mean(axis=1), sr)
        if b.found:
            x = trim_silence(x, sr, b, s.trim_leading, s.trim_trailing, s.trim_keep_ms)
            steps.append("Silence trimmed")

    if s.loudness_normalize:
        p(0.88, "Normalising loudness")
        x, rep = normalize(x, sr, "lufs", s.target_lufs, s.true_peak_db, max_gain_db=40.0)
        steps.append(f"Loudness → {rep.lufs_after:.1f} LUFS")

    if s.output_gain_db:
        x = x * dsp.db_to_lin(s.output_gain_db)
        steps.append(f"Output gain {s.output_gain_db:+.1f} dB")

    if clip_protect and true_peak_db(x, sr) > -0.1:     # never ship clipped audio
        x = true_peak_limit(x, sr, min(-0.1, s.true_peak_db))
        steps.append("Clip protection")

    p(1.0, "Done")
    out = AudioData(np.ascontiguousarray(x, dtype=np.float32), sr)
    return CleanResult(out, time.perf_counter() - t0, lufs_before, measure_lufs(x, sr),
                       true_peak_db(x, sr), steps)

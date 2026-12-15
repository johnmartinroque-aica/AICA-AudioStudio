"""Speech onset / offset detection tuned for single-word pronunciation recordings.

Two stages:

1. **Silero VAD** (neural, robust to noise, clicks and hum) finds the speech region.
2. **Acoustic refinement**: Silero works on 32 ms windows and tends to start late on
   weak initial consonants (/s/ /ʃ/ /f/ /θ/ /h/ /v/). From the VAD boundary we walk
   backwards (and forwards at the end) in 5 ms frames while either the broadband
   energy *or* the high-frequency (2.5-10 kHz) energy stays above the estimated
   noise floor. The high band is what catches fricatives, whose energy sits mostly
   above 3 kHz and is nearly invisible in broadband level.

Final consonants (stop bursts after a closure gap, e.g. "cat", "cap") are kept by
tolerating short below-threshold gaps when extending the end boundary.

If Silero finds nothing (e.g. a lone whispered sound), a pure acoustic detector is
used as fallback.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from processing.dsp import resample

VAD_SR = 16000
FRAME_MS = 10.0
HOP_MS = 5.0

_vad_lock = threading.Lock()
_vad_model = None


def _vad():
    global _vad_model
    if _vad_model is None:
        with _vad_lock:
            if _vad_model is None:
                from silero_vad import load_silero_vad

                _vad_model = load_silero_vad()
    return _vad_model


@dataclass
class DetectionSettings:
    sensitivity: int = 60          # 0-100; higher = catches quieter speech
    min_speech_ms: int = 80
    min_silence_ms: int = 200
    max_backtrack_ms: int = 400    # how far before the VAD onset refinement may go
    max_extend_ms: int = 600       # how far after the VAD offset refinement may go


@dataclass
class SpeechBounds:
    found: bool
    onset_s: float = 0.0
    offset_s: float = 0.0
    vad_onset_s: float | None = None
    vad_offset_s: float | None = None
    noise_floor_db: float = -120.0
    method: str = "none"
    segments: list[tuple[float, float]] = field(default_factory=list)
    thresholds_db: tuple[float, float] | None = None  # (broadband, high band) used


def _vad_segments(mono: np.ndarray, sr: int, ds: DetectionSettings) -> list[tuple[float, float]]:
    import torch
    from silero_vad import get_speech_timestamps

    x16 = resample(mono[:, None], sr, VAD_SR)[:, 0]
    thr = float(np.clip(0.75 - 0.5 * ds.sensitivity / 100.0, 0.15, 0.85))
    model = _vad()
    with _vad_lock:
        ts = get_speech_timestamps(
            torch.from_numpy(x16), model, threshold=thr, sampling_rate=VAD_SR,
            min_speech_duration_ms=ds.min_speech_ms, min_silence_duration_ms=ds.min_silence_ms,
            speech_pad_ms=0, return_seconds=False,
        )
    return [(t["start"] / VAD_SR, t["end"] / VAD_SR) for t in ts]


def _frame_db(x: np.ndarray, sr: int) -> np.ndarray:
    win = max(1, int(sr * FRAME_MS / 1000))
    hop = max(1, int(sr * HOP_MS / 1000))
    if x.shape[0] < win:
        x = np.pad(x, (0, win - x.shape[0]))
    n_frames = 1 + (x.shape[0] - win) // hop
    # cumulative-sum framing: O(n) memory even for long files
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    starts = hop * np.arange(n_frames)
    e = (c[starts + win] - c[starts]) / win
    return 10.0 * np.log10(np.maximum(e, 0.0) + 1e-14)


def _smooth_db(db: np.ndarray, frames: int) -> np.ndarray:
    """Average in the power domain over `frames` (suppresses isolated clicks/ticks)."""
    if frames <= 1:
        return db
    p = 10 ** (db / 10)
    k = np.ones(frames) / frames
    return 10 * np.log10(np.convolve(p, k, mode="same") + 1e-14)


def _features(mono: np.ndarray, sr: int):
    sos_hp = signal.butter(2, 60.0, "highpass", fs=sr, output="sos")
    full = signal.sosfiltfilt(sos_hp, mono)
    hi_lo, hi_hi = 2500.0, min(10000.0, sr / 2 * 0.95)
    if hi_hi > hi_lo * 1.2:
        sos_bp = signal.butter(4, [hi_lo, hi_hi], "bandpass", fs=sr, output="sos")
        high = signal.sosfiltfilt(sos_bp, mono)
    else:
        high = full
    sm = max(1, int(20 / HOP_MS))  # 20 ms power smoothing
    return _smooth_db(_frame_db(full, sr), sm), _smooth_db(_frame_db(high, sr), sm)


def _noise_ceiling(db: np.ndarray, speech: np.ndarray | None) -> float:
    """Upper level of the background noise (90th percentile of frames well away from
    speech). Using the noise *ceiling* rather than its mean prevents fluctuating noise
    (ticks, fans, hiss bursts) from being mistaken for speech. Leading digital silence
    (fade-ins, zero padding) is ignored."""
    vals = db
    if speech is not None and speech.any():
        dil = int(300 / HOP_MS)
        away = ~np.convolve(speech.astype(np.int32), np.ones(2 * dil + 1, np.int32),
                            mode="same").astype(bool)
        if away.sum() >= 20:
            vals = db[away]
        elif (~speech).sum() >= 10:
            vals = db[~speech]
    vals = vals[vals > -110.0]  # exclude digital silence
    if vals.size < 5:
        return float(np.percentile(db, 20))
    return float(np.percentile(vals, 90))


def detect_speech(mono: np.ndarray, sr: int, ds: DetectionSettings | None = None,
                  fixed_thresholds_db: tuple[float, float] | None = None) -> SpeechBounds:
    """fixed_thresholds_db: reuse thresholds from a previous analysis (e.g. of the input
    file, shifted by the applied gain) instead of estimating them from this signal."""
    ds = ds or DetectionSettings()
    mono = np.asarray(mono, dtype=np.float32)
    dur = mono.shape[0] / sr
    if mono.shape[0] < int(0.03 * sr) or np.max(np.abs(mono)) < 1e-6:
        return SpeechBounds(found=False, method="silent")

    full_db, high_db = _features(mono, sr)
    hop_s = HOP_MS / 1000.0
    n_frames = full_db.shape[0]
    frame_t = np.arange(n_frames) * hop_s

    segs = _vad_segments(mono, sr, ds)
    speech_mask = np.zeros(n_frames, dtype=bool)
    for s, e in segs:
        speech_mask[(frame_t >= s) & (frame_t < e)] = True

    floor_full = _noise_ceiling(full_db, speech_mask if segs else None)
    floor_high = _noise_ceiling(high_db, speech_mask if segs else None)
    # Margin above the noise ceiling: 1.5 dB (very sensitive) .. 7.5 dB (conservative)
    margin = 7.5 - 6.0 * ds.sensitivity / 100.0
    # Relative floor: never treat anything more than `rel` dB below the speech level as
    # speech. Keeps detection sane on files with digital silence / no measurable noise.
    rel = 40.0 + 15.0 * ds.sensitivity / 100.0
    ref_full = float(np.percentile(full_db[speech_mask] if speech_mask.any() else full_db, 95))
    ref_high = float(np.percentile(high_db[speech_mask] if speech_mask.any() else high_db, 95))
    thr_full = max(floor_full + margin, ref_full - rel)
    thr_high = max(floor_high + margin, ref_high - rel)

    def local(region_sets) -> tuple[float, float]:
        """Thresholds from a specific region (background just before / after speech).
        Noise often differs between the start and end of a take (fade-outs, gates), and
        the onset must be judged against the noise that actually surrounds it."""
        for sel, min_frames in region_sets:
            ok = sel & (full_db > -110.0)
            if ok.sum() >= min_frames:
                return (max(float(np.percentile(full_db[ok], 90)) + margin, ref_full - rel),
                        max(float(np.percentile(high_db[ok], 90)) + margin, ref_high - rel))
        return thr_full, thr_high

    if segs:
        v_on, v_off = segs[0][0], segs[-1][1]
        # Skip the 100-250 ms just before the VAD onset: weak fricatives live there.
        lead_thr = local([(frame_t < v_on - 0.25, 20), (frame_t < v_on - 0.10, 10)])
        trail_thr = local([(frame_t > v_off + 0.30, 20), (frame_t > v_off + 0.15, 10)])
    else:
        lead_thr = trail_thr = (thr_full, thr_high)
    if fixed_thresholds_db is not None:
        lead_thr = trail_thr = (thr_full, thr_high) = tuple(fixed_thresholds_db)
    active = (full_db > thr_full) | (high_db > thr_high)
    active_lead = (full_db > lead_thr[0]) | (high_db > lead_thr[1])
    active_trail = (full_db > trail_thr[0]) | (high_db > trail_thr[1])

    if segs:
        vad_on, vad_off = segs[0][0], segs[-1][1]
        method = "silero+refine"
    else:
        # Fallback: purely acoustic. Require a sustained active run.
        min_run = max(1, int(ds.min_speech_ms / HOP_MS))
        runs = _runs(active)
        runs = [r for r in runs if r[1] - r[0] >= min_run]
        if not runs:
            return SpeechBounds(found=False, noise_floor_db=floor_full, method="none")
        vad_on, vad_off = runs[0][0] * hop_s, runs[-1][1] * hop_s
        method = "energy"

    i_on = min(n_frames - 1, int(vad_on / hop_s))
    i_off = min(n_frames - 1, max(0, int(vad_off / hop_s) - 1))

    # If the VAD start lands on an inactive frame, move forward to the first active one (<=60 ms).
    fwd_limit = i_on + int(60 / HOP_MS)
    j = i_on
    while j < min(fwd_limit, i_off) and not active_lead[j]:
        j += 1
    if active_lead[j]:
        i_on = j

    # Walk back while active, tolerating gaps of up to 15 ms (e.g. between /s/ and vowel).
    gap_tol = int(15 / HOP_MS)
    back_limit = max(0, i_on - int(ds.max_backtrack_ms / HOP_MS))
    i, gap, onset_i = i_on, 0, i_on
    while i > back_limit:
        i -= 1
        if active_lead[i]:
            onset_i, gap = i, 0
        else:
            gap += 1
            if gap > gap_tol:
                break

    # Walk forward from the VAD end, tolerating stop-closure gaps up to 150 ms.
    gap_tol_end = int(150 / HOP_MS)
    fwd_limit = min(n_frames - 1, i_off + int(ds.max_extend_ms / HOP_MS))
    i, gap, offset_i = i_off, 0, i_off
    while i < fwd_limit:
        i += 1
        if active_trail[i]:
            offset_i, gap = i, 0
        else:
            gap += 1
            if gap > gap_tol_end:
                break

    onset_s = max(0.0, onset_i * hop_s)
    offset_s = min(dur, offset_i * hop_s + FRAME_MS / 1000.0)
    return SpeechBounds(
        found=True, onset_s=onset_s, offset_s=max(offset_s, onset_s),
        vad_onset_s=segs[0][0] if segs else None, vad_offset_s=segs[-1][1] if segs else None,
        noise_floor_db=floor_full, method=method, segments=segs,
        thresholds_db=(float(lead_thr[0]), float(lead_thr[1])),  # used to verify the onset
    )


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def speech_mask(mono: np.ndarray, sr: int, sensitivity: int = 60, pad_ms: float = 80.0,
                ramp_ms: float = 40.0) -> np.ndarray:
    """Per-sample 0..1 mask that is 1 inside detected speech (padded, smoothed ramps).

    Uses the *refined* onset/offset so weak initial fricatives and final consonants
    are inside the mask (raw VAD often starts 50-200 ms too late on them).
    """
    n = mono.shape[0]
    mask = np.zeros(n, dtype=np.float32)
    try:
        b = detect_speech(mono, sr, DetectionSettings(sensitivity=sensitivity,
                                                      min_speech_ms=60, min_silence_ms=120))
    except Exception:
        return np.ones(n, dtype=np.float32)
    if not b.found:
        return mask
    segs = list(b.segments) or [(b.onset_s, b.offset_s)]
    segs[0] = (min(segs[0][0], b.onset_s), segs[0][1])
    segs[-1] = (segs[-1][0], max(segs[-1][1], b.offset_s))
    pad = pad_ms / 1000.0
    for s, e in segs:
        a = max(0, int((s - pad) * sr))
        b = min(n, int((e + pad) * sr))
        mask[a:b] = 1.0
    r = max(1, int(sr * ramp_ms / 1000))
    if r > 1:
        k = np.ones(r, dtype=np.float32) / r
        mask = np.convolve(mask, k, mode="same").astype(np.float32)
    return np.clip(mask, 0.0, 1.0)

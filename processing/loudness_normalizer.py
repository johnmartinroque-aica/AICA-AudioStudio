"""Loudness measurement (ITU-R BS.1770-4 / EBU R128) and normalisation with true-peak limiting."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyloudnorm as pyln
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from processing.dsp import db_to_lin, lin_to_db


def measure_lufs(x: np.ndarray, sr: int) -> float:
    """Integrated loudness in LUFS (-inf for silence). x: (n, ch) or (n,)."""
    if x.ndim == 1:
        x = x[:, None]
    dur = x.shape[0] / sr
    if dur <= 0:
        return float("-inf")
    block = 0.400 if dur >= 0.400 else max(0.05, dur)
    meter = pyln.Meter(sr, block_size=block)
    data = x[:, 0] if x.shape[1] == 1 else x[:, :5]
    try:
        return float(meter.integrated_loudness(data.astype(np.float64)))
    except Exception:
        return float("-inf")


def _os_envelope(x: np.ndarray, block: int = 480000, pad: int = 256) -> np.ndarray:
    """Per-sample max |x| of the 4x-oversampled signal (inter-sample peaks), computed in
    blocks so long files do not need gigabytes of RAM. x: (n, ch) -> (n,)."""
    n = x.shape[0]
    env = np.empty(n, dtype=np.float64)
    for s in range(0, n, block):
        a, b = max(0, s - pad), min(n, s + block + pad)
        up = signal.resample_poly(x[a:b].astype(np.float64), 4, 1, axis=0)
        m = np.max(np.abs(up), axis=1)
        need = (b - a) * 4
        if m.shape[0] < need:
            m = np.pad(m, (0, need - m.shape[0]))
        m = m[:need].reshape(b - a, 4).max(axis=1)
        e = min(n, s + block)
        env[s:e] = m[s - a: e - a]
    return np.maximum(env, np.max(np.abs(x), axis=1))


def true_peak_db(x: np.ndarray, sr: int) -> float:
    """BS.1770 true peak estimate via 4x oversampling (dBTP)."""
    if x.size == 0:
        return -120.0
    if x.ndim == 1:
        x = x[:, None]
    return lin_to_db(float(np.max(_os_envelope(x))))


def sample_peak_db(x: np.ndarray) -> float:
    return lin_to_db(float(np.max(np.abs(x)))) if x.size else -120.0


def true_peak_limit(x: np.ndarray, sr: int, ceiling_db: float = -1.0, window_ms: float = 10.0
                    ) -> np.ndarray:
    """Transparent look-ahead limiter (offline, zero added latency).

    Required gain is computed from the 4x-oversampled envelope. A minimum filter
    of width 2W followed by a box filter of width W yields a smooth gain curve that
    is guaranteed never to exceed the required gain at any sample.
    """
    if x.size == 0:
        return x
    ceiling = db_to_lin(ceiling_db)
    xx = x if x.ndim == 2 else x[:, None]
    env = _os_envelope(xx)
    if env.max() <= ceiling:
        return x
    g = np.minimum(1.0, ceiling / np.maximum(env, 1e-12))
    w = max(3, int(sr * window_ms / 1000.0)) | 1
    g = minimum_filter1d(g, size=2 * w + 1, mode="nearest")
    g = uniform_filter1d(g, size=w, mode="nearest")
    y = xx * g[:, None]
    # Residual safety: tiny static trim if inter-sample overs remain
    tp = true_peak_db(y, sr)
    if tp > ceiling_db:
        y = y * db_to_lin(ceiling_db - tp - 0.05)
    y = y.astype(np.float32)
    return y if x.ndim == 2 else y[:, 0]


def compress(x: np.ndarray, sr: int, threshold_db: float, ratio: float,
             window_ms: float = 20.0, smooth_ms: float = 60.0) -> np.ndarray:
    """Gentle RMS compressor (offline, symmetric smoothing). threshold in dBFS RMS."""
    if ratio <= 1.0:
        return x
    mono_sq = np.mean(x.astype(np.float64) ** 2, axis=1)
    w = max(1, int(sr * window_ms / 1000))
    rms_db = 10 * np.log10(uniform_filter1d(mono_sq, size=w, mode="nearest") + 1e-14)
    over = np.maximum(0.0, rms_db - threshold_db)
    gain_db = -over * (1.0 - 1.0 / ratio)
    s = max(1, int(sr * smooth_ms / 1000))
    gain_db = uniform_filter1d(minimum_filter1d(gain_db, size=s, mode="nearest"), size=s,
                               mode="nearest")
    return (x * (10 ** (gain_db / 20))[:, None]).astype(np.float32)


@dataclass
class LoudnessReport:
    lufs_before: float
    lufs_after: float
    tp_before: float
    tp_after: float
    gain_db: float
    gain_capped: bool
    noise_floor_after_db: float | None = None


def normalize(
    x: np.ndarray,
    sr: int,
    mode: str = "lufs",            # lufs | peak | off
    target_lufs: float = -16.0,
    true_peak_ceiling_db: float = -1.0,
    peak_target_db: float = -1.0,
    max_gain_db: float = 30.0,
    compression: bool = False,
    compression_ratio: float = 2.0,
    compression_threshold_rel_db: float = -6.0,
) -> tuple[np.ndarray, LoudnessReport]:
    lufs0 = measure_lufs(x, sr)
    tp0 = true_peak_db(x, sr)
    y = x.astype(np.float32)
    gain = 0.0
    capped = False

    if compression and np.isfinite(lufs0):
        y = compress(y, sr, threshold_db=lufs0 + compression_threshold_rel_db,
                     ratio=compression_ratio)

    if mode == "lufs":
        base = y
        cur = measure_lufs(base, sr)
        if np.isfinite(cur):
            gain = target_lufs - cur
            # Limiting removes some loudness from peaky files (e.g. a sharp /p/ burst);
            # re-measure and nudge the gain so every file lands on target. The limiter
            # only acts on the few-ms peaks, so the extra passes are inaudible.
            for _ in range(8):
                if gain > max_gain_db:
                    gain, capped = max_gain_db, True
                y = true_peak_limit(base * db_to_lin(gain), sr, true_peak_ceiling_db)
                short = target_lufs - measure_lufs(y, sr)
                if capped or short < 0.2:
                    break
                gain += short
        else:
            y = true_peak_limit(y, sr, true_peak_ceiling_db)
    elif mode == "peak":
        cur_tp = true_peak_db(y, sr)
        gain = peak_target_db - cur_tp
        if gain > max_gain_db:
            gain, capped = max_gain_db, True
        y = y * db_to_lin(gain)
        y = true_peak_limit(y, sr, min(true_peak_ceiling_db, peak_target_db))
    else:
        if true_peak_db(y, sr) > 0.0:   # prevent clipping even when not normalising
            y = true_peak_limit(y, sr, true_peak_ceiling_db)

    rep = LoudnessReport(
        lufs_before=lufs0, lufs_after=measure_lufs(y, sr), tp_before=tp0,
        tp_after=true_peak_db(y, sr), gain_db=gain, gain_capped=capped,
    )
    return y.astype(np.float32), rep

"""Shared signal-processing helpers: resampling, filters, channel conversion."""
from __future__ import annotations

import numpy as np
from scipy import signal


def db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def lin_to_db(x: float, floor: float = -120.0) -> float:
    return float(20.0 * np.log10(x)) if x > 0 else floor


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """High-quality band-limited resampling (Kaiser-windowed sinc). x: (n, ch)."""
    if sr_in == sr_out or x.shape[0] == 0:
        return x
    import torch
    import torchaudio.functional as AF

    t = torch.from_numpy(np.ascontiguousarray(x.T, dtype=np.float32))
    y = AF.resample(
        t, sr_in, sr_out, lowpass_filter_width=64, rolloff=0.9475,
        resampling_method="sinc_interp_kaiser", beta=14.769656459379492,
    )
    return np.ascontiguousarray(y.numpy().T, dtype=np.float32)


def highpass(x: np.ndarray, sr: int, cutoff: float, order: int = 2) -> np.ndarray:
    """Zero-phase high-pass (no latency, no phase smearing of consonants)."""
    if cutoff <= 0 or cutoff >= sr / 2:
        return x
    sos = signal.butter(order, cutoff, btype="highpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)


def lowpass(x: np.ndarray, sr: int, cutoff: float, order: int = 4) -> np.ndarray:
    if cutoff <= 0 or cutoff >= sr / 2 * 0.98:
        return x
    sos = signal.butter(order, cutoff, btype="lowpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)


def _shelf_sos(sr: int, f0: float, gain_db: float, high: bool, q: float = 0.707) -> np.ndarray:
    """RBJ cookbook shelving biquad as an SOS row."""
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * q)
    cw = np.cos(w0)
    sa = 2 * np.sqrt(a) * alpha
    if high:
        b0 = a * ((a + 1) + (a - 1) * cw + sa)
        b1 = -2 * a * ((a - 1) + (a + 1) * cw)
        b2 = a * ((a + 1) + (a - 1) * cw - sa)
        a0 = (a + 1) - (a - 1) * cw + sa
        a1 = 2 * ((a - 1) - (a + 1) * cw)
        a2 = (a + 1) - (a - 1) * cw - sa
    else:
        b0 = a * ((a + 1) - (a - 1) * cw + sa)
        b1 = 2 * a * ((a - 1) - (a + 1) * cw)
        b2 = a * ((a + 1) - (a - 1) * cw - sa)
        a0 = (a + 1) + (a - 1) * cw + sa
        a1 = -2 * ((a - 1) + (a + 1) * cw)
        a2 = (a + 1) + (a - 1) * cw - sa
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def clarity_eq(x: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """Gentle speech clarity: up to +3 dB presence shelf (3.5 kHz) and -2 dB low-mid shelf (200 Hz).

    amount: 0..1. Kept deliberately subtle so the voice stays natural.
    """
    if amount <= 0:
        return x
    sos = []
    if sr > 9000:
        sos.append(_shelf_sos(sr, 3500.0, 3.0 * amount, high=True))
    sos.append(_shelf_sos(sr, 200.0, -2.0 * amount, high=False))
    return signal.sosfilt(np.vstack(sos), x, axis=0).astype(np.float32)


def convert_channels(x: np.ndarray, mode: str) -> np.ndarray:
    """mode: original | mono | stereo."""
    if mode == "mono" and x.shape[1] > 1:
        return x.mean(axis=1, keepdims=True).astype(np.float32)
    if mode == "stereo":
        if x.shape[1] == 1:
            return np.repeat(x, 2, axis=1)
        if x.shape[1] > 2:
            return x[:, :2]
    return x


def fade(x: np.ndarray, sr: int, fade_in_ms: float = 0.0, fade_out_ms: float = 0.0) -> np.ndarray:
    y = x.copy()
    n_in = min(int(sr * fade_in_ms / 1000), y.shape[0])
    n_out = min(int(sr * fade_out_ms / 1000), y.shape[0])
    if n_in > 1:
        y[:n_in] *= np.linspace(0.0, 1.0, n_in, dtype=np.float32)[:, None]
    if n_out > 1:
        y[-n_out:] *= np.linspace(1.0, 0.0, n_out, dtype=np.float32)[:, None]
    return y

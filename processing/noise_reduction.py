"""AI noise suppression with DeepFilterNet3 (48 kHz full-band speech enhancement).

* One model instance per server process, shared across sessions (loaded lazily).
* A lock serialises inference so concurrent users cannot corrupt the stateful
  STFT/GRU state; extra users simply wait.
* Long files are processed in overlapping chunks to bound RAM.
"""
from __future__ import annotations

import os
import threading
import warnings
from typing import Callable, Optional

import numpy as np

from processing.dsp import resample

DF_SR = 48000
CHUNK_S = 30.0
OVERLAP_S = 0.5

_lock = threading.Lock()
_model = None
_state = None


def _load():
    global _model, _state
    if _model is not None:
        return _model, _state
    with _lock:
        if _model is None:
            import torch

            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from df.enhance import init_df

                model, state, _ = init_df(post_filter=False, log_level="ERROR", log_file=None)
            model.eval()
            if not hasattr(model, "post_filter_beta"):
                model.post_filter_beta = 0.02
            _model, _state = model, state
    return _model, _state


def warmup() -> None:
    """Load the model (downloads ~10 MB of weights on first use)."""
    _load()


def _enhance_block(block: np.ndarray, atten_db: Optional[float]) -> np.ndarray:
    """block: (n,) float32 at 48 kHz. Caller holds the lock."""
    import torch
    from df.enhance import enhance

    model, state = _model, _state
    wav = torch.from_numpy(np.ascontiguousarray(block, dtype=np.float32))[None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = enhance(model, state, wav, pad=True, atten_lim_db=atten_db)
    out = out.squeeze(0).numpy().astype(np.float32)
    if out.shape[0] < block.shape[0]:
        out = np.pad(out, (0, block.shape[0] - out.shape[0]))
    return out[: block.shape[0]]


def _enhance_channel(x: np.ndarray, atten_db, progress: Callable[[float], None] | None,
                     p0: float, p1: float) -> np.ndarray:
    n = x.shape[0]
    chunk = int(CHUNK_S * DF_SR)
    if n <= chunk + int(OVERLAP_S * DF_SR):
        out = _enhance_block(x, atten_db)
        if progress:
            progress(p1)
        return out
    # Weighted overlap-add: each chunk is extended by `ov` on both sides and
    # cross-faded with linear ramps, so chunk borders are seamless.
    ov = int(OVERLAP_S * DF_SR)
    out = np.zeros(n, dtype=np.float64)
    wsum = np.zeros(n, dtype=np.float64)
    starts = list(range(0, n, chunk))
    for i, s in enumerate(starts):
        a = max(0, s - ov)
        b = min(n, s + chunk + ov)
        y = _enhance_block(x[a:b], atten_db)
        w = np.ones(b - a, dtype=np.float64)
        if a > 0:
            w[: 2 * ov] = np.linspace(0.0, 1.0, 2 * ov)
        if b < n:
            w[-2 * ov:] = np.minimum(w[-2 * ov:], np.linspace(1.0, 0.0, 2 * ov))
        out[a:b] += y * w
        wsum[a:b] += w
        if progress:
            progress(p0 + (p1 - p0) * (i + 1) / len(starts))
    return (out / np.maximum(wsum, 1e-9)).astype(np.float32)


def denoise(
    x: np.ndarray,
    sr: int,
    atten_db: Optional[float] = None,
    post_filter: bool = False,
    progress: Callable[[float], None] | None = None,
) -> np.ndarray:
    """Denoise x (n, ch) at sample rate sr. Returns same shape and rate.

    atten_db: maximum noise attenuation in dB (None = unlimited, 0 = bypass).
    """
    if atten_db is not None and atten_db <= 0:
        return x
    _load()
    import torch

    n_orig = x.shape[0]
    x48 = resample(x, sr, DF_SR)  # DeepFilterNet is trained at 48 kHz
    out = np.zeros_like(x48)
    chans = x48.shape[1]
    with _lock, torch.inference_mode():
        _model.post_filter = bool(post_filter)
        try:
            for c in range(chans):
                out[:, c] = _enhance_channel(
                    x48[:, c], atten_db, progress, c / chans, (c + 1) / chans
                )
        finally:
            _model.post_filter = False
    y = resample(out, DF_SR, sr)
    if y.shape[0] < n_orig:
        y = np.pad(y, ((0, n_orig - y.shape[0]), (0, 0)))
    return np.ascontiguousarray(y[:n_orig], dtype=np.float32)

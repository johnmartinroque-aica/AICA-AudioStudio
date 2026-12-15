"""Leading / trailing silence alignment around detected speech boundaries."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from processing.dsp import fade
from processing.silence_detector import SpeechBounds


@dataclass
class AlignResult:
    samples: np.ndarray
    original_lead_ms: float
    final_lead_ms: float
    original_trail_ms: float
    final_trail_ms: float


def align_silence(
    x: np.ndarray,
    sr: int,
    bounds: SpeechBounds,
    lead_ms: float | None,
    trail_mode: str = "target",   # target | preserve | remove
    trail_ms: float = 300.0,
    safety_ms: float = 40.0,
) -> AlignResult:
    """Place exactly `lead_ms` of silence before the detected onset.

    Up to `safety_ms` of the *original* audio directly before the onset is kept
    (so the first consonant can never be clipped by detection error); the rest of
    the target lead is digital silence. If lead_ms is None, leading audio is kept.
    """
    n = x.shape[0]
    dur_ms = n / sr * 1000.0
    on = int(round(bounds.onset_s * sr))
    off = int(round(bounds.offset_s * sr))
    orig_lead = bounds.onset_s * 1000.0
    orig_trail = max(0.0, dur_ms - bounds.offset_s * 1000.0)

    # ---------------- leading
    if lead_ms is None:
        start = 0
        pad_front = 0
        final_lead = orig_lead
    else:
        keep_ms = min(safety_ms, lead_ms)
        keep = int(round(keep_ms / 1000.0 * sr))
        start = max(0, on - keep)
        kept_ms = (on - start) / sr * 1000.0
        pad_front = int(round(max(0.0, lead_ms - kept_ms) / 1000.0 * sr))
        final_lead = (pad_front / sr * 1000.0) + kept_ms

    # ---------------- trailing
    tail_keep = int(round(safety_ms / 1000.0 * sr))
    if trail_mode == "preserve":
        end = n
        pad_back = 0
        final_trail = orig_trail
    else:
        end = min(n, off + tail_keep)
        kept_tail_ms = (end - off) / sr * 1000.0
        target = trail_ms if trail_mode == "target" else kept_tail_ms
        pad_back = int(round(max(0.0, target - kept_tail_ms) / 1000.0 * sr))
        final_trail = kept_tail_ms + pad_back / sr * 1000.0

    body = x[start:end]
    # Short fades only where we cut into the original noise floor (never on speech).
    body = fade(body, sr,
                fade_in_ms=min(5.0, (on - start) / sr * 1000.0) if start > 0 else 0.0,
                fade_out_ms=min(10.0, (end - off) / sr * 1000.0) if end < n else 0.0)
    ch = x.shape[1]
    y = np.concatenate([
        np.zeros((pad_front, ch), dtype=np.float32),
        body.astype(np.float32),
        np.zeros((pad_back, ch), dtype=np.float32),
    ])
    return AlignResult(y, orig_lead, final_lead, orig_trail, final_trail)


def trim_silence(x: np.ndarray, sr: int, bounds: SpeechBounds, leading: bool, trailing: bool,
                 keep_ms: float = 150.0) -> np.ndarray:
    """Simple trimming used by the Audio Cleaner (keeps `keep_ms` around speech)."""
    if not bounds.found or not (leading or trailing):
        return x
    keep = int(keep_ms / 1000.0 * sr)
    a = max(0, int(bounds.onset_s * sr) - keep) if leading else 0
    b = min(x.shape[0], int(bounds.offset_s * sr) + keep) if trailing else x.shape[0]
    y = x[a:b]
    return fade(y, sr, fade_in_ms=5.0 if a > 0 else 0.0, fade_out_ms=10.0 if b < x.shape[0] else 0.0)

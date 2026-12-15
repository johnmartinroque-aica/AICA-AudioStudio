"""Lightweight waveform plots (min/max envelope, Plotly)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

ACCENT = "#4F46E5"
ACCENT_2 = "#0EA5E9"
MUTED = "#94A3B8"


def _envelope(mono: np.ndarray, sr: int, points: int = 1600):
    n = mono.shape[0]
    if n == 0:
        return np.array([0.0]), np.array([0.0]), np.array([0.0])
    bucket = max(1, n // points)
    m = n // bucket * bucket
    if m == 0:
        return np.arange(n) / sr, mono, mono
    blocks = mono[:m].reshape(-1, bucket)
    t = (np.arange(blocks.shape[0]) * bucket + bucket / 2) / sr
    return t, blocks.max(axis=1), blocks.min(axis=1)


def waveform_figure(
    tracks: list[tuple[str, np.ndarray, int, str]],
    markers: list[tuple[float, str, str]] | None = None,
    height: int = 170,
    regions: list[tuple[float, float, str]] | None = None,
) -> go.Figure:
    """tracks: (label, mono samples, sr, color). markers: (time_s, label, color)."""
    fig = go.Figure()
    for label, mono, sr, color in tracks:
        t, hi, lo = _envelope(np.asarray(mono, dtype=np.float32), sr)
        fig.add_trace(go.Scatter(x=np.concatenate([t, t[::-1]]),
                                 y=np.concatenate([hi, lo[::-1]]),
                                 fill="toself", mode="lines", line=dict(width=0.6, color=color),
                                 fillcolor=color, opacity=0.55, name=label, hoverinfo="skip"))
    for a, b, color in regions or []:
        fig.add_vrect(x0=a, x1=b, fillcolor=color, opacity=0.10, line_width=0)
    # Labels go on separate rows (never on top of each other, even for close markers) and
    # on whichever side of their line has room, so they are not clipped at the edges.
    t_max = max((m.shape[0] / s for _, m, s, _ in tracks), default=1.0) or 1.0
    for i, (t, label, color) in enumerate(markers or []):
        fig.add_vline(x=t, line=dict(color=color, width=1.5, dash="dot"))
        right_side = t < 0.5 * t_max
        fig.add_annotation(x=t, xref="x", y=1.0 - 0.16 * i, yref="paper", text=label,
                           showarrow=False, xanchor="left" if right_side else "right",
                           xshift=4 if right_side else -4, yanchor="top",
                           font=dict(size=11, color=color),
                           bgcolor="rgba(255,255,255,0.85)")
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=24, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=len(tracks) > 1,
        legend=dict(orientation="h", y=1.18, x=0, font=dict(size=11)),
        xaxis=dict(title=None, ticksuffix=" s", showgrid=False, zeroline=False,
                   color="#64748B"),
        yaxis=dict(visible=False, range=[-1.05, 1.05]),
        dragmode=False,
    )
    return fig


def normalize_for_display(mono: np.ndarray) -> np.ndarray:
    """Scale so quiet recordings are still visible (display only)."""
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    return mono / peak if peak > 1e-6 else mono

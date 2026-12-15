"""Objective validation of the processing pipelines on real recordings.

Run:  python -m tests.validate_pipeline [path/to/sample audios]

Checks
  1. Onset detection on words starting with weak consonants (S, SH, TH, F, H, V).
  2. Onset robustness: the same words with added noise and random leading silence
     must give the same onset (relative to the clean file).
  3. Noise removal: SNR / SI-SDR improvement on clean words mixed with noise types.
  4. Batch: leading silence aligned to target, LUFS spread, true peak below ceiling.
  5. Export: every format encodes and decodes back with the expected length.

This does not replace listening tests; it catches regressions and gross errors.
"""
from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CLEANER_PRESETS, CleanerSettings, ExportSettings, NormalizerSettings  # noqa: E402
from processing.audio_cleaner import clean_audio  # noqa: E402
from processing.audio_exporter import encode  # noqa: E402
from processing.audio_loader import AudioData, load_audio  # noqa: E402
from processing.batch_normalizer import process  # noqa: E402
from processing.loudness_normalizer import measure_lufs, true_peak_db  # noqa: E402
from processing.silence_detector import DetectionSettings, detect_speech  # noqa: E402

RNG = np.random.default_rng(1234)


def load(path: str) -> AudioData:
    with open(path, "rb") as f:
        return load_audio(f.read(), os.path.basename(path))


def make_noise(kind: str, n: int, sr: int) -> np.ndarray:
    t = np.arange(n) / sr
    if kind == "white_hiss":
        x = RNG.standard_normal(n)
    elif kind == "pink_room":
        w = np.fft.rfft(RNG.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / sr)
        w /= np.sqrt(np.maximum(f, 20.0))
        x = np.fft.irfft(w, n)
    elif kind == "fan_hum":
        x = sum(np.sin(2 * np.pi * 60 * k * t + RNG.uniform(0, 6)) / k for k in range(1, 8))
        w = np.fft.rfft(RNG.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / sr)
        w *= np.exp(-f / 800.0)          # brown-ish fan rumble
        x = x * 0.5 + np.fft.irfft(w, n) / 30
    elif kind == "keyboard":
        x = RNG.standard_normal(n) * 0.05
        for c in RNG.integers(0, n - 2000, size=max(1, int(n / sr * 6))):
            env = np.exp(-np.arange(1500) / 120.0)
            x[c:c + 1500] += RNG.standard_normal(1500) * env * 3
    else:
        raise ValueError(kind)
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-12)).astype(np.float32)


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float, active: slice) -> np.ndarray:
    ps = np.mean(clean[active] ** 2)
    return clean + noise * np.sqrt(ps / (10 ** (snr_db / 10)))


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    ref = ref - ref.mean()
    est = est - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    return float(10 * np.log10(np.sum(t ** 2) / (np.sum((est - t) ** 2) + 1e-12)))


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def main(root: str):
    folders = {
        "S vs SH": ["sack", "said", "see", "seat", "sin", "sip", "she", "sheep", "ship", "shoe", "shy"],
        "TH Sounds": ["thin", "think", "thick", "thumb", "three", "thaw", "than", "then", "they", "though"],
        "B vs V": ["van", "vase", "vat", "vest", "vote", "view", "vile", "fiber", "fiver"],
        "Short I vs Long E": ["feel", "feet", "fill", "fit", "heal", "heat", "hill", "hit"],
        "Final Consonants": ["safe", "proof", "leaf", "cap", "cat" if False else "cart", "back", "dog"],
    }
    files = []
    for folder, words in folders.items():
        for w in words:
            p = os.path.join(root, folder, f"{w}.wav")
            if os.path.exists(p):
                files.append((folder, w, p))
    ds = DetectionSettings()

    # ------------------------------------------------------------------ 1
    section("1. Onset detection on clean recordings (refined vs raw Silero VAD)")
    print(f"{'word':<10}{'VAD onset':>11}{'refined':>10}{'gain':>8}{'offset':>9}{'dur':>7}  method")
    clean_onsets = {}
    for folder, w, p in files:
        a = load(p)
        b = detect_speech(a.mono(), a.sr, ds)
        clean_onsets[p] = b
        vad = f"{b.vad_onset_s * 1000:.0f}" if b.vad_onset_s is not None else "-"
        gain = f"{(b.vad_onset_s - b.onset_s) * 1000:.0f}" if b.vad_onset_s is not None else "-"
        print(f"{w:<10}{vad:>11}{b.onset_s * 1000:>10.0f}{gain:>8}{b.offset_s * 1000:>9.0f}"
              f"{a.duration:>7.2f}  {b.method}")

    # ------------------------------------------------------------------ 2
    section("2. Onset robustness: + noise (20 dB SNR) + random leading silence")
    errs = []
    for folder, w, p in files:
        a = load(p)
        b0 = clean_onsets[p]
        pad = int(RNG.uniform(0.05, 1.2) * a.sr)
        x = np.concatenate([np.zeros(pad, np.float32), a.mono()])
        act = slice(pad + int(b0.onset_s * a.sr), pad + int(b0.offset_s * a.sr))
        noisy = mix_at_snr(x, make_noise("pink_room", len(x), a.sr), 20, act)
        b = detect_speech(noisy, a.sr, ds)
        expected = b0.onset_s + pad / a.sr
        err = (b.onset_s - expected) * 1000
        errs.append(err)
        flag = "  <-- late (risk of clipping onset)" if err > 25 else ""
        print(f"{w:<10} expected {expected * 1000:7.0f} ms  got {b.onset_s * 1000:7.0f} ms  "
              f"error {err:+6.0f} ms{flag}")
    errs = np.array(errs)
    print(f"\nmean error {errs.mean():+.1f} ms, median {np.median(errs):+.1f}, "
          f"max late {errs.max():+.0f} ms, max early {errs.min():+.0f} ms")
    print("(negative = earlier = safer; noise raises the floor so slightly-late onsets are expected"
          " and are covered by the safety buffer)")

    # ------------------------------------------------------------------ 3
    section("3. Noise removal — speech-region SI-SDR, background reduction, onset consonant energy")
    print("SI-SDR is measured only inside the speech region (the reference recordings contain\n"
          "their own ~-51 dB noise floor, which the model also removes). 'HF onset' is the\n"
          "change of 4-10 kHz energy in the first 120 ms of the word vs. the clean file\n"
          "(0 dB = consonant fully preserved; strongly negative = consonant damaged).\n")
    sub = [f for f in files if f[1] in ("sheep", "think", "see", "fit", "safe", "heat", "van")]
    print(f"{'word':<8}{'noise':<11}{'SNR':>4}{'preset':>10}{'SI-SDR in':>10}{'out':>7}{'Δ':>7}"
          f"{'bg ↓dB':>8}{'HF onset':>10}{'time':>7}")
    from scipy import signal as sps
    hf_sos = sps.butter(4, [4000, 10000], "bandpass", fs=48000, output="sos")

    def hf_energy(sig, sr, a0, a1):
        f = sps.sosfiltfilt(hf_sos, sig) if sr == 48000 else sig
        return 10 * np.log10(np.mean(f[a0:a1] ** 2) + 1e-14)

    for folder, w, p in sub:
        a = load(p)
        clean = a.mono()
        b0 = clean_onsets[p]
        on, off = int(b0.onset_s * a.sr), int(b0.offset_s * a.sr)
        act = slice(on, off)
        onset_win = (on, on + int(0.12 * a.sr))
        hf_clean = hf_energy(clean, a.sr, *onset_win)
        for kind, snr in (("none", None), ("white_hiss", 5), ("fan_hum", 10), ("keyboard", 10)):
            if kind == "none":
                noisy = clean.copy()
            else:
                noisy = mix_at_snr(clean, make_noise(kind, len(clean), a.sr), snr, act)
            for preset in ("Light", "Balanced", "Strong"):
                s = CleanerSettings(**{**CleanerSettings().to_dict(), **CLEANER_PRESETS[preset],
                                       "loudness_normalize": False, "highpass_hz": 0,
                                       "enhancement": False})
                t = time.perf_counter()
                r = clean_audio(AudioData(noisy[:, None].astype(np.float32), a.sr), s)
                dt = time.perf_counter() - t
                out = r.audio.samples[:, 0]
                pre = slice(0, max(1, on - int(0.05 * a.sr)))
                red = 10 * np.log10((np.mean(noisy[pre] ** 2) + 1e-14) / (np.mean(out[pre] ** 2) + 1e-14))
                si_in, si_out = si_sdr(clean[act], noisy[act]), si_sdr(clean[act], out[act])
                hf = hf_energy(out, a.sr, *onset_win) - hf_clean
                print(f"{w:<8}{kind:<11}{snr if snr else '-':>4}{preset:>10}{si_in:>10.1f}"
                      f"{si_out:>7.1f}{si_out - si_in:>+7.1f}{red:>8.1f}{hf:>+10.1f}{dt:>6.2f}s")

    # ------------------------------------------------------------------ 4
    section("4. Batch normalizer: align to 300 ms, -19 LUFS, -1.5 dBTP")
    ns = NormalizerSettings(target_lufs=-19.0, true_peak_db=-1.5, lead_ms=300, trail_ms=400)
    lufs_out, leads = [], []
    for folder, w, p in files:
        a = load(p)
        pad = int(RNG.uniform(0.05, 1.2) * a.sr)
        gain = RNG.uniform(0.3, 2.0)
        x = np.concatenate([np.zeros((pad, a.channels), np.float32), a.samples * gain])
        r = process(AudioData(x, a.sr), ns)
        lufs_out.append(r.loud.lufs_after)
        leads.append(r.measured_lead_ms)
        print(f"{w:<10} orig lead {r.original_lead_ms:7.0f} ms -> final {r.final_lead_ms:5.0f} ms "
              f"(measured {r.measured_lead_ms:5.0f})  LUFS {r.loud.lufs_before:6.1f} -> "
              f"{r.loud.lufs_after:6.1f}  TP {r.loud.tp_after:5.2f}  {'; '.join(r.warnings)}")
    lufs_out = np.array(lufs_out)
    leads = np.array(leads, dtype=float)
    print(f"\nLUFS out: mean {lufs_out.mean():.2f}, spread {lufs_out.max() - lufs_out.min():.2f} LU")
    print(f"Measured lead: mean {np.nanmean(leads):.1f} ms, min {np.nanmin(leads):.0f}, "
          f"max {np.nanmax(leads):.0f}")

    # ------------------------------------------------------------------ 5
    section("5. Export formats round-trip")
    a = load(files[0][2])
    for fmt in ("WAV", "FLAC", "MP3", "OGG", "M4A"):
        for extra in ({"bit_depth": 16}, {"bit_depth": 24}, {"bit_depth": 32}) if fmt == "WAV" else ({},):
            es = ExportSettings(fmt=fmt, **extra)
            data, sr = encode(a.samples, a.sr, es)
            back = load_audio(data, f"x.{fmt.lower()}")
            print(f"{fmt:<5}{str(extra):<18} {len(data) / 1024:8.1f} KB  sr {back.sr}  "
                  f"ch {back.channels}  dur {back.duration:.3f}s (in {a.duration:.3f}s)  "
                  f"LUFS {measure_lufs(back.samples, back.sr):.1f}")
    es = ExportSettings(fmt="WAV", sample_rate=16000, channels="mono")
    data, sr = encode(a.samples, a.sr, es)
    back = load_audio(data, "x.wav")
    print(f"WAV 16k mono -> sr {back.sr} ch {back.channels} dur {back.duration:.3f}s")


if __name__ == "__main__":
    default = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample audios")
    main(sys.argv[1] if len(sys.argv) > 1 else default)

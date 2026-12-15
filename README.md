# AICA Audio Studio

A web app for preparing speech recordings, built with Python and Streamlit. It is suitable for English
pronunciation datasets.

| Tool | What it does |
|---|---|
| **Audio Cleaner** | Record in the browser or upload files. Removes background noise with an AI model while keeping the natural voice. Lets you compare before and after, then export. |
| **Batch Normalizer** | Matches perceived loudness (LUFS) across many files and places the start of speech at the same time in every file, keeping weak first consonants. Downloads files one by one or as a ZIP. |

Everything runs on the server's CPU. No audio is sent to third-party services.

---

## 1. Quick start (local)

Requires **Python 3.11** (or 3.10) and **FFmpeg** on PATH.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py                  # http://localhost:8501
```

The DeepFilterNet3 weights (about 10 MB) download automatically on first start. Silero VAD ships
inside its pip package.

> **Why not Python 3.12?** `deepfilterlib`, DeepFilterNet's Rust extension, only publishes wheels for
> Python ≤ 3.11. On 3.12, pip tries to compile it from source, which needs a Rust toolchain and fails
> on Streamlit Cloud.

### Tests
```powershell
pip install -r requirements-dev.txt
python -m tests.validate_pipeline     # objective audio checks on "sample audios/"
python -m pytest tests -q             # headless UI tests (clicks real buttons)
```

---

## 2. Technology choices (research summary)

### Speech enhancement / noise removal

| Model | Quality and naturalness | Band | CPU speed | Licence (code / weights) | Verdict |
|---|---|---|---|---|---|
| **DeepFilterNet3** | Very good. Two-stage ERB mask plus "deep filtering" keeps harmonics and fricatives better than a mask alone, with few musical-noise artefacts | **48 kHz full-band** | Real-time on 1 core | MIT / Apache-2.0 (weights in the same repo) | ✅ **Selected** |
| RNNoise | Fair. Removes stationary noise but sounds thin or "underwater" with strong noise and can damage soft consonants | 48 kHz (band-energy gains, coarse) | Extremely fast | BSD-3 | Fast, but lower quality |
| Meta/Facebook Denoiser (Demucs) | Good, but sometimes over-suppresses | **16 kHz only** (cuts /s/ /ʃ/ energy above 8 kHz) | Slower | Code MIT, **pretrained weights CC-BY-NC 4.0 (no commercial use)** | ❌ Rejected (licence, bandwidth) |
| SpeechBrain MetricGAN+ / SepFormer | Good metrics, some artefacts | 16 kHz / 8 kHz | Slow (SepFormer) | Apache-2.0 | ❌ Narrow-band |
| Generative / "restoration" models (e.g. Resemble Enhance, VoiceFixer) | Can sound clean but **re-synthesise** the voice, so timbre and pronunciation can change | 44.1 kHz | Slow, GPU preferred | Varies | ❌ Violates "sound like the original speaker" |

DeepFilterNet3 was chosen on **audio quality first**. It works at 48 kHz so sibilants and fricatives
survive, it is a masking/filtering model rather than a generative one so the speaker's own voice is
preserved, it runs comfortably on a CPU, and it is permissively licensed.

**Controls built on top of the model, so naturalness wins over total silence:**
- **Noise reduction strength**: DeepFilterNet's attenuation limit (`atten_lim_db`). Light ≈ 20 dB,
  Balanced ≈ 38 dB, Strong = unlimited plus post-filter.
- **Voice preservation**: blends part of the original back **only inside detected speech**. This uses
  the refined onset and offset, so weak initial and final consonants are covered. Residual noise there
  is masked by the voice.
- **Background suppression**: extra attenuation applied only *between* words.

### Speech onset detection (silence alignment)

| Option | Notes |
|---|---|
| **Silero VAD** (selected, stage 1) | Neural and robust to hum, fans and clicks. MIT licence, about 2 MB, fast on CPU. Works on 32 ms windows and **starts late on weak consonants**. |
| WebRTC VAD | GMM-based. Many false triggers in noise, coarse 10–30 ms frames. Not used. |
| Energy threshold only | Fails with fluctuating noise and misses /f/ /θ/ /h/. Not used alone. |
| **Acoustic refinement** (selected, stage 2) | From the VAD boundary, walks back in 5 ms frames while broadband **or 2.5–10 kHz** energy is above the measured noise ceiling. The high band is what catches /s/ /ʃ/ /f/ /θ/. A relative floor (speech level − 40…55 dB) handles files with digital silence. At the end of a word, it tolerates closure gaps of up to 150 ms so final stop bursts ("cat", "cap") are kept. |

On the 45 sample words, refinement moved onsets earlier by a median of about 30 ms and by **up to
214 ms** compared with raw Silero (e.g. "said", "van", "feel"). The final aligned onset is then
**verified by re-detecting it in the output**.

### Loudness
**pyloudnorm** implements ITU-R BS.1770-4 integrated loudness with K-weighting and gating (the EBU R128
measure). Gain is followed by a **4× oversampled true-peak look-ahead limiter** (offline, zero latency,
gain curve guaranteed never to exceed the required reduction). The process repeats up to 3 times so
peaky files still reach target. A **maximum gain** cap (default +30 dB) stops very quiet files from
having their noise floor amplified, and capped files are flagged. FFmpeg `loudnorm` was considered;
pyloudnorm keeps everything in-process and testable.

### Other libraries
soundfile/libsndfile (WAV, FLAC, OGG, MP3 I/O), FFmpeg (M4A/AAC decoding; MP3, OGG and AAC encoding),
torchaudio Kaiser-sinc resampling (only when needed), SciPy (zero-phase filters), Plotly (waveforms),
and two browser recorders:

- **Raw (default)**, `components/raw_recorder.py`: a small Streamlit components-v2 recorder. It asks
  the browser to switch off its echo cancellation, noise suppression and automatic gain control,
  captures PCM samples with the Web Audio API (AudioWorklet, ScriptProcessor fallback) at the
  microphone's own sample rate, and builds an uncompressed 24-bit WAV in the browser. The app shows
  what the browser actually reported, because a browser or operating system may ignore the request.
  Limit: 5 minutes mono, 2.5 minutes stereo (`server.maxWidgetStateSize = 100` in
  `.streamlit/config.toml` allows the upload). Tested in Chrome with a fake microphone playing a
  sample file: the captured word matched the source at 0.00 dB gain with a -67 dB residual.
- **Browser-processed**: Streamlit's `st.audio_input` (MediaRecorder). The browser applies its own
  voice processing and Opus compression first. Set to 48 kHz; Streamlit's default is 16 kHz.

---

## 3. Architecture

```
app.py                     navigation, one-time model preload (shared by all sessions)
config.py                  settings dataclasses + presets (presets set real parameters)
processing/                pure audio code, no Streamlit imports
  audio_loader.py          decode at native rate/channels (libsndfile → FFmpeg fallback)
  dsp.py                   resampling, zero-phase HP/LP, clarity EQ, channel conversion
  noise_reduction.py       DeepFilterNet3 wrapper: lazy singleton, lock, chunked overlap-add
  silence_detector.py      Silero VAD + consonant-aware refinement, speech masks
  silence_aligner.py       exact leading/trailing silence placement
  loudness_normalizer.py   LUFS, true peak, limiter, optional compressor
  audio_cleaner.py         Cleaner pipeline
  batch_normalizer.py      Normalizer pipeline + verification
  audio_exporter.py        WAV/FLAC (lossless) and MP3/OGG/M4A encoding
components/                recorder, audio players, waveform plots
ui/                        cleaner_page, normalizer_page, about_page, shared helpers
utils/                     filename sanitising, ZIP, validation, metadata
tests/                     validate_pipeline.py (audio metrics), test_app_ui.py (AppTest)
```

**Cleaner pipeline:** high-pass (zero-phase) → DeepFilterNet3 → voice-preservation blend → between-word
suppression → clarity EQ → low-pass → optional silence trim → LUFS normalisation and true-peak limit →
output gain (clip-safe). Format, sample rate, channels and bit depth are applied at export.
**Resampling happens only when the source is not 48 kHz** (for the model) or when you ask for a
different output rate.

**Normalizer pipeline:** (optional Audio Cleaner pass) → onset/offset detection → silence alignment
(safety buffer of original audio, then digital silence) → LUFS or peak normalisation and limiter →
verification. The optional cleaning step ("Clean audio first", off by default, Light preset) uses the
same model and settings as the Audio Cleaner, minus its level, trimming and resampling options, which
the normalizer handles itself. Audio stays in 32-bit float between the steps and is limited once, at
the end. Cleaned audio is brought to the target loudness before speech detection, because Silero VAD
hears a soft first consonant late on very quiet, noise-free audio. Measured on 20 sample words, the
result matches running the Audio Cleaner and then the normalizer (median difference -122 dB); with
Balanced, 4 of 20 files differ by up to 10 ms at the speech start and up to 0.3 s in where the word end is
detected.

**Concurrency and privacy:** each browser session has its own in-memory file store
(`st.session_state`), so users never see each other's files. A single model instance is shared and
inference is serialised by a lock, so a second user waits rather than doubling RAM. Temp files exist
only during FFmpeg conversion (`aica_*` dirs, deleted immediately; leftovers older than one hour are
purged on start). Audio is never logged.

---

## 4. Validation results (from `tests/validate_pipeline.py` on the provided samples)

| Check | Result |
|---|---|
| Onset robustness (pink noise at 20 dB SNR plus random 50–1200 ms leading silence, 45 words) | Median error **+6 ms**, worst case 51 ms late. The default 40–50 ms safety buffer covers almost all cases. |
| Batch alignment (target 300 ms) | Measured final leading silence **300 ms on all 45 files** |
| Loudness consistency (target −19 LUFS) | Spread **0.13 LU**, true peak ≤ −1.5 dBTP on every file |
| **Independent check, all 240 sample files** (−16 LUFS, 300 ms) | Loudness measured with **FFmpeg `ebur128`** (not the app's meter): 239/240 within 0.7 LU of target. One very peaky word (`see.wav`) reached −17.2 LUFS and is **flagged in the results**. Speech position located by **cross-correlating output with the original** (no detector involved): **300.0 ms in all 240 files** |
| Export round-trip | WAV 16/24/32f, FLAC, MP3, OGG and M4A all decode back with the correct rate, channels and duration |
| Speed and RAM | Models about 260 MB RAM. 60 s stereo 48 kHz is cleaned in about 13 s on a desktop CPU. 10 min uses about 730 MB peak |
| Noise removal (hiss, fan/hum, keyboard at 5–10 dB SNR) | Background reduced by about 2–19 dB (Light), 8–34 dB (Balanced) and 14–43 dB (Strong). Speech-region SI-SDR on Light stays within about ±3 dB of the input and is often better. Stronger presets trade some speech fidelity for more noise removal. |

**Honest limitations**
- **No denoiser is perfect.** On clean input, Balanced and Strong lower 4–10 kHz energy at the start of
  /f/, /h/ and /v/ by roughly 6–20 dB. Part of that is the recording's own noise floor being removed,
  and part is real softening of those consonants. **For clean pronunciation recordings, use Light**,
  or Balanced with higher voice preservation.
- Metrics are not listening tests. Always listen to a few files from each batch.
- Very weak onsets under heavy noise can still be detected slightly late. Use **Detect speech
  boundaries**, raise sensitivity, or increase the safety buffer.
- Music, TV or other voices in the background are not "noise" to the model and are only partly removed.

---

## 5. Deployment

### Streamlit Community Cloud (recommended: free, sufficient for 1–3 users)
The app needs about 300–750 MB of RAM and no GPU, which fits the Community Cloud limits.

1. Push this repository to GitHub. `.gitignore` excludes `.venv/`, audio files and secrets.
2. On https://share.streamlit.io choose **Create app** and select the repo, the branch and `app.py`.
3. **Advanced settings → Python version: 3.11** (required, see above).
4. Deploy. `packages.txt` installs `ffmpeg` and `libsndfile1`, and `requirements.txt` installs CPU-only
   PyTorch. The first boot takes a few minutes, and the model is downloaded on the first visit.

Notes: apps on the free tier sleep after inactivity (the first visit then takes about 1 minute to wake),
and the CPU is shared, so processing is slower than on a desktop. Microphone recording works because
the app is served over HTTPS.

### Alternative: a small VPS (if Cloud is too slow or sleeps too often)
Any 2 vCPU / 2–4 GB RAM Linux VPS is enough. No GPU is needed.
```bash
sudo apt install -y python3.11 python3.11-venv ffmpeg libsndfile1
python3.11 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
streamlit run app.py --server.port 8501 --server.address 127.0.0.1
```
Put Caddy or nginx in front for HTTPS, which browsers require for microphone access.

---

## 6. Licences and commercial use

| Component | Licence | Commercial use / notes |
|---|---|---|
| DeepFilterNet (code **and** pretrained DeepFilterNet3 weights) | MIT **or** Apache-2.0 | ✅ Allowed. Keep the copyright and licence notice. Weights are distributed in the same GitHub repo under the same terms (check the upstream repo before redistributing weights yourself). |
| deepfilterlib (Rust core) | MIT / Apache-2.0 | ✅ |
| Silero VAD (code and model) | MIT | ✅ Keep the notice |
| PyTorch / torchaudio | BSD-3 / BSD-2 | ✅ |
| Streamlit | Apache-2.0 | ✅ |
| pyloudnorm | MIT | ✅ |
| NumPy, SciPy, pandas | BSD-3 | ✅ |
| soundfile | BSD-3; **libsndfile is LGPL-2.1** | ✅ Dynamic linking (as used) is fine |
| FFmpeg | LGPL-2.1+, or **GPL** depending on the build (Debian/Ubuntu packages and the gyan.dev Windows builds are GPL) | ✅ Running it as a separate program on your server is fine. Distributing FFmpeg binaries brings GPL/LGPL obligations. AAC/MP3 patents have expired in most countries. |
| Plotly, pyarrow | MIT / Apache-2.0 | ✅ |
| *Rejected:* Meta Denoiser pretrained weights | CC-BY-NC 4.0 | ❌ Non-commercial only |

Hosting this app publicly for commercial purposes is compatible with all the selected components.
This is not legal advice. Re-check licences when upgrading dependencies.

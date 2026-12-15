"""Raw browser recording: unprocessed microphone audio, uncompressed.

Streamlit's built-in `st.audio_input` records through the browser's MediaRecorder: the
browser applies its own echo cancellation, noise suppression and automatic gain control
(on by default in Chrome, Edge and Firefox), and the audio is Opus-compressed before it is
turned into WAV. That is fine for a quick voice note, but it is not the raw signal.

This component asks the browser to switch all three of those off, captures the
microphone's PCM samples directly (Web Audio AudioWorklet, with a ScriptProcessor fallback)
at the device's own sample rate, and builds a 24-bit WAV in the browser. Nothing is
compressed and nothing is resampled. The browser reports which processing it actually
switched off; the app shows that next to the recording, because a browser or operating
system may ignore the request.

Microphone access needs HTTPS or localhost.
"""
from __future__ import annotations

import base64
from datetime import datetime

import streamlit as st

MAX_SECONDS_MONO = 300      # 5 min mono 24-bit 48 kHz ~= 43 MB (58 MB in transit)
MAX_SECONDS_STEREO = 150

_HTML = """
<div class="rr">
  <div class="rr-row">
    <button class="rr-btn" type="button" aria-label="Start recording">
      <span class="rr-dot"></span><span class="rr-label">Start recording</span>
    </button>
    <span class="rr-time">0:00.0</span>
    <div class="rr-meter" title="Input level"><div class="rr-fill"></div></div>
    <span class="rr-clip" hidden>CLIP</span>
  </div>
  <div class="rr-status">Raw mode: no browser noise suppression, echo cancellation or automatic
  volume. Uncompressed, at your microphone's own sample rate.</div>
</div>
"""

_CSS = """
.rr { font-family: Inter, system-ui, sans-serif; border: 1px solid #E2E8F0; border-radius: .6rem;
      padding: .8rem .9rem; background: #fff; }
.rr-row { display: flex; align-items: center; gap: .8rem; flex-wrap: wrap; }
.rr-btn { display: inline-flex; align-items: center; gap: .5rem; border: 1px solid #4F46E5;
          background: #4F46E5; color: #fff; border-radius: .5rem; padding: .45rem .9rem;
          font: 500 .92rem Inter, system-ui, sans-serif; cursor: pointer; }
.rr-btn:disabled { opacity: .6; cursor: default; }
.rr-btn.rec { background: #fff; color: #B91C1C; border-color: #DC2626; }
.rr-dot { width: .7rem; height: .7rem; border-radius: 999px; background: #fff; }
.rr-btn.rec .rr-dot { background: #DC2626; border-radius: .15rem; }
.rr-time { font: 500 .95rem ui-monospace, SFMono-Regular, Menlo, monospace; color: #0F172A;
           min-width: 4.2rem; }
.rr-meter { flex: 1 1 8rem; min-width: 6rem; height: .5rem; background: #EEF2FF;
            border-radius: 999px; overflow: hidden; }
.rr-fill { height: 100%; width: 0%; background: #4F46E5; transition: width 60ms linear; }
.rr-fill.hot { background: #DC2626; }
.rr-clip { font: 600 .72rem Inter, sans-serif; color: #fff; background: #DC2626;
           border-radius: .3rem; padding: .1rem .35rem; }
.rr-status { margin-top: .55rem; color: #64748B; font-size: .82rem; line-height: 1.35; }
.rr-status.err { color: #B91C1C; }
"""

_JS = r"""
const WORKLET = `
class RRCapture extends AudioWorkletProcessor {
  process(inputs) {
    const inp = inputs[0];
    if (inp && inp.length) this.port.postMessage(inp.map((c) => c.slice(0)));
    return true;
  }
}
registerProcessor('rr-capture', RRCapture);
`;

function fmt(t) {
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, '0')}`;
}

function encodeWav24(chans, sr) {
  const n = chans[0].length, nch = chans.length;
  const buf = new ArrayBuffer(44 + n * nch * 3);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + n * nch * 3, true); str(8, 'WAVE');
  str(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, nch, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * nch * 3, true); v.setUint16(32, nch * 3, true);
  v.setUint16(34, 24, true); str(36, 'data'); v.setUint32(40, n * nch * 3, true);
  let o = 44;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < nch; c++) {
      let x = Math.max(-1, Math.min(1, chans[c][i]));
      let q = Math.round(x < 0 ? x * 8388608 : x * 8388607);
      v.setUint8(o, q & 255); v.setUint8(o + 1, (q >> 8) & 255); v.setUint8(o + 2, (q >> 16) & 255);
      o += 3;
    }
  }
  return new Blob([buf], { type: 'audio/wav' });
}

function blobToB64(blob) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(String(r.result).split(',', 2)[1] || '');
    r.onerror = () => rej(r.error);
    r.readAsDataURL(blob);
  });
}

export default function (component) {
  const { data, setTriggerValue, parentElement } = component;
  const root = parentElement.querySelector('.rr');
  if (!root) return;
  const cfg = Object.assign({ channels: 1, maxSeconds: 300 }, data || {});
  root.__cfg = cfg;
  root.__send = setTriggerValue;
  if (root.__init) return;          // already wired up: keep any recording in progress
  root.__init = true;

  const btn = root.querySelector('.rr-btn'), label = root.querySelector('.rr-label');
  const timeEl = root.querySelector('.rr-time'), fill = root.querySelector('.rr-fill');
  const clipEl = root.querySelector('.rr-clip'), status = root.querySelector('.rr-status');
  let S = null;   // active session

  const setStatus = (msg, err) => { status.textContent = msg; status.classList.toggle('err', !!err); };

  async function start() {
    const want = root.__cfg.channels === 2 ? 2 : 1;
    btn.disabled = true;
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: {
        echoCancellation: false, noiseSuppression: false, autoGainControl: false,
        channelCount: { ideal: want } } });
    } catch (e) {
      btn.disabled = false;
      setStatus(e && e.name === 'NotAllowedError'
        ? 'Microphone permission was denied. Allow the microphone in the browser address bar and try again.'
        : `Could not open the microphone (${e && e.name ? e.name : e}). Recording needs HTTPS or localhost.`, true);
      return;
    }
    const track = stream.getAudioTracks()[0];
    const ts = (track && track.getSettings) ? track.getSettings() : {};
    let ctx, src;
    try {
      ctx = ts.sampleRate ? new AudioContext({ sampleRate: ts.sampleRate }) : new AudioContext();
      src = ctx.createMediaStreamSource(stream);
    } catch (e) {
      try { if (ctx) ctx.close(); } catch (_) {}
      ctx = new AudioContext();
      src = ctx.createMediaStreamSource(stream);
    }
    if (ctx.state === 'suspended') await ctx.resume();
    const chunks = [], sess = { stream, ctx, src, chunks, n: 0, peak: 0, clipped: false,
                                 want, ts, label: track ? track.label : '', t0: performance.now(),
                                 lastPeak: 0, stopping: false };
    const onData = (chs) => {
      if (sess.stopping) return;
      chunks.push(chs);
      sess.n += chs[0].length;
      let p = 0;
      for (const c of chs) for (let i = 0; i < c.length; i++) { const a = Math.abs(c[i]); if (a > p) p = a; }
      if (p > sess.peak) sess.peak = p;
      if (p >= 0.999) sess.clipped = true;
      sess.lastPeak = Math.max(p, sess.lastPeak * 0.92);
    };
    const sink = ctx.createGain(); sink.gain.value = 0; sink.connect(ctx.destination);
    try {
      const url = URL.createObjectURL(new Blob([WORKLET], { type: 'application/javascript' }));
      await ctx.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);
      const node = new AudioWorkletNode(ctx, 'rr-capture', { numberOfInputs: 1, numberOfOutputs: 1,
        channelCount: want, channelCountMode: 'explicit', channelInterpretation: 'speakers' });
      node.port.onmessage = (ev) => onData(ev.data);
      src.connect(node); node.connect(sink); sess.node = node;
    } catch (e) {
      const sp = ctx.createScriptProcessor(4096, want, want);
      sp.channelCountMode = 'explicit'; sp.channelInterpretation = 'speakers';
      sp.onaudioprocess = (ev) => {
        const chs = [];
        for (let c = 0; c < want; c++) chs.push(ev.inputBuffer.getChannelData(c).slice(0));
        onData(chs);
      };
      src.connect(sp); sp.connect(sink); sess.node = sp;
    }
    S = sess;
    btn.disabled = false; btn.classList.add('rec'); label.textContent = 'Stop recording';
    btn.setAttribute('aria-label', 'Stop recording');
    clipEl.hidden = true;
    const off = [];
    if (ts.noiseSuppression) off.push('noise suppression');
    if (ts.echoCancellation) off.push('echo cancellation');
    if (ts.autoGainControl) off.push('automatic volume');
    setStatus(`Recording raw at ${ctx.sampleRate / 1000} kHz, ${want === 2 ? 'stereo' : 'mono'}`
      + (off.length ? `. Note: this browser kept ${off.join(', ')} on.` : ', browser processing off.'));
    const tick = () => {
      if (S !== sess) return;
      if (!root.isConnected) { stop(true); return; }
      const t = sess.n / ctx.sampleRate;
      timeEl.textContent = fmt(t);
      const db = 20 * Math.log10(sess.lastPeak + 1e-9);
      fill.style.width = `${Math.max(0, Math.min(100, (db + 60) / 60 * 100))}%`;
      fill.classList.toggle('hot', sess.lastPeak >= 0.89);
      if (sess.clipped) clipEl.hidden = false;
      if (t >= root.__cfg.maxSeconds) { stop(false); return; }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  async function stop(discard) {
    const sess = S;
    if (!sess) return;
    S = null;
    sess.stopping = true;
    try { sess.src.disconnect(); sess.node.disconnect(); } catch (_) {}
    sess.stream.getTracks().forEach((t) => t.stop());
    const sr = sess.ctx.sampleRate;
    try { await sess.ctx.close(); } catch (_) {}
    btn.classList.remove('rec'); label.textContent = 'Record again';
    btn.setAttribute('aria-label', 'Start recording');
    fill.style.width = '0%';
    if (discard || !sess.n) {
      if (!discard) setStatus('Nothing was recorded. Check that the right microphone is selected.', true);
      return;
    }
    btn.disabled = true;
    setStatus('Preparing the recording…');
    const nch = sess.chunks[0].length, chans = [];
    for (let c = 0; c < nch; c++) {
      const out = new Float32Array(sess.n);
      let o = 0;
      for (const ch of sess.chunks) { out.set(ch[c], o); o += ch[c].length; }
      chans.push(out);
    }
    try {
      const b64 = await blobToB64(encodeWav24(chans, sr));
      root.__send('recording', {
        b64, sr, channels: nch, seconds: sess.n / sr, peak: sess.peak, clipped: sess.clipped,
        device: sess.label || '',
        browser: { noiseSuppression: !!sess.ts.noiseSuppression,
                   echoCancellation: !!sess.ts.echoCancellation,
                   autoGainControl: !!sess.ts.autoGainControl,
                   sampleRate: sess.ts.sampleRate || null },
      });
      setStatus(`Recorded ${fmt(sess.n / sr)} at ${sr / 1000} kHz. Click "Record again" to replace it.`);
    } catch (e) {
      setStatus(`Could not prepare the recording: ${e}`, true);
    }
    btn.disabled = false;
  }

  btn.addEventListener('click', () => { if (S) stop(false); else start(); });
}
"""

_component = st.components.v2.component("aica_raw_recorder", html=_HTML, css=_CSS, js=_JS)


def record_raw(key: str, channels: int = 1):
    """Returns (wav_bytes, filename, info) for the latest raw recording, else None.

    The recording arrives once (a trigger value) and is then kept in session state, so it
    is not re-sent from the browser on every rerun."""
    max_s = MAX_SECONDS_STEREO if channels == 2 else MAX_SECONDS_MONO
    res = _component(key=key, data={"channels": channels, "maxSeconds": max_s},
                     on_recording_change=lambda: None)
    rec = getattr(res, "recording", None)
    store_key = f"{key}__last"
    if isinstance(rec, dict) and rec.get("b64"):
        data = base64.b64decode(rec["b64"])
        info = {k: v for k, v in rec.items() if k != "b64"}
        name = f"recording_raw_{datetime.now():%Y%m%d_%H%M%S}.wav"
        st.session_state[store_key] = (data, name, info)
    return st.session_state.get(store_key)


def clear_raw(key: str) -> None:
    st.session_state.pop(f"{key}__last", None)

"""Privacy & how-it-works page."""
from __future__ import annotations

import streamlit as st

from ui.common import hero
from ui.help_text import GLOSSARY


def render() -> None:
    hero("About", "Privacy & how it works",
         "What happens to your recordings, and the technology behind the tools.")
    st.markdown("""
### Your recordings
- Audio is processed **on this server only**. It is never sent to third-party APIs or cloud AI services.
- Files live in **your browser session's memory** and are not visible to other visitors.
  Temporary files needed for format conversion are deleted immediately after use.
- Nothing is stored permanently. Closing the tab or clicking **Clear all** discards your files.
  Sessions that are inactive are removed by the server.
- Audio content is never written to logs.
- Browser recording uses your microphone only while you press record.

### Technology
| Task | Technology |
|---|---|
| Noise removal | **DeepFilterNet3**: a 48 kHz full-band neural speech enhancer, run locally on CPU |
| Speech detection | **Silero VAD** plus an acoustic refinement stage tuned for weak consonants (/s/ /ʃ/ /f/ /θ/ /h/ /v/) |
| Loudness | **ITU-R BS.1770-4 / EBU R128** integrated loudness (pyloudnorm), 4× oversampled true-peak limiter |
| Decoding / encoding | libsndfile (WAV, FLAC, OGG, MP3) and FFmpeg (M4A/AAC, MP3, OGG) |

### Known limitations
- No noise remover is perfect. Very loud noise, music or other voices in the background cannot be fully
  removed without affecting the voice. The **Light** preset and the **Voice preservation** control trade
  noise removal for naturalness.
- Speech-onset detection is very accurate on typical recordings, but extremely quiet onsets buried in
  heavy noise may be detected slightly late. The **safety buffer** keeps extra original audio before
  every detected onset for this reason. Use **Detect speech boundaries** to check files before processing.
- Very long files (over 30 minutes) are not accepted, to keep the shared server responsive.
""")
    st.markdown("### Glossary")
    st.markdown(GLOSSARY)

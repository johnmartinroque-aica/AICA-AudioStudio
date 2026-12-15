"""Plain-language explanations shown in the "?" tooltips (Markdown supported).

Written for people who are not audio engineers: what the setting does, when to change
it, and a safe default. Keep every entry short enough to read in a tooltip.
"""

HELP = {
    # ------------------------------------------------------------------ general
    "upload": "Drag files here or click **Browse files**. Supported: WAV, MP3, FLAC, M4A, AAC "
              "and OGG, up to 200 MB each. Files stay private to your browser session.",
    "record": "Click the microphone to start and the stop button to finish. A timer shows the "
              "length. Click ✕ to discard and record again. Your browser will ask for permission "
              "to use the microphone the first time.",
    "record_mode": "**Raw (recommended)** records exactly what the microphone picks up: the "
                   "browser's own noise suppression, echo cancellation and automatic volume are "
                   "switched off, and nothing is compressed. The AI cleaner works best on this, "
                   "and you can compare before and after honestly.\n\n"
                   "**Browser-processed** uses the browser's standard recorder, which cleans and "
                   "compresses the audio itself. Use it if raw recording does not work in your "
                   "browser.",
    "record_channels": "**Mono** is right for one voice and one microphone. Choose **Stereo** "
                       "only if your microphone really records two different channels.",
    "clear_recording": "Discard this recording. Files already sent to the cleaner stay in the "
                       "list.",
    "download_recording": "Save the raw recording exactly as captured, before any cleaning.",
    "send_to_cleaner": "Add this recording to the file list below so it can be cleaned.",
    "clear_all": "Remove every file and result from this page. Nothing is kept on the server.",
    "remove_file": "Remove this file from the list.",
    "mode": "**Simple** shows only the essential controls.\n\n"
            "**Advanced** shows every processing option. Your settings are kept when you switch.",

    # ------------------------------------------------------------------ cleaner
    "cleaner_preset": "Ready-made settings.\n\n"
                      "- **Light**: gentle cleaning, most natural voice. Best for recordings that "
                      "are already fairly quiet, and for pronunciation material.\n"
                      "- **Balanced**: good noise removal with a natural voice. A safe default.\n"
                      "- **Strong**: removes as much noise as possible. The voice may sound "
                      "slightly thinner.\n\nChoosing a preset updates the sliders below.",
    "noise_reduction": "How much background noise (fans, air conditioning, hiss, hum, traffic) "
                       "the AI may remove.\n\n**0** = no noise removal · **100** = remove as much "
                       "as possible.\n\nIf the voice starts to sound robotic or muffled, lower this.",
    "voice_preservation": "Mixes a little of the original recording back in, **only while "
                          "someone is speaking**.\n\nHigher = more natural voice and clearer soft "
                          "sounds like *f*, *h*, *th*, with a little more background noise under "
                          "the voice. Lower = cleaner but more processed.",
    "enhancement": "Gently makes speech a little clearer: slightly brighter (more presence) and "
                   "less boomy. Subtle on purpose, so the voice still sounds like the speaker.",
    "post_filter": "An extra noise-removal pass built into the AI model. Useful for very noisy "
                   "recordings. May make the voice slightly thinner, so leave it off for "
                   "clean recordings.",
    "background_suppression": "Turns the volume down **only in the gaps between words**, where "
                              "there is just background noise. Speech itself is not affected.\n\n"
                              "**dB** (decibels) measures loudness: 6 dB ≈ half as loud, "
                              "20 dB ≈ a tenth as loud.",
    "clarity": "How strong the clarity enhancement is. 0 = none, 100 = maximum (still subtle: "
               "about +3 dB presence boost).",
    "highpass": "Removes very deep sounds **below** the chosen frequency, such as rumble, desk "
                "bumps, traffic drone and electrical hum.\n\n**Hz** (hertz) = pitch; lower "
                "numbers are deeper sounds. 60–80 Hz is safe for all voices.",
    "lowpass": "Removes very high sounds **above** the chosen frequency, such as harsh hiss.\n\n"
               "Leave **Off** for pronunciation material: *s*, *sh*, *f* and *th* need the high "
               "frequencies to stay crisp.",
    "input_sample_rate": "Converts the recording to another quality setting **before** "
                         "processing.\n\n**Sample rate** = how many times per second the sound is "
                         "measured (kHz = thousands). Keep original unless you have a specific "
                         "reason; the AI works internally at 48 kHz anyway.",
    "loudness_normalize": "Adjusts the overall volume so the result has a standard **perceived** "
                          "loudness, measured the same way broadcasters do (EBU R128).",
    "target_lufs": "How loud the result should sound.\n\n**LUFS** measures loudness the way "
                   "people hear it. Values are negative: **closer to 0 = louder**.\n\n"
                   "- −16 LUFS: typical for speech, podcasts and e-learning\n"
                   "- −19 LUFS: common for mono speech\n- −23 LUFS: broadcast TV",
    "true_peak": "The loudest any instant of the audio may reach, so it never distorts "
                 "(\"clips\") on any device.\n\n**dBTP** = decibels true peak. 0 is the absolute "
                 "maximum; −1.0 leaves a small safety margin and is recommended.",
    "output_gain": "Makes the final result louder (+) or quieter (−) after everything else. "
                   "Distortion is always prevented automatically.",
    "trim_leading": "Cuts the silence before the speaker starts, keeping a short natural "
                    "pause (set below).",
    "trim_trailing": "Cuts the silence after the speaker finishes, keeping a short natural "
                     "pause (set below).",
    "trim_keep": "How much quiet time to keep before and after the speech when trimming. "
                 "**ms** = milliseconds (1000 ms = 1 second).",
    "output_filename": "The name of the downloaded file (the extension is added for you). "
                       "Characters that are not allowed in filenames are replaced automatically.",
    "reprocess": "Runs the cleaning again with the current settings. There is no need to "
                 "upload the files again.",
    "retry": "Try processing this file again.",
    "zip": "Download every processed file in one ZIP archive.",
    "processing_steps": "Exactly what was done to this file, in order.",

    # ------------------------------------------------------------------ export
    "format": "The file type to save.\n\n"
              "- **WAV**: uncompressed, highest quality, large files. Best for datasets and "
              "editing.\n- **FLAC**: same quality as WAV, about half the size (lossless).\n"
              "- **MP3 / OGG / M4A**: much smaller files that drop a little detail (lossy). "
              "Fine for sharing and listening.",
    "bitrate": "Quality of compressed formats (MP3/OGG/M4A). Higher = better quality and bigger "
               "files.\n\n**kbps** = kilobits per second. 128 kbps is fine for speech; "
               "192 kbps or more sounds identical to the original for most listeners.",
    "bit_depth": "How precisely each sound sample is stored (WAV/FLAC).\n\n"
                 "- **16-bit**: CD quality, smaller files\n- **24-bit**: studio quality, "
                 "recommended after processing\n- **32-bit float**: for further professional "
                 "editing",
    "sample_rate": "How many times per second the sound is measured (kHz = thousands).\n\n"
                   "**Keep original** avoids any conversion. 44.1 or 48 kHz = full quality; "
                   "16 kHz is common for speech-recognition datasets but sounds duller.",
    "channels": "**Mono** = one channel (the same sound in both ears). Ideal for a single voice "
                "and half the file size.\n\n**Stereo** = separate left and right channels.\n\n"
                "**Keep original** leaves it as recorded.",
    "suffix": "Text added to the end of each original filename. Example: `_cleaned` turns "
              "*hello.wav* into *hello_cleaned.wav*. Leave empty to keep the original name.",
    "prefix": "Text added to the start of each filename. Example: `en_` turns *hello.wav* "
              "into *en_hello.wav*.",

    # ------------------------------------------------------------------ normalizer
    "normalizer_preset": "Ready-made settings.\n\n"
                         "- **English Speech**: −16 LUFS, 300 ms before speech, 500 ms after.\n"
                         "- **Pronunciation Dataset**: −19 LUFS, 300 ms before, 400 ms after, "
                         "extra-careful detection of soft first sounds, mono 48 kHz 24-bit WAV.\n"
                         "- **Custom**: your own settings.",
    "detect": "Finds where speech starts and ends in every file, **without changing anything**. "
              "Use it to check the detection before processing. Results appear in the table "
              "and in the preview below.",
    "remove_selected": "Tick rows in the table, then click here to remove those files.",
    "file_table": "Tick a row to preview that file (with its detected speech boundaries) or to "
                  "remove it.",
    "target_loudness_choice": "How loud every file should sound. All files are matched to this "
                              "level so none is noticeably louder or quieter than the others.\n\n"
                              "**LUFS** measures loudness the way people hear it; closer to 0 "
                              "= louder.",
    "custom_lufs": "Your own loudness target in LUFS. Speech is usually between −14 and −23.",
    "lead_silence": "How much silence every file should have **before the speech starts**. "
                    "Every file gets exactly this amount, so they all start speaking at the "
                    "same moment.\n\n1000 ms = 1 second.",
    "custom_lead": "Your own amount of silence before the speech, in milliseconds "
                   "(1000 ms = 1 second).",
    "trail_mode": "What happens after the speech ends:\n\n"
                  "- **Set to target**: every file gets the same amount of silence at the end\n"
                  "- **Keep original**: the end of each file is not changed\n"
                  "- **Remove**: cut right after the speech (a tiny safety margin is kept)",
    "trail_ms": "Silence after the speech ends, in milliseconds (1000 ms = 1 second).",
    "norm_mode": "How volume is matched.\n\n"
                 "- **Loudness (LUFS)**: matches how loud files **sound**. Recommended.\n"
                 "- **Peak**: matches only the single loudest instant. Files can still sound "
                 "different in loudness.\n- **Off**: volume unchanged; only silence is aligned.",
    "peak_target": "The level the loudest instant of each file is set to in Peak mode. "
                   "−1 dBTP is a safe choice.",
    "max_gain": "The most a quiet file may be turned up. Turning a very quiet recording up a "
                "lot also makes its background noise loud, so files that need more than this "
                "are capped and flagged.\n\n+6 dB ≈ twice as loud.",
    "compression": "Evens out loud and soft parts **within** a file (like a sound engineer "
                   "riding the volume). Off keeps the natural dynamics. Only use it if some "
                   "words are much louder than others in the same recording.",
    "comp_ratio": "How strongly loud parts are turned down. 2 means \"for every 2 dB above the "
                  "threshold, only 1 dB comes through\". Higher = stronger evening-out.",
    "comp_threshold": "Parts louder than this (relative to the file's average loudness) are "
                      "turned down. Lower values affect more of the audio.",
    "sensitivity": "How easily sound counts as speech.\n\n**Higher** finds soft first sounds "
                   "(*s*, *sh*, *f*, *th*, *h*, *v*) earlier, but may mistake noise for speech. "
                   "**Lower** ignores more background noise but may start too late.\n\nUse "
                   "**Detect speech boundaries** to check.",
    "safety_ms": "A little of the original recording kept just **before** the detected start, so "
                 "a soft first sound is never cut off. It counts as part of the silence before "
                 "speech. 30–60 ms is a good range.",
    "min_speech": "Sounds shorter than this are **not** treated as speech, for example a mouse "
                  "click or a lip smack.",
    "min_silence": "Pauses shorter than this stay **inside** the speech. This keeps words like "
                   "*cat* or *cap* in one piece (there is a tiny silent gap before the final "
                   "*t* or *p*).",
    "align_leading": "Turn off to change only the volume and leave the silence at the start "
                     "of each file as it is.",
    "max_lead": "If speech appears to start later than this, the file is flagged for review. "
                "It usually means a noise was mistaken for speech, or the file has a very long "
                "pause.",
    "clean_first": "Runs the **Audio Cleaner** on every file before the volume and silence "
                   "are adjusted, using the same AI model and settings as the Audio Cleaner "
                   "tab. Quiet recordings then do not get louder background noise when turned "
                   "up, and the start of speech is found more reliably.\n\n"
                   "Off by default. **Light** is recommended for fairly clean pronunciation "
                   "recordings; Balanced and Strong can soften soft sounds like /f/, /h/, /v/. "
                   "Processing takes a little longer.",
    "save_preset": "Download your current settings as a small file so you can reuse them "
                   "later or share them with others.",
    "load_preset": "Load a settings file you saved earlier.",
    "process_all": "Normalize every file in the list with the current settings.",
    "prepare_zip": "Package every processed file into one ZIP archive for download.",
    "compare": "Pick a file to listen to before and after processing and see both waveforms.",
    "retry_failed": "Try processing the failed files again.",
}

# Tooltips for table column headers
COLUMN_HELP = {
    "Filename": "Name of the uploaded file.",
    "Duration": "Length of the recording.",
    "Sample rate": "How many times per second the sound was measured (kHz = thousands). "
                   "Higher = more detail.",
    "Channels": "Mono = one channel; Stereo = separate left and right.",
    "Current loudness": "How loud the file sounds now, in LUFS (closer to 0 = louder).",
    "Detected onset": "When the speech starts in the original file (ms = milliseconds).",
    "Speech end": "When the speech ends in the original file.",
    "Cleaning": "Which Audio Cleaner preset was applied before normalizing (Off = not "
                "cleaned; Custom = your own cleaning settings).",
    "Status": "Ready → Analyzed (speech detected) → Processed.",
    "Original LUFS": "Perceived loudness before processing (closer to 0 = louder).",
    "Final LUFS": "Perceived loudness after processing. Should be close to your target.",
    "Detected onset (ms)": "When the speech starts in the original file.",
    "Original lead (ms)": "Silence before the speech in the original file.",
    "Final leading silence (ms)": "Silence before the speech in the processed file, measured "
                                  "on the output. Should equal your target.",
    "True peak (dBTP)": "Loudest instant of the processed file. Must stay below your true "
                        "peak limit, so it never distorts.",
}

# Tooltips for the stat cards (rendered as hover titles)
STAT_HELP = {
    "Duration": "Length before → after processing.",
    "Sample rate": "Original → output sample rate.",
    "Loudness": "Perceived loudness before → after, in LUFS (closer to 0 = louder).",
    "File size": "Original upload → file you download (depends on format and settings).",
    "Processing": "Time the server took to process this file.",
    "Processed": "Files processed successfully / total.",
    "Failed": "Files that could not be processed (see the Status column).",
    "Processing time": "Total time for the last batch.",
    "Loudness spread": "Difference between the loudest and quietest processed file. Smaller "
                       "= more consistent; under 1 LU sounds identical to most listeners.",
    "Leading silence": "Range of measured silence before speech across processed files. "
                       "Should equal your target.",
}

GLOSSARY = """
| Term | Meaning |
|---|---|
| **dB** (decibel) | Unit for loudness differences. +6 dB ≈ twice as loud; +20 dB ≈ ten times as loud. |
| **LUFS** | Loudness measured the way people hear it (EBU R128 / ITU-R BS.1770). Negative numbers; closer to 0 = louder. Speech is usually −16 to −19 LUFS. |
| **LU** | A difference in LUFS. 1 LU = 1 dB of perceived loudness. |
| **dBTP** (true peak) | The loudest instant of a file, including the in-between points a player reconstructs. Staying below −1 dBTP prevents distortion. |
| **Clipping** | Distortion that happens when audio is louder than the maximum a file can hold. |
| **Hz / kHz** | Hertz: pitch, or how many times per second something happens. 1 kHz = 1000 Hz. |
| **Sample rate** | How many times per second the sound is measured. 48 kHz = 48,000 times per second. |
| **Bit depth** | How precisely each measurement is stored. 24-bit is studio quality. |
| **Bitrate (kbps)** | Data per second in compressed formats (MP3/OGG/M4A). Higher = better quality. |
| **Lossless / lossy** | Lossless formats (WAV, FLAC) keep everything; lossy ones (MP3, OGG, M4A) drop some detail to make files smaller. |
| **Mono / stereo** | One channel versus separate left and right channels. |
| **ms** | Milliseconds. 1000 ms = 1 second. |
| **Onset** | The moment speech begins in a recording. |
| **Leading / trailing silence** | Silence before the speech starts / after it ends. |
| **Noise floor** | The constant background sound in a recording when nobody speaks. |
| **VAD** | Voice Activity Detection: finding which parts of a recording contain speech. |
| **High-pass / low-pass filter** | Removes sounds below / above a chosen pitch. |
| **Normalization** | Adjusting volume to a standard level. |
| **Compression (dynamics)** | Making loud and quiet parts closer in volume. Not the same as file compression. |
| **Fricatives** | Soft, hissy consonants such as *s*, *sh*, *f*, *th*, *h*, *v*. They are quiet at the start, so they are easy to cut off by mistake. |
"""

# Audio for Python, without ffmpeg.

sound_rs plays, streams, decodes, records, writes and edits the audio formats people actually have — MP3, FLAC, WAV, OGG/Vorbis, M4A/AAC/ALAC, Opus in Ogg/WebM, AIFF and CAF — from a single wheel. The decoders are compiled in: no ffmpeg binary, no PortAudio install, no libsndfile. Linux wheels bundle the ALSA runtime, and array APIs need NumPy.

MP3FLACWAVOGGM4A/AACOpusAIFFCAF

Figures above are local 2026-11-12 measurements on one Apple M5 Pro, not device guarantees. The [benchmark page](benchmarks.html) has the method, the full tables and the rows where sound_rs loses.

```bash
pip install sound_rs
```

```
import sound_rs

with sound_rs.Player() as player:
    player.play_file("music.flac")   # streams from disk, returns immediately
    player.seek(42.0)
    print(player.position, player.duration)
    player.wait()
```

## Why not just soundfile + sounddevice or pydub?

|  | sound_rs | soundfile + sounddevice | pydub |
|---|---|---|---|
| External runtime | none — decoders in the wheel | libsndfile + PortAudio | ffmpeg on PATH |
| Formats | WAV, MP3, FLAC, OGG, M4A/AAC/ALAC, Opus, AIFF, CAF | WAV, FLAC, MP3, OGG; no AAC | whatever ffmpeg reads |
| Streaming playback, seek, pause | built in | custom OutputStream + queue | no seek; extra playback backend |
| Recording | yes | yes | no |
| Python 3.13 / 3.14 | wheels | wheels | 0.25.1 (2021) needs audioop-lts |
| Editing / mixing | trim, join, gain, fade, normalize, peak/RMS | no | cut, mix, effects via ffmpeg |

If you need multitrack mixing, effects or MP3/FLAC export, pydub with ffmpeg is still the right tool. For playback, datasets, recording, WAV writing and frame-first editing with level analysis, sound_rs replaces a stack of libraries with one wheel. [Migration recipes](migration.html) show the exact code swaps.

## What it does

- **Playback** of files and NumPy arrays, blocking or through a persistent player with pause, seek, volume, queue and position.

- **Streaming decode**: file playback fills a bounded ring incrementally instead of retaining the whole decoded track.

- **Decoding to arrays** for analysis, one file at a time or in parallel, with optional resampling and mono conversion.

- **Recording** from an input device to float32 arrays or straight to WAV; `record_to(..., streaming=True)` streams a take to disk with bounded memory.

- **Writing** WAV in PCM16, PCM24 or float32; save a recorded take in one call or append chunks with `WavWriter`.

- **Editing and levels** on float32 arrays: `trim`, `join`, `gain` (dB), `fade`, `normalize`, `peak` and `rms` — frame counts, new arrays, finite-input validation.

- **Metadata** from the container header when complete, with decoding as a fallback.

- **CLI and agents**: `soundrs info --json`, `soundrs convert`, `soundrs edit` (trim/gain/fade/normalize) and an MCP stdio server with `audio_info`, `convert` and `edit_audio`.

- **Typed**: ships `sound_rs.pyi` and `py.typed`, so editors autocomplete every call.

## What it does not do

No multitrack mixing graph, effects chain, plugin system or compressed-format encoding. Editing covers trim, join, gain, fade, normalize and peak/RMS levels on float32 arrays; if you need a DAW-style graph, convolution or MP3 export, this is the wrong tool. If you need to play, stream, load, record, edit and save WAV reliably, it is the right one. The [benchmark page](benchmarks.html) also says where it is slower than the alternatives.

## Where to go next

- [Installation](install.html) — platforms, wheels, Linux audio libraries.

- [Quickstart](quickstart.html) — the things most code does.

- [Command line](cli.html) — `soundrs --help` without writing Python.

- [The player](player.html) — controls, seeking, lifecycle.

- [Recording](recording.html), [writing WAV files](writing.html) and [editing and levels](editing.html).

- [Migrating from sounddevice, soundfile, pydub or playsound](migration.html).

- [API reference](api.html) — every function and method.

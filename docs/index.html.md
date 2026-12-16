# Audio for Python, without ffmpeg.

sound_rs plays, streams, decodes, records and writes the audio formats people actually have — MP3, FLAC, WAV, OGG/Vorbis, M4A/AAC/ALAC, Opus in Ogg/WebM, AIFF and CAF — from a single wheel. The decoders are compiled in: no ffmpeg binary, no PortAudio install, no libsndfile. Linux wheels bundle the ALSA runtime, and array APIs need NumPy.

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
| Editing / mixing | no | no | yes, via ffmpeg |

If you need cutting, mixing and MP3 export, pydub with ffmpeg is still the right tool. For playback, datasets, recording and WAV output, sound_rs replaces a stack of libraries with one wheel. [Migration recipes](migration.html) show the exact code swaps.

## What it does

- **Playback** of files and NumPy arrays, blocking or through a persistent player with pause, seek, volume, queue and position.

- **Streaming decode**: file playback fills a bounded ring incrementally instead of retaining the whole decoded track.

- **Decoding to arrays** for analysis, one file at a time or in parallel, with optional resampling and mono conversion.

- **Recording** from an input device to float32 arrays or straight to WAV.

- **Writing** WAV in PCM16, PCM24 or float32; save a recorded take in one call.

- **Metadata** from the container header when complete, with decoding as a fallback.

- **CLI and agents**: `soundrs info --json`, `soundrs convert` and an MCP stdio server.

- **Typed**: ships `sound_rs.pyi` and `py.typed`, so editors autocomplete every call.

## What it does not do

No effects, editing, mixing graph or plugin system. If you need a DAW-style graph or cut-and-export workflows, this is the wrong tool; if you need to play, stream, load or record audio reliably, it is the right one. The [benchmark page](benchmarks.html) also says where it is slower than the alternatives.

## Where to go next

- [Installation](install.html) — platforms, wheels, Linux audio libraries.

- [Quickstart](quickstart.html) — the five things most code does.

- [Command line](cli.html) — `soundrs --help` without writing Python.

- [The player](player.html) — controls, seeking, lifecycle.

- [Recording](recording.html) and [writing WAV files](writing.html).

- [Migrating from sounddevice, soundfile, pydub or playsound](migration.html).

- [API reference](api.html) — every function and method.

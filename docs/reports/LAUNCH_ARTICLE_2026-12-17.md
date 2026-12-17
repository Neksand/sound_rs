# Audio for Python without ffmpeg — and what it took to make it fast, small and editable

*Draft technical article for dev.to / personal blog / newsletter syndication, 2026-12-17.
Published version should link https://github.com/Neksand/sound_rs and
https://neksand.github.io/sound_rs/.*

Python audio usually means stitching three things together: `soundfile` (libsndfile) to
decode, `sounddevice` (PortAudio) to play, and maybe `pydub` plus ffmpeg for everything else.
That stack works until it doesn't: libsndfile cannot read AAC/M4A, PortAudio needs a system
library, pydub's last release was 0.25.1 in March 2021 and imports the removed `audioop`
module on Python 3.13 unless you add `audioop-lts`, and none of those libraries gives you a
seekable player out of the box.

I built **sound_rs** to collapse that stack into one wheel: play, stream, decode to NumPy,
edit, record and write audio without ffmpeg, PortAudio or libsndfile. It is written in Rust
(PyO3 + maturin), ships stable-ABI wheels for Linux, Windows and macOS on Python 3.10+, and
is MIT licensed.

## What is inside

- **Decoders compiled in:** WAV (including 24-bit PCM), MP3, FLAC, OGG/Vorbis, AAC and ALAC
  in M4A/MP4, Opus in Ogg and WebM, AIFF and CAF via Symphonia 0.6 + `symphonia-opus`.
  Linux wheels bundle the ALSA runtime; source builds need ALSA headers.
- **Playback:** one-shot `play_audio`, or a persistent `Player` with `play_file`, pause,
  resume, seek, volume, queueing, live sample feed, position/duration, underrun and latency
  reporting. File playback decodes incrementally into a bounded one-second ring, so a long
  track is not held in RAM.
- **NumPy decode:** `load(path, sample_rate=, mono=, offset=, duration=)` returns float32
  `(frames, channels)`; `load_many` decodes in parallel; `Decoder` yields fixed-size blocks
  with retained resampler state.
- **Editing and levels (frame-first):** `trim`, `join`, `gain` (amplitude dB), `fade`
  (linear, exact 0/1 endpoints), `normalize`, `peak`, `rms`. Inputs are never mutated,
  1D/2D layout is preserved, non-finite samples raise `SoundRsError(code="usage")`.
- **Recording and WAV output:** `Recorder.record_to(path, seconds, streaming=True)` writes
  chunks to a temp WAV during capture, finalizes the header and renames only on success, so
  memory stays bounded and failures leave an existing destination untouched. `WavWriter`
  exposes the same incremental writer directly; `write`/`write_bytes` handle one-shot WAV.
- **CLI and agents:** `soundrs info --json`, `soundrs convert`, `soundrs edit` (trim/gain/
  fade/normalize in seconds/dB, JSON summary) and an MCP stdio server with `audio_info`,
  `convert` and `edit_audio` — all without opening an audio device.

```python
import sound_rs

sound_rs.play_audio("music.mp3")

with sound_rs.Player() as player:
    player.play_file("long.flac")        # returns immediately, streams from disk
    player.seek(42.0)
    player.wait()

audio, rate = sound_rs.load("voice.m4a", sample_rate=16000, mono=True)
clip = sound_rs.trim(audio, int(5 * rate), int(20 * rate))
clip = sound_rs.fade(clip, int(0.2 * rate), int(0.5 * rate))
clip = sound_rs.normalize(clip, 0.9)
sound_rs.write("clip.wav", clip, rate, subtype="pcm24")
```

## Benchmarks (and the rows where it loses)

The repository has a reproducible harness (`bench/run.py --compare`) that runs each
measurement in its own process: timing and memory cannot share one. Latest local run:
2026-11-12, Apple M5 Pro, Python 3.14, median over repeated runs; competitors soundfile
0.14/libsndfile 1.2.2, sounddevice 0.5.6/PortAudio, miniaudio 1.73, librosa 0.11, pydub
0.25.1 with ffmpeg. This is one machine and one date, not a guarantee.

| Scenario | sound_rs | closest competitor |
|---|---:|---:|
| Cold import | **1.0 ms** | 28.3 ms (soundfile) |
| Metadata, 10-min MP3 | **1.1 ms** | ~32 ms (soundfile) |
| First sound, 10-min FLAC | **10.2 ms / 39 MB RSS** | 475 ms / 252 MB (soundfile+sounddevice) |
| Playback overhead, 3 s tone | **+26 ms** | +216 ms (sounddevice) |
| Decode 10-min FLAC | **260 ms** | 278 ms (pydub); 458 ms (soundfile) |
| Decode 10-min AAC/M4A | **353 ms** | 577 ms (pydub); soundfile cannot read it |
| Decode 10-min WAV | 120 ms | **113 ms (miniaudio)** |
| Decode 10-min MP3 | 311 ms | **266 ms (soundfile)**; miniaudio 296 ms |

MP3 decode is ~17% slower than libsndfile after replacing minimp3 with one Symphonia path
for correctness/gapless trimming; WAV is essentially a memcpy race; AAC is slower than
FLAC/MP3 but faster than pydub with ffmpeg and unsupported in libsndfile. Full tables and
methodology are in the repo; the docs keep the losing rows visible.

## Notes from building it

- **Streaming playback:** a decoder thread fills an `rtrb` ring sized for one second while
  the audio callback drains it. The callback never allocates, locks or touches Python;
  seeking discards stale queued audio; a stall watchdog turns no-progress into a stable
  `stalled` error instead of hanging.
- **Resampling:** rubato's FFT resampler with exact integer frame accounting and a flushed
  filter tail — resampled output length is `ceil(input_frames * dst / src)`, not padded.
- **Editing:** frame-based operations run in the owned Rust copy of the NumPy array under
  `py.detach`, validate finite samples and return new arrays. Contiguous NumPy inputs use a
  single memcpy; unary edits work in place with no second allocation.
- **Incremental WAV:** `WavStream<W: Write + Seek>` writes a placeholder header, encodes in
  small blocks, then seeks back to patch RIFF/data sizes and alignment padding on finalize.
  `record_to(streaming=True)` runs that writer on a temp file from the capture collector;
  failures remove the temp instead of leaving a half-written destination.
- **Errors and tests:** library failures are `SoundRsError` with stable codes (`io`,
  `format`, `device`, `stalled`, `unsupported`, `usage`), all malformed-input paths return
  errors instead of panicking, and the crate has 122 Rust tests plus 83 Python tests covering
  decode fixtures, fuzz/property cases, ring/collector races, editing, CLI/MCP and docs/API
  drift. `cargo audit` is clean.

## Honest limits

- No multitrack mixing, effects chain, FFT/STFT or compressed (MP3/FLAC) export; WAV output only.
- Headless CI does not prove real speaker/microphone behavior on every OS; device tests are
  reported as local observations, not universal guarantees.
- Classic RIFF WAV size limits apply; streaming writing avoids the in-memory 230 M sample
  cap but not the 4 GiB container limit.
- Benchmarks are one machine/date; treat them as reproducible local evidence.

## Try it

```bash
pip install sound_rs
python examples/demo.py                 # no audio device needed
soundrs edit in.mp3 out.wav --start 5 --end 20 --fade-in 0.3 --fade-out 1 --gain -3 --normalize 0.9 --json
```

- Code: https://github.com/Neksand/sound_rs
- Docs: https://neksand.github.io/sound_rs/
- Benchmarks: https://github.com/Neksand/sound_rs/blob/master/bench/REPORT-2026-11-12.md
- Changelog: https://neksand.github.io/sound_rs/changelog.html

If sound_rs saves you from installing ffmpeg or wiring three libraries together, a star on
GitHub helps other people find it. If you need a feature it deliberately does not have, open
an issue and describe the job — the roadmap is driven by real use cases.

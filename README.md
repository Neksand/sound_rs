# 🎵 sound_rs

<!-- mcp-name: io.github.Neksand/soundrs -->

[![PyPI](https://img.shields.io/pypi/v/sound_rs)](https://pypi.org/project/sound-rs/)
[![crates.io](https://img.shields.io/crates/v/sound_rs)](https://crates.io/crates/sound_rs)
[![Downloads](https://img.shields.io/pypi/dm/sound_rs)](https://pypi.org/project/sound-rs/)
[![Python](https://img.shields.io/pypi/pyversions/sound_rs)](https://pypi.org/project/sound-rs/)
[![CI](https://img.shields.io/github/actions/workflow/status/Neksand/sound_rs/ci.yml?branch=master)](https://github.com/Neksand/sound_rs/actions/workflows/ci.yml)
[![Stars](https://img.shields.io/github/stars/Neksand/sound_rs?style=flat)](https://github.com/Neksand/sound_rs/stargazers)
[![Docs](https://img.shields.io/badge/docs-neksand.github.io%2Fsound__rs-ff5a36)](https://neksand.github.io/sound_rs/)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/Neksand/sound_rs/blob/master/LICENSE)

![sound_rs — audio for Python, without ffmpeg](https://neksand.github.io/sound_rs/assets/card.png)

**Play, stream, decode, record and edit audio in Python — without ffmpeg.**

sound_rs is a fast audio library with a Rust core and wheels for Linux, macOS and
Windows. The decoders are compiled in, so there is no ffmpeg binary, no PortAudio
install and no libsndfile to wire up. One package covers playback, a seekable
`Player`, NumPy decoding with resampling, microphone recording, WAV writing, frame-first
editing and level analysis, a `soundrs` CLI and an MCP server for coding agents.

```bash
pip install sound_rs
```

Works with Python 3.10+ (one stable-ABI wheel per platform).

**Documentation:** [neksand.github.io/sound_rs](https://neksand.github.io/sound_rs/) — guides,
API reference, CLI, benchmark methodology and [migration recipes](https://neksand.github.io/sound_rs/migration.html).

**Latest release:** [0.10.1](https://github.com/Neksand/sound_rs/releases/tag/v0.10.1) — `istft` now
reconstructs odd FFT sizes exactly via an optional `n_fft` argument.
[0.10.0](https://github.com/Neksand/sound_rs/releases/tag/v0.10.0) — pure-Rust
**FLAC & AIFF encoding** (zero external deps), multitrack `mix`/`overlay`/`crossfade`,
silence tools (`detect_silence`/`trim_silence`/`split_on_silence`), **ITU-R BS.1770-4 LUFS**
loudness & normalization, RBJ biquad filters, dynamics (`compress`/`limit`/`delay`), signal
synthesis (`sine`/`noise`/`silence`/`chirp`), and high-speed **STFT/ISTFT/Mel-spectrogram/MFCC**
analysis via `realfft` — plus multi-format CLI/MCP `convert`/`edit`/`mix` and LUFS `levels`.
[0.9.7](https://github.com/Neksand/sound_rs/releases/tag/v0.9.7) delivered up to 3× faster
zero-copy editing, streaming WAV conversion (9.8× less RAM), multi-track packet filtering,
`Decoder.seek`/`position` and symlink-safe temp files.
For coding agents: [llms.txt](https://neksand.github.io/sound_rs/llms.txt) and [AGENTS.md](https://github.com/Neksand/sound_rs/blob/master/AGENTS.md).

---

## ⚡ Quick start

```python
import sound_rs

# Play a file — blocks until it ends, releases the GIL
sound_rs.play_audio("music.mp3")

# Decode to a float32 NumPy array, shape (frames, channels)
audio, rate = sound_rs.load("music.flac")

# Or resample to 16 kHz mono in one call for datasets / speech models
audio, rate = sound_rs.load("music.flac", sample_rate=16000, mono=True)

# Metadata without decoding the whole file
print(sound_rs.probe("music.m4a"))
# {'codec': 'aac', 'sample_rate': 44100, 'channels': 2, 'duration_seconds': 213.4, ...}
```

A persistent player with pause, seek, volume and queueing:

```python
import sound_rs

with sound_rs.Player() as player:
    player.play_file("music.flac")   # streams from disk, returns immediately
    player.volume = 0.7
    player.seek(42.0)
    player.pause()
    player.resume()
    print(player.position, player.duration)
    player.enqueue("next.mp3")
    player.wait()
```

Record from the microphone and save a take:

```python
with sound_rs.Recorder() as recorder:
    audio, rate = recorder.record(5.0)          # float32, (frames, channels)
    recorder.record_to("take.wav", 5.0)         # record and save PCM16 WAV
```

No audio hardware to try it? Run the bundled no-device demo:

```bash
python examples/demo.py
```

---

## 🤔 Why sound_rs

| | **sound_rs** | soundfile + sounddevice | pydub | playsound / playsound3 |
|---|---|---|---|---|
| Formats | WAV, MP3, FLAC, OGG/Vorbis, M4A (AAC/ALAC), Opus (Ogg/WebM), AIFF, CAF | WAV, FLAC, MP3, OGG; no AAC | whatever ffmpeg reads | depends on OS backend |
| External runtime | none — decoders in the wheel | libsndfile + PortAudio | ffmpeg on `PATH` | OS-specific |
| Streaming playback, seek, pause | built in | custom `OutputStream` + queue | no seek; extra playback backend | no controls |
| Recording | yes | yes | no | no |
| Decode to NumPy + resample | yes, one call | decode only | via ffmpeg | no |
| Python 3.13 / 3.14 | wheels | wheels | 0.25.1 (2021) needs `audioop-lts` | original unmaintained |
| CLI + MCP for agents | yes | no | no | no |
| Editing, mixing & silence | **yes** (`trim`, `mix`, `overlay`, `crossfade`, `split_on_silence`) | no | yes | no |
| DSP, LUFS loudness, synthesis & STFT/Mel/MFCC | **yes** (native Rust) | no | partial effects | no |
| Lossless export (WAV, FLAC, AIFF) | **yes** (pure Rust, no libsndfile) | yes (via libsndfile) | via ffmpeg | no |

The design goal is **one fast, typed, zero-ffmpeg wheel** covering playback, streaming,
recording, multi-format decoding, lossless WAV/FLAC/AIFF writing, multitrack editing,
BS.1770 LUFS loudness, DSP filters/dynamics, synthesis and librosa-compatible STFT/Mel/MFCC
spectral analysis — with nothing external to install. Only lossy MP3/AAC export still calls
for ffmpeg.

---

## 🧩 Benchmarks

**Latest local run:** 2026-11-12 on Apple M5 Pro, Python 3.14, against soundfile,
sounddevice, miniaudio, librosa and pydub — [full report](https://github.com/Neksand/sound_rs/blob/master/bench/REPORT-2026-11-12.md).
Every measurement runs in its own process; median and p95 over repeated runs;
competitors decode the same generated files.

| Axis | sound_rs | closest competitor |
|---|---|---|
| Import, cold process | **1.0 ms** | 28.3 ms (soundfile) |
| Metadata, 10 min MP3 | **1.1 ms** | ~32 ms (soundfile) |
| First sound, 10 min FLAC | **10.2 ms** | 475 ms (soundfile + sounddevice) |
| Peak RSS, streaming that file | **39 MB** | 252 MB (soundfile + sounddevice) |
| Playback overhead, 3 s tone | **+26 ms** | +216 ms (sounddevice) |
| Decode 10 min FLAC | **260 ms** | 278 ms (pydub); 458 ms (soundfile) |
| Decode 10 min M4A/AAC | **353 ms** | 577 ms (pydub); soundfile unsupported |
| Batch decode, 2 FLAC files | **260 ms** | 462 ms (soundfile) |

What the numbers do not hide:

- **WAV decode is a memcpy race:** 120 ms vs 113 ms for miniaudio — that is the
  whole gap.
- **MP3 decode is ~17% slower than libsndfile** on the 10-minute file (311 vs
  266 ms, and 296 ms for miniaudio) after removing minimp3 for a single,
  gapless-correct Symphonia decoder. All are far faster than realtime.
- **AAC decode is slower than the other formats** (353 ms vs 260 ms for FLAC) but
  that is still faster than pydub with ffmpeg (577 ms), and libsndfile cannot
  read M4A/AAC at all.
- **Timings are one machine, one date.** The [benchmark page](https://neksand.github.io/sound_rs/benchmarks.html)
  keeps the method, the historical 0.3.0 numbers and the rows where sound_rs loses.

Reproduce it:

```bash
python bench/run.py                 # sound_rs only
python bench/run.py --compare       # + soundfile / sounddevice / miniaudio / librosa / pydub
python bench/run.py --compare --no-audio   # device-free subset
```

---

## 🚀 Features

- **Formats:** WAV (including tested 24-bit PCM), MP3, FLAC, OGG/Vorbis, AAC and ALAC in
  M4A/MP4, Opus in Ogg/WebM, AIFF and CAF; support depends on codec and container,
  not just the file extension
- **Streaming playback:** incremental decoding into a bounded one-second playback ring;
  the full file is not retained in memory, while decoder/filter/process overhead is additional
- **`Player`:** one output stream stays open — `play_file`, `play_array`, `pause`, `resume`, `seek`,
  `stop`, `volume`, `position`, `duration`, `paused`, `underruns`, `latency`
- **Decode to NumPy:** `load(path, sample_rate=, mono=, offset=, duration=)` — resample to
  16 kHz mono in one call, or decode only a window
- **Streaming decoder:** `Decoder(path, block_frames=, sample_rate=, mono=)` iterates
  fixed-size float32 blocks with bounded memory, retained resampler state, `seek()`/`position`
  and GIL release
- **Parallel decode:** `load_many(paths, sample_rate=, mono=, on_error="skip")` uses every
  core, releases the GIL and can leave `None` for corrupt files
- **Recording:** `Recorder()` captures from the microphone; `record_to(path, seconds)`
  saves a take in one call, and `record_to(..., streaming=True)` encodes chunks to a
  temporary WAV during capture (bounded memory) and renames it only on success. A bounded
  callback ring feeds a collector thread; overflow and device faults raise an error
  instead of returning an incomplete successful take
- **Writing:** `write(path, audio, rate, subtype=)` saves WAV as PCM16, PCM24 or float32;
  `write_bytes` returns the same WAV without touching disk; `WavWriter(path, rate,
  channels, subtype)` appends chunks with bounded memory and finalizes the header on
  `close()`/context exit. Encoding releases the GIL
- **Editing and levels:** `trim`, `join`, `gain(db)`, `fade`, `normalize`, `peak`, `rms` —
  frame counts, new arrays (inputs never mutated), 1D/2D shape preserved, non-finite input
  rejected with `sound_rs.SoundRsError(code="usage")`
- **Queues and live input:** `Player.enqueue(path)` chains tracks; `begin_feed/feed` push
  samples from Python with backpressure. Queueing requires a file source; feed timeouts
  measure lack of progress, and `wait()` includes the final audio drain
- **Gapless metadata:** encoder delay/padding are trimmed where available. All MP3 paths
  use Symphonia; AAC can retain less than one codec frame of tail padding
- **Metadata:** `get_audio_info` returns the `(rate, channels, duration)` tuple;
  `probe` returns a dict with codec, bit depth, frames and optional fields
- **Resampling:** rubato's FFT resampler with a proper anti-aliasing filter
  and streaming EOF drain that preserves the converted frame count and filter tail
- **Device-native output:** the stream opens in whatever sample format the device
  wants (f32, f64, i16, i32, u8, u16)
- **Errors:** library failures raise `sound_rs.SoundRsError` with a stable `.code`
  (`io`, `format`, `device`, `stalled`, `unsupported`, `usage`)
- **Tested behavior:** malformed-input mutation tests, quantized fixture hashes and MP3
  length/level checks, ring-starvation reporting. The full list is on the [docs site](https://neksand.github.io/sound_rs/guarantees.html).
- **No external decoder:** MP3, FLAC, OGG, AAC, Opus, ALAC, AIFF, CAF and WAV decoders are inside the wheel.
  Linux wheels bundle the ALSA runtime; source builds need ALSA development headers. NumPy is
  required for array APIs
- **CLI and MCP:** `soundrs info --json`, `soundrs levels --json`, streaming
  `soundrs convert` (`--sample-rate`, `--mono`), `soundrs edit`
  (trim/gain/fade/normalize with `--json` summary), and `soundrs mcp` with
  `audio_info`, `audio_levels`, `convert` and `edit_audio` for agent tool calls without
  opening an audio device
- **Typed:** ships `sound_rs.pyi` and `py.typed`, so editors autocomplete everything

---

## 🧠 Installation

```bash
pip install sound_rs
```

Wheels are built with the stable ABI (`abi3-py310`): one per platform — Linux
x86_64 and aarch64 (glibc), Linux x86_64 (musl), Windows amd64, macOS arm64 and
Intel — each covering Python 3.10 and newer. Other platforms build from source.

For loading, writing, array playback and recording arrays, use `pip install 'sound_rs[numpy]'`.
Python argument conversion may raise `TypeError` or `OverflowError`; float64 arrays are rejected.

---

## ⌨️ Command line

Installing the package also installs `soundrs`, so you can check the setup and read the docs
without opening Python:

```bash
soundrs --help       # commands and the documentation link
soundrs devices      # output devices, default marked with *
soundrs info a.flac  # rate, channels, duration; decodes if the header is incomplete
soundrs info a.flac --json
soundrs levels a.flac --json
soundrs convert a.mp3 a.wav --subtype pcm24 --sample-rate 16000 --mono
soundrs edit a.mp3 b.wav --start 5 --end 20 --fade-in 0.3 --fade-out 1 --gain -3 --normalize 0.9 --json
soundrs mcp          # MCP stdio server for agents (audio_info, audio_levels, convert, edit_audio)
soundrs play a.flac --volume 0.5
soundrs docs         # prints https://neksand.github.io/sound_rs/
```

Exit codes: `0` success, `1` runtime failure, `2` bad usage.

## 💻 Usage

File-path arguments accept `str` or `os.PathLike` (`pathlib.Path`) throughout, including
`Player.play_file`, `Player.enqueue` and `Recorder.record_to`.

### The player

```python
import sound_rs

with sound_rs.Player() as player:
    player.play_file("music.flac")   # returns immediately, streams from disk
    player.volume = 0.7
    player.seek(42.0)
    player.pause()
    player.resume()
    print(player.position, player.duration)
    player.wait()                    # block until it ends

sound_rs.list_devices()              # [(0, "MacBook Pro Speakers", True), ...]
```

Create, use and destroy each `Player` or `Recorder` on the same thread. Separate threads
can own separate instances. Playback waits release the GIL; preparation and teardown can
still run while holding it.

### Write a file

```python
import sound_rs

audio, rate = sound_rs.load("take.flac")          # (frames, channels)
sound_rs.write("take.wav", audio, rate, subtype="pcm24")
raw = sound_rs.write_bytes(audio, rate)            # complete WAV as bytes
```

Arrays use `(frames, channels)` — the layout `load` returns — so a load/write round-trip
needs no transpose. For long output, stream chunks with `WavWriter`:

```python
with sound_rs.WavWriter("long.wav", 48000, 2, "pcm24") as writer:
    for block in blocks:                 # (frames, 2) float32
        writer.write(block)
```

`Recorder.record_to("take.wav", 300.0, subtype="pcm24", streaming=True)` uses the same
bounded-memory writer while recording and only replaces the destination after success.

### Queue and live input

```python
import numpy as np
import sound_rs

with sound_rs.Player() as player:
    player.play_file("a.flac")
    player.enqueue("b.mp3")                # plays next, own rate and layout
    player.wait()

player = sound_rs.Player()
player.begin_feed(48000)
player.feed(np.zeros(4800, dtype=np.float32))   # blocks when the buffer is full
player.end_feed()
player.wait()
```

### Inspect and decode

```python
sample_rate, channels, duration = sound_rs.get_audio_info("music.mp3")  # header when sufficient
info = sound_rs.probe("music.mp3")                                      # dict incl. codec/bit depth
audio, rate = sound_rs.load("music.flac")                               # (frames, channels) float32
audio, rate = sound_rs.load("music.flac", sample_rate=16000, mono=True) # dataset shape

pairs = sound_rs.load_many(["a.flac", "b.flac", "c.flac"])              # parallel
pairs = sound_rs.load_many(paths, on_error="skip")                      # None for corrupt files

with sound_rs.Decoder("long.flac", block_frames=4800, sample_rate=16000, mono=True) as d:
    for block in d:
        process(block)          # bounded memory, (frames, 1) float32
```

### From a NumPy array

```python
import numpy as np

rate = 44100
t = np.linspace(0, 2.0, rate * 2, endpoint=False, dtype=np.float32)
sound_rs.play_array(np.sin(2 * np.pi * 440 * t), rate)   # mono, 1D
sound_rs.play_array(np.stack([left, right]), rate)       # 2D, channels first
sound_rs.play_sine_wave(440.0, 1.0, 44100)
```

### Edit and measure

```python
import sound_rs

audio, rate = sound_rs.load("music.flac")                    # (frames, channels) float32
clip = sound_rs.trim(audio, int(10 * rate), int(30 * rate))  # frame range, not seconds
clip = sound_rs.fade(clip, int(0.5 * rate), int(2 * rate))   # linear fade in / out
clip = sound_rs.gain(clip, -1.5)                             # amplitude dB: 10 ** (db / 20)
clip = sound_rs.normalize(clip, 0.9)                         # peak to 0.9 full scale
print(sound_rs.peak(clip), sound_rs.rms(clip))               # linear levels (0.0 if empty)
sound_rs.write("clip.wav", clip, rate, subtype="pcm24")

long = sound_rs.join([sound_rs.trim(audio, 0, rate), clip])  # same channel count
```

Editing is frame-first and returns new arrays; inputs are never modified. Details and
validation rules are in [Editing and levels](https://neksand.github.io/sound_rs/editing.html).

### Coming from another library?

[Side-by-side migration recipes](https://neksand.github.io/sound_rs/migration.html) for
sounddevice, soundfile, pydub and playsound live in the docs.

---

## 🛠️ Roadmap

| Step | Feature | Description |
|------|---------|-------------|
| ✅ 1 | Playback + formats | WAV, MP3, FLAC, OGG, M4A/AAC/ALAC, AIFF, CAF, 24-bit |
| ✅ 2 | NumPy integration | 1D/2D arrays, `load`, `load_many` |
| ✅ 3 | `Player` | Persistent stream: pause, seek, volume, position |
| ✅ 4 | Streaming decode | Bounded playback ring, incremental file decoding |
| ✅ 5 | Device selection | `list_devices`, `list_input_devices`, `device=` |
| ✅ 6 | Recording | `Recorder`: microphone to float32 array |
| ✅ 7 | Queues and live input | `enqueue`, `begin_feed`/`feed` |
| ✅ 8 | Datasets | `load(..., sample_rate=16000, mono=True)`, parallel `load_many` |
| ✅ 9 | Writing files | `write`, `Recorder.record_to`, PCM16/PCM24/float32 WAV |
| ✅ 10 | Opus and metadata | Opus in Ogg/WebM, `probe()`, continuous fed resampling |
| ✅ 11 | Editing and levels | Frame-first `trim`, `join`, `gain`, `fade`, `normalize`, `peak`, `rms` with explicit semantics and tests |
| ✅ 12 | Streaming WAV writing | `WavWriter` chunked append/finalize and `Recorder.record_to(streaming=True)` with temp-file rename and bounded memory |
| Under investigation | Hot-swap on disconnect | Requires device-backed recovery and cancellation tests on each OS |
| Planned | Mixing and effects | Multitrack mix, effects chain and compressed export; out of scope for now |
| Under investigation | FFT/STFT, filters and synthesis | Independent numerical references and documented axes/latency |

The [implementation plan](https://github.com/Neksand/sound_rs/blob/master/docs/IMPLEMENTATION_PLAN.md) gives acceptance criteria. The
[engineering audit](https://github.com/Neksand/sound_rs/blob/master/docs/reports/ENGINEERING_AUDIT.md) and [PR roadmap](https://github.com/Neksand/sound_rs/blob/master/docs/PR_ROADMAP.md)
distinguish current capabilities, proposed fixes and deferred work.

---

## 🧪 Development

```bash
cargo test                      # decode, gapless, seek, fuzzing, properties, player
cargo clippy --all-targets -- -D warnings
maturin develop --release       # build into your venv
python tests/smoke.py           # end-to-end decode + API checks
python tests/test_validation.py # invalid inputs, WAV boundaries, NumPy layouts, GIL
SOUND_RS_PLAY=1 python tests/smoke.py   # also plays (needs an audio device)
python tests/decode_regression.py  # PCM hashes; must not change
python docs/check_api.py        # every public name is documented
python docs/check_site.py       # links, anchors, search, sitemap, Markdown and llms
python -m unittest discover -s tests -p 'test_*.py'
python3 docs/_build.py          # docs site, llms.txt and .md pages
python bench/run.py --compare --no-audio  # reproducible device-free subset
```

Contributions are welcome — see [CONTRIBUTING.md](https://github.com/Neksand/sound_rs/blob/master/CONTRIBUTING.md).

---

## ⚙️ Built With

- 🦀 **Rust** — performance and safety
- 🔗 **PyO3** — Python bridge
- 🧰 **Maturin** — building and publishing
- 🔊 **cpal**, **symphonia**, **rubato** — output, decoding, resampling

---

## 👨‍💻 Author

**Nurassyl Mussainov**
Kazakhstan 🇰🇿 — Python / Rust Developer

🔗 GitHub: [Neksand](https://github.com/Neksand)
📦 PyPI: [sound_rs](https://pypi.org/project/sound-rs/)

If sound_rs saves you from installing ffmpeg or wiring three libraries together, a ⭐ on
[GitHub](https://github.com/Neksand/sound_rs) helps other people find it.

---

## 📜 License

Licensed under the **MIT License** — free for personal and commercial use.

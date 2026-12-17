# AGENTS.md

Guidance for coding agents working on `sound_rs`. Humans: see `README.md`.

## What this is

A Python audio library written in Rust (PyO3 + maturin): playback, streaming, recording,
decoding to NumPy, frame-first editing/levels and WAV writing. No ffmpeg, no system decoders.

## Layout

| Path | Owns |
|---|---|
| `src/lib.rs` | module registration, most PyO3 functions, NumPy conversion, `SoundRsError` |
| `src/audio.rs` | decoding (symphonia 0.6 + symphonia-opus), gapless trim, MP4 edit list, resampling (rubato), channel conversion |
| `src/edit.rs` | frame-first array editing and levels: `trim`, `join`, `gain`, `fade`, `normalize`, `peak`, `rms` |
| `src/player.rs` | the persistent output stream: `Player`, queue, fed streams, underruns |
| `src/decoder.rs` | incremental `Decoder`: fixed-size blocks, optional resampling and mono |
| `src/mcp.rs` | Model Context Protocol stdio server (`soundrs mcp`) |
| `src/recorder.rs` | input devices and `Recorder` (in-memory and streaming `record_to`) |
| `src/writer.rs` | WAV encoding: one-shot `write`/`write_bytes`, incremental `WavStream`/`WavWriter` |
| `src/cli.rs` | the `soundrs` command |
| `tests/` | smoke tests, decode fixtures, PCM hashes |
| `bench/` | benchmark harness (`run.py`) |
| `docs/` | static docs site; content lives in `docs/_content.py` |

## Commands

```bash
cargo test                                   # unit + fuzz + properties
cargo test --no-default-features             # no NumPy feature
cargo audit                                  # RustSec advisories; must be clean
cargo clippy --all-targets -- -D warnings    # must be clean
cargo fmt --all -- --check
maturin develop --release                    # build into the active venv
python tests/smoke.py                        # API end-to-end, no audio needed
SOUND_RS_PLAY=1 python tests/smoke.py        # + real playback and recording
python tests/decode_regression.py            # PCM hashes; must not change
python docs/check_api.py                     # every public name is documented
python docs/check_site.py                    # local links and generated indexes
python -m unittest discover -s tests -p 'test_*.py'
python3 docs/_build.py                       # regenerate docs, llms.txt, .md pages
python bench/run.py --compare                # benchmark
python bench/run.py --compare --no-audio     # no speaker/microphone access
```

CI is configured for Rust tests on Linux, Windows and macOS; headless Python checks run on
Python 3.12 on each OS and Python 3.10/3.14 on Linux. Hardware playback/recording and full benchmarks are
separate optional runs; never report them passed merely because a headless job passed.

## Invariants — do not break

1. **Keep registered APIs synchronized:** Rust functions/classes/members, `sound_rs.pyi`,
   and `docs/api.html` (via `docs/_content.py`). `docs/check_api.py` compares registrations
   and members with the stub and checks scoped documentation; it does not verify signatures.
2. **Library failures use `SoundRsError` with a `.code`** from `io`, `format`, `device`,
   `stalled`, `unsupported`, `usage`. Python argument conversion can raise `TypeError` or
   `OverflowError`; preserve strict float32 dtype rejection. No panic may cross the FFI boundary.
3. **Audio data callbacks must not allocate, block or touch Python.** Playback copies and
   applies gain from an `Arc<Vec<f32>>` or an `rtrb` ring; capture converts into a bounded
   ring. Silence on playback lock contention is not counted in `Player.underruns`.
4. **Release the GIL around bulk decode/write and playback/recording waits** using the
   PyO3 `py.detach` API.
   Do not claim every blocking path releases it: array preparation, player joins and device
   teardown still have ownership constraints. Create, use and destroy each Player/Recorder
   on the same thread; sequential access from another thread is also invalid.
5. **Arrays are float32.** `load`/`write` use `(frames, channels)`; `play_array` takes
   `(channels, frames)`. Do not silently accept float64.
6. **Preserve decode regressions.** Fifteen fixtures compare dimensions/rates; lossless and
   MP3 fixtures use PCM hashes rounded to 1e-4, Opus uses an RMS tolerance because decoder
   output can vary a few LSB across CPUs. These checks do not detect every sample
   change or prove cross-CPU identity. Verify against ffmpeg before updating expectations.
7. **Editing helpers are frame-first.** Inputs are float32 1D/2D arrays; every helper
   returns a new array with the same layout, never mutates inputs, rejects non-finite
   samples with `usage`, preserves empty shapes, and `join` requires matching channel
   counts. `gain` is amplitude decibels (`10 ** (db / 20)`), `fade` is linear with exact 0/1
   endpoints, `normalize` takes a positive linear `target_peak` and leaves silence as a
   copy, `rms` accumulates in f64. Tests live in `src/edit.rs` and `tests/test_edit.py`.
8. **Gate:** nothing is pushed, tagged, published or deployed without the maintainer's
   explicit approval after seeing the report.

## Adding a feature

1. Write the failing test first (`cargo test` for logic, `tests/smoke.py` for the Python
   surface).
2. Implement in the module that owns the concern; do not add a layer.
3. Add the stub to `sound_rs.pyi` and the section to `docs/_content.py`.
4. `python3 docs/_build.py` and `python docs/check_api.py`.
5. Update `README.md` features and the changelog page.
6. Run the full command list above.

## Style

- Match the surrounding code; comments explain *why*, not *what*.
- No new crates or system dependencies without a written reason. Linux already requires
  ALSA (runtime for wheels, development headers for source builds).
- Prefer deleting code to adding it. A helper used once is not a helper.

## Traps seen before

- `pyo3` methods called from Rust need `pub(crate)`; console scripts need `sys.argv`, not
  `std::env::args()`.
- cpal streams are `!Send`; `Player`/`Recorder` are `unsendable` pyclasses.
- Container seeks land on packet boundaries; `Stream::seek` records the difference and drops
  it on the next packet. Do not "simplify" that away.
- Full-file MP3 goes through Symphonia now; it used to use minimp3. Full-file, bytes,
  streaming and windowed MP3 share one decoder path. The fixture aligns with ffmpeg at lag 0.
- AAC-in-MP4 bytes read the MP4 edit list for priming, same as the file path.
- Symphonia 0.6's MP3 and Vorbis decoders apply their own packet trims; do not subtract
  container delay/padding again. `Track.num_frames` is the playable count after delay.
- Opus in WebM keeps pre-skip in `OpusHead`; Matroska does not expose final padding, so the
  WebM path can retain up to one Opus packet of tail audio.
- `pub(crate)` inside `#[pymethods]` is still exposed to Python. Check the generated API,
  not just Rust visibility; keep `Player.play_samples` documented and typed.
